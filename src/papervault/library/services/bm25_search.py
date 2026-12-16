"""Per-term BM25 ranking over the year-eligible library corpus + the shared
fair-share round-robin shortlister (search_papers Stage 1 + Stage 2.5, §2/§4).

V6 (2026-05-31): the old single-pool ``bm25_topk`` + ``dedupe_pool`` are GONE.
The library arm now builds ``BM25Okapi`` ONCE over the year-eligible corpus and
queries it once per search term (``bm25_per_term_ranklists``), emitting one
ranked node-ref list per term — byte-identical in shape to the external arm's
per-term ranklists. ONE ``round_robin`` (per-arm key-fn) fair-shares either arm's
``list[list[node]]`` down to a cap. ``_node_key`` is the inline identity helper
for EXTERNAL nodes (and the cross-arm fold collision test); LIBRARY nodes key on
their stable ``Paper.key``.

RRF consensus (2026-06-01): ``rrf_fuse`` + ``reorder_ranklists_by_rrf`` add true
Reciprocal Rank Fusion (``score = Σ 1/(RRF_K + rank0)``) as a calibration-free
cross-term / cross-backend CONSENSUS signal. RRF re-orders each per-term list
(consensus to the head) — the WITHIN-term half of the locked composition — while
``round_robin`` stays the BETWEEN-term diversity FLOOR (every term keeps a slot,
term-0 the A1 anchor leading each cycle). RRF reorders; round-robin guarantees.
"""
from __future__ import annotations

from collections import OrderedDict, defaultdict
import logging
import math
import re
import threading
from typing import Any, Callable

import numpy as np

from ..models import normalize_title

logger = logging.getLogger(__name__)


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    """Lowercase + alphanumeric tokens. Ignores punctuation / unicode."""
    return _TOKEN_RE.findall((text or "").lower())


def _paper_text(p: dict) -> str:
    """Concatenate paper fields into a single string for the BM25 corpus."""
    authors = p.get("authors") or []
    if not isinstance(authors, list):
        authors = []
    return " ".join(filter(None, [
        p.get("title") or "",
        p.get("venue") or "",
        (p.get("abstract") or "")[:2000],   # cap abstract to 2K chars (named recall ceiling, §10)
        " ".join(str(a) for a in authors),
        str(p.get("year") or ""),
    ]))


def _node_key(node: dict) -> str:
    """Inline identity key for an EXTERNAL node (and the cross-arm fold collision
    test). Precedence: normalized DOI > version-stripped arXiv id
    (case-insensitive) > normalized title > a per-OBJECT ``_uid:<id>`` sentinel.

    The ``_uid`` fallback is per-object (NOT copy-tolerant): it gives an
    identity-LESS node a guaranteed-unique key so two all-empty-identity works
    stay DISTINCT (they ARE distinct works, must not collide). Computed at the
    POINT OF USE — never stamped onto a node.
    """
    doi = (node.get("doi") or "").strip().lower()         # _norm_doi
    if doi:
        return f"doi:{doi}"
    ax = node.get("arxiv_id") or ""
    ax = re.sub(r"[vV]\d+$", "", ax)                       # version-strip, case-insensitive
    if ax:
        return f"arx:{ax}"
    nt = normalize_title(node.get("title") or "")
    if nt:
        return f"ttl:{nt}"
    return f"_uid:{id(node)}"                              # all three empty → unique sentinel


_BM25_K1 = 1.5
_BM25_B = 0.75
_BM25_EPSILON = 0.25
# Keep at most 1 active corpus index (matching paper_library_client's maxsize=1
# idiom) so catalog revisions immediately evict superseded posting tables.
_BM25_CACHE_MAXSIZE = 1
_BM25_CACHE_LOCK = threading.Lock()
_BM25_CACHE: OrderedDict[Any, _OkapiInvertedIndex] = OrderedDict()


class _InflightBuild:
    __slots__ = ("event", "index")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.index: _OkapiInvertedIndex | None = None


_BM25_INFLIGHT: dict[Any, _InflightBuild] = {}


class _OkapiInvertedIndex:
    """Exact Okapi BM25 inverted posting-list index (bit-identical to ``rank_bm25.BM25Okapi``).

    Precomputes per-(term, doc) score contributions once per corpus snapshot so
    each query token executes a single NumPy indexed add over matching docs
    instead of scanning the full 30k-document corpus in Python.
    """

    __slots__ = ("corpus_size", "empty_vocab", "postings", "key_rank")

    def __init__(
        self,
        corpus_size: int,
        empty_vocab: bool,
        postings: dict[str, tuple[np.ndarray, np.ndarray]],
        key_rank: np.ndarray,
    ) -> None:
        self.corpus_size = corpus_size
        self.empty_vocab = empty_vocab
        self.postings = postings
        self.key_rank = key_rank

    @classmethod
    def build(cls, pool: list[dict]) -> _OkapiInvertedIndex:
        corpus_size = len(pool)
        doc_lens = np.empty(corpus_size, dtype=np.int64)
        raw_doc_ids: dict[str, list[int]] = defaultdict(list)
        raw_tfs: dict[str, list[int]] = defaultdict(list)
        total_tokens = 0

        for idx, paper in enumerate(pool):
            tokens = _tokenize(_paper_text(paper))
            doc_len = len(tokens)
            doc_lens[idx] = doc_len
            total_tokens += doc_len
            if doc_len:
                freqs: dict[str, int] = {}
                for word in tokens:
                    freqs[word] = freqs.get(word, 0) + 1
                for word, tf in freqs.items():
                    raw_doc_ids[word].append(idx)
                    raw_tfs[word].append(tf)

        if total_tokens == 0 or not raw_doc_ids:
            return cls(
                corpus_size=corpus_size,
                empty_vocab=True,
                postings={},
                key_rank=np.empty(0, dtype=np.int32),
            )

        avgdl = total_tokens / corpus_size
        norm_base = _BM25_K1 * (1.0 - _BM25_B + _BM25_B * doc_lens / avgdl)

        idf: dict[str, float] = {}
        idf_sum = 0.0
        negative_idfs: list[str] = []
        for word, doc_ids in raw_doc_ids.items():
            df = len(doc_ids)
            val = math.log(corpus_size - df + 0.5) - math.log(df + 0.5)
            idf[word] = val
            idf_sum += val
            if val < 0.0:
                negative_idfs.append(word)
        average_idf = idf_sum / len(idf)
        eps = _BM25_EPSILON * average_idf
        for word in negative_idfs:
            idf[word] = eps

        k1_plus_1 = _BM25_K1 + 1.0
        postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for word, doc_ids in raw_doc_ids.items():
            w_idf = idf[word]
            if w_idf == 0.0:
                continue
            d_arr = np.asarray(doc_ids, dtype=np.int32)
            tf_arr = np.asarray(raw_tfs[word], dtype=np.int64)
            contrib = w_idf * (tf_arr * k1_plus_1 / (tf_arr + norm_base[d_arr]))
            postings[word] = (d_arr, contrib)

        # Precompute total tiebreak order: ascending stable Paper.key, preserving
        # original index order on identical keys (matches Python Timsort).
        order = sorted(range(corpus_size), key=lambda i: pool[i].get("key") or "")
        key_rank = np.empty(corpus_size, dtype=np.int32)
        for rank, doc_idx in enumerate(order):
            key_rank[doc_idx] = rank

        return cls(
            corpus_size=corpus_size,
            empty_vocab=False,
            postings=postings,
            key_rank=key_rank,
        )

    def rank_terms(self, pool: list[dict], terms: list[str]) -> list[list[dict]]:
        if self.empty_vocab:
            return [[] for _ in terms]
        scores = np.zeros(self.corpus_size, dtype=np.float64)
        postings = self.postings
        key_rank = self.key_rank
        ranklists: list[list[dict]] = []
        for term in terms:
            tokens = _tokenize(term)
            if not tokens:
                ranklists.append([])
                continue
            scores.fill(0.0)
            touched = False
            for q in tokens:
                entry = postings.get(q)
                if entry is not None:
                    d_arr, contrib = entry
                    scores[d_arr] += contrib
                    touched = True
            if not touched:
                ranklists.append([])
                continue
            pos = np.flatnonzero(scores > 0.0)
            if pos.size == 0:
                ranklists.append([])
                continue
            perm = np.lexsort((key_rank[pos], -scores[pos]))
            ranklists.append([pool[i] for i in pos[perm].tolist()])
        return ranklists


def _corpus_cache_key(pool: list[dict]) -> tuple[tuple[Any, ...], ...]:
    """Exact positional content key for ``pool`` reusing Python's cached str hashes."""
    return tuple(
        (
            p.get("key") or "",
            p.get("title") or "",
            p.get("venue") or "",
            p.get("abstract") or "",
            tuple(p["authors"]) if isinstance(p.get("authors"), list) else (),
            p.get("year") or "",
        )
        for p in pool
    )


def _corpus_cache_key_fallback(pool: list[dict]) -> tuple[tuple[str, str], ...]:
    """Guaranteed-hashable fallback key if a caller supplies unhashable dict values."""
    return tuple((str(p.get("key") or ""), _paper_text(p)) for p in pool)


def _clear_bm25_cache() -> None:
    """Clear the process-local BM25 inverted index cache (for tests/memory hygiene)."""
    with _BM25_CACHE_LOCK:
        _BM25_CACHE.clear()


def _get_or_build_index(pool: list[dict]) -> _OkapiInvertedIndex:
    cache_key: Any = _corpus_cache_key(pool)
    while True:
        inflight: _InflightBuild | None = None
        mine: _InflightBuild | None = None
        with _BM25_CACHE_LOCK:
            try:
                cached = _BM25_CACHE.get(cache_key)
            except TypeError:
                cache_key = _corpus_cache_key_fallback(pool)
                cached = _BM25_CACHE.get(cache_key)
            if cached is not None:
                _BM25_CACHE.move_to_end(cache_key)
                return cached
            inflight = _BM25_INFLIGHT.get(cache_key)
            if inflight is None:
                mine = _InflightBuild()
                _BM25_INFLIGHT[cache_key] = mine

        if inflight is not None:
            inflight.event.wait()
            if inflight.index is not None:
                return inflight.index
            continue

        assert mine is not None
        try:
            index = _OkapiInvertedIndex.build(pool)
            mine.index = index
            with _BM25_CACHE_LOCK:
                _BM25_CACHE[cache_key] = index
                _BM25_CACHE.move_to_end(cache_key)
                while len(_BM25_CACHE) > _BM25_CACHE_MAXSIZE:
                    _BM25_CACHE.popitem(last=False)
            return index
        finally:
            with _BM25_CACHE_LOCK:
                if _BM25_INFLIGHT.get(cache_key) is mine:
                    _BM25_INFLIGHT.pop(cache_key, None)
            mine.event.set()


def bm25_per_term_ranklists(pool: list[dict], terms: list[str]) -> list[list[dict]]:
    """Build (or reuse cached) exact Okapi BM25 inverted index over ``pool``;
    return one ranked node-ref list per term.

    Each list = the ``pool`` nodes with BM25 score > 0 for that term, sorted by
    ``(-score, node["key"])`` (DESC score, then ascending stable ``Paper.key`` —
    the shared relevance-NEUTRAL tiebreak). Positional rank is implicit in list
    order; the round-robin consumes node refs directly.

    Empty-token term (CJK / degenerate → ``_tokenize`` → ``[]``) → an EMPTY list
    (NEVER ``pool[:k]``). ``pool`` is the YEAR-ELIGIBLE library subset (==
    ``lib_corpus``). AUTHORITATIVE EMPTY-CORPUS GUARD: ``if not pool: return
    [[] for _ in terms]`` — never construct an index over an empty corpus. This
    helper stamps NO field on any node; the returned lists hold ``pool`` node refs.
    """
    if not pool:
        return [[] for _ in terms]

    index = _get_or_build_index(pool)
    if index.empty_vocab:
        return [[] for _ in terms]
    ranklists = index.rank_terms(pool, terms)

    logger.info(
        "bm25_per_term_ranklists: corpus=%d, terms=%d, per-term hits=%s",
        len(pool), len(terms), [len(rl) for rl in ranklists],
    )
    return ranklists


# Standard Cormack RRF damping constant. score(node) = Σ 1/(RRF_K + rank0).
# k=60 is the canonical value: it makes the rank-1 vs rank-2 contribution ratio
# gentle (1/60 : 1/61 ≈ 1.016), so a paper many lists agree on accrues a high
# consensus score WITHOUT any one list's head dominating — calibration-free,
# which is the whole point for the 6 incomparable-native-score backends.
RRF_K = 60


def rrf_fuse(
    ranklists: list[list[dict]],
    key_fn: Callable[[dict], str],
    *,
    k: int = RRF_K,
) -> dict[str, float]:
    """True Reciprocal Rank Fusion (search_papers §2.5 consensus signal).

    ``score(node) = Σ`` over the per-term ranklists the node appears in of
    ``1 / (k + rank0)``, where ``rank0`` is the node's 0-BASED position IN THAT
    list. A node ranked high in MANY lists (many terms / many backends agreeing)
    accrues a HIGH score = cross-term / cross-backend CONSENSUS, using ONLY
    within-list ORDER — never the incomparable native scores of the 6 backends
    (calibration-free, the reason RRF is the right fuser here). A node alone in
    ONE list still earns its single ``1/(k+rank0)``.

    PURE: returns a ``{key_fn(node): score}`` dict and stamps NOTHING on any
    node. Empty ranklists contribute nothing. Keyed by the per-arm ``key_fn``
    (``_node_key`` external, ``lambda n: n["key"]`` library) so a node surfacing
    under several terms fuses onto ONE identity.
    """
    scores: dict[str, float] = {}
    for rl in ranklists:
        for rank0, node in enumerate(rl):
            key = key_fn(node)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank0)
    return scores


def reorder_ranklists_by_rrf(
    ranklists: list[list[dict]],
    rrf: dict[str, float],
    key_fn: Callable[[dict], str],
) -> list[list[dict]]:
    """Re-sort each per-term ranklist by RRF score DESC (search_papers §2.5).

    Consensus papers (high ``rrf``) rise to each term's HEAD; the node's ORIGINAL
    position (native rank / BM25 order) is the relevance-NEUTRAL stable tiebreak,
    so a tie in RRF preserves the per-term native order. RRF reorders WITHIN a
    term only — a term holding a single niche entry is UNCHANGED (its lone head
    stays its head), so the niche-survives floor that the round-robin guarantees
    is never touched. PURE: returns NEW lists holding the SAME node refs.

    This is the within-term half of the locked RRF ⊕ fair-share composition: RRF
    decides the per-term ORDER, ``round_robin`` keeps the between-term FLOOR.
    """
    out: list[list[dict]] = []
    for rl in ranklists:
        # (-rrf, i): RRF DESC primary; original index i the stable tiebreak.
        reordered = [n for _i, n in sorted(
            enumerate(rl),
            key=lambda pair: (-rrf.get(key_fn(pair[1]), 0.0), pair[0]),
        )]
        out.append(reordered)
    return out


def round_robin(ranklists: list[list[dict]], cap: int, key_fn: Callable[[dict], str]) -> list[dict]:
    """Per-term fair-share round-robin (mechanism 1) — ONE function, called once
    per arm with a per-arm KEY FUNCTION. The BETWEEN-term diversity FLOOR of the
    RRF ⊕ fair-share composition: RRF reorders WITHIN each term (so each list's
    head is now the consensus-best); this floor guarantees every non-empty term
    still contributes that head in round order before any term contributes a
    second — so a niche-but-relevant paper surfaced by only ONE term is never
    dropped by the RRF consensus score.

    Walks the per-term ranklists in cycles, taking the next not-yet-emitted node
    from each non-exhausted term per pass, until ``cap`` is reached or every term
    is exhausted. Term order is the ranklist order, so ``ranklists[0]`` (the A1
    anchor = the verbatim core concept) leads every cycle and is emitted first. A
    node appearing under several terms is emitted exactly ONCE (global ``emitted``
    set keyed on ``key_fn(node)``) but is NOT exiled from its niche term.
    ``key_fn`` is ``_node_key`` (external; non-empty via the ``_uid`` sentinel) or
    ``lambda n: n["key"]`` (library; a real stable ``Paper.key``).
    """
    emitted: set[str] = set()                 # keyed on key_fn(node)
    pool: list[dict] = []
    T_active = [t for t in range(len(ranklists)) if ranklists[t]]
    cursors = {t: 0 for t in T_active}
    while len(pool) < cap and T_active:
        for t in list(T_active):
            rl = ranklists[t]
            while cursors[t] < len(rl):
                if key_fn(rl[cursors[t]]) in emitted:
                    cursors[t] += 1
                    continue
                break
            if cursors[t] >= len(rl):
                T_active.remove(t)
                continue
            node = rl[cursors[t]]
            cursors[t] += 1
            emitted.add(key_fn(node))
            pool.append(node)
            if len(pool) >= cap:
                break
    return pool


def paper_to_dict(paper: Any) -> dict:
    """Normalize a ``Paper`` model object (or dict) into a plain dict shape.

    Used to merge ``library.all_papers()`` (Paper objects) with external
    search results (dicts) into one homogeneous pool. Adds a ``_source_origin``
    marker so the §4a partition can tell library vs external nodes apart.
    """
    if isinstance(paper, dict):
        # Already a dict (external candidate). Add origin marker if missing.
        out = dict(paper)
        out.setdefault("_source_origin", "external")
        return out

    # Paper model object (papervault.library.models.Paper)
    return {
        "key":            getattr(paper, "key", None),
        "title":          getattr(paper, "title", "") or "",
        "authors":        list(getattr(paper, "authors", []) or []),
        "year":           getattr(paper, "year", None),
        "venue":          getattr(paper, "venue", "") or "",
        "abstract":       getattr(paper, "abstract", "") or "",
        "doi":            getattr(paper, "doi", "") or "",
        "arxiv_id":       getattr(paper, "arxiv_id", "") or "",
        "inspire_record_id": getattr(paper, "inspire_record_id", "") or "",
        "inspire_document_urls": list(getattr(paper, "inspire_document_urls", []) or []),
        "source_identities": [o.model_dump() for o in getattr(paper, "source_identities", [])],
        "citation_count": getattr(paper, "citation_count", 0) or 0,
        "is_review":      bool(getattr(paper, "is_review", False)),
        "publication_types": list(getattr(paper, "publication_types", []) or []),
        "_source_origin": "library",
    }
