"""Multi-source literature search across arXiv + Semantic Scholar + OpenAlex +
INSPIRE + ADS + CORE. Returns deduped Paper-shaped dicts (not yet inserted
into the library).

Also exposes citation-graph chasing: given a seed paper, pull its references
(papers it cites) and citations (papers that cite it) from Semantic Scholar.

✦ Phase 29 (2026-05-27): query expansion moved upstream (LLM intent parser
in ``services.intent_parser``). This module no longer does rule-based
``expand_queries``; callers pass a list of search-term variants directly.
EuropePMC was dropped (medical bias, off-topic for space physics + AI4Science).
External fetch is now ``async`` with per-backend concurrency.
"""

from __future__ import annotations

import asyncio
import collections
import contextvars
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Optional
from weakref import WeakValueDictionary

import requests

from papervault.config import polite_v2_enabled

from . import fetch
from .polite_http import PolitenessDenied, get_ledger, polite_get
from .politeness_v2 import Scope

# Resolved by NAME via module globals() in the backend registry (search_<backend>),
# so they read as "unused" to the linter — keep them imported.
from .sources.arxiv import search_arxiv  # noqa: F401
from .sources.semantic_scholar import search_semantic_scholar  # noqa: F401
from .sources.inspire import search_inspire  # noqa: F401
from .sources.inspire import retained_inspire_fields
from .sources.ads import search_ads  # noqa: F401
from .sources.core import search_core  # noqa: F401
from .sources.exceptions import (
    BackendDegraded, SourceGateOutcome, backend_degraded, source_errors, source_results,
)
from .sources.identity import normalized_source_identities, source_identity

logger = logging.getLogger(__name__)


_SOURCE_OBSERVER = contextvars.ContextVar("source_gate_observer", default=None)


@contextmanager
def observe_source_gates(callback):
    """Observe this request's backend/term outcomes without changing fetch results.

    ContextVar propagation isolates concurrent requests and restores nested
    observers. The callback runs on the event-loop thread, once per pair.
    """
    token = _SOURCE_OBSERVER.set(callback)
    try:
        yield
    finally:
        _SOURCE_OBSERVER.reset(token)


def _observe_source(outcome: SourceGateOutcome) -> None:
    callback = _SOURCE_OBSERVER.get()
    if callback is not None:
        try:
            callback(outcome)
        except Exception:
            # Observation cannot turn a source success into failure; do not log
            # callback exception text, which can contain provider credentials.
            logger.warning("search: source observation callback failed")


_SS_BASE = "https://api.semanticscholar.org/graph/v1/paper"
_SS_FIELDS = ("title,authors,year,abstract,citationCount,externalIds,"
              "publicationTypes,venue,publicationVenue,url")


# Per-(term, backend) fetch cap — the SINGLE source of truth (§0). Replaces the
# old ``_BACKEND_WEIGHTS`` list AND the V5 SPECIALIST_CAP/GENERALIST_CAP. KEYS ARE
# THE FULL ``search_*`` SUFFIXES (``semantic_scholar``, NEVER ``s2``) so that
# ``f"search_{name}"`` resolves to the real backend function via a call-time
# ``globals()`` lookup (the lookup is call-time — NOT a frozen dict — specifically
# so ``monkeypatch.setattr`` in tests intercepts; see ``_fetch_one_backend``).
CAPS = {
    "arxiv":            30,
    "ads":              30,
    "semantic_scholar": 15,
    "openalex":         15,
    "inspire":          15,
    "core":             15,
}
_POLITE_V2_SEARCH_SCOPES = {"arxiv", "semantic_scholar", "openalex"}


def _normalize_ss_paper(paper: dict, source: str) -> dict:
    """Normalize a Semantic Scholar paper record to our Paper-dict shape."""
    authors = [a.get("name", "") for a in paper.get("authors", [])]
    ext = paper.get("externalIds") or {}
    venue = paper.get("venue") or (paper.get("publicationVenue") or {}).get("name", "")
    pub_types = paper.get("publicationTypes") or []
    title = (paper.get("title") or "").strip()
    return {
        "title": title,
        "authors": authors,
        "abstract": (paper.get("abstract") or "").strip(),
        "year": paper.get("year"),
        "doi": (ext.get("DOI") or "").strip(),
        "arxiv_id": (ext.get("ArXiv") or "").strip(),
        "paper_id": paper.get("paperId", ""),
        "venue": venue,
        "publication_types": pub_types,
        "citation_count": int(paper.get("citationCount") or 0),
        "url": paper.get("url") or "",
        "is_review": _looks_like_review({"title": title, "publication_types": pub_types}),
        "source": source,
    }


def fetch_references(paper_id_or_doi: str, *, limit: int = 200) -> list[dict]:
    """Fetch papers cited by the given paper (its bibliography)."""
    if not paper_id_or_doi:
        return []
    pid = paper_id_or_doi
    url = f"{_SS_BASE}/{pid}/references"
    api_key = os.environ.get("SEMANTIC_SCHOLAR_API_KEY", "").strip()
    auth = {"headers": {"x-api-key": api_key}} if api_key else {}
    try:
        r = polite_get(requests.get, url, params={"fields": _SS_FIELDS, "limit": min(limit, 1000)},
                         timeout=30, **auth)
        if r.status_code == 429:
            time.sleep(5.0)
            r = polite_get(requests.get, url, params={"fields": _SS_FIELDS, "limit": min(limit, 1000)},
                             timeout=30, **auth)
        r.raise_for_status()
    except Exception:
        return []
    out: list[dict] = []
    for entry in r.json().get("data", []) or []:
        cited = entry.get("citedPaper") or {}
        if not cited.get("title"):
            continue
        out.append(_normalize_ss_paper(cited, "ss_references"))
    return out


@source_errors
def search_openalex(query: str, *, max_results: int = 30,
                    mailto: Optional[str] = None) -> list[dict]:
    """Search OpenAlex (250M+ academic works, free, no key needed)."""
    import os
    if not query:
        return []
    mailto = mailto or os.environ.get("OPENALEX_MAILTO", "research@example.invalid")
    url = "https://api.openalex.org/works"
    params = {
        "search": query,
        "per-page": min(max_results, 200),
        "select": ("id,title,authorships,publication_year,abstract_inverted_index,"
                   "cited_by_count,doi,type,primary_location,open_access"),
        "mailto": mailto,
    }
    oa_headers = {"User-Agent": f"paper-pipeline (mailto:{mailto})"}
    try:
        r = polite_get(requests.get, url, params=params, timeout=30, headers=oa_headers)
        if polite_v2_enabled() and r.status_code == 429:
            raise backend_degraded(response=r)
        # Retry on 429 (rate limit) AND 409 (conflict/transient). RE-SEND the
        # mailto/User-Agent header on the retry (the prior single re-issue
        # dropped it, dropping OpenAlex into the slow anonymous pool).
        if r.status_code in (429, 409):
            time.sleep(5.0)
            r = polite_get(requests.get, url, params=params, timeout=30, headers=oa_headers)
        r.raise_for_status()
    except requests.RequestException as error:
        raise backend_degraded(error) from error
    works = source_results(r.json(), "results")
    out: list[dict] = []
    for w in works:
        title = (w.get("title") or "").strip()
        if not title:
            continue
        # OpenAlex stores abstracts as inverted index — reconstruct
        abs_inv = w.get("abstract_inverted_index") or {}
        abstract = ""
        if abs_inv:
            positions: list[tuple[int, str]] = []
            for word, idxs in abs_inv.items():
                for i in idxs:
                    positions.append((i, word))
            positions.sort()
            abstract = " ".join(w for _, w in positions)
        authors = []
        for a in (w.get("authorships") or []):
            name = ((a.get("author") or {}).get("display_name") or "").strip()
            if name:
                authors.append(name)
        # Real OpenAlex nests the venue at primary_location.source.display_name
        # (the old top-level host_venue field was REMOVED from the API). Read the
        # nested path first; fall back to a legacy host_venue dict for any
        # archived/legacy payloads still carrying it.
        venue = (((w.get("primary_location") or {}).get("source") or {})
                 .get("display_name") or "").strip()
        if not venue:
            venue = ((w.get("host_venue") or {}).get("display_name") or "").strip()
        doi = fetch.normalize_doi(w.get("doi") or "")
        location = w.get("primary_location") or {}
        urls = [w.get("doi"), w.get("id"), location.get("landing_page_url"),
                location.get("pdf_url"), (w.get("open_access") or {}).get("oa_url")]
        arxiv_id = fetch.extract_arxiv_id_from_doi_or_url(doi)
        if not arxiv_id:
            arxiv_id = next((identifier for url in urls
                             if (identifier := fetch.extract_arxiv_id_from_doi_or_url(url=url))), "")
        identity = source_identity(
            "openalex", source_ids={"openalex:work": (w.get("id") or "").rsplit("/", 1)[-1]},
            dois=doi, arxiv_ids=[arxiv_id] if arxiv_id else [], urls=urls,
        )
        out.append({
            "title": title,
            "authors": authors,
            "abstract": abstract,
            "year": w.get("publication_year"),
            "doi": doi,
            "arxiv_id": arxiv_id,
            "paper_id": (w.get("id") or "").rsplit("/", 1)[-1],
            "venue": venue,
            "publication_types": [w.get("type") or ""],
            "citation_count": int(w.get("cited_by_count") or 0),
            "url": w.get("doi") or w.get("id") or "",
            "is_review": _looks_like_review(
                {"title": title, "publication_types": [w.get("type") or ""]}
            ),
            "source": "openalex",
            "source_identities": [identity],
        })
    return out


def fetch_citations(paper_id_or_doi: str, *, limit: int = 200) -> list[dict]:
    """Fetch papers that cite the given paper (forward citation lookup)."""
    if not paper_id_or_doi:
        return []
    url = f"{_SS_BASE}/{paper_id_or_doi}/citations"
    api_key = os.environ.get("SEMANTIC_SCHOLAR_API_KEY", "").strip()
    auth = {"headers": {"x-api-key": api_key}} if api_key else {}
    try:
        r = polite_get(requests.get, url, params={"fields": _SS_FIELDS, "limit": min(limit, 1000)},
                         timeout=30, **auth)
        if r.status_code == 429:
            time.sleep(5.0)
            r = polite_get(requests.get, url, params={"fields": _SS_FIELDS, "limit": min(limit, 1000)},
                             timeout=30, **auth)
        r.raise_for_status()
    except Exception:
        return []
    out: list[dict] = []
    for entry in r.json().get("data", []) or []:
        citing = entry.get("citingPaper") or {}
        if not citing.get("title"):
            continue
        out.append(_normalize_ss_paper(citing, "ss_citations"))
    return out


_REVIEW_KEYWORDS = ("review", "survey", "overview", "perspective", "annual")


def _normalize_paper(p: dict, source: str) -> dict:
    """Normalize a search result into the Paper dict shape (sans key)."""
    doi = fetch.normalize_doi(p.get("doi") or "")
    arxiv_id = fetch.normalize_arxiv(p.get("arxiv_id") or "")
    # Preserve synthetic IDs used by callers; reject the invalid numeric DOI
    # fragments fabricated by older external adapters when there is evidence.
    if (arxiv_id and arxiv_id[0].isdigit() and arxiv_id in doi
            and not doi.lower().startswith("10.48550/")
            and not fetch.is_valid_arxiv_id(arxiv_id)):
        arxiv_id = ""
    if not arxiv_id:
        arxiv_id = fetch.extract_arxiv_id_from_doi_or_url(doi, p.get("url") or "")
    p = {**p, "doi": doi, "arxiv_id": arxiv_id}
    return {
        "title": (p.get("title") or "").strip(),
        "authors": p.get("authors") or [],
        "year": int(p.get("year")) if p.get("year") and str(p.get("year")).isdigit() else None,
        "venue": p.get("venue") or "",
        "abstract": (p.get("abstract") or "").strip(),
        "doi": doi,
        "arxiv_id": arxiv_id,
        "paper_id": (p.get("paper_id") or "").strip(),
        **retained_inspire_fields(p),
        "url": (p.get("url") or "").strip(),
        "citation_count": int(p.get("citation_count") or 0),
        "publication_types": p.get("publication_types") or [],
        "is_review": _looks_like_review(p),
        "source": source,
        "source_identities": normalized_source_identities(p, source),
    }


def _looks_like_review(p: dict) -> bool:
    title = (p.get("title") or "").lower()
    if any(kw in title for kw in _REVIEW_KEYWORDS):
        return True
    if "Review" in (p.get("publication_types") or []):
        return True
    return False


_BACKEND_TIMEOUT_SECONDS = 30.0

# Per-backend min-interval pacing (mechanisms 2 & 3, §3). arXiv = one call per
# unique term ≥3s apart; CORE ≥6s apart. Process-global so the limiters protect
# the upstream rate limit across all concurrent ``search_papers`` calls (under
# search_network_sem=4 this serializes arXiv/CORE across calls — accepted; the
# ``_pace`` wait is OUTSIDE the fetch ``wait_for``, so late calls do not
# self-timeout). The lazy ``asyncio.Lock`` binds to the current running loop
# (fine for the single long-lived server loop).
ARXIV_MIN_INTERVAL = 3.0
CORE_MIN_INTERVAL = 6.0

_LAST_CALL: dict[str, float] = {}
_LAST_CALL_LOCK = threading.Lock()
_PACE_LOCK: WeakValueDictionary[
    tuple[asyncio.AbstractEventLoop, str], asyncio.Lock
] = WeakValueDictionary()
# Hold a strong local reference while using a lock. Idle locks and their loop
# keys can then expire, including after short-lived asyncio.run() callers.
_POLITE_FETCH_LOCKS: WeakValueDictionary[
    tuple[asyncio.AbstractEventLoop, str], asyncio.Lock
] = WeakValueDictionary()


def _interval_for(backend: str) -> float:
    return {"arxiv": ARXIV_MIN_INTERVAL, "core": CORE_MIN_INTERVAL}.get(backend, 0.0)


async def _pace(backend: str, min_interval: float) -> None:
    """Enforce a per-backend minimum inter-call interval. Called OUTSIDE the
    fetch ``wait_for`` (load-bearing — the pacing wait must NOT count against the
    30s fetch timeout)."""
    if min_interval <= 0:
        return
    # Key by (loop, backend) so short-lived asyncio.run() loops never clash on
    # a lock bound to a previous closed loop, while _LAST_CALL_LOCK atomically
    # reserves slots across separate loops/threads.
    key = (asyncio.get_running_loop(), backend)
    lock = _PACE_LOCK.get(key)
    if lock is None:
        lock = _PACE_LOCK[key] = asyncio.Lock()
    async with lock:
        with _LAST_CALL_LOCK:
            now = time.monotonic()
            last = _LAST_CALL.get(backend)
            next_slot = now if last is None else max(now, last + min_interval)
            wait = next_slot - now
            _LAST_CALL[backend] = next_slot
        if wait > 0:
            await asyncio.sleep(wait)


# ---------------- per-backend circuit breaker (#115) ----------------
# A backend that is rate-limiting THIS BOX (keyless S2 429s on the very first
# request) costs a full bounded-retry backoff chain per (term, backend) pair on
# EVERY search — 5 terms x <=3 backoffs of wall-clock spent on a source known to
# be dead. The breaker stops paying: N CONSECUTIVE degraded outcomes open a
# backend's circuit; while open every pair for that backend is skipped WITHOUT
# calling it (and without its pacing wait); after a cooldown window the next
# fan-out calls it again, and one success closes the circuit.
#
# A skipped pair is STILL counted into ``degraded_map``: §8's ``sources_degraded``
# is derived as "configured AND all T of its pairs degraded", so under-counting
# the skipped pairs would silently drop the dead backend out of the health report.
# The caller keeps seeing the backend as degraded — that is the honest answer —
# and the ONE per-fan-out log line names the open circuits, which is how an
# operator tells "circuit open" from "tried and failed".
#
# The same rule applies to EVERY backend in ``CAPS``; arXiv under fan-out load
# trips it too (#115 Bounds: no per-backend special cases).
#
# State is PROCESS-LIFETIME and keyed by backend name — the same scope as the
# ``_pace`` limiters, because the upstream rate limit is a property of this box,
# not of one ``search_papers`` call. It is mutated ONLY on the loop thread (in
# the async body of ``_fetch_one_backend``, no ``await`` mid-update), so it is
# race-safe under the concurrent ``gather`` — the same discipline as the
# ``degraded_map`` increments (R3-F5).
BREAKER_TRIPS_DEFAULT = 3
BREAKER_COOLDOWN_DEFAULT_S = 3600.0


def _env_nonneg(name: str, default, cast):
    """Read a NON-NEGATIVE number from the environment, falling back to
    ``default`` for an absent / blank / unparseable / negative value — a typo in
    the knob must never silently disable the breaker or hair-trigger it. Only an
    explicit ``0`` is honored (the operator's off-switch). Called ONCE at import
    (below), so a bad value logs one warning, not one per fetch."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = cast(raw)
    except ValueError:
        logger.warning("search: ignoring unparseable %s=%r; using %s", name, raw, default)
        return default
    if value < 0:
        logger.warning("search: ignoring negative %s=%r; using %s", name, raw, default)
        return default
    return value


# Consecutive degraded outcomes that open a circuit (0 = breaker disabled) and
# how long it stays open. Read at import — the service loads its .env before
# importing this module; tests monkeypatch the module attributes.
BREAKER_TRIPS = _env_nonneg("PAPERVAULT_SEARCH_BREAKER_TRIPS", BREAKER_TRIPS_DEFAULT, int)
BREAKER_COOLDOWN_S = _env_nonneg(
    "PAPERVAULT_SEARCH_BREAKER_COOLDOWN_S", BREAKER_COOLDOWN_DEFAULT_S, float,
)

# ---------------- bounded search-fetch executor (#99) ----------------
# Backends are synchronous, so every (term, backend) pair runs in a thread. They
# used to go through ``asyncio.to_thread`` — the loop's DEFAULT executor, shared
# with rerank / embedding / ``get_paper`` — and one ``search_papers`` fan-out of
# 30-48 blocking fetches could fill it and starve those calls. The fan-out now
# runs on its OWN bounded pool, so a search burst queues behind itself.
#
# Time spent QUEUED for a pool thread is NOT charged to the per-fetch timeout
# (the same rule as the ``_pace`` wait): a healthy backend that merely waited for
# a free thread must not be recorded DEGRADED or feed the #115 breaker. The
# timeout starts when the thread starts running the backend.
#
# The queue wait has its OWN outer deadline (#137). ``requests``' ``timeout=30``
# bounds each socket read, not the whole call, so hung backends can hold every
# pool thread far longer than the fetch timeout (``wait_for`` abandons the
# await, not the thread). Without a deadline a pair still queued behind them
# waited forever and ``search_papers`` stalled. Past the deadline the pair is
# withdrawn (never called) and recorded DEGRADED like a timeout — but it does
# NOT feed the breaker: the backend was never tried, and the hung backend that
# holds the threads trips its own breaker through its own fetch timeouts.
FETCH_WORKERS_DEFAULT = 16
FETCH_THREAD_PREFIX = "pv-search-fetch"
FETCH_QUEUE_TIMEOUT_DEFAULT_S = 120.0


class FetchQueueTimeout(asyncio.TimeoutError):
    """No search-fetch thread became free within ``FETCH_QUEUE_TIMEOUT_S``; the
    backend was never called. A ``TimeoutError``, so it degrades the pair like
    any fetch timeout."""


def _fetch_workers_from_env() -> int:
    """``PAPERVAULT_SEARCH_FETCH_WORKERS``: the pool size. Parsed like the
    breaker knobs; ``0`` also falls back to the default (a pool cannot have
    zero workers)."""
    return (_env_nonneg("PAPERVAULT_SEARCH_FETCH_WORKERS", FETCH_WORKERS_DEFAULT, int)
            or FETCH_WORKERS_DEFAULT)


def _fetch_queue_timeout_from_env() -> float:
    """``PAPERVAULT_SEARCH_FETCH_QUEUE_TIMEOUT_S``: the outer deadline on the wait
    for a pool thread. Parsed like the breaker knobs; ``0`` also falls back to
    the default (a zero deadline would refuse every fetch that has to queue, and
    no deadline at all is the stall this knob exists to prevent)."""
    return (_env_nonneg("PAPERVAULT_SEARCH_FETCH_QUEUE_TIMEOUT_S",
                        FETCH_QUEUE_TIMEOUT_DEFAULT_S, float)
            or FETCH_QUEUE_TIMEOUT_DEFAULT_S)


# Read at import, like the breaker knobs; tests monkeypatch the attributes.
FETCH_WORKERS = _fetch_workers_from_env()
FETCH_QUEUE_TIMEOUT_S = _fetch_queue_timeout_from_env()
_FETCH_EXECUTOR: ThreadPoolExecutor | None = None


def _fetch_executor() -> ThreadPoolExecutor:
    """The process-lifetime search-fetch pool, created on first use (on the loop
    thread, so no creation race)."""
    global _FETCH_EXECUTOR
    if _FETCH_EXECUTOR is None:
        _FETCH_EXECUTOR = ThreadPoolExecutor(
            max_workers=FETCH_WORKERS, thread_name_prefix=FETCH_THREAD_PREFIX,
        )
    return _FETCH_EXECUTOR


async def _run_fetch(backend_fn, query: str, fn_kwargs: dict, timeout: float):
    """Run ``backend_fn(query, **fn_kwargs)`` on the search-fetch pool.

    Waits at most ``FETCH_QUEUE_TIMEOUT_S`` for a pool thread, then applies
    ``timeout`` to the backend call itself. Raises ``FetchQueueTimeout`` when no
    thread came free in time, ``asyncio.TimeoutError`` when the call overran, or
    the backend's own exception, like the ``wait_for(to_thread(...))`` it
    replaces (contextvars are carried into the thread, as ``to_thread`` does). A
    cancellation or queue timeout while still queued withdraws the job, so the
    backend is never called.
    """
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    ctx = contextvars.copy_context()

    def job():
        loop.call_soon_threadsafe(started.set)
        return ctx.run(backend_fn, query, **fn_kwargs)

    fut = loop.run_in_executor(_fetch_executor(), job)
    queue_timeout = FETCH_QUEUE_TIMEOUT_S
    try:
        await asyncio.wait_for(started.wait(), timeout=queue_timeout)
    except asyncio.TimeoutError:
        if not started.is_set():      # else it started at the deadline: let it run
            fut.cancel()
            raise FetchQueueTimeout(
                f"no search-fetch thread free within {queue_timeout:.0f}s"
            ) from None
    except asyncio.CancelledError:
        fut.cancel()
        raise
    return await asyncio.wait_for(fut, timeout=timeout)


_BREAKER_FAILS: dict[str, int] = {}          # backend -> CONSECUTIVE degraded outcomes
_BREAKER_OPEN_UNTIL: dict[str, float] = {}   # backend -> monotonic deadline while open


def _breaker_now() -> float:
    """The breaker's clock. A named seam so tests can inject time instead of
    sleeping through a one-hour cooldown (``_pace`` keeps its own ``time``
    calls — the two mechanisms are independent)."""
    return time.monotonic()


def _breaker_is_open(backend: str) -> bool:
    """True iff ``backend``'s circuit is open RIGHT NOW (so: skip the pair).

    Once the deadline has passed the circuit is in PROBATION: this returns False
    (the next fan-out calls the backend again) but the open state is NOT cleared
    here — only a success clears it (``_breaker_record_success``), and a failed
    probe re-arms the cooldown (``_breaker_record_degraded``). Nothing is logged:
    this runs once per (term, backend) pair, and a per-term line is exactly the
    noise the breaker exists to remove.
    """
    deadline = _BREAKER_OPEN_UNTIL.get(backend)
    return deadline is not None and _breaker_now() < deadline


def _breaker_open_backends() -> list[str]:
    """The backends whose circuits are open right now — for the ONE per-fan-out
    log line (and the thing tests assert on)."""
    return sorted(b for b in _BREAKER_OPEN_UNTIL if _breaker_is_open(b))


def _breaker_record_degraded(backend: str) -> None:
    """Count one DEGRADED outcome (any of the three classes) and open the
    circuit when the threshold is reached. Logs exactly ONE INFO line per
    open/re-arm transition."""
    if BREAKER_TRIPS <= 0:
        return                                      # breaker disabled by configuration
    fails = _BREAKER_FAILS[backend] = _BREAKER_FAILS.get(backend, 0) + 1
    deadline = _BREAKER_OPEN_UNTIL.get(backend)
    now = _breaker_now()
    if deadline is None and fails < BREAKER_TRIPS:
        return                                      # still below the threshold
    if deadline is not None and deadline > now:
        # Already open — reachable only when SEVERAL probation pairs of the same
        # fan-out fail: the first re-armed the cooldown below, the rest land here
        # and only count (no second log line).
        return
    _BREAKER_OPEN_UNTIL[backend] = now + BREAKER_COOLDOWN_S
    logger.info(
        "search: circuit OPEN for backend %s after %d consecutive degraded "
        "outcome(s) — skipping it for %.0fs",
        backend, fails, BREAKER_COOLDOWN_S,
    )


def _breaker_record_success(backend: str) -> None:
    """A successful fetch (including a genuine 0-hit) resets the consecutive
    counter and closes an open/probation circuit — ONE INFO line, emitted by the
    first pair of the fan-out to close it."""
    _BREAKER_FAILS.pop(backend, None)
    if _BREAKER_OPEN_UNTIL.pop(backend, None) is not None:
        logger.info("search: circuit CLOSED for backend %s — a retry succeeded", backend)


def _breaker_reset() -> None:
    """Drop all breaker state. Test seam: process-lifetime state must not leak
    from one test into the next."""
    _BREAKER_FAILS.clear()
    _BREAKER_OPEN_UNTIL.clear()


def _year_drop(paper: dict, year_min, year_max) -> bool:
    """The ONE real filter (§1 YEAR_DROP) — applied client-side here in the
    external arm because no backend signature accepts a year bound.

    Drop iff a window bound is set AND the paper's year is a non-None int
    OUTSIDE ``[year_min, year_max]``. A None-year (or any non-int) paper is
    ALWAYS KEPT (recency unverifiable, not a reason to cut). No-op when both
    bounds are None. Mirrors ``server.YEAR_DROP`` exactly (kept local so
    search.py has no import-cycle back into the MCP server).
    """
    if year_min is None and year_max is None:
        return False
    y = paper.get("year")                      # NEVER paper.year (AttributeError on a dict)
    if not isinstance(y, int):                 # None-year (and any non-int) → KEEP
        return False
    return (year_min is not None and y < year_min) or (year_max is not None and y > year_max)


async def _wait_for_search_admission(backend_name: str) -> None:
    """Wait for local capacity, but fail immediately on terminal ledger denials."""
    admission_deadline = time.monotonic() + FETCH_QUEUE_TIMEOUT_S
    while not (decision := get_ledger().gate(Scope(backend_name))).allowed:
        remaining = admission_deadline - time.monotonic()
        if remaining <= 0:
            raise FetchQueueTimeout
        if decision.reason == "window" and decision.retry_after > 0:
            if decision.retry_after > remaining:
                raise FetchQueueTimeout
            await asyncio.sleep(decision.retry_after)
        elif decision.reason == "concurrency":
            await asyncio.sleep(0.05)
            if time.monotonic() >= admission_deadline:
                raise FetchQueueTimeout
        else:
            raise PolitenessDenied(f"politeness admission denied: {decision.reason}")


async def _fetch_one_backend(
    query: str,
    backend_name: str,
    max_n: int,
    *,
    term_idx: int,
    year_min=None,
    year_max=None,
    degraded_map=None,
    sort_by_recency: bool = False,
    timeout: float = _BACKEND_TIMEOUT_SECONDS,
) -> list[dict]:
    """Run one (term, backend) call on the bounded search-fetch pool (#99); never
    raises.

    Per-backend timeout (default 30s) prevents one slow backend from blocking
    the whole ``asyncio.gather`` — a dead/slow/blocked backend is one EMPTY
    list for that pair, never a retry-to-abort. It starts when a pool thread
    starts the call: the wait for a free thread is not charged (``_run_fetch``).
    That wait has its own outer deadline (``FETCH_QUEUE_TIMEOUT_S``, #137): past
    it the pair is withdrawn uncalled and recorded DEGRADED like a timeout, but
    it does not feed the breaker (the backend was never tried).

    Three failure classes are recorded as DEGRADED into ``degraded_map`` (a
    ``collections.Counter`` keyed by backend; ``backend -> #DEGRADED pairs``):
    a typed ``BackendDegraded`` raised by the source (retry-exhausted, WAF,
    auth-rejected, …), this coroutine's own ``asyncio.TimeoutError``, and any
    other ``Exception`` (e.g. a raw non-429 HTTPError from an un-hardened path).
    All three still return ``[]`` (failure isolation unchanged). The increment
    happens on the LOOP thread (this async body, no ``await`` mid-increment),
    NOT inside the threaded ``backend_fn`` — race-safe under the concurrent
    ``gather`` (R3-F5).

    Pacing (``_pace``) runs after polite-v2 admission and OUTSIDE ``wait_for``, so the per-backend
    min-interval wait does NOT count against the 30s fetch timeout. Polite-v2
    API backends also serialize pacing and fetching per loop/backend, waiting
    for ledger windows before submitting to the fetch pool.

    Tags every surviving result with its provenance at fetch time:
      - ``_source_origin="external"`` (the §4a partition is library-positive;
        an un-stamped external node would mis-classify and the WHOLE external
        arm would silently vanish — ``_normalize_paper`` does NOT stamp it),
      - ``term_idx`` (which search term fired this fetch),
      - ``rank`` = the backend's TRUE NATIVE position, stamped BEFORE the
        client-side year cut so ``term_ranks`` (§4a) holds the genuine native
        rank, not a dense re-rank among year-survivors.

    Backend function is looked up from this module's globals at CALL TIME via a
    subscript (so ``monkeypatch.setattr`` in tests intercepts correctly; the
    import-time wiring check at module bottom makes the ``KeyError`` impossible
    for a wired backend).

    Circuit breaker (#115): an OPEN circuit short-circuits this pair BEFORE the
    lookup, the pacing wait and the thread hop — the backend is not called at
    all — while still recording the pair as DEGRADED. Otherwise the outcome
    feeds the breaker: service-scoped failures count one consecutive degrade;
    item-scoped failures and local politeness denials retain their observations
    without blaming the service.
    A completed fetch resets the counter.
    """
    started = time.monotonic()

    def observe(status, *, hit_count=0, error=None):
        _observe_source(SourceGateOutcome(
            backend=backend_name, term=query, term_idx=term_idx, status=status,
            hit_count=hit_count, latency_ms=max(0.0, (time.monotonic() - started) * 1000),
            code=error.code if error else None, scope=error.scope if error else None,
            retryability=error.retryability if error else None,
            retry_after_s=error.retry_after_s if error else None,
        ))

    def skip_open_circuit():
        if not _breaker_is_open(backend_name):
            return False
        if degraded_map is not None:
            degraded_map[backend_name] += 1
        observe("skipped", error=BackendDegraded(
            "Source circuit open", code="circuit_open",
            retry_after_s=max(0.0, _BREAKER_OPEN_UNTIL[backend_name] - _breaker_now()),
        ))
        return True

    if skip_open_circuit():
        return []
    backend_fn = globals()[f"search_{backend_name}"]
    # Direct adapters return [] when optional API credentials are unset. Short-circuit
    # BEFORE pacing, admission, or search-fetch thread submission so unconfigured
    # backends never sleep in _pace or occupy executor slots; injected test backends
    # (whose module differs) still execute normally.
    if (
        ((backend_name == "ads" and not os.environ.get("ADS_API_TOKEN"))
         or (backend_name == "core" and not os.environ.get("CORE_API_KEY", "").strip()))
        and getattr(backend_fn, "__module__", None) == f"papervault.library.sources.{backend_name}"
    ):
        observe("skipped", error=BackendDegraded(
            "Source unconfigured", code="unconfigured", retryability="permanent",
        ))
        return []
    fn_kwargs = {"max_results": max_n}
    if backend_name == "arxiv":
        fn_kwargs["sort_by_recency"] = sort_by_recency
    try:
        if (polite_v2_enabled()
                and backend_name in _POLITE_V2_SEARCH_SCOPES
                and backend_fn is _DEFAULT_BACKEND_FNS.get(backend_name)):
            key = (asyncio.get_running_loop(), backend_name)
            lock = _POLITE_FETCH_LOCKS.get(key)
            if lock is None:
                lock = _POLITE_FETCH_LOCKS[key] = asyncio.Lock()
            async with lock:
                if skip_open_circuit():
                    return []
                await _wait_for_search_admission(backend_name)
                if skip_open_circuit():
                    return []
                interval = _interval_for(backend_name)
                await _pace(backend_name, interval)
                if skip_open_circuit():
                    return []
                if interval > 0:
                    await _wait_for_search_admission(backend_name)
                if skip_open_circuit():
                    return []
                raw = await _run_fetch(backend_fn, query, fn_kwargs, timeout)
        else:
            await _pace(backend_name, _interval_for(backend_name))
            if skip_open_circuit():
                return []
            raw = await _run_fetch(backend_fn, query, fn_kwargs, timeout)
        if not isinstance(raw, list) or any(not isinstance(paper, dict) for paper in raw):
            raise backend_degraded(ValueError("invalid backend results"))
        results = [_normalize_paper(p, backend_name) for p in raw]
    except FetchQueueTimeout:
        # Admission or pool starvation means this source was never contacted; preserve the
        # historical degraded count without blaming the backend's breaker.
        logger.warning("search: backend %s skipped: no search-fetch thread free", backend_name)
        if degraded_map is not None:
            degraded_map[backend_name] += 1
        observe("skipped", error=BackendDegraded(
            "Source fetch queue timeout", code="fetch_queue_timeout",
        ))
        return []
    except Exception as error:
        failure = backend_degraded(error)
        local_denial = isinstance(error, PolitenessDenied) or isinstance(error.__cause__, PolitenessDenied)
        log_failure = logger.info if local_denial else logger.warning
        log_failure("search: backend %s DEGRADED: %s", backend_name, failure.code)
        if degraded_map is not None:
            degraded_map[backend_name] += 1
        if failure.scope == "service" and not local_denial:
            _breaker_record_degraded(backend_name)
        observe("degraded", error=failure)
        return []
    _breaker_record_success(backend_name)
    observe("success", hit_count=len(raw))
    for i, d in enumerate(results):
        d["_source_origin"] = "external"
        d["term_idx"] = term_idx
        d["rank"] = i
    return [d for d in results if not _year_drop(d, year_min, year_max)]


async def search_external_async(
    queries: list[str],
    *,
    year_min=None,
    year_max=None,
    ranking_hint: str = "by_relevance",
) -> tuple[list[dict], dict]:
    """Fan out T×6 concurrent (term, backend) fetches; return the TAGGED,
    UN-deduped, UN-sorted concatenation of every pair's results (``ext_raw``)
    PLUS the ``degraded_map`` (the §3 channel back to §8's ``sources_degraded``).

    Every (term, backend) pair fires via ``asyncio.gather`` on the bounded
    search-fetch pool (backends are synchronous; #99) — EXCEPT a backend whose
    circuit breaker is open (#115), whose pairs are skipped without a call and
    counted straight into ``degraded_map`` (so the per-backend pairs-COUNTED
    total is still exactly T and §8's ``sources_degraded`` keeps its shape). Per-(term, backend) caps
    come from the flat ``CAPS`` dict. Each surviving result carries its
    provenance tags ``{_source_origin="external", term_idx, rank (native)}``
    and has passed the client-side year cut (``_year_drop``, stamped BEFORE the
    cut). The §4a fold downstream does identity-dedup and rebuilds the per-term
    ranklists from ``term_idx``/``rank`` — there is NO flatten-sort-cap here.

    Args:
        queries: the parsed search terms (1..8 distinct, non-empty — §1).
            Each becomes one query per backend.
        year_min / year_max: the parsed year window, applied client-side per
            pair (no backend signature accepts a year bound — §3 reality).
        ranking_hint: when ``"by_recency"``, arXiv sorts ``submittedDate desc``
            (threaded to the arXiv backend only); else relevance.

    Returns:
        ``(ext_raw, degraded_map)`` — ``ext_raw`` is the flat concatenation of
        every (term, backend) pair's tagged result dicts (NOT
        flattened-sorted-capped); ``degraded_map`` is a Counter of
        ``backend -> #DEGRADED pairs`` for §8's ``sources_degraded``. BOTH the
        normal AND the empty-queries paths emit the 2-tuple.
    """
    degraded_map: dict[str, int] = collections.Counter()   # init BEFORE the guard
    if not queries:
        return [], degraded_map                            # 2-tuple on the empty path too

    sort_by_recency = ranking_hint == "by_recency"

    # Build (term_idx, query, backend, max_n) task list. Function lookup
    # happens in _fetch_one_backend (call-time globals) so monkeypatch works.
    tasks = [
        _fetch_one_backend(q, name, n, term_idx=ti,
                           year_min=year_min, year_max=year_max,
                           degraded_map=degraded_map,
                           sort_by_recency=sort_by_recency)
        for ti, q in enumerate(queries)
        for (name, n) in CAPS.items()
    ]

    # ONE line per fan-out naming the open circuits (#115) — this is how an
    # operator reading the journal tells "skipped, circuit open" from "tried and
    # failed"; the skipped pairs themselves log nothing.
    open_backends = _breaker_open_backends()
    skipped = len(queries) * len(open_backends)
    circuit_note = f" (circuit open, skipped: {open_backends})" if open_backends else ""
    logger.info(
        "search_external_async: %d terms x %d backends = %d concurrent fetches%s",
        len(queries), len(CAPS), len(tasks) - skipped, circuit_note,
    )

    # All (term, backend) pairs in parallel. One dead backend = one empty list.
    results = await asyncio.gather(*tasks)
    ext_raw = [p for batch in results for p in batch]
    logger.info("search_external_async: ext_raw=%d tagged nodes, degraded=%s "
                "(no dedup/sort here)", len(ext_raw), dict(degraded_map))
    return ext_raw, degraded_map


# ---------------- Backward-compat alias ----------------
# Phase 29 (2026-05-27) renamed the production entry point to
# ``search_external_async`` (async, no rule-based expansion). Existing
# tests in tests/test_mcp_server.py monkeypatch ``search_all`` to inject
# canned external candidates; we keep this name resolvable so test
# collection doesn't error out. Production code path no longer calls it.
def search_all(*args, **kwargs):
    """Deprecated. Use ``search_external_async`` directly. Kept as a
    resolvable symbol so legacy ``monkeypatch.setattr`` in tests doesn't
    crash at collection time. Calling this in production code is a bug."""
    raise NotImplementedError(
        "search_all() is deprecated; use search_external_async()."
    )


# ---------------- import-time wiring check (-O-safe) ----------------
# Deploy-time guard: MUST survive ``python -O`` (a bare ``assert`` is stripped
# under -O/PYTHONOPTIMIZE; with the §3 rewrite a genuinely-unwired backend would
# then raise a bare ``KeyError`` out of ``_fetch_one_backend`` into the
# ``asyncio.gather`` → hard crash of the whole external fan-out). NAME PRESENCE
# only — not call-signature compatibility. Placed at module bottom so every
# ``search_*`` function (including ``search_openalex`` defined here) is already
# bound when the check runs. CAPS key ``semantic_scholar`` must resolve to
# ``search_semantic_scholar``; a stray ``s2`` key would fire this RuntimeError.
if not all(f"search_{_n}" in globals() for _n in CAPS):   # noqa: E305
    raise RuntimeError("search.py: a backend in CAPS has no search_* function")

_DEFAULT_BACKEND_FNS = {name: globals()[f"search_{name}"] for name in CAPS}
