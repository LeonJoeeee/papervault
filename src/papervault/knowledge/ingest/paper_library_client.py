"""Lightweight paper-library client.

Reads from paper-library's on-disk data store directly (index.json + extracts/).
We bypass the MCP HTTP layer for batch operations (massive throughput diff:
disk read ~ms vs MCP HTTP round-trip ~100ms). Ad-hoc single-paper lookups go
through paper-library's own MCP server (used by Executor/Reviewer LLMs, not by KS).

The knowledge plane depends on the library plane ONLY through this on-disk contract:
the vault path (papervault.config.VAULT_PATH — the SAME source the library plane
writes through, so the co-hosted reader and writer always agree) and the index.json
shape (version-checked on load, so a producer-side format change fails loud here
instead of silently yielding empty records).
"""
from __future__ import annotations

import atexit
import json
import logging
import os
import re
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator, Optional

import psycopg
from psycopg import sql
from psycopg.rows import dict_row

logger = logging.getLogger("ks.ingest.paper_library_client")
_REAL_PSYCOPG_CONNECT = psycopg.connect
_PG_POOL_LOCK = threading.Lock()
_PG_POOLS: dict[str, Any] = {}


def _close_pg_pools() -> None:
    with _PG_POOL_LOCK:
        pools = list(_PG_POOLS.values())
        _PG_POOLS.clear()
    for pool in pools:
        try:
            pool.close()
        except Exception:
            pass


atexit.register(_close_pg_pools)


@contextmanager
def _pg_connection(dsn: str):
    if psycopg.connect is not _REAL_PSYCOPG_CONNECT:
        with psycopg.connect(dsn, autocommit=True, connect_timeout=5, row_factory=dict_row) as conn:
            yield conn
        return
    with _PG_POOL_LOCK:
        pool = _PG_POOLS.get(dsn)
        if pool is None:
            from psycopg_pool import ConnectionPool
            pool = ConnectionPool(
                dsn,
                min_size=1,
                max_size=2,
                open=True,
                kwargs={"autocommit": True, "connect_timeout": 5, "row_factory": dict_row},
                check=ConnectionPool.check_connection,
            )
            _PG_POOLS[dsn] = pool
    with pool.connection() as conn:
        yield conn

# Resolve the vault from the SAME source the library plane writes through
# (papervault.config.VAULT_PATH: PAPERVAULT_VAULT -> legacy PAPER_LIBRARY_PATH ->
# PAPERVAULT_DATA/vault, expanduser'd). In the unified single process the library
# writer and this ingest reader MUST agree on the directory, or the scheduler reads
# an empty/absent vault and the knowledge graph never populates.
from papervault import config as _pv_config

DEFAULT_VAULT = _pv_config.VAULT_PATH

# paper-library writes index.json as {"version": 1, "papers": {...}}.
_EXPECTED_INDEX_VERSION = 1


@lru_cache(maxsize=1)
def _terminal_state_adapter():
    from pydantic import TypeAdapter
    from papervault.library.state_v2 import TerminalState

    return TypeAdapter(TerminalState)


@dataclass
class PaperRecord:
    """Subset of paper-library Paper model fields needed by KS."""

    key: str
    title: str = ""
    authors: list[str] = field(default_factory=list)
    year: Optional[int] = None
    venue: str = ""
    abstract: str = ""
    doi: str = ""
    arxiv_id: str = ""
    url: str = ""
    citation_count: int = 0
    is_review: bool = False
    publication_types: list[str] = field(default_factory=list)
    # Paths (relative to vault root)
    pdf_path: Optional[str] = None
    txt_path: Optional[str] = None
    md_path: Optional[str] = None
    # Distillation state
    distilled_at: Optional[str] = None
    insight: Optional[dict[str, Any]] = None  # raw dict; insight_v1 or v2 schema
    insight_invalid_reason: Optional[str] = None
    # New fields (Phase 27)
    source_type: str = "research_paper"  # research_paper / textbook / review
    # Domain membership (paper-library Phase 32). None = in-domain. A non-None
    # status (off_domain / non_paper / bad_extract) means the paper is quarantined
    # at the source; load_vault_index() excludes these by default so the KS graph
    # build sees the library's clean view (no KS-side domain classifier needed).
    domain_status: Optional[str] = None
    # Library terminal acquisition status (#144, #148): metadata_only / extract_failed / failed
    # can supply an abstract-only graph doc without an extract. Empty on legacy entries.
    download_status: str = ""
    terminal_state: Optional[dict[str, Any]] = None
    merge_intent: Optional[dict[str, Any]] = None

    @property
    def is_deterministic_garbage(self) -> bool:
        """True when bibliographic metadata matches the two-way deterministic garbage fence.

        Checked on NEW distillation intake (``diff()`` / ``reconcile_library()``) rather than
        ``eligible`` so pre-fence already-distilled graph documents are not retroactively
        mass-purged on upgrade.
        """
        from papervault.library.services.registration import deterministic_garbage_reason

        return bool(deterministic_garbage_reason(self))

    @property
    def eligible(self) -> bool:
        if self.domain_status is not None or self.merge_intent is not None:
            return False
        if self.terminal_state is None:
            return True
        from pydantic import ValidationError
        from papervault.library.state_v2 import Merge, Policy, Retrieval, effective_policy

        try:
            state = _terminal_state_adapter().validate_python(self.terminal_state)
        except ValidationError:
            return False
        policy_eligible = effective_policy(state, key=self.key)
        if state.policy == Policy.UNKNOWN:
            # Cause-unrecorded legacy terminals may supply existing evidence;
            # the stricter acquisition gate still controls new downloads.
            policy_eligible = (not state.policy_reasons and state.override is None
                and state.required_revision == 0
                and (state.retrieval in {Retrieval.VERIFIED, Retrieval.ACQUIRED, Retrieval.EXHAUSTED}
                     or self.download_status in {"ok", "extract_failed", "metadata_only", "failed"}))
        return (not state.quarantine and state.merge == Merge.CANONICAL
                and not state.alias_key and policy_eligible)

    @classmethod
    def from_index_entry(cls, entry: dict[str, Any]) -> "PaperRecord":
        return cls(
            key=entry["key"],
            title=entry.get("title") or "",
            authors=entry.get("authors", []) or [],
            year=entry.get("year"),
            venue=entry.get("venue") or "",
            abstract=entry.get("abstract") or "",
            doi=entry.get("doi") or "",
            arxiv_id=entry.get("arxiv_id") or "",
            url=entry.get("url") or "",
            citation_count=entry.get("citation_count", 0) or 0,
            is_review=bool(entry.get("is_review", False)),
            publication_types=entry.get("publication_types", []) or [],
            pdf_path=entry.get("pdf_path"),
            txt_path=entry.get("txt_path"),
            md_path=entry.get("md_path"),
            distilled_at=entry.get("distilled_at"),
            insight=entry.get("insight"),
            insight_invalid_reason=entry.get("insight_invalid_reason"),
            source_type=entry.get("source_type", "research_paper") or "research_paper",
            domain_status=entry.get("domain_status"),
            download_status=entry.get("download_status") or "",
            terminal_state=entry.get("terminal_state"),
            merge_intent=entry.get("merge_intent"),
        )

    @property
    def has_insight(self) -> bool:
        if not self.insight:
            return False
        answers = self.insight.get("answers") or {}
        # Either v1 or v2 fields must have non-empty content
        v1_keys = (
            "q1_new_understanding",
            "q2_reusable_methods",
            "q3_assumptions_failures",
            "q4_open_questions",
            "q5_idea_seeds",
        )
        v2_keys = (
            "q1_domain_addition",
            "q2_method_addition",
            "q3_boundary_warning",
            "q4_ak_revision",
            "q5_collision_idea",
        )
        has_v1 = any(answers.get(k) for k in v1_keys)
        has_v2 = any(answers.get(k) for k in v2_keys)
        return has_v1 or has_v2

    @property
    def insight_version(self) -> Optional[str]:
        """Return 'v1' or 'v2' based on which Q fields are populated."""
        if not self.insight:
            return None
        version = self.insight.get("version")
        if version in ("v1", "v2"):
            return version
        # Fall back to content detection
        answers = self.insight.get("answers") or {}
        if any(answers.get(k) for k in ("q1_domain_addition", "q2_method_addition")):
            return "v2"
        if any(answers.get(k) for k in ("q1_new_understanding", "q2_reusable_methods")):
            return "v1"
        return None


def _use_pg_catalog(vault_path: Path) -> tuple[str, str] | None:
    """Return (dsn, schema) when reading the default vault under PG authority.

    Fails closed when PG authority is enabled for ``DEFAULT_VAULT`` without
    ``PAPERVAULT_CATALOG_DSN`` (never silently falls back to stale index.json).
    Explicit non-default vault paths (e.g. isolated test vaults) continue to
    read ``{vault_path}/index.json``.
    """
    if os.environ.get("PAPERVAULT_CATALOG_AUTHORITY", "json") != "postgres":
        return None
    try:
        if Path(vault_path).resolve() != Path(DEFAULT_VAULT).resolve():
            return None
    except OSError:
        return None
    dsn = os.environ.get("PAPERVAULT_CATALOG_DSN", "").strip()
    if not dsn:
        raise ValueError("postgres authority requires PAPERVAULT_CATALOG_DSN")
    schema = os.environ.get("PAPERVAULT_CATALOG_SCHEMA", "catalog").strip() or "catalog"
    if not re.fullmatch(r"catalog(?:_[a-z0-9_]+)?", schema):
        raise ValueError("catalog schema must be catalog or catalog_<suffix>")
    return dsn, schema


def _pg_catalog_stamp(dsn: str, schema: str) -> tuple[int, int, int]:
    """Return a monotonic catalog stamp for cache & scheduler change detection.

    Prefers an O(1) index-only ``MAX(id)`` lookup on append-only ``{schema}.audit``
    (all catalog writers serialize under a schema advisory xact lock and append an
    audit row in the same transaction), avoiding full-table sequential scans on
    ``{schema}.records``. Tradeoff: rare audit-only events (such as a duplicate
    registration with novel observations) conservatively trigger one cache refresh
    rather than risking staleness or requiring new catalog indexes. Falls back to
    the ``records`` aggregate when ``audit`` is empty or absent (e.g. minimal
    test fixtures).
    """
    with _pg_connection(dsn) as conn:
        try:
            audit_row = conn.execute(sql.SQL(
                "SELECT MAX(id) AS max_audit_id FROM {}"
            ).format(sql.Identifier(schema, "audit"))).fetchone()
        except psycopg.errors.UndefinedTable:
            audit_row = None
        if audit_row is not None and audit_row.get("max_audit_id") is not None:
            return (-1, int(audit_row["max_audit_id"]), 0)
        row = conn.execute(sql.SQL(
            "SELECT COALESCE(SUM(revision), 0) AS sum_rev, "
            "COALESCE(MAX(revision), 0) AS max_rev, COUNT(*) AS cnt FROM {}"
        ).format(sql.Identifier(schema, "records"))).fetchone()
    return int(row["sum_rev"]), int(row["max_rev"]), int(row["cnt"])


def _read_pg_records(dsn: str, schema: str, *, include_quarantined: bool) -> dict[str, PaperRecord]:
    with _pg_connection(dsn) as conn:
        rows = conn.execute(sql.SQL(
            "SELECT key, payload FROM {} ORDER BY key"
        ).format(sql.Identifier(schema, "records"))).fetchall()
    recs = {row["key"]: PaperRecord.from_index_entry(row["payload"]) for row in rows}
    if include_quarantined:
        return recs
    return {k: r for k, r in recs.items() if r.eligible}


@lru_cache(maxsize=1)
def _load_pg_vault_index(
    dsn: str, schema: str, sum_rev: int, max_rev: int, cnt: int,
) -> dict[str, PaperRecord]:
    return _read_pg_records(dsn, schema, include_quarantined=False)


@lru_cache(maxsize=1)
def _load_pg_vault_index_all(
    dsn: str, schema: str, sum_rev: int, max_rev: int, cnt: int,
) -> dict[str, PaperRecord]:
    return _read_pg_records(dsn, schema, include_quarantined=True)


def _dir_mtime_ns(path: Path) -> int:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return 0


def catalog_state_token(vault_path: Path = DEFAULT_VAULT) -> tuple:
    """Cheap monotonic-ish state token for scheduler idle change-detection."""
    vault = Path(vault_path)
    md_mtime = _dir_mtime_ns(vault / "extracts" / "md")
    pg_target = _use_pg_catalog(vault)
    if pg_target is not None:
        dsn, schema = pg_target
        sum_rev, max_rev, cnt = _pg_catalog_stamp(dsn, schema)
        return ("pg", schema, sum_rev, max_rev, cnt, md_mtime)
    index_file = (vault / "index.json").resolve()
    st = index_file.stat()
    return ("json", str(index_file), st.st_mtime_ns, st.st_size, md_mtime)


def load_vault_index(
    vault_path: Path = DEFAULT_VAULT, *, include_quarantined: bool = False
) -> dict[str, PaperRecord]:
    """Load papers from PostgreSQL catalog (when PG-authoritative for DEFAULT_VAULT)
    or ``{vault}/index.json``.

    By DEFAULT returns the library's clean view — papers domain-quarantined at the
    source (``domain_status`` set: off_domain / non_paper / bad_extract, per
    paper-library Phase 32), deterministic metadata garbage, terminal policy
    exclusions, quarantines, merge aliases and pending merges are excluded, so the
    KS graph build never ingests off-domain contamination and no KS-side domain
    classifier is needed. Pass ``include_quarantined=True`` for audits.

    Version-checks index.json so a paper-library export-format change is loud (a
    warning) rather than silently mapping every field to its default.
    """
    pg_target = _use_pg_catalog(Path(vault_path))
    if pg_target is not None:
        dsn, schema = pg_target
        sum_rev, max_rev, cnt = _pg_catalog_stamp(dsn, schema)
        loader = _load_pg_vault_index_all if include_quarantined else _load_pg_vault_index
        cached = loader(dsn, schema, sum_rev, max_rev, cnt)
        return {key: replace(rec) for key, rec in cached.items()}
    index_file = (Path(vault_path) / "index.json").resolve()
    stat = index_file.stat()
    if include_quarantined:
        cached = _load_vault_index_all(str(index_file), stat.st_mtime_ns, stat.st_size)
    else:
        cached = _load_vault_index(str(index_file), stat.st_mtime_ns, stat.st_size)
    return {key: replace(rec) for key, rec in cached.items()}


def _read_json_vault_index(index_file: str, *, include_quarantined: bool) -> dict[str, PaperRecord]:
    with open(index_file) as f:
        index = json.load(f)
    version = index.get("version")
    if version != _EXPECTED_INDEX_VERSION:
        logger.warning(
            "paper-vault index.json version=%r, expected %r — paper-library may "
            "have changed its export format; KS field mapping (from_index_entry) "
            "may be stale.",
            version,
            _EXPECTED_INDEX_VERSION,
        )
    papers = index.get("papers", {})
    recs = {key: PaperRecord.from_index_entry(entry) for key, entry in papers.items()}
    if include_quarantined:
        return recs
    return {k: r for k, r in recs.items() if r.eligible}


@lru_cache(maxsize=1)
def _load_vault_index(
    index_file: str, mtime_ns: int, size: int,
) -> dict[str, PaperRecord]:
    """Keep at most one parsed clean snapshot in RAM."""
    return _read_json_vault_index(index_file, include_quarantined=False)


@lru_cache(maxsize=1)
def _load_vault_index_all(
    index_file: str, mtime_ns: int, size: int,
) -> dict[str, PaperRecord]:
    """Keep at most one parsed full audit snapshot in RAM."""
    return _read_json_vault_index(index_file, include_quarantined=True)


def iter_distilled(vault_path: Path = DEFAULT_VAULT) -> Iterator[PaperRecord]:
    """Iterate papers that have a valid insight."""
    for paper in load_vault_index(vault_path).values():
        if paper.has_insight and not paper.insight_invalid_reason:
            yield paper


def iter_undistilled(vault_path: Path = DEFAULT_VAULT) -> Iterator[PaperRecord]:
    """Iterate papers that have no valid insight yet."""
    for paper in load_vault_index(vault_path).values():
        if not paper.has_insight and not paper.insight_invalid_reason:
            yield paper


_REF_HEADING = re.compile(r"(?im)^\s{0,3}#{0,4}\s*(references|bibliography)\b")


def _strip_references(text: str) -> str:
    """Cut the bibliography/references section before graph ingest — it is the single
    biggest source of junk graph entities (cited author surnames, journal abbreviations)
    and adds nothing to 'what is known'. Only cuts a references heading in the latter half
    (avoids an early in-text mention of the word)."""
    if not text:
        return text
    for m in _REF_HEADING.finditer(text):
        if m.start() > len(text) * 0.5:
            return text[: m.start()].rstrip()
    return text


def resolve_extract_path(vault_path: Path, relative: str) -> Path:
    """Reject malformed legacy locators before opening any artifact."""
    root = vault_path.resolve()
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("extract path must be relative and strictly inside the vault")
    resolved = (root / path).resolve()
    if resolved == root or not resolved.is_relative_to(root):
        raise ValueError("extract path must resolve strictly inside the vault")
    return resolved


def read_paper_text(paper: PaperRecord, vault_path: Path = DEFAULT_VAULT) -> Optional[str]:
    """Read paper's extracted text from disk (markdown preferred), references section
    stripped (junk-entity source for the knowledge-graph build)."""
    for rel in (paper.md_path, paper.txt_path):
        if rel:
            full = resolve_extract_path(vault_path, rel)
            if full.exists():
                return _strip_references(full.read_text(encoding="utf-8", errors="replace"))
    return None
