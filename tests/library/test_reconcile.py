"""Tests for the D8 reconcile sweep (services.reconcile.reconcile_once).

The sweep re-routes every non-terminal paper via ``classify`` and is the
automatic safety net for the firecrawl-md papers (md on disk, no PDF) that the
download queue's pending-only recovery scan forgets.
"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from papervault.library import Library
from papervault.library.services import reconcile
from papervault.library.services.reconcile import reconcile_once


class _RecordingQueue:
    """Stand-in queue that just records (key, priority) of every add()."""

    def __init__(self):
        self.added: list[tuple[str, int]] = []

    def add(self, key, priority=5):
        self.added.append((key, priority))


def _mk(lib, key, status, *, pdf=False, md=False, md_source=None, attempts=0,
        firecrawl_exhausted=False):
    """Create a paper with the given on-disk facts + status."""
    p, _ = lib.upsert({"title": f"Paper {key} title for upsert",
                       "authors": ["A"], "year": 2024,
                       "doi": f"10.1/{key}"})
    p.download_status = status
    p.extract_attempts = attempts
    p.firecrawl_pdf_hunt_exhausted = firecrawl_exhausted
    if pdf:
        lib.pdf_path(p.key).write_bytes(b"%PDF-1.4 fake pdf bytes here")
    if md:
        body = "# body\n\nlots of text\n"
        if md_source:
            body = f"---\nsource: {md_source}\n---\n\n" + body
        lib.md_path(p.key).write_text(body)
    lib.save()
    return p


def _run(coro):
    return asyncio.run(coro)


def test_read_extract_head_bounds_disk_read(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from pathlib import Path
    from types import SimpleNamespace

    lib = Library(tmp_path)
    paper = SimpleNamespace(md_path="extracts/md/Test.md", txt_path=None)
    path = lib.root / paper.md_path
    path.write_text("Scientific text. " * 10000)
    original_open = Path.open
    reads = []

    @contextmanager
    def observe_open(p, *args, **kwargs):
        with original_open(p, *args, **kwargs) as stream:
            def read(size=-1):
                reads.append(size)
                return stream.read(size)
            yield SimpleNamespace(read=read)

    monkeypatch.setattr(Path, "open", observe_open)
    try:
        assert len(reconcile._read_extract_head(lib, paper, 123)) == 123
        assert reads == [123]
    finally:
        lib.close()


@pytest.mark.parametrize("labelled", [False, True])
async def test_abstract_extract_reads_run_off_loop(tmp_path, monkeypatch, labelled):
    import threading
    from types import SimpleNamespace

    lib = Library(tmp_path)
    paper = SimpleNamespace(md_path="extracts/md/Test.md", txt_path=None, doi="")
    paragraph = "We measured the solar wind across the heliosphere and found coherent waves. " * 5
    text = f"# Abstract\n{paragraph}\n# Introduction\nBody" if labelled else paragraph
    (lib.root / paper.md_path).write_text(text)
    original_read = reconcile._read_extract_head
    threads = []
    loop_thread = threading.get_ident()

    def observe_read(*args):
        threads.append(threading.get_ident())
        return original_read(*args)

    monkeypatch.setattr(reconcile, "_read_extract_head", observe_read)
    try:
        assert await reconcile._abstract_one(lib, paper) == paragraph.strip()
        assert len(threads) == (1 if labelled else 2)
        assert loop_thread not in threads
    finally:
        lib.close()


def test_abstract_section_parses_setext_heading_and_stops_before_paywall_banner(tmp_path):
    """Springer firecrawl renders 'Abstract\\n--------' followed by 'This is a preview of
    subscription content' with no Introduction heading. _abstract_section must extract
    the real abstract instead of falling through to the cookie consent banner."""
    lib = Library(tmp_path)
    p = _mk(lib, "Potgieter1998a", "ok", md=False)
    real_abstract = (
        "Almost all theoretical and numerical models for the modulation of cosmic ray "
        "in the heliosphere are based on Parker's transport equation which contains all "
        "the important basic physical processes over the 22-year solar cycle."
    )
    md = (
        "---\nsource: firecrawl\nurl: https://doi.org/10.1023/a:1005014722123\n---\n\n"
        "Your privacy, your choice\n-------------------------\n\n"
        "We use essential cookies to make sure the site can function. We also use optional "
        "cookies for advertising, personalisation of content, usage analysis, and social "
        "media, as well as to allow video information to be shared for marketing purposes.\n\n"
        "Abstract\n--------\n\n"
        f"{real_abstract}\n\n"
        "This is a preview of subscription content, log in via an institution to check access.\n\n"
        "Access this article\n-------------------\n"
    )
    lib.md_path(p.key).write_text(md, encoding="utf-8")
    p.md_path = f"extracts/md/{p.key}.md"
    assert reconcile._abstract_section(lib, p) == real_abstract
    assert reconcile._opening_paragraph(lib, p) == real_abstract


@pytest.mark.parametrize("intro_heading", ["Introduction\n------------", "## Introduction"])
def test_abstract_section_short_abstract_does_not_bleed_into_introduction(tmp_path, intro_heading):
    """A real abstract shorter than the 120-char floor must stop at the Introduction
    heading and return '' rather than crossing Introduction to grab the next section."""
    lib = Library(tmp_path)
    p = _mk(lib, "ShortAbs2024", "ok", md=False)
    short_ab = "We report the first direct measurement of cosmic ray transport across the outer heliosphere."
    intro = (
        "The outer heliosphere contains a number of regions where the importance of "
        "particle scattering can be compared with solar activity and magnetic field structure."
    )
    md = f"Abstract\n--------\n\n{short_ab}\n\n{intro_heading}\n\n{intro}\n\nMethods\n-------\n\nWe used Voyager data.\n"
    lib.md_path(p.key).write_text(md, encoding="utf-8")
    p.md_path = f"extracts/md/{p.key}.md"
    assert reconcile._abstract_section(lib, p) == ""


def test_opening_paragraph_skips_cookie_and_paywall_boilerplate(tmp_path):
    """When no labelled Abstract exists, _opening_paragraph must never store a GDPR
    cookie consent or paywall preview paragraph as the paper's abstract."""
    lib = Library(tmp_path)
    p = _mk(lib, "CookieOnly2024", "ok", md=False)
    md = (
        "---\nsource: firecrawl\n---\n\n"
        "We use essential cookies to make sure the site can function. We also use optional "
        "cookies for advertising, personalisation of content, usage analysis, and social "
        "media, as well as to allow video information to be shared for marketing purposes.\n\n"
        "By accepting optional cookies, you consent to the processing of your personal data "
        "including transfers to third parties outside of the European Economic Area with "
        "varying standards of data protection in this service.\n"
    )
    lib.md_path(p.key).write_text(md, encoding="utf-8")
    p.md_path = f"extracts/md/{p.key}.md"
    assert reconcile._abstract_section(lib, p) == ""
    assert reconcile._opening_paragraph(lib, p) == ""


@pytest.mark.asyncio
async def test_abstract_probe_rejects_boilerplate_doi_response(tmp_path, monkeypatch):
    lib = Library(tmp_path)
    p = _mk(lib, "DoiBoilerplate2024", "metadata_only")
    p.abstract = ""
    cookie_text = (
        "We use essential cookies to make sure the site can function and we also use "
        "optional cookies for advertising and analytics across the website."
    )
    monkeypatch.setattr(
        "papervault.library.fetch._fetch_abstract_by_doi_3state",
        lambda doi: ("ok", cookie_text),
    )
    status, ab = await reconcile._abstract_probe(lib, p)
    assert status == "miss"
    assert ab == ""


@pytest.mark.asyncio
async def test_reconcile_skips_trim_memory_when_idle_and_runs_when_active(
    tmp_path, metadata_sweeps, monkeypatch
):
    lib = Library(tmp_path)
    _mk(lib, "Done2024", "metadata_only")
    trims = []
    monkeypatch.setattr(reconcile.concurrency, "trim_process_memory", lambda: trims.append(1) or True)

    idle_counts = await reconcile_once(lib, _RecordingQueue(), _RecordingQueue())
    assert idle_counts["download"] == 0
    assert trims == [], "idle reconcile sweep must not trigger GIL-blocking gc.collect()"

    _mk(lib, "NeedsDl2024", "pending")
    active_counts = await reconcile_once(lib, _RecordingQueue(), _RecordingQueue())
    assert active_counts["download"] == 1
    assert trims == [1]


@pytest.mark.asyncio
async def test_reconcile_routing_and_path_backfill_run_disk_stats_off_loop(
    tmp_path, metadata_sweeps, monkeypatch
):
    import threading

    lib = Library(tmp_path)
    _mk(lib, "OffLoop2024", "ok", pdf=True, md=True)
    loop_thread = threading.get_ident()
    classify_threads = []
    stat_threads = []

    orig_classify = reconcile.classify
    orig_has_extract = lib.has_extract

    def spy_classify(paper, library):
        classify_threads.append(threading.get_ident())
        return orig_classify(paper, library)

    def spy_has_extract(key, fmt="md"):
        stat_threads.append(threading.get_ident())
        return orig_has_extract(key, fmt)

    monkeypatch.setattr(reconcile, "classify", spy_classify)
    monkeypatch.setattr(lib, "has_extract", spy_has_extract)

    await reconcile_once(lib, _RecordingQueue(), _RecordingQueue())
    assert classify_threads and loop_thread not in classify_threads
    assert stat_threads and loop_thread not in stat_threads


@pytest.fixture
def metadata_sweeps(monkeypatch):
    """Keep routing fixtures with synthetic DOIs off live metadata APIs."""
    enrich = AsyncMock(return_value=0)
    abstract = AsyncMock(return_value=0)
    monkeypatch.setattr(reconcile, "_enrich_sweep", enrich)
    monkeypatch.setattr(reconcile, "_abstract_sweep", abstract)
    return enrich, abstract


def test_reconcile_enqueues_pending_scan_verification_with_existing_md(tmp_path, metadata_sweeps):
    lib = Library(tmp_path)
    paper = _mk(lib, "ScanPending", "ok", pdf=True, md=True)
    paper.verification_deferred_to_ocr = True
    dq, eq = _RecordingQueue(), _RecordingQueue()
    counts = _run(reconcile_once(lib, dq, eq))
    assert counts["extract"] == 1
    assert eq.added == [(paper.key, 5)]
    assert dq.added == []


def test_tier_skip_events_preserve_reconcile_counters(tmp_path, monkeypatch):
    """Manifest tier skips must not change paper routing or count as downloads."""
    lib = Library(tmp_path)
    pending = _mk(lib, "Pending", "pending")
    _mk(lib, "Terminal", "metadata_only")
    monkeypatch.delenv("PAPER_PIPELINE_RESOLVE_STUB_DOIS", raising=False)
    monkeypatch.delenv("PAPER_PIPELINE_JANITOR_PURGE", raising=False)
    monkeypatch.setattr(reconcile, "_enrich_sweep", AsyncMock(return_value=0))
    monkeypatch.setattr(reconcile, "_abstract_sweep", AsyncMock(return_value=0))
    before = _run(reconcile_once(lib, _RecordingQueue(), _RecordingQueue()))
    lib.log({"event": "download_skip", "key": pending.key,
             "source": "wiley_tdm", "reason": "missing_credentials"})
    lib.log({"event": "download_miss", "key": pending.key, "source": "arxiv"})
    dq, eq = _RecordingQueue(), _RecordingQueue()

    after = _run(reconcile_once(lib, dq, eq))

    assert after == before
    assert after["scanned"] == 2
    assert after["download"] == 1
    assert after["terminal"] == 1
    assert after["errors"] == 0
    assert dq.added == [(pending.key, 5)]
    assert eq.added == []
    events = [json.loads(line) for line in lib.manifest_path.read_text().splitlines()]
    outcomes = [e for e in events if e.get("source") in {"wiley_tdm", "arxiv"}]
    assert [e["event"] for e in outcomes] == ["download_skip", "download_miss"]


def test_path_backfill_sets_md_path_when_on_disk_but_field_null(tmp_path):
    """The Ye2016-class lag: an md is on disk but md_path is null (torn write).
    The sweep sets the canonical relative path; serving was already fine."""
    lib = Library(tmp_path)
    p = _mk(lib, "Mdnoindexpath2024", "ok", pdf=True, md=True)   # md written, md_path NOT set
    assert lib.get(p.key).md_path is None
    assert lib.has_extract(p.key, "md")
    n = _run(reconcile._path_backfill_sweep(lib))
    assert n == 1
    assert lib.get(p.key).md_path == f"extracts/md/{p.key}.md"


def test_path_backfill_never_overwrites_an_existing_path(tmp_path):
    lib = Library(tmp_path)
    p = _mk(lib, "Hasindexpath2024", "ok", pdf=True, md=True)
    lib.get(p.key).md_path = f"extracts/md/{p.key}.md"
    lib.save()
    assert _run(reconcile._path_backfill_sweep(lib)) == 0        # already set → no-op


def test_path_backfill_noop_when_no_extract_on_disk(tmp_path):
    lib = Library(tmp_path)
    _mk(lib, "Nodisk2024", "pending", pdf=False, md=False)
    assert _run(reconcile._path_backfill_sweep(lib)) == 0


@pytest.mark.parametrize("populated", [("md",), ("txt",), ("md", "txt")])
def test_path_backfill_checks_disk_only_for_missing_paths(tmp_path, monkeypatch, populated):
    lib = Library(tmp_path)
    paper = _mk(lib, "IndexedPaths", "ok")
    for fmt in populated:
        setattr(paper, f"{fmt}_path", f"extracts/{fmt}/{paper.key}.{fmt}")
    calls = []

    def has_extract(key, fmt):
        calls.append((key, fmt))
        return False

    monkeypatch.setattr(lib, "has_extract", has_extract)
    assert _run(reconcile._path_backfill_sweep(lib)) == 0
    assert calls == [(paper.key, fmt) for fmt in ("md", "txt") if fmt not in populated]


@pytest.mark.asyncio
async def test_path_backfill_yields_after_200_papers(tmp_path, monkeypatch):
    from papervault.library.models import Paper

    lib = Library(tmp_path)
    lib._papers = {str(i): Paper(key=str(i)) for i in range(401)}
    calls, observed = [], []

    def has_extract(key, fmt):
        calls.append((key, fmt))
        return False

    monkeypatch.setattr(lib, "has_extract", has_extract)
    asyncio.get_running_loop().call_soon(lambda: observed.append(len(calls)))
    assert await reconcile._path_backfill_sweep(lib) == 0
    await asyncio.sleep(0)
    assert observed == [400]  # first yield follows 200 papers, two missing paths each
    assert len(calls) == 802


def test_reconcile_routes_pending_no_pdf_to_download(tmp_path, metadata_sweeps):
    lib = Library(tmp_path)
    p = _mk(lib, "Pendingnopdf2024", "pending", pdf=False)
    dq, eq = _RecordingQueue(), _RecordingQueue()

    counts = _run(reconcile_once(lib, dq, eq))

    assert (p.key, 5) in dq.added           # PRIORITY_NORMAL
    assert eq.added == []
    assert counts["download"] == 1


def test_reconcile_rescues_firecrawl_md_to_download(tmp_path, metadata_sweeps):
    """The D8 headline case: md on disk (firecrawl) but no PDF + status ok →
    classify routes DOWNLOAD to hunt the real PDF. The download queue's own
    recovery scan only re-enqueues ``pending``, so reconcile is what catches
    this — otherwise the paper is forgotten by both queues."""
    lib = Library(tmp_path)
    p = _mk(lib, "Firecrawlonly2024", "ok", pdf=False, md=True,
            md_source="firecrawl")
    dq, eq = _RecordingQueue(), _RecordingQueue()

    _run(reconcile_once(lib, dq, eq))

    assert (p.key, 5) in dq.added
    assert eq.added == []


def test_reconcile_skips_exhausted_firecrawl_md(tmp_path, metadata_sweeps):
    """The other half of the firecrawl story (S3 issue #1/#2): a firecrawl-md
    paper whose real-PDF hunt is already exhausted
    (``firecrawl_pdf_hunt_exhausted`` stamped on a gate-PASS) must NOT be
    re-routed to DOWNLOAD on this or any later sweep — otherwise reconcile
    re-runs the whole PDF download + LLM gate on it every 600s forever (the
    permanent hot-loop, and the repeated re-gating eventually deletes a good
    md). It RESTS in classify's rule-5 TERMINAL/skip while serve-safety keeps
    handing out its md. So neither queue is touched, and it counts as terminal."""
    lib = Library(tmp_path)
    _mk(lib, "Firecrawldone2024", "ok", pdf=False, md=True,
        md_source="firecrawl", firecrawl_exhausted=True)
    dq, eq = _RecordingQueue(), _RecordingQueue()

    counts = _run(reconcile_once(lib, dq, eq))

    assert dq.added == []                    # NOT re-hunted (hot-loop is dead)
    assert eq.added == []
    assert counts["terminal"] == 1
    assert counts["download"] == 0


def test_reconcile_routes_ok_pdf_no_md_to_extract(tmp_path, monkeypatch, metadata_sweeps):
    """PDF on disk, no md, status ok, attempts under ceiling → EXTRACT."""
    lib = Library(tmp_path)
    p = _mk(lib, "Pdfnoextract2024", "ok", pdf=True, md=False)
    # Short paper → PRIORITY_NORMAL. Stub probe so no real subprocess/parse.
    from papervault.library import extract
    monkeypatch.setattr(extract, "pdf_probe",
                        lambda *a, **kw: extract.PDFProbe(
                            bad=False, n_pages=10, reason="ok"))
    dq, eq = _RecordingQueue(), _RecordingQueue()

    _run(reconcile_once(lib, dq, eq))

    assert (p.key, 5) in eq.added           # PRIORITY_NORMAL
    assert dq.added == []


def test_reconcile_long_paper_goes_low_priority(tmp_path, monkeypatch, metadata_sweeps):
    """>90-page paper routed to EXTRACT lands in the PRIORITY_LOW slow lane."""
    lib = Library(tmp_path)
    p = _mk(lib, "Longreview2024", "ok", pdf=True, md=False)
    from papervault.library import extract
    monkeypatch.setattr(extract, "pdf_probe",
                        lambda *a, **kw: extract.PDFProbe(
                            bad=False, n_pages=200, reason="ok"))
    dq, eq = _RecordingQueue(), _RecordingQueue()

    _run(reconcile_once(lib, dq, eq))

    assert (p.key, 10) in eq.added          # PRIORITY_LOW


@pytest.mark.parametrize("status", ["extract_failed", "failed", "metadata_only"])
def test_reconcile_skips_terminal(tmp_path, status, metadata_sweeps):
    """Terminal papers are never auto-revived — neither queue is touched."""
    lib = Library(tmp_path)
    _mk(lib, f"Terminal{status}2024", status, pdf=True, md=False)
    dq, eq = _RecordingQueue(), _RecordingQueue()

    counts = _run(reconcile_once(lib, dq, eq))

    assert dq.added == []
    assert eq.added == []
    assert counts["terminal"] == 1


def test_reconcile_real_pdf_already_extracted_is_terminal(tmp_path, metadata_sweeps):
    """has_pdf ∧ has_md (a real PDF already extracted) = done → skipped."""
    lib = Library(tmp_path)
    _mk(lib, "Donealready2024", "ok", pdf=True, md=True)  # md, no firecrawl src
    dq, eq = _RecordingQueue(), _RecordingQueue()

    counts = _run(reconcile_once(lib, dq, eq))

    assert dq.added == []
    assert eq.added == []
    assert counts["terminal"] == 1


def test_reconcile_is_idempotent(tmp_path, metadata_sweeps):
    """Running twice is safe and produces the same routing (queue add() is
    itself idempotent at the worker, so re-adds are harmless)."""
    lib = Library(tmp_path)
    _mk(lib, "Pendingidem2024", "pending", pdf=False)
    dq, eq = _RecordingQueue(), _RecordingQueue()

    c1 = _run(reconcile_once(lib, dq, eq))
    c2 = _run(reconcile_once(lib, dq, eq))

    assert c1["download"] == c2["download"] == 1
    assert len(dq.added) == 2               # added each sweep, by design


def test_reconcile_bad_record_does_not_abort_sweep(tmp_path, monkeypatch, metadata_sweeps):
    """A classify() blowup on ONE paper is logged + skipped; the rest of the
    sweep still routes (SDD §6.4 — one bad record never blocks the rest)."""
    lib = Library(tmp_path)
    good = _mk(lib, "Goodone2024", "pending", pdf=False)
    bad = _mk(lib, "Badone2024", "pending", pdf=False)
    dq, eq = _RecordingQueue(), _RecordingQueue()

    real_classify = reconcile.classify

    def flaky(paper, library):
        if paper.key == bad.key:
            raise RuntimeError("corrupt record")
        return real_classify(paper, library)

    monkeypatch.setattr(reconcile, "classify", flaky)

    counts = _run(reconcile_once(lib, dq, eq))

    assert counts["errors"] == 1
    assert (good.key, 5) in dq.added        # good paper still routed
    assert counts["scanned"] == 2


# ============ by-title DOI resolution sweep (root-cause PLUG) ============


def _mk_stub(lib, key, *, abstract="we model cosmic-ray transport here", doi="",
             arxiv_id="", attempted=None):
    """A no-DOI in-domain stub (has abstract). The title embeds the key so each
    stub has a distinct normalized title."""
    p, _ = lib.upsert({"title": f"Transport study {key} of heliospheric rays",
                       "authors": ["Strauss"], "year": 2012,
                       "abstract": abstract, "doi": doi, "arxiv_id": arxiv_id,
                       "source": "ads"})
    if attempted is not None:
        p.resolve_attempted_at = attempted
    lib.save()
    return p


def test_needs_doi_resolve_predicate(tmp_path):
    lib = Library(tmp_path)
    stub = _mk_stub(lib, "Stubone")
    assert reconcile._needs_doi_resolve(stub) is True

    # Has a DOI -> not a candidate.
    has_doi = _mk_stub(lib, "Hasdoi", doi="10.1/x")
    assert reconcile._needs_doi_resolve(has_doi) is False

    # Has a usable arxiv id -> not a candidate.
    has_arxiv = _mk_stub(lib, "Hasarxiv", arxiv_id="2401.12345")
    assert reconcile._needs_doi_resolve(has_arxiv) is False

    # No abstract -> not a searchable stub.
    no_abs = _mk_stub(lib, "Noabs", abstract="")
    assert reconcile._needs_doi_resolve(no_abs) is False

    # Already attempted -> termination guard skips it.
    attempted = _mk_stub(lib, "Attempted", attempted="2026-06-03T00:00:00Z")
    assert reconcile._needs_doi_resolve(attempted) is False


def test_resolve_sweep_sets_doi_and_stamps(tmp_path, monkeypatch):
    """A successful resolve sets the DOI (re-indexed) + stamps resolve_attempted_at."""
    lib = Library(tmp_path)
    stub = _mk_stub(lib, "Hitkey")

    monkeypatch.setattr(reconcile.fetch, "_crossref_title_candidates",
                        lambda *a, **k: [{"doi": "10.1234/hit"}])
    monkeypatch.setattr(reconcile.fetch, "resolve_doi_by_title",
                        lambda *a, **k: "10.1234/hit")

    resolved = _run(reconcile._resolve_doi_sweep(lib, cap=50))
    assert resolved == 1
    p = lib.get(stub.key)
    assert p.doi == "10.1234/hit"
    assert lib.find(doi="10.1234/hit").key == stub.key
    assert p.resolve_attempted_at is not None


def test_resolve_sweep_miss_stamps_no_doi(tmp_path, monkeypatch):
    """A clean miss (query succeeded, no safe match) stamps the guard but
    writes no DOI — so it isn't re-probed every sweep."""
    lib = Library(tmp_path)
    stub = _mk_stub(lib, "Misskey")
    monkeypatch.setattr(reconcile.fetch, "_crossref_title_candidates",
                        lambda *a, **k: [])  # query OK, no items
    monkeypatch.setattr(reconcile.fetch, "resolve_doi_by_title",
                        lambda *a, **k: None)

    resolved = _run(reconcile._resolve_doi_sweep(lib, cap=50))
    assert resolved == 0
    p = lib.get(stub.key)
    assert p.doi == ""
    assert p.resolve_attempted_at is not None  # stamped -> won't re-probe


def test_resolve_sweep_transient_does_not_stamp(tmp_path, monkeypatch):
    """A transient failure leaves resolve_attempted_at None -> retried later."""
    lib = Library(tmp_path)
    stub = _mk_stub(lib, "Transientkey")
    monkeypatch.setattr(reconcile.fetch, "_crossref_title_candidates",
                        lambda *a, **k: None)  # network/429/5xx
    monkeypatch.setattr(reconcile.fetch, "resolve_doi_by_title",
                        lambda *a, **k: None)

    resolved = _run(reconcile._resolve_doi_sweep(lib, cap=50))
    assert resolved == 0
    p = lib.get(stub.key)
    assert p.doi == ""
    assert p.resolve_attempted_at is None  # NOT stamped -> retried next sweep


# ─────────────── issue #43: transport-defer skip + bounded retry ────────────
#
# A paper with a PDF but no md, status ok (classify → EXTRACT), whose extraction
# keeps failing on TRANSPORT (backend down) is left non-terminal + uncharged by
# design (C1), so reconcile used to re-enqueue the whole pending-extract set
# every sweep forever. The fix: extract_md stamps a per-artifact deferral marker;
# reconcile SKIPS a still-deferred paper, but auto-re-enqueues it when the PDF
# artifact changes (re-download) OR the backend recovers (a sibling extract
# succeeds → the success epoch advances), and keeps a bounded recovery canary.


def _mk_deferred_extract(lib, key):
    """An EXTRACT-routed paper (pdf, no md, status ok) stamped transport-deferred
    against its current PDF artifact + the current success epoch."""
    from papervault.library.services import extract_defer
    p = _mk(lib, key, "ok", pdf=True, md=False)
    extract_defer.mark_extract_deferred(p, lib)
    lib.save()
    return p


def test_reconcile_skips_transport_deferred_extract(tmp_path, monkeypatch, metadata_sweeps):
    """Terminal-state skip: a deferred EXTRACT paper is NOT re-enqueued. (Canary
    disabled here to isolate the skip; the canary bound is its own test below.)"""
    from papervault.library.services import extract_defer
    extract_defer.reset_for_test()
    monkeypatch.setattr(extract_defer, "DEFER_CANARY", 0)
    lib = Library(tmp_path)
    p = _mk_deferred_extract(lib, "Deferred2024")
    dq, eq = _RecordingQueue(), _RecordingQueue()

    counts = _run(reconcile_once(lib, dq, eq))

    enrich, abstract = metadata_sweeps
    enrich.assert_awaited_once_with(lib, cap=reconcile._ENRICH_CAP)
    abstract.assert_awaited_once_with(lib, cap=reconcile._ABSTRACT_CAP)
    assert eq.added == []                       # skipped, not re-enqueued
    assert counts["extract"] == 0
    assert counts["extract_deferred"] == 1


def test_reconcile_reenqueues_when_pdf_artifact_changes(tmp_path, metadata_sweeps):
    """Artifact-appearance retry: if the PDF changes (re-download lands new
    bytes → new signature), the deferral no longer matches and the paper
    re-enters extraction."""
    from papervault.library.services import extract_defer
    extract_defer.reset_for_test()
    lib = Library(tmp_path)
    p = _mk_deferred_extract(lib, "Rezdl2024")
    # A re-download replaces the PDF with different bytes → different size/mtime.
    lib.pdf_path(p.key).write_bytes(b"%PDF-1.7 a DIFFERENT, larger real pdf body " * 4)
    dq, eq = _RecordingQueue(), _RecordingQueue()

    counts = _run(reconcile_once(lib, dq, eq))

    assert [k for k, _ in eq.added] == [p.key]  # re-enqueued (artifact changed)
    assert counts["extract"] == 1
    assert counts["extract_deferred"] == 0


def test_reconcile_reenqueues_deferred_after_backend_recovery(tmp_path, metadata_sweeps):
    """Backend recovery: once ANY extraction succeeds (success epoch advances),
    a deferred paper goes stale and is re-enqueued (no data loss)."""
    from papervault.library.services import extract_defer
    extract_defer.reset_for_test()
    lib = Library(tmp_path)
    p = _mk_deferred_extract(lib, "Recov2024")
    dq, eq = _RecordingQueue(), _RecordingQueue()

    # Backend comes back: a sibling extraction succeeds somewhere.
    extract_defer.note_extract_success()

    counts = _run(reconcile_once(lib, dq, eq))
    assert [k for k, _ in eq.added] == [p.key]
    assert counts["extract"] == 1
    assert counts["extract_deferred"] == 0


def test_reconcile_deferred_canary_is_bounded(tmp_path, metadata_sweeps):
    """During a stable outage reconcile still promotes a bounded canary slice
    (DEFER_CANARY) to detect recovery — not the whole pending-extract set."""
    from papervault.library.services import extract_defer
    extract_defer.reset_for_test()
    lib = Library(tmp_path)
    n = extract_defer.DEFER_CANARY + 5
    for i in range(n):
        _mk_deferred_extract(lib, f"Canary{i:03d}v2024")
    dq, eq = _RecordingQueue(), _RecordingQueue()

    counts = _run(reconcile_once(lib, dq, eq))

    enrich, abstract = metadata_sweeps
    enrich.assert_awaited_once_with(lib, cap=reconcile._ENRICH_CAP)
    abstract.assert_awaited_once_with(lib, cap=reconcile._ABSTRACT_CAP)
    # Only DEFER_CANARY promoted; the rest stay deferred (skipped).
    assert counts["extract_canary"] == extract_defer.DEFER_CANARY
    assert len(eq.added) == extract_defer.DEFER_CANARY
    assert counts["extract_deferred"] == n - extract_defer.DEFER_CANARY


def test_reconcile_extract_not_deferred_is_enqueued_normally(tmp_path, metadata_sweeps):
    """Control: an EXTRACT paper with NO deferral marker is enqueued as before."""
    from papervault.library.services import extract_defer
    extract_defer.reset_for_test()
    lib = Library(tmp_path)
    p = _mk(lib, "Plainextract2024", "ok", pdf=True, md=False)
    dq, eq = _RecordingQueue(), _RecordingQueue()

    counts = _run(reconcile_once(lib, dq, eq))
    assert [k for k, _ in eq.added] == [p.key]
    assert counts["extract"] == 1
    assert counts["extract_deferred"] == 0


def test_reconcile_reprobes_persisted_epoch0_stamp_on_fresh_process(tmp_path, metadata_sweeps):
    """Restart-semantics (issue #43 corrected mechanism, PI decision).

    A row PERSISTED transport-deferred at epoch 0 — the field default, i.e. the
    prolonged-outage-FROM-BOOT case that never saw a success — must read STALE on a
    FRESH process, whose success epoch starts at 1. So reconcile RE-PROBES it rather
    than spuriously skipping a freshly-booted row. This is the SECONDARY epoch layer
    agreeing with the authoritative ``extract_queue.start()`` recovery scan.

    (Pre-fix the process also started at 0, so a persisted 0 MATCHED the fresh epoch
    and the paper was wrongly SKIPPED — the exact staleness bug the epoch-start-at-1
    change fixes.)"""
    from papervault.library.services import extract_defer
    extract_defer.reset_for_test()                          # fresh process → epoch 1
    assert extract_defer.success_epoch() == 1               # start-at-1 is load-bearing

    lib = Library(tmp_path)
    p = _mk_deferred_extract(lib, "Epoch0restart2024")      # sig set; stamp epoch = 1
    p.extract_deferred_epoch = 0                             # ...persisted under the epoch-0 regime
    lib.save()

    # Reload a FRESH Library from disk (a restart): the epoch-0 stamp persists,
    # the process epoch is still the fresh-process 1.
    lib2 = Library(str(tmp_path))
    p2 = lib2.get(p.key)
    assert p2.extract_deferred_epoch == 0                   # survived the round-trip
    assert p2.extract_deferred_sig == extract_defer.pdf_sig(lib2, p2.key)  # sig still matches
    # Epoch layer alone now reads it STALE (0 != 1) → re-probe, not skip.
    assert extract_defer.is_extract_deferred(p2, lib2) is False

    dq, eq = _RecordingQueue(), _RecordingQueue()
    counts = _run(reconcile_once(lib2, dq, eq))
    assert [k for k, _ in eq.added] == [p2.key]             # re-enqueued (re-probed), not skipped
    assert counts["extract"] == 1
    assert counts["extract_deferred"] == 0
