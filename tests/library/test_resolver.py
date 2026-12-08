"""Tests for services/resolver.py — fuzzy in-library lookup."""

from __future__ import annotations

import pytest

from papervault.library import Library
from papervault.library.services.resolver import ResolverService, _keyword_score


@pytest.fixture
def populated_lib(tmp_path):
    lib = Library(tmp_path)
    lib.upsert({"title": "Solar wind modulation review", "authors": ["Potgieter"],
                "year": 2013, "abstract": "Cosmic ray transport in the heliosphere.",
                "doi": "10.1/a", "is_review": True})
    lib.upsert({"title": "Deep learning for image classification", "authors": ["He"],
                "year": 2016, "abstract": "ResNet architecture", "doi": "10.1/b"})
    lib.upsert({"title": "Cosmic ray spectrum", "authors": ["Aslam"], "year": 2020,
                "abstract": "high energy spectrum measurements", "doi": "10.1/c"})
    return lib


# ----------- _keyword_score -------------------------------------------------


def test_keyword_score_perfect_overlap():
    paper = type("P", (), {"title": "cosmic ray transport", "venue": "",
                            "abstract": "", "authors": [], "year": 2020})
    s = _keyword_score("cosmic ray", paper())
    assert s == 1.0


def test_keyword_score_no_match():
    paper = type("P", (), {"title": "deep learning", "venue": "",
                            "abstract": "", "authors": [], "year": 2020})
    s = _keyword_score("cosmic ray transport", paper())
    assert s == 0.0


def test_keyword_score_empty_query_zero():
    paper = type("P", (), {"title": "anything", "venue": "",
                            "abstract": "", "authors": [], "year": 2020})
    assert _keyword_score("", paper()) == 0.0


# ----------- ResolverService.resolve ---------------------------------------


def test_resolve_empty_library_returns_empty(tmp_path):
    lib = Library(tmp_path)
    svc = ResolverService(lib)
    assert svc.resolve("anything") == []


def test_resolve_no_llm_returns_keyword_ranked(populated_lib):
    svc = ResolverService(populated_lib)
    out = svc.resolve("cosmic ray", top_k=5, use_llm=False)
    assert out
    titles = [r["title"] for r in out]
    # Both cosmic-ray papers should be there; deep learning should not.
    assert any("Cosmic" in t or "cosmic" in t for t in titles)
    assert not any("Deep learning" in t for t in titles)


def test_resolve_no_keyword_match_returns_empty(populated_lib):
    svc = ResolverService(populated_lib)
    out = svc.resolve("entirely unrelated topic xyzzy", use_llm=False)
    assert out == []


class _FakeLLM:
    def __init__(self, response: str):
        self._response = response

    def call(self, messages):
        return self._response


def test_resolve_llm_filters_by_min_confidence(populated_lib):
    # Pretend LLM returns two matches: one above threshold, one below.
    fake = _FakeLLM('{"matches": ['
                    '{"i": 1, "confidence": 0.9, "reason": "exact"},'
                    '{"i": 2, "confidence": 0.4, "reason": "weak"}]}')
    svc = ResolverService(populated_lib, llm=fake)
    out = svc.resolve("cosmic ray", min_confidence=0.7)
    assert len(out) == 1
    assert out[0]["score"] == pytest.approx(0.9)


def test_resolve_llm_failure_falls_back_to_keyword(populated_lib):
    class BoomLLM:
        def call(self, msgs):
            raise RuntimeError("api down")
    svc = ResolverService(populated_lib, llm=BoomLLM())
    out = svc.resolve("cosmic ray")
    # Got something via the keyword fallback.
    assert out
    assert all(r["in_library"] for r in out)


def test_resolve_llm_returns_invalid_json_falls_back(populated_lib):
    fake = _FakeLLM("not json at all")
    svc = ResolverService(populated_lib, llm=fake)
    out = svc.resolve("cosmic ray")
    # Falls back to keyword-scored results.
    assert out


def test_resolve_llm_returns_malformed_matches(populated_lib):
    fake = _FakeLLM('{"matches": [{"missing_keys": "x"}]}')
    svc = ResolverService(populated_lib, llm=fake)
    out = svc.resolve("cosmic ray")
    # Malformed match silently skipped → falls through with [], NOT keyword
    # fallback (the LLM did respond, just produced no usable matches).
    assert out == []


def test_resolve_top_k_caps_result_count(populated_lib):
    svc = ResolverService(populated_lib)
    # use_llm=False → straight keyword result, capped to top_k
    out = svc.resolve("cosmic", top_k=1, use_llm=False)
    assert len(out) == 1


# ----------- score provenance (degraded-path hardening, fix #7) -------------


def test_resolve_llm_path_tags_score_kind_llm(populated_lib):
    """An LLM-graded match carries score_kind='llm' so the server's auto-resolve
    gate uses the lenient 0.85 floor (not the stricter keyword floor)."""
    fake = _FakeLLM('{"matches": [{"i": 1, "confidence": 0.9, "reason": "x"}]}')
    svc = ResolverService(populated_lib, llm=fake)
    out = svc.resolve("cosmic ray", min_confidence=0.7)
    assert out
    assert all(c["score_kind"] == "llm" for c in out)


def test_resolve_keyword_fallback_tags_score_kind_keyword(populated_lib):
    """The degraded (LLM-down) keyword fallback tags candidates
    score_kind='keyword' so the server holds them to the stricter ≥0.95 floor —
    a token-saturated overlap of 1.0 must NOT pass the lenient 0.85 LLM floor."""
    class BoomLLM:
        def call(self, msgs):
            raise RuntimeError("api down")
    svc = ResolverService(populated_lib, llm=BoomLLM())
    out = svc.resolve("cosmic ray")
    assert out
    assert all(c["score_kind"] == "keyword" for c in out)


def test_resolve_no_llm_path_tags_score_kind_keyword(populated_lib):
    """use_llm=False is also a keyword-only path → score_kind='keyword'."""
    svc = ResolverService(populated_lib)
    out = svc.resolve("cosmic ray", use_llm=False)
    assert out
    assert all(c["score_kind"] == "keyword" for c in out)


def test_resolve_token_disjoint_target_reachable_via_llm(tmp_path):
    """fix #7b: the keyword pre-filter is no longer a hard >0 admission veto.
    A query whose distinctive tokens are absent from the alpha-token blob (here:
    a year/volume-only style query that scores 0 on overlap) must still reach the
    LLM, which recognises it from the full metadata. Before the fix prelim was
    empty → not_found; the LLM never saw the paper."""
    lib = Library(tmp_path)
    lib.upsert({"title": "Heliospheric modulation of galactic cosmic rays",
                "authors": ["Potgieter"], "year": 2013, "venue": "Living Reviews",
                "abstract": "transport theory", "doi": "10.1/z"})

    seen_candidate_count = {"n": 0}

    class RecognisingLLM:
        def call(self, msgs):
            # The user message embeds the candidate JSON; count how many the LLM
            # was offered, then confidently pick #1.
            user = msgs[-1]["content"]
            seen_candidate_count["n"] = user.count('"key"')
            return '{"matches": [{"i": 1, "confidence": 0.97, "reason": "match"}]}'

    svc = ResolverService(lib, llm=RecognisingLLM())
    # "2013" matches year via the alphanumeric tokenizer → admitted to the LLM.
    out = svc.resolve("2013")
    assert seen_candidate_count["n"] >= 1, "target was NOT admitted to the LLM"
    assert out and out[0]["key"] == lib.all_papers()[0].key


def test_resolve_truly_token_disjoint_target_reachable_via_llm(tmp_path):
    """When NO candidate has positive alphanumeric overlap, _LLM_ADMIT_FLOOR
    still hands the top-N candidates to the LLM so token-disjoint queries stay
    reachable."""
    lib = Library(tmp_path)
    lib.upsert({"title": "Heliospheric modulation of galactic cosmic rays",
                "authors": ["Potgieter"], "year": 2013, "venue": "Living Reviews",
                "abstract": "transport theory", "doi": "10.1/z"})

    seen_candidate_count = {"n": 0}

    class RecognisingLLM:
        def call(self, msgs):
            user = msgs[-1]["content"]
            seen_candidate_count["n"] = user.count('"key"')
            return '{"matches": [{"i": 1, "confidence": 0.95, "reason": "match"}]}'

    svc = ResolverService(lib, llm=RecognisingLLM())
    out = svc.resolve("xyzzy9999")
    assert seen_candidate_count["n"] == 1
    assert out and out[0]["key"] == lib.all_papers()[0].key


def test_keyword_score_preserves_year_and_alphanumeric_tokens():
    parker_1965 = type("P", (), {
        "title": "The passage of energetic charged particles through interplanetary space",
        "venue": "Planetary and Space Science",
        "abstract": "Cosmic ray diffusion.",
        "authors": ["E. Parker"],
        "year": 1965,
    })()
    psp_2024 = type("P", (), {
        "title": "Parker Solar Probe observations of switchbacks",
        "venue": "ApJ",
        "abstract": "Solar wind turbulence measurements.",
        "authors": ["J. Smith"],
        "year": 2024,
    })()
    assert _keyword_score("Parker 1965", parker_1965) == 1.0
    assert _keyword_score("Parker 1965", psp_2024) == pytest.approx(0.5)


def test_resolve_author_year_not_drowned_by_same_surname_decoys(tmp_path):
    """Regression for get_paper(['Parker 1965']) returning not_found when
    hundreds of Parker Solar Probe papers tied at 1.0 after digits were stripped."""
    lib = Library(tmp_path)
    # 35 decoys mentioning Parker (exceeding _MAX_LLM_CANDIDATES=30), including
    # one that even cites 'Parker (1965)' in its abstract.
    for i in range(35):
        lib.upsert({
            "title": f"Parker Solar Probe encounter {i} turbulence study",
            "authors": [f"Author{i}"],
            "year": 2020 + (i % 5),
            "abstract": "Following Parker (1965), we analyze solar wind waves." if i == 0 else "Solar wind study.",
            "doi": f"10.1/psp-{i}",
            "citation_count": 100 + i,
        })
    p1, _ = lib.upsert({
        "title": "The passage of energetic charged particles through interplanetary space",
        "authors": ["E. Parker"],
        "year": 1965,
        "abstract": "Fokker-Planck cosmic ray diffusion.",
        "doi": "10.1016/0032-0633(65)90131-5",
        "citation_count": 1463,
    })
    p2, _ = lib.upsert({
        "title": "Dynamical Theory of the Solar Wind",
        "authors": ["Parker, E. N."],
        "year": 1965,
        "abstract": "Supersonic expansion of the solar corona.",
        "doi": "10.1007/bf00216273",
        "citation_count": 526,
    })

    offered_keys: list[str] = []

    class CaptureLLM:
        def call(self, msgs):
            import json as _json
            user = msgs[-1]["content"]
            payload = _json.loads(user.split("Candidates (JSON):\n", 1)[1])
            offered_keys.extend(item["key"] for item in payload)
            return '{"matches": [{"i": 1, "confidence": 0.85, "reason": "Parker 1965"}, {"i": 2, "confidence": 0.85, "reason": "Parker 1965"}]}'

    svc = ResolverService(lib, llm=CaptureLLM())
    out = svc.resolve("Parker 1965", top_k=5)
    # Both 1965 Parker papers must lead the candidate list ahead of abstract-only decoys.
    assert offered_keys[:2] == [p1.key, p2.key]
    assert [c["key"] for c in out] == [p1.key, p2.key]

    # End-to-end _resolve_identifier should return ambiguous (not not_found) with both papers.
    from papervault.library.mcp.server import _resolve_identifier
    res = _resolve_identifier("Parker 1965", lib, svc)
    assert res["status"] == "ambiguous"
    assert [c["key"] for c in res["candidates"]] == [p1.key, p2.key]


def test_resolve_llm_outage_does_not_auto_resolve_abstract_citation_coincidence(tmp_path):
    """During an LLM outage, a 2024 paper that merely cites 'Parker (1965)' in its
    abstract must NOT clear the 0.95 keyword auto-resolve floor for 'Parker 1965'."""
    from papervault.library.mcp.server import _resolve_identifier, _should_auto_resolve

    lib = Library(tmp_path)
    lib.upsert({
        "title": "Parker Solar Probe measurements of the solar wind",
        "authors": ["J. Smith"],
        "year": 2024,
        "venue": "ApJ",
        "abstract": "We use the method of Parker (1965) to analyze solar wind observations.",
        "doi": "10.1/smith-2024",
    })
    lib.upsert({
        "title": "Parker Solar Probe observations of switchbacks",
        "authors": ["K. Lee"],
        "year": 2025,
        "venue": "ApJ",
        "abstract": "We report new observations of magnetic switchbacks.",
        "doi": "10.1/lee-2025",
    })

    class BrokenLLM:
        def call(self, _):
            raise RuntimeError("gateway down")

    svc = ResolverService(lib, llm=BrokenLLM())
    out = svc.resolve("Parker 1965")
    assert out
    assert out[0]["score"] < 0.95
    assert not _should_auto_resolve(out)
    res = _resolve_identifier("Parker 1965", lib, svc)
    assert res["status"] == "ambiguous"
