"""Source labels must expose the paper keys already accepted by citation aggregation."""

import re

import pytest

from papervault.knowledge.query.synth import _SYNTH_SYSTEM, _build_prompt, _source_label

# Wording that told the model NOT to bracket an operator source (or never to bracket a colon),
# contradicting the one rule of issue #122: operator sources are bracketed with their full key.
_CONTRADICTING = (
    "inline in prose", "not in square brackets", "colon inside", "PAPER keys only",
    "do NOT put it in square brackets",
)


@pytest.mark.parametrize("path, expected", [
    ("paper/An2017", ("An2017", "empirical")),
    ("An2017", ("An2017", "empirical")),
    ("Suvorovand", ("Suvorovand", "empirical")),
    ("textbook:Griffiths", ("textbook:Griffiths", "established")),
    ("textbook/Griffiths#s2", ("textbook:Griffiths", "established")),
    ("notebook:idea", ("notebook:idea", "preliminary")),
    ("notebook/idea#s1", ("notebook:idea", "preliminary")),
    ("web:nasa", ("web:nasa", "preliminary")),
    ("web/nasa", ("web:nasa", "preliminary")),
    ("textbook/", ("unknown", "preliminary")),
    ("", ("unknown", "preliminary")),
    ("unknown_source", ("unknown", "preliminary")),
    ("unknown", ("unknown", "preliminary")),
    ("   ", ("unknown", "preliminary")),
    ("bogus:x", ("unknown", "preliminary")),
    ("paper/", ("unknown", "preliminary")),
])
def test_source_label_provenance_shapes(path, expected):
    assert _source_label(path) == expected


def test_prompt_exposes_bare_paper_key_and_marks_residue_unciteable():
    prompt = _build_prompt({"chunks": [
        {"file_path": "An2017", "content": "A measured storm response."},
        {"file_path": "", "content": "Unattributed material."},
    ]}, "Explain the storm response.")
    assert "(source key: An2017 | credibility: empirical)" in prompt
    assert "source key: unknown" not in prompt
    assert "Unattributed material." in prompt
    assert "no citeable source key" in prompt


def test_prompt_carries_one_bracketed_operator_source_rule():
    """#122: a textbook/notebook/web source is cited as [textbook:Key], and nothing says otherwise."""
    prompt = _build_prompt({"chunks": [
        {"file_path": "textbook:Griffiths#s3", "content": "Plasma frequency."},
        {"file_path": "Reames2023", "content": "SEP onset."},
    ]}, "Explain the plasma frequency.")
    assert "(source key: textbook:Griffiths | credibility: established)" in prompt
    operator_rules = re.findall(r"\[(?:textbook|notebook|web):[^\]\s]+\]", prompt)
    assert operator_rules == ["[textbook:Baumjohann2012]"]
    for text in (_SYNTH_SYSTEM, prompt):
        for phrase in _CONTRADICTING:
            assert phrase not in text, phrase


def test_system_prompt_cites_operator_sources_with_the_same_bracket_form():
    assert "[textbook:" in _SYNTH_SYSTEM


def test_preliminary_sources_have_lowest_source_tier():
    from papervault.knowledge.query.synth import SOURCE_TIER_RANK, source_tier

    assert source_tier({"file_path": "textbook:Schlickeiser2002", "content": "x"}) == "canon"
    assert source_tier({"file_path": "paper/Reames2023", "content": "x"}) == "fulltext"
    assert source_tier({"file_path": "notebook:idea-1", "content": "x"}) == "preliminary"
    assert source_tier({"file_path": "web:nasa", "content": "x"}) == "preliminary"
    assert source_tier({"file_path": "notebook/idea-1", "content": "x"}) == "preliminary"
    assert SOURCE_TIER_RANK["canon"] < SOURCE_TIER_RANK["fulltext"] < SOURCE_TIER_RANK["abstract_only"] < SOURCE_TIER_RANK["preliminary"]


def test_build_prompt_trims_tail_chunks_to_token_ceiling(monkeypatch, caplog):
    import logging
    from papervault.knowledge.query import synth

    limit = 220
    monkeypatch.setattr(synth, "_SYNTH_MAX_PROMPT_TOKENS", limit)
    data = {
        "chunks": [
            {"file_path": "paper/Keep1", "content": "Important first finding about solar wind."},
            {"file_path": "paper/Drop2", "content": " ".join(["overflow"] * 200)},
            {"file_path": "paper/Drop3", "content": " ".join(["tail"] * 200)},
        ],
    }
    with caplog.at_level(logging.WARNING, logger="ks.query.synth"):
        prompt = _build_prompt(data, "Summarize.")
    assert "Keep1" in prompt
    assert "Drop2" not in prompt and "Drop3" not in prompt
    assert synth._count_prompt_tokens(prompt) <= limit
    assert "trimmed" in caplog.text.lower()


def test_build_prompt_truncates_single_oversized_chunk_to_token_ceiling(monkeypatch, caplog):
    import logging
    from papervault.knowledge.query import synth

    limit = 220
    monkeypatch.setattr(synth, "_SYNTH_MAX_PROMPT_TOKENS", limit)
    data = {
        "chunks": [
            {"file_path": "paper/Giant2024", "content": " ".join(f"word{i}" for i in range(600))},
        ],
    }
    with caplog.at_level(logging.WARNING, logger="ks.query.synth"):
        prompt = _build_prompt(data, "Summarize.")
    assert "Giant2024" in prompt
    assert "[truncated]" in prompt
    assert synth._count_prompt_tokens(prompt) <= limit
    assert "truncated lead chunk" in caplog.text.lower()


def test_build_prompt_skips_tokenizer_below_utf8_byte_bound_and_trims_cjk(monkeypatch):
    from papervault.knowledge.query import synth

    calls = []
    orig_count = synth._count_prompt_tokens

    def spy_count(text: str) -> int:
        calls.append(len(text))
        return orig_count(text)

    monkeypatch.setattr(synth, "_count_prompt_tokens", spy_count)

    # Normal prompt well below UTF-8 byte ceiling must skip tokenization completely.
    monkeypatch.setattr(synth, "_SYNTH_MAX_PROMPT_TOKENS", 10_000)
    short_prompt = _build_prompt(
        {"chunks": [{"file_path": "paper/Short1", "content": "Solar wind turbulence " * 200}]},
        "Summarize.",
    )
    assert "Short1" in short_prompt
    assert calls == []

    # CJK prompt whose character count is <= max_tokens while its UTF-8 byte and actual
    # token counts exceed max_tokens MUST still trigger exact token trimming (a broken
    # char-count guard len(prompt) > max_tokens would silently skip tokenization!).
    cjk_data = {
        "chunks": [
            {"file_path": "paper/CjkKeep", "content": "磁重联观测。"},
            {"file_path": "paper/CjkDrop", "content": "日冕抛射耀斑磁重联湍流耗散激波加速" * 200},
        ],
    }
    monkeypatch.setattr(synth, "_SYNTH_MAX_PROMPT_TOKENS", 0)
    untrimmed = _build_prompt(cjk_data, "总结。")
    untrimmed_tokens = orig_count(untrimmed)
    cjk_limit = len(untrimmed) + 5
    assert len(untrimmed) <= cjk_limit < untrimmed_tokens <= len(untrimmed.encode("utf-8"))

    calls.clear()
    monkeypatch.setattr(synth, "_SYNTH_MAX_PROMPT_TOKENS", cjk_limit)
    cjk_prompt = _build_prompt(cjk_data, "总结。")
    assert calls, "CJK prompt over UTF-8 byte ceiling must invoke exact tokenizer"
    assert "CjkKeep" in cjk_prompt
    assert "CjkDrop" not in cjk_prompt
    assert orig_count(cjk_prompt) <= cjk_limit


@pytest.mark.asyncio
async def test_synth_answer_builds_prompt_off_event_loop_thread(monkeypatch):
    import threading
    from papervault.knowledge.query import synth

    loop_tid = threading.get_ident()
    build_tids: list[int] = []
    orig_build = synth._build_prompt_with_chunks

    def spy_build(*args, **kwargs):
        build_tids.append(threading.get_ident())
        return orig_build(*args, **kwargs)

    async def fake_mimo(prompt, **kwargs):
        return "Grounded answer [Keep1]."

    monkeypatch.setattr(synth, "_build_prompt_with_chunks", spy_build)
    monkeypatch.setattr(synth, "mimo_complete", fake_mimo)

    out = await synth.synth_answer(
        {"chunks": [{"file_path": "paper/Keep1", "content": "Observed solar wind proton heating."}]},
        "Explain heating.",
    )
    assert out == "Grounded answer [Keep1]."
    assert build_tids and build_tids[0] != loop_tid
