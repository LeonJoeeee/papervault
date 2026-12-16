"""Bounded internal retry around the S3 synth MiMo call (issue #70).

Retrieval already SUCCEEDED by the time synth runs, so a single TRANSIENT synth hiccup
(timeout / connection reset / 5xx / 429 / empty-200) must be retried a few times BEFORE the
honest SYNTH_FAILED fallback — not surfaced to the caller who then manually re-sends. A
DETERMINISTIC failure (400 validation / all-deployments-blocked 401/403) must FAIL FAST, and a
true full outage of transient errors must still exhaust the retries and then fall back.

Pure unit tests: mimo_complete is stubbed (no LightRAG / no DB / no real LLM), backoff is
zeroed, so they run instantly.
"""
import asyncio

import pytest

from papervault.knowledge.query import synth as synth_mod
from papervault.knowledge.query.synth import SYNTH_FAILED_PREFIX, _is_transient_synth_error, synth_answer
from papervault.knowledge.store.llm import StreamTruncated

# Minimal aquery_data subgraph — one paper chunk is enough for _build_prompt.
_DATA = {"chunks": [{"content": "SEP flux drops during Forbush decreases.", "file_path": "paper/X2023"}]}
_INTENT = "What does the retrieved material say about SEP observation noise models?"


class _FakeStatusError(Exception):
    """openai-style error carrying a status_code (what synth's _error_code classifier reads)."""

    def __init__(self, status_code: int):
        super().__init__(f"fake http {status_code}")
        self.status_code = status_code


@pytest.fixture(autouse=True)
def _instant_backoff(monkeypatch):
    """Zero the exponential backoff so retry tests don't actually sleep."""
    monkeypatch.setattr(synth_mod, "_SYNTH_BACKOFF_BASE", 0.0)
    monkeypatch.setattr(synth_mod, "_SYNTH_MAX_RETRIES", 2)  # → up to 3 attempts (pin the default)


def _install(monkeypatch, outcomes):
    """Stub mimo_complete to yield ``outcomes`` in order: a str is returned, an Exception is
    raised. Returns a mutable ``calls`` list recording how many attempts happened."""
    seq = iter(outcomes)
    calls: list[int] = []

    async def _fake(*args, **kwargs):
        calls.append(1)
        out = next(seq)
        if isinstance(out, Exception):
            raise out
        return out

    monkeypatch.setattr(synth_mod, "mimo_complete", _fake)
    return calls


# ---- transient: retried, then succeeds --------------------------------------

async def test_transient_5xx_retried_then_succeeds(monkeypatch):
    calls = _install(monkeypatch, [_FakeStatusError(503), "real synthesized answer [X2023]"])
    out = await synth_answer(_DATA, _INTENT)
    assert out == "real synthesized answer [X2023]"     # the successful retry's prose, not the fallback
    assert len(calls) == 2                                # failed once, succeeded on retry


async def test_transient_timeout_retried_then_succeeds(monkeypatch):
    calls = _install(monkeypatch, [asyncio.TimeoutError(), "recovered answer [X2023]"])
    out = await synth_answer(_DATA, _INTENT)
    assert out == "recovered answer [X2023]"
    assert len(calls) == 2


async def test_empty_200_retried_then_succeeds(monkeypatch):
    # S16: an empty/whitespace 200 is the "malformed response" transient class → retry it too.
    calls = _install(monkeypatch, ["   \n  ", "non-empty answer [X2023]"])
    out = await synth_answer(_DATA, _INTENT)
    assert out == "non-empty answer [X2023]"
    assert len(calls) == 2


# ---- deterministic: fail fast, NO retry -------------------------------------

async def test_deterministic_400_fails_fast(monkeypatch):
    calls = _install(monkeypatch, [_FakeStatusError(400), "should never be reached"])
    out = await synth_answer(_DATA, _INTENT)
    assert out.startswith(SYNTH_FAILED_PREFIX)           # honest fallback
    assert len(calls) == 1                                # NOT retried


async def test_all_deployments_blocked_403_fails_fast(monkeypatch):
    # KeyPool's terminal error when every deployment is 403-blocked — deterministic, fail fast.
    err = RuntimeError("All configured LLM keys failed after 2 rounds. Last error: PermissionDeniedError")
    calls = _install(monkeypatch, [err, "should never be reached"])
    out = await synth_answer(_DATA, _INTENT)
    assert out.startswith(SYNTH_FAILED_PREFIX)
    assert len(calls) == 1


# ---- true outage: transient errors exhaust retries, then fall back ----------

async def test_transient_exhausts_retries_then_falls_back(monkeypatch):
    calls = _install(monkeypatch, [_FakeStatusError(503)] * 3)  # every attempt fails transiently
    out = await synth_answer(_DATA, _INTENT)
    assert out.startswith(SYNTH_FAILED_PREFIX)           # terminal graceful degradation unchanged
    assert len(calls) == 3                                # MAX_RETRIES(2) + 1 = 3 attempts, then give up


async def test_empty_200_exhausts_retries_then_falls_back(monkeypatch):
    calls = _install(monkeypatch, ["", "  ", "\n"])
    out = await synth_answer(_DATA, _INTENT)
    assert out.startswith(SYNTH_FAILED_PREFIX)
    assert len(calls) == 3


# ---- transient: a stream cut before its finish_reason (issue #100) ---------------

def test_stream_truncated_is_classified_transient():
    # No HTTP status, not an APIConnectionError — it must be recognised by type, or a cut
    # synthesis stream would fall back immediately instead of using the bounded retry.
    assert _is_transient_synth_error(StreamTruncated("stream ended without a finish_reason")) is True


async def test_stream_truncated_retried_then_succeeds(monkeypatch):
    calls = _install(monkeypatch, [StreamTruncated("stream ended without a finish_reason"),
                                   "answer after the cut [X2023]"])
    out = await synth_answer(_DATA, _INTENT)
    assert out == "answer after the cut [X2023]"
    assert len(calls) == 2


async def test_midstream_transport_error_reaches_synth_as_transient(monkeypatch):
    """End to end: the wrapper turns a mid-stream httpx failure into StreamTruncated (cause
    chained); synth must retry it like a connection reset, not fall back at once."""
    import httpx
    cause = httpx.RemoteProtocolError("peer closed connection without sending complete message body")
    err = StreamTruncated("stream broke after 3 content pieces: RemoteProtocolError")
    err.__cause__ = cause
    calls = _install(monkeypatch, [err, "answer after the reset [X2023]"])
    out = await synth_answer(_DATA, _INTENT)
    assert out == "answer after the reset [X2023]"
    assert len(calls) == 2


# ---- #352: omit synth max_tokens unless KS_SYNTH_MAX_TOKENS is explicitly set ----

def test_synth_max_tokens_env_default_is_none_and_parses_explicit(tmp_path):
    import json
    import os
    import subprocess
    import sys

    assert synth_mod._SYNTH_MAX_TOKENS is None
    env = {k: v for k, v in os.environ.items() if k != "KS_SYNTH_MAX_TOKENS"}
    env["PYTHON_DOTENV_DISABLED"] = "1"
    for unset_val in (None, "", "   "):
        run_env = dict(env)
        if unset_val is not None:
            run_env["KS_SYNTH_MAX_TOKENS"] = unset_val
        out = subprocess.run(
            [sys.executable, "-c", "import json, papervault.knowledge.query.synth as s; print(json.dumps(s._SYNTH_MAX_TOKENS))"],
            cwd=tmp_path,
            env=run_env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert json.loads(out.stdout.strip().splitlines()[-1]) is None

    explicit = subprocess.run(
        [sys.executable, "-c", "import json, papervault.knowledge.query.synth as s; print(json.dumps(s._SYNTH_MAX_TOKENS))"],
        cwd=tmp_path,
        env={**env, "KS_SYNTH_MAX_TOKENS": "12000"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(explicit.stdout.strip().splitlines()[-1]) == 12000


async def test_synth_answer_omits_max_tokens_by_default_and_forwards_when_set(monkeypatch):
    seen_kwargs: list[dict] = []

    async def _capture(*args, **kwargs):
        seen_kwargs.append(dict(kwargs))
        return "synthesized answer [X2023]"

    monkeypatch.setattr(synth_mod, "mimo_complete", _capture)
    monkeypatch.delenv("PAPERVAULT_LLM_SYNTH", raising=False)

    monkeypatch.setattr(synth_mod, "_SYNTH_MAX_TOKENS", None)
    assert await synth_answer(_DATA, _INTENT) == "synthesized answer [X2023]"
    assert "max_tokens" not in seen_kwargs[-1]
    assert seen_kwargs[-1]["model"] == "gpt-6.3-astra@xhigh,relay-gpt-6.3-astra@xhigh"

    monkeypatch.setattr(synth_mod, "_SYNTH_MAX_TOKENS", 12000)
    assert await synth_answer(_DATA, _INTENT) == "synthesized answer [X2023]"
    assert seen_kwargs[-1]["max_tokens"] == 12000
    assert seen_kwargs[-1]["retries"] == 0


async def test_quota_429_is_not_retried_by_synth(monkeypatch):
    class _Quota429(Exception):
        status_code = 429

    err = _Quota429("Weekly usage limit reached")
    assert _is_transient_synth_error(err) is False
    calls = _install(monkeypatch, [err, "should never be reached"])
    out = await synth_answer(_DATA, _INTENT)
    assert out.startswith(SYNTH_FAILED_PREFIX)
    assert len(calls) == 1


async def test_direct_mode_single_key_transient_503_retries_and_403_fails_fast(tmp_path, monkeypatch):
    """In direct mode (USE_GATEWAY=False) with a single key, retries=0 stops KeyPool rounds at 1,
    so synth_answer's outer retry loop must unwrap KeyPool's RuntimeError.__cause__ and retry
    transient 503s while still failing fast on deterministic 403s."""
    import json
    from papervault import config
    from papervault.knowledge.store import llm as llm_mod

    monkeypatch.setattr(config, "USE_GATEWAY", False)
    monkeypatch.setattr(llm_mod, "_BASE_BACKOFF", 0.0)
    monkeypatch.setattr(llm_mod, "_STREAM", False)

    # 1. Transient 503 on single direct key -> retries cleanly and recovers on attempt 2.
    f1 = tmp_path / "keys_503.json"
    f1.write_text(json.dumps([{"model": "openai/test-model", "api_key": "k1", "base_url": "https://x/v1"}]))
    pool1 = llm_mod.KeyPool(f1)
    monkeypatch.setattr(llm_mod, "_pool", pool1)
    monkeypatch.setattr(synth_mod, "mimo_complete", llm_mod.mimo_complete)

    attempts_503 = 0

    async def _create_503(client, model, messages, kw):
        nonlocal attempts_503
        attempts_503 += 1
        if attempts_503 == 1:
            raise _FakeStatusError(503)
        return type("R", (), {"choices": [type("C", (), {"message": type("M", (), {"content": "recovered [X2023]"})(), "finish_reason": "stop"})()]})()

    monkeypatch.setattr(llm_mod, "_create_completion", _create_503)
    out = await synth_answer(_DATA, _INTENT)
    assert out == "recovered [X2023]"
    assert attempts_503 == 2

    # 2. Permanent 403 on single direct key -> fails fast in 1 attempt (not retried).
    f2 = tmp_path / "keys_403.json"
    f2.write_text(json.dumps([{"model": "openai/test-model", "api_key": "k2", "base_url": "https://x/v1"}]))
    pool2 = llm_mod.KeyPool(f2)
    monkeypatch.setattr(llm_mod, "_pool", pool2)
    attempts_403 = 0

    async def _create_403(client, model, messages, kw):
        nonlocal attempts_403
        attempts_403 += 1
        raise _FakeStatusError(403)

    monkeypatch.setattr(llm_mod, "_create_completion", _create_403)
    out2 = await synth_answer(_DATA, _INTENT)
    assert out2.startswith(SYNTH_FAILED_PREFIX)
    assert attempts_403 == 1
