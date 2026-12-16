"""Unit tests for the central hot-reloaded MiMo key pool (store/llm.py).

Contract: research/docs/llm-key-pool.md ("给 KS 的实现契约"). Covers the 7 requirements:
  * active-only selection (skip ``disabled`` + keyless groups)               [req 1]
  * mtime hot-reload (edit the temp file → next call re-reads)               [req 1]
  * per-request random.shuffle failover, NO cross-request state              [req 2]
  * 429/timeout/5xx = transient (fail over, nothing written)                 [req 3]
  * 401/403 = permanent → file-locked + atomic ``disabled`` write, pl schema [req 3]
  * mimo_complete signature unchanged + valid_endpoint_count = active count  [req 4]
  * env fallback when the file is missing                                    [req 6]

ALL HTTP is mocked — no network, and we ALWAYS point LLM_KEYS_FILE at a tmp_path file via
monkeypatch, never the real research/llm_keys.json (which the suite must not corrupt).
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path

import httpx
import openai
import pytest

import papervault.knowledge.store.llm as llm_mod
from papervault import config
from papervault.knowledge.store.llm import KeyPool, _sdk_model, mimo_complete


# ---- helpers ----------------------------------------------------------------

def _group(key: str, base: str = "https://sgp.example/v1", model: str = "openai/test-model",
           disabled: dict | None = None) -> dict:
    g = {"model": model, "api_key": key, "base_url": base}
    if disabled is not None:
        g["disabled"] = disabled
    return g


def _write(path: Path, groups: list[dict]) -> None:
    path.write_text(json.dumps(groups, indent=2, ensure_ascii=False) + "\n")


class _FakeResp:
    def __init__(self, text: str):
        self.choices = [type("C", (), {"message": type("M", (), {"content": text})()})()]


class _FakeError(Exception):
    """openai-style error carrying a status_code (what _error_code reads)."""
    def __init__(self, status_code: int):
        super().__init__(f"fake http {status_code}")
        self.status_code = status_code


@pytest.fixture(autouse=True)
def _stream_on(monkeypatch):
    """Pin the documented default (streaming ON) regardless of the developer's / deployment's
    .env, so the streaming tests exercise the streaming branch; the kill-switch test overrides.
    Also zero the gateway-path retry backoff so no test sleeps (retry COUNTS stay at their
    defaults; the #102 tests pin what they assert)."""
    llm_mod.clear_fallback_cooldowns()
    monkeypatch.delenv("PAPERVAULT_LLM_FALLBACK_COOLDOWN_S", raising=False)
    monkeypatch.setattr(llm_mod, "_STREAM", True)
    monkeypatch.setattr(llm_mod, "_GW_TRANSIENT_BACKOFF_CAP", 0.0)
    yield
    llm_mod.clear_fallback_cooldowns()


def _pin_order(monkeypatch):
    """Make random.shuffle a no-op so the pool tries groups in file order — lets the disable
    tests deterministically exercise a specific (bad-then-good) order. (The genuine per-request
    randomness is covered separately by test_shuffle_is_per_request_no_cross_state.)"""
    monkeypatch.setattr(llm_mod.random, "shuffle", lambda seq: None)


def _install_fake_client(monkeypatch, behavior):
    """Replace store.llm.AsyncOpenAI with a fake whose chat.completions.create dispatches by
    api_key via ``behavior(api_key) -> str | Exception``. Records the call order in ``calls``."""
    calls: list[str] = []

    class _Completions:
        def __init__(self, key):
            self._key = key

        async def create(self, *, model, messages, **kw):
            calls.append(self._key)
            out = behavior(self._key)
            if isinstance(out, Exception):
                raise out
            if kw.get("stream"):
                # Mirror the real SDK: stream=True hands back an async iterator of chunks
                # (the pool streams by default since issue #100 and joins the deltas).
                async def _gen():
                    yield _chunk(content=out, finish="stop")
                return _gen()
            return _FakeResp(out)

    class _Chat:
        def __init__(self, key):
            self.completions = _Completions(key)

    class _FakeAsyncOpenAI:
        def __init__(self, *, api_key, base_url, timeout=None, max_retries=None):
            self.chat = _Chat(api_key)

    monkeypatch.setattr(llm_mod, "AsyncOpenAI", _FakeAsyncOpenAI)
    return calls


# ---- req 4 / req 6: model-prefix mapping + signature ------------------------

def test_sdk_model_strips_litellm_prefix(monkeypatch):
    assert _sdk_model("openai/test-model") == "test-model"
    assert _sdk_model("test-model") == "test-model"
    # _sdk_model(None) falls back to the module default; pin it, don't hardcode a provider model.
    monkeypatch.setattr(llm_mod, "_DEFAULT_MODEL", "default-model")
    assert _sdk_model(None) == "default-model"


# ---- req 1: active-only selection -------------------------------------------

def test_active_skips_disabled_and_keyless(tmp_path):
    f = tmp_path / "keys.json"
    _write(f, [
        _group("k-ok-1"),
        _group("k-dead", disabled={"at": "x", "code": 401, "reason": "r"}),
        {"model": "openai/test-model", "base_url": "b"},  # no api_key
        _group("k-ok-2"),
    ])
    pool = KeyPool(f)
    keys = {g["api_key"] for g in pool.active_groups}
    assert keys == {"k-ok-1", "k-ok-2"}
    assert len(pool.active_groups) == 2


# ---- req 1: mtime hot-reload ------------------------------------------------

def test_hot_reload_on_mtime_change(tmp_path):
    f = tmp_path / "keys.json"
    _write(f, [_group("k1")])
    pool = KeyPool(f)
    assert {g["api_key"] for g in pool.active_groups} == {"k1"}

    # rewrite with a newer mtime; next access must re-read
    _write(f, [_group("k1"), _group("k2")])
    os.utime(f, (time.time() + 10, time.time() + 10))
    assert {g["api_key"] for g in pool.active_groups} == {"k1", "k2"}


# ---- req 6: env fallback when file missing ----------------------------------

def test_env_fallback_when_file_missing(tmp_path, monkeypatch):
    missing = tmp_path / "nope.json"
    # NEW contract: a SINGLE-endpoint env fallback built from config.LLM_API_KEY (+ base_url),
    # used ONLY when the key-pool file is missing. config is import-frozen, so patch the config
    # attribute directly — _env_fallback_groups reads config.LLM_API_KEY live.
    monkeypatch.setattr(config, "LLM_API_KEY", "tp-envkey1")
    monkeypatch.setattr(config, "LLM_BASE_URL", "https://sgp.example/v1")
    pool = KeyPool(missing)
    keys = {g["api_key"] for g in pool.active_groups}
    assert keys == {"tp-envkey1"}


def test_key_pool_gateway_mode_skips_missing_key_file_error_log(tmp_path, monkeypatch, caplog):
    """In gateway mode (USE_GATEWAY=True), constructing KeyPool must not eagerly
    read a missing llm_keys.json or emit a spurious ERROR log; disabling gateway
    mode later still lazily reloads on demand."""
    missing = tmp_path / "absent_keys.json"
    monkeypatch.setattr(config, "USE_GATEWAY", True)
    monkeypatch.setattr(config, "LLM_API_KEY", "")
    with caplog.at_level("ERROR", logger="papervault.knowledge.store.llm"):
        pool = KeyPool(missing)
    assert not [r for r in caplog.records if "missing" in r.getMessage()]

    # Switching back to direct mode still lazily loads env fallback on access.
    monkeypatch.setattr(config, "USE_GATEWAY", False)
    monkeypatch.setattr(config, "LLM_API_KEY", "tp-lazy")
    monkeypatch.setattr(config, "LLM_BASE_URL", "https://sgp.example/v1")
    assert {g["api_key"] for g in pool.active_groups} == {"tp-lazy"}


# ---- req 2: success returns first good; per-request shuffle, stateless ------

async def test_complete_returns_first_success(tmp_path, monkeypatch):
    f = tmp_path / "keys.json"
    _write(f, [_group("kA"), _group("kB"), _group("kC")])
    _install_fake_client(monkeypatch, lambda key: f"hello from {key}")
    pool = KeyPool(f)
    out = await pool.complete("ping")
    assert out.startswith("hello from k")


async def test_shuffle_is_per_request_no_cross_state(tmp_path, monkeypatch):
    """Over many calls every active key should get picked first at least once → proves
    per-request random.shuffle and that there is no fixed sequential counter."""
    f = tmp_path / "keys.json"
    _write(f, [_group("k1"), _group("k2"), _group("k3"), _group("k4")])
    calls = _install_fake_client(monkeypatch, lambda key: "ok")
    pool = KeyPool(f)
    firsts = set()
    for _ in range(60):
        calls.clear()
        await pool.complete("ping")
        firsts.add(calls[0])  # first endpoint tried this request
    assert firsts == {"k1", "k2", "k3", "k4"}


# ---- req 3: transient failover (429/timeout/5xx) — nothing written ----------

async def test_transient_429_fails_over_and_does_not_disable(tmp_path, monkeypatch):
    f = tmp_path / "keys.json"
    _write(f, [_group("bad429"), _group("good")])

    def behavior(key):
        return _FakeError(429) if key == "bad429" else "ok"

    _install_fake_client(monkeypatch, behavior)
    pool = KeyPool(f)
    out = await pool.complete("ping")
    assert out == "ok"
    # file must be UNCHANGED — no disabled written for a transient code
    data = json.loads(f.read_text())
    assert all("disabled" not in g for g in data)


async def test_all_transient_raises_after_max_rounds(tmp_path, monkeypatch):
    f = tmp_path / "keys.json"
    _write(f, [_group("a"), _group("b")])
    _install_fake_client(monkeypatch, lambda key: _FakeError(500))
    # speed up: no real backoff sleeps
    monkeypatch.setattr(llm_mod, "_BASE_BACKOFF", 0.0)
    pool = KeyPool(f)
    with pytest.raises(RuntimeError, match="All configured LLM keys failed"):
        await pool.complete("ping")
    data = json.loads(f.read_text())
    assert all("disabled" not in g for g in data)  # 500 is transient → never disabled


# ---- req 3: permanent 401/403 → atomic+locked disabled write (pl schema) ----

async def test_401_auto_disables_with_pl_schema(tmp_path, monkeypatch):
    f = tmp_path / "keys.json"
    _write(f, [_group("dead401"), _group("good")])

    def behavior(key):
        return _FakeError(401) if key == "dead401" else "ok"

    _pin_order(monkeypatch)
    _install_fake_client(monkeypatch, behavior)
    pool = KeyPool(f)
    out = await pool.complete("ping")
    assert out == "ok"

    data = json.loads(f.read_text())
    by_key = {g["api_key"]: g for g in data}
    assert "disabled" not in by_key["good"]
    dis = by_key["dead401"]["disabled"]
    # EXACT pl schema: keys {at, code, reason}; ISO-Z timestamp; numeric code.
    assert set(dis.keys()) == {"at", "code", "reason"}
    assert dis["code"] == 401
    assert isinstance(dis["reason"], str) and dis["reason"]
    assert dis["at"].endswith("Z") and "T" in dis["at"]


async def test_403_also_disables(tmp_path, monkeypatch):
    f = tmp_path / "keys.json"
    _write(f, [_group("dead403"), _group("good")])
    _pin_order(monkeypatch)
    _install_fake_client(monkeypatch,
                         lambda key: _FakeError(403) if key == "dead403" else "ok")
    pool = KeyPool(f)
    await pool.complete("ping")
    by_key = {g["api_key"]: g for g in json.loads(f.read_text())}
    assert by_key["dead403"]["disabled"]["code"] == 403


async def test_disable_uses_pl_lock_filename(tmp_path, monkeypatch):
    """The lock file MUST be ``<keyfile>.lock`` (same name pl uses) so concurrent writes from
    both processes are mutually safe. We assert FileLock is constructed with that exact path."""
    f = tmp_path / "keys.json"
    _write(f, [_group("dead401"), _group("good")])
    _pin_order(monkeypatch)
    _install_fake_client(monkeypatch,
                         lambda key: _FakeError(401) if key == "dead401" else "ok")

    seen_lock_paths: list[str] = []
    import filelock
    real_filelock = filelock.FileLock

    def _spy_filelock(path, *a, **kw):
        seen_lock_paths.append(path)
        return real_filelock(path, *a, **kw)

    monkeypatch.setattr(filelock, "FileLock", _spy_filelock)
    pool = KeyPool(f)
    await pool.complete("ping")
    assert seen_lock_paths == [str(f) + ".lock"]


async def test_disable_is_atomic_no_partial_file(tmp_path, monkeypatch):
    """Atomic write = temp→os.replace; after the disable the file is still valid JSON with all
    original groups intact (only a `disabled` block appended to the dead one)."""
    f = tmp_path / "keys.json"
    _write(f, [_group("dead401", base="https://a/v1"),
               _group("good", base="https://b/v1", model="openai/test-model")])
    _pin_order(monkeypatch)
    _install_fake_client(monkeypatch,
                         lambda key: _FakeError(401) if key == "dead401" else "ok")
    pool = KeyPool(f)
    await pool.complete("ping")

    data = json.loads(f.read_text())          # parses → not corrupted
    assert len(data) == 2                      # both groups still present
    by_key = {g["api_key"]: g for g in data}
    # untouched fields preserved
    assert by_key["dead401"]["base_url"] == "https://a/v1"
    assert by_key["dead401"]["model"] == "openai/test-model"
    assert not (tmp_path / "keys.json.tmp").exists()   # temp cleaned up by os.replace


async def test_disable_then_hot_reload_drops_key(tmp_path, monkeypatch):
    """After a 401 disable, the SAME pool's next call must skip the now-disabled key
    (the disable bumps mtime/forces a re-read)."""
    f = tmp_path / "keys.json"
    _write(f, [_group("dead401"), _group("good")])
    _pin_order(monkeypatch)
    _install_fake_client(monkeypatch,
                         lambda key: _FakeError(401) if key == "dead401" else "ok")
    pool = KeyPool(f)
    await pool.complete("ping")                 # triggers the disable
    keys = {g["api_key"] for g in pool.active_groups}
    assert keys == {"good"}                      # dead401 gone after re-read


# ---- req 4: public mimo_complete signature + delegation ---------------------

async def test_mimo_complete_delegates_to_pool(tmp_path, monkeypatch):
    f = tmp_path / "keys.json"
    _write(f, [_group("kX")])
    monkeypatch.setenv("LLM_KEYS_FILE", str(f))
    monkeypatch.setattr(llm_mod, "_KEYS_FILE", f)
    monkeypatch.setattr(llm_mod, "_pool", None)   # fresh singleton for this temp file
    _install_fake_client(monkeypatch, lambda key: "delegated-ok")
    out = await mimo_complete("ping", system_prompt="sys", history_messages=[], temperature=0.1)
    assert out == "delegated-ok"


def test_active_endpoint_count_and_pool_model(tmp_path, monkeypatch):
    f = tmp_path / "keys.json"
    _write(f, [_group("k1"), _group("k2"),
               _group("kdead", disabled={"at": "x", "code": 401, "reason": "r"})])
    monkeypatch.setattr(llm_mod, "_KEYS_FILE", f)
    monkeypatch.setattr(llm_mod, "_pool", None)
    assert llm_mod.active_endpoint_count() == 2
    assert llm_mod.pool_model() == "test-model"   # litellm prefix stripped


# ---- streaming (issue #100): long generations must not die at the relay's 120 s idle cut ----
#
# The relay behind the gateway closes any request that sends no bytes for ~120 s. A streamed
# completion keeps bytes flowing, so the pool streams by default and joins the deltas back into
# the str the LightRAG contract expects. ALL HTTP is faked — the fake `create` returns an async
# iterator of chunk objects when called with stream=True.

def _chunk(content=None, reasoning=None, finish=None, usage=None, index=0):
    """A minimal chat-completion CHUNK: `.choices[0].delta.content` (+ optional
    `reasoning_content`), `.choices[0].finish_reason`, `.choices[0].index` (the real API's
    choice index, non-zero only with n>1) and `.usage` (None except on the trailing usage-only
    chunk, which carries EMPTY choices like the real API)."""
    if usage is not None:
        return type("Chunk", (), {"choices": [], "usage": type("U", (), usage)()})()
    delta = type("Delta", (), {"content": content, "reasoning_content": reasoning})()
    choice = type("Choice", (), {"delta": delta, "finish_reason": finish, "index": index})()
    return type("Chunk", (), {"choices": [choice], "usage": None})()


def _install_fake_stream_client(monkeypatch, behavior):
    """Like _install_fake_client, but `behavior(api_key)` returns either a plain str (served for
    a NON-stream create) or a list of chunk objects / exceptions (served, in order, from an async
    iterator for a stream=True create; an Exception element is raised mid-stream). Records every
    create() kwargs dict in ``created``."""
    created: list[dict] = []

    class _Completions:
        def __init__(self, key):
            self._key = key

        async def create(self, *, model, messages, **kw):
            created.append(dict(model=model, **kw))
            out = behavior(self._key)
            if isinstance(out, Exception):
                raise out
            if not kw.get("stream"):
                return _FakeResp(out if isinstance(out, str) else "".join(
                    c.choices[0].delta.content or "" for c in out if c.choices))

            async def _gen():
                for item in out:
                    if isinstance(item, Exception):
                        raise item
                    yield item
            return _gen()

    class _Chat:
        def __init__(self, key):
            self.completions = _Completions(key)

    class _FakeAsyncOpenAI:
        def __init__(self, *, api_key, base_url, timeout=None, max_retries=None):
            self.chat = _Chat(api_key)

    monkeypatch.setattr(llm_mod, "AsyncOpenAI", _FakeAsyncOpenAI)
    return created


def _gateway_mode(monkeypatch):
    monkeypatch.setattr(config, "USE_GATEWAY", True)
    monkeypatch.setattr(config, "GATEWAY_URL", "http://gw.example/v1")
    monkeypatch.setattr(config, "GATEWAY_KEY", "gw-key")


_HELLO_STREAM = [
    _chunk(reasoning="let me think"),          # reasoning delta: NOT part of the answer
    _chunk(content="Hel"),
    _chunk(content=None),                      # keep-alive / role-only delta
    _chunk(content="lo", finish="stop"),
    _chunk(usage={"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}),
]


async def test_gateway_path_streams_and_joins_content_deltas(tmp_path, monkeypatch):
    _gateway_mode(monkeypatch)
    created = _install_fake_stream_client(monkeypatch, lambda key: list(_HELLO_STREAM))
    pool = KeyPool(tmp_path / "unused.json")
    out = await pool.complete("ping")
    assert out == "Hello"
    assert len(created) == 1
    assert created[0]["stream"] is True
    assert created[0]["stream_options"] == {"include_usage": True}


async def test_gateway_stream_usage_chunk_reaches_llmtok(tmp_path, monkeypatch, caplog):
    _gateway_mode(monkeypatch)
    _install_fake_stream_client(monkeypatch, lambda key: list(_HELLO_STREAM))
    pool = KeyPool(tmp_path / "unused.json")
    with caplog.at_level("INFO", logger="papervault.knowledge.store.llm"):
        await pool.complete("ping")
    tok = [r.getMessage() for r in caplog.records if r.getMessage().startswith("LLMTOK ")]
    assert len(tok) == 1
    assert "ptok=10 ctok=2 ttok=12" in tok[0]


async def test_stream_kill_switch_falls_back_to_plain_completion(tmp_path, monkeypatch):
    _gateway_mode(monkeypatch)
    monkeypatch.setattr(llm_mod, "_STREAM", False)
    created = _install_fake_stream_client(monkeypatch, lambda key: "plain-ok")
    pool = KeyPool(tmp_path / "unused.json")
    assert await pool.complete("ping") == "plain-ok"
    assert "stream" not in created[0] and "stream_options" not in created[0]


async def test_caller_stream_kwarg_never_leaks_a_stream_object(tmp_path, monkeypatch):
    """The contract returns str. A caller-supplied stream=False must not switch the wrapper
    back to the 120 s-vulnerable plain call, and stream=True must not hand back an iterator."""
    _gateway_mode(monkeypatch)
    created = _install_fake_stream_client(monkeypatch, lambda key: list(_HELLO_STREAM))
    pool = KeyPool(tmp_path / "unused.json")
    assert await pool.complete("ping", stream=False) == "Hello"
    assert await pool.complete("ping", stream=True) == "Hello"
    assert all(c["stream"] is True for c in created)


_MIDSTREAM_ERRORS = [
    # What openai's AsyncStream actually raises while ITERATING (it reads response.aiter_bytes()
    # directly; only request setup is normalised to APIConnectionError/APITimeoutError):
    httpx.RemoteProtocolError("peer closed connection without sending complete message body"),
    httpx.ReadTimeout("timed out"),
    openai.APIError("upstream error event", httpx.Request("POST", "http://gw.example/v1/chat/completions"), body=None),
]


@pytest.mark.parametrize("err", _MIDSTREAM_ERRORS, ids=lambda e: type(e).__name__)
async def test_gateway_midstream_failure_becomes_stream_truncated(tmp_path, monkeypatch, caplog, err):
    """A failure while iterating the stream is normalised to StreamTruncated (cause chained) so
    every caller's classifier sees ONE transient type instead of status-less httpx/APIError
    instances; the gateway path still logs the attempt-fail before re-raising."""
    _gateway_mode(monkeypatch)
    _install_fake_stream_client(monkeypatch, lambda key: [_chunk(content="par"), err])
    pool = KeyPool(tmp_path / "unused.json")
    with caplog.at_level("WARNING", logger="papervault.knowledge.store.llm"):
        with pytest.raises(llm_mod.StreamTruncated) as ei:
            await pool.complete("ping")
    assert ei.value.__cause__ is err
    assert any("attempt-fail" in r.getMessage() and "err=StreamTruncated" in r.getMessage()
               for r in caplog.records)


async def test_request_time_error_is_not_wrapped(tmp_path, monkeypatch, caplog):
    """An error raised by create() itself (before any chunk) keeps its type and status — the
    401/403 auto-disable and the 429/5xx routing depend on it."""
    _gateway_mode(monkeypatch)
    _install_fake_stream_client(monkeypatch, lambda key: _FakeError(429))
    pool = KeyPool(tmp_path / "unused.json")
    with caplog.at_level("WARNING", logger="papervault.knowledge.store.llm"):
        with pytest.raises(_FakeError):
            await pool.complete("ping")
    assert any("code=429" in r.getMessage() for r in caplog.records)


async def test_direct_pool_streams_and_fails_over_on_midstream_error(tmp_path, monkeypatch):
    """The direct KeyPool path streams too, and a stream that dies mid-way is a TRANSIENT
    failure: fail over to the next key, write nothing."""
    monkeypatch.setattr(config, "USE_GATEWAY", False)
    f = tmp_path / "keys.json"
    _write(f, [_group("dies"), _group("good")])
    _pin_order(monkeypatch)

    def behavior(key):
        return ([_chunk(content="par"), httpx.RemoteProtocolError("peer closed connection")]
                if key == "dies" else list(_HELLO_STREAM))

    created = _install_fake_stream_client(monkeypatch, behavior)
    pool = KeyPool(f)
    assert await pool.complete("ping") == "Hello"
    assert [c["stream"] for c in created] == [True, True]
    assert all("disabled" not in g for g in json.loads(f.read_text()))


async def test_stream_cut_before_finish_is_an_error_not_an_empty_answer(tmp_path, monkeypatch, caplog):
    """A stream that ends WITHOUT any finish_reason was truncated upstream (the relay's cut, a
    dropped connection). Returning "" would be a silent success that the callers' retry /
    fail-over can never see — it must raise like any other failed attempt."""
    _gateway_mode(monkeypatch)
    _install_fake_stream_client(monkeypatch, lambda key: [_chunk(reasoning="hmm"), _chunk(content="par")])
    pool = KeyPool(tmp_path / "unused.json")
    with caplog.at_level("WARNING", logger="papervault.knowledge.store.llm"):
        with pytest.raises(llm_mod.StreamTruncated):
            await pool.complete("ping")
    assert any("attempt-fail" in r.getMessage() for r in caplog.records)


async def test_stream_that_finishes_with_empty_content_raises_stream_truncated(tmp_path, monkeypatch):
    """finish_reason present + empty content (e.g. after thinking) raises StreamTruncated so
    callers fail over / retry instead of returning '' and poisoning caches."""
    _gateway_mode(monkeypatch)
    monkeypatch.setattr(llm_mod, "_GW_TRANSIENT_RETRIES", 0)
    _install_fake_stream_client(monkeypatch, lambda key: [_chunk(reasoning="hmm"), _chunk(content=None, finish="stop")])
    pool = KeyPool(tmp_path / "unused.json")
    with pytest.raises(llm_mod.StreamTruncated, match="empty content"):
        await pool.complete("ping")


async def test_stream_collects_only_choice_index_0_when_n_gt_1(tmp_path, monkeypatch):
    """The plain path returns choices[0] only; with n>1 a stream interleaves the alternatives'
    chunks, so the join must keep index 0 and drop the rest instead of concatenating them."""
    _gateway_mode(monkeypatch)
    _install_fake_stream_client(monkeypatch, lambda key: [
        _chunk(content="A1", index=0), _chunk(content="B1", index=1),
        _chunk(content="A2", index=0, finish="stop"), _chunk(content="B2", index=1, finish="stop"),
        _chunk(usage={"prompt_tokens": 1, "completion_tokens": 4, "total_tokens": 5}),
    ])
    pool = KeyPool(tmp_path / "unused.json")
    assert await pool.complete("ping", n=2) == "A1A2"


async def test_extra_body_cannot_override_transport_parameters(tmp_path, monkeypatch):
    """Provider extensions are discarded, preserving streaming and the caller's input dict."""
    _gateway_mode(monkeypatch)
    created = _install_fake_stream_client(monkeypatch, lambda key: list(_HELLO_STREAM))
    pool = KeyPool(tmp_path / "unused.json")
    body = {"stream": False, "stream_options": {"include_usage": False}, "keep": 1}
    assert await pool.complete("ping", extra_body=body) == "Hello"
    assert "extra_body" not in created[0]
    assert created[0]["stream"] is True and created[0]["stream_options"] == {"include_usage": True}
    assert body == {"stream": False, "stream_options": {"include_usage": False}, "keep": 1}


async def test_error_after_finish_reason_keeps_the_complete_answer(tmp_path, monkeypatch, caplog):
    """The collector keeps reading after the finish chunk to pick up the usage chunk. A failure
    in THAT tail (between the terminal answer chunk and usage/[DONE]) must not discard an answer
    that is already complete — it returns the answer with usage unavailable and logs it."""
    _gateway_mode(monkeypatch)
    _install_fake_stream_client(monkeypatch, lambda key: [
        _chunk(content="Hel"), _chunk(content="lo", finish="stop"),
        httpx.RemoteProtocolError("peer closed connection before the usage chunk"),
    ])
    pool = KeyPool(tmp_path / "unused.json")
    with caplog.at_level("INFO", logger="papervault.knowledge.store.llm"):
        assert await pool.complete("ping") == "Hello"
    tok = [r.getMessage() for r in caplog.records if r.getMessage().startswith("LLMTOK ")]
    assert len(tok) == 1 and "ptok=? ctok=? ttok=?" in tok[0]
    assert any("after finish_reason" in r.getMessage() for r in caplog.records)


# ---- issue #102: bounded retry of TRANSIENT gateway failures on the gateway path -------------
#
# One bad minute of the relay (a stream cut before its first byte, a 5xx, a streamed error event)
# must not fail a whole document: the gateway path retries transient failures a bounded number of
# times with backoff, inside a wall-clock budget, and never retries deterministic 4xx.

@pytest.fixture
def _instant_gateway_backoff(monkeypatch):
    monkeypatch.setattr(llm_mod, "_GW_TRANSIENT_RETRIES", 2)        # -> up to 3 attempts
    monkeypatch.setattr(llm_mod, "_GW_TRANSIENT_BACKOFF_CAP", 0.0)  # no real sleeps
    monkeypatch.setattr(llm_mod, "_GW_RETRY_BUDGET_S", 600.0)


def _install_sequenced_stream_client(monkeypatch, outcomes):
    """Like _install_fake_stream_client but consumes ``outcomes`` IN ORDER, one per create():
    each is a str (plain answer), a list of chunks / exceptions (a stream), or an Exception raised
    by create() itself. Returns the list of create() kwargs (one per attempt)."""
    seq = iter(outcomes)
    return _install_fake_stream_client(monkeypatch, lambda key: next(seq))


async def test_gateway_retries_stream_truncated_then_succeeds(tmp_path, monkeypatch, caplog, _instant_gateway_backoff):
    _gateway_mode(monkeypatch)
    created = _install_sequenced_stream_client(monkeypatch, [
        [_chunk(content="par"), httpx.RemoteProtocolError("peer closed")],   # attempt 1: cut
        list(_HELLO_STREAM),                                                 # attempt 2: fine
    ])
    pool = KeyPool(tmp_path / "unused.json")
    with caplog.at_level("WARNING", logger="papervault.knowledge.store.llm"):
        assert await pool.complete("ping", model="gpt-6.3-astra@xhigh") == "Hello"
    assert len(created) == 2
    assert any("transient" in r.getMessage() and "retrying" in r.getMessage() for r in caplog.records)


async def test_gateway_retries_5xx_then_succeeds(tmp_path, monkeypatch, _instant_gateway_backoff):
    _gateway_mode(monkeypatch)
    created = _install_sequenced_stream_client(monkeypatch, [_FakeError(502), list(_HELLO_STREAM)])
    pool = KeyPool(tmp_path / "unused.json")
    assert await pool.complete("ping", model="gpt-6.3-astra@xhigh") == "Hello"
    assert len(created) == 2


async def test_gateway_does_not_retry_4xx(tmp_path, monkeypatch, _instant_gateway_backoff):
    _gateway_mode(monkeypatch)
    created = _install_sequenced_stream_client(monkeypatch, [_FakeError(400), list(_HELLO_STREAM)])
    pool = KeyPool(tmp_path / "unused.json")
    with pytest.raises(_FakeError):
        await pool.complete("ping", model="gpt-6.3-astra@xhigh")
    assert len(created) == 1


async def test_gateway_transient_retries_exhaust_then_raise(tmp_path, monkeypatch, _instant_gateway_backoff):
    _gateway_mode(monkeypatch)
    created = _install_sequenced_stream_client(monkeypatch, [
        [httpx.ReadTimeout("t")], [httpx.ReadTimeout("t")], [httpx.ReadTimeout("t")], list(_HELLO_STREAM)])
    pool = KeyPool(tmp_path / "unused.json")
    with pytest.raises(llm_mod.StreamTruncated):
        await pool.complete("ping", model="gpt-6.3-astra@xhigh")
    assert len(created) == 3          # retries(2) + 1, the 4th (good) outcome is never reached


async def test_gateway_retry_stays_inside_the_wall_clock_budget(tmp_path, monkeypatch, _instant_gateway_backoff):
    """A retry is only worth it if the whole call can still finish under the caller's cap: with
    the budget already spent, a transient failure surfaces instead of starting attempt 2."""
    _gateway_mode(monkeypatch)
    monkeypatch.setattr(llm_mod, "_GW_RETRY_BUDGET_S", 0.0)
    created = _install_sequenced_stream_client(monkeypatch, [_FakeError(503), list(_HELLO_STREAM)])
    pool = KeyPool(tmp_path / "unused.json")
    with pytest.raises(_FakeError):
        await pool.complete("ping", model="gpt-6.3-astra@xhigh")
    assert len(created) == 1


async def test_no_first_chunk_within_deadline_is_stream_truncated(tmp_path, monkeypatch, _instant_gateway_backoff):
    """The relay's idle timer also runs BEFORE the first token; waiting the full 120 s (x3 gateway
    retries = 365 s) for it is the residual failure of #100. A first-chunk deadline turns that
    into an early StreamTruncated, which the retry loop can act on."""
    _gateway_mode(monkeypatch)
    monkeypatch.setattr(llm_mod, "_FIRST_CHUNK_S", 0.05)
    monkeypatch.setattr(llm_mod, "_GW_TRANSIENT_RETRIES", 0)

    async def _never():
        await asyncio.sleep(5)
        yield _chunk(content="late", finish="stop")

    class _Completions:
        async def create(self, *, model, messages, **kw):
            return _never()

    class _Fake:
        def __init__(self, *, api_key, base_url, timeout=None, max_retries=None):
            self.chat = type("Chat", (), {"completions": _Completions()})()

    monkeypatch.setattr(llm_mod, "AsyncOpenAI", _Fake)
    pool = KeyPool(tmp_path / "unused.json")
    t0 = time.monotonic()
    with pytest.raises(llm_mod.StreamTruncated, match="first chunk"):
        await pool.complete("ping")
    assert time.monotonic() - t0 < 2.0


# ---- #102 merge check 1, round 1: the deadline and the budget are absolute ----------------------

def _stalling_client(monkeypatch, create_delay=None, create_raises=None):
    """A fake client whose create() itself stalls for ``create_delay`` s (never yielding a stream
    before the deadline) or raises ``create_raises`` every time. Returns the attempt counter."""
    created: list[int] = []

    class _Completions:
        async def create(self, *, model, messages, **kw):
            created.append(1)
            if create_raises is not None:
                raise create_raises
            await asyncio.sleep(create_delay)

            async def _gen():
                yield _chunk(content="late", finish="stop")
            return _gen()

    class _Fake:
        def __init__(self, *, api_key, base_url, timeout=None, max_retries=None):
            self.chat = type("Chat", (), {"completions": _Completions()})()

    monkeypatch.setattr(llm_mod, "AsyncOpenAI", _Fake)
    return created


async def test_first_chunk_deadline_covers_create_itself(tmp_path, monkeypatch, _instant_gateway_backoff):
    """Response headers are only sent once the upstream answers, so a stalled create() is the
    same 120 s wait as a stalled first chunk — the deadline must span both."""
    _gateway_mode(monkeypatch)
    monkeypatch.setattr(llm_mod, "_FIRST_CHUNK_S", 0.05)
    monkeypatch.setattr(llm_mod, "_GW_TRANSIENT_RETRIES", 0)
    _stalling_client(monkeypatch, create_delay=5)
    pool = KeyPool(tmp_path / "unused.json")
    t0 = time.monotonic()
    with pytest.raises(llm_mod.StreamTruncated, match="first chunk"):
        await pool.complete("ping")
    assert time.monotonic() - t0 < 2.0


async def test_retry_not_started_when_the_budget_is_nearly_spent(tmp_path, monkeypatch, _instant_gateway_backoff):
    """A transient failure just past the budget (not only one that started after it) gets no
    retry: the budget is an absolute deadline measured from the first attempt."""
    _gateway_mode(monkeypatch)
    monkeypatch.setattr(llm_mod, "_GW_RETRY_BUDGET_S", 0.3)
    monkeypatch.setattr(llm_mod, "_FIRST_CHUNK_S", 0)
    created: list[int] = []

    class _Completions:
        async def create(self, *, model, messages, **kw):
            created.append(1)
            await asyncio.sleep(0.4)          # the failing attempt itself outlives the budget
            raise _FakeError(503)

    class _Fake:
        def __init__(self, *, api_key, base_url, timeout=None, max_retries=None):
            self.chat = type("Chat", (), {"completions": _Completions()})()

    monkeypatch.setattr(llm_mod, "AsyncOpenAI", _Fake)
    pool = KeyPool(tmp_path / "unused.json")
    with pytest.raises(_FakeError):
        await pool.complete("ping", model="gpt-6.3-astra@xhigh")
    assert len(created) == 1


def test_retry_delay_never_exceeds_the_cap():
    for cap in (0.0, 1.0, 15.0):
        for attempt in range(1, 8):
            for _ in range(20):
                assert 0.0 <= llm_mod._retry_delay(attempt, cap) <= cap


async def test_unreachable_gateway_loop_respects_the_budget(tmp_path, monkeypatch, _instant_gateway_backoff):
    """The gateway-unreachable backoff loop is bounded by the same absolute deadline: with the
    budget spent it gives up after the attempt instead of six more reconnects."""
    _gateway_mode(monkeypatch)
    monkeypatch.setattr(llm_mod, "_GW_RETRY_BUDGET_S", 0.0)
    monkeypatch.setattr(llm_mod, "_GW_CONN_BACKOFF_CAP", 0.0)
    err = openai.APIConnectionError(request=httpx.Request("POST", "http://gw.example/v1/chat/completions"))
    created = _stalling_client(monkeypatch, create_raises=err)
    pool = KeyPool(tmp_path / "unused.json")
    with pytest.raises(openai.APIConnectionError):
        await pool.complete("ping")
    assert len(created) == 1


async def test_mimo_complete_merge_stage_call_survives_one_cut(tmp_path, monkeypatch, _instant_gateway_backoff):
    """LightRAG's merge stage calls the public mimo_complete with the graph's kwargs; one cut
    stream must not surface to it (that is what failed 4 documents on 2026-09-02)."""
    _gateway_mode(monkeypatch)
    monkeypatch.setattr(llm_mod, "_KEYS_FILE", tmp_path / "unused.json")
    monkeypatch.setattr(llm_mod, "_pool", None)
    created = _install_sequenced_stream_client(monkeypatch, [
        [_chunk(content="par"), httpx.RemoteProtocolError("peer closed")], list(_HELLO_STREAM)])
    out = await mimo_complete("Summarize entity `Energy`", system_prompt="merge",
                              model="gpt-6.1-terra@high", max_tokens=131072)
    assert out == "Hello"
    assert len(created) == 2
    assert created[1]["reasoning_effort"] == "high"
    assert "extra_body" not in created[1] and created[1]["max_tokens"] == 131072


# ---- #102 merge check 1, round 2: transport timeouts are transient; the unreachable loop needs room --

async def test_gateway_retries_a_transport_timeout_then_succeeds(tmp_path, monkeypatch, _instant_gateway_backoff):
    """APITimeoutError is the transport saying nothing arrived in time — the same transient class
    synth already retries; on the gateway path it takes the bounded retry, not an instant fail."""
    _gateway_mode(monkeypatch)
    err = openai.APITimeoutError(request=httpx.Request("POST", "http://gw.example/v1/chat/completions"))
    created = _install_sequenced_stream_client(monkeypatch, [err, list(_HELLO_STREAM)])
    pool = KeyPool(tmp_path / "unused.json")
    assert await pool.complete("ping") == "Hello"
    assert len(created) == 2


async def test_unreachable_retry_needs_room_for_a_first_chunk(tmp_path, monkeypatch, _instant_gateway_backoff):
    """Near the deadline the unreachable loop must not start another request that could only run
    past the budget: with less than a first-chunk interval left it gives up; with room, it retries."""
    _gateway_mode(monkeypatch)
    monkeypatch.setattr(llm_mod, "_GW_CONN_BACKOFF_CAP", 0.0)
    monkeypatch.setattr(llm_mod, "_GW_CONN_MAX_RETRIES", 1)
    monkeypatch.setattr(llm_mod, "_FIRST_CHUNK_S", 0.5)
    err = openai.APIConnectionError(request=httpx.Request("POST", "http://gw.example/v1/chat/completions"))
    monkeypatch.setattr(llm_mod, "_GW_RETRY_BUDGET_S", 0.3)      # budget alive, but < first-chunk room
    created = _stalling_client(monkeypatch, create_raises=err)
    with pytest.raises(openai.APIConnectionError):
        await KeyPool(tmp_path / "unused.json").complete("ping")
    assert len(created) == 1
    monkeypatch.setattr(llm_mod, "_GW_RETRY_BUDGET_S", 10.0)     # room: one reconnect, then give up
    created = _stalling_client(monkeypatch, create_raises=err)
    with pytest.raises(openai.APIConnectionError):
        await KeyPool(tmp_path / "unused.json").complete("ping")
    assert len(created) == 2


# ---- #102 merge check 1, round 3: a transport timeout that USED its interval is still retriable --

def test_retry_budget_defaults_to_the_worker_cap():
    """LightRAG's per-worker cap is 2 x KS_LLM_TIMEOUT (graph.py); the retry budget follows it so
    a retry can still be started after a transport timeout that consumed a full attempt."""
    assert llm_mod._retry_budget_default({}) == 2 * llm_mod.DEFAULT_LLM_TIMEOUT_S      # 480
    assert llm_mod._retry_budget_default({"KS_LLM_TIMEOUT": "900"}) == 1800.0
    assert llm_mod._retry_budget_default({"KS_LLM_TIMEOUT": "900", "KS_GATEWAY_RETRY_BUDGET_S": "300"}) == 300.0


async def test_gateway_retries_a_transport_timeout_that_consumed_its_interval(tmp_path, monkeypatch, _instant_gateway_backoff):
    """The timeout arrives only after the transport waited its whole interval; with the interval
    below (budget - first-chunk room) there is still room and the retry succeeds."""
    _gateway_mode(monkeypatch)
    monkeypatch.setattr(llm_mod, "_FIRST_CHUNK_S", 0.5)
    monkeypatch.setattr(llm_mod, "_GW_RETRY_BUDGET_S", 10.0)
    created: list[int] = []
    err = openai.APITimeoutError(request=httpx.Request("POST", "http://gw.example/v1/chat/completions"))

    class _Completions:
        async def create(self, *, model, messages, **kw):
            created.append(1)
            if len(created) == 1:
                await asyncio.sleep(0.3)      # the transport interval elapses before the timeout
                raise err

            async def _gen():
                for c in _HELLO_STREAM:
                    yield c
            return _gen()

    class _Fake:
        def __init__(self, *, api_key, base_url, timeout=None, max_retries=None):
            self.chat = type("Chat", (), {"completions": _Completions()})()

    monkeypatch.setattr(llm_mod, "AsyncOpenAI", _Fake)
    assert await KeyPool(tmp_path / "unused.json").complete("ping") == "Hello"
    assert len(created) == 2


# ---- #352: omit default max_tokens on the wire unless explicitly configured ----------------------

def test_default_max_tokens_is_none_when_env_unset_and_parses_explicit_int(tmp_path):
    """When KS_LLM_MAX_TOKENS is unset or blank, _DEFAULT_MAX_TOKENS is None so Gateway v0.7.3
    injects each model's official output ceiling; explicit integer overrides remain honored."""
    import subprocess
    import sys

    assert llm_mod._DEFAULT_MAX_TOKENS is None
    assert llm_mod.effective_execution_settings()["max_tokens"] is None

    env = {k: v for k, v in os.environ.items() if k != "KS_LLM_MAX_TOKENS"}
    env["PYTHON_DOTENV_DISABLED"] = "1"
    for unset_val in (None, "", "   "):
        run_env = dict(env)
        if unset_val is not None:
            run_env["KS_LLM_MAX_TOKENS"] = unset_val
        out = subprocess.run(
            [
                sys.executable,
                "-c",
                "import json, papervault.knowledge.store.llm as m; "
                "print(json.dumps([m._DEFAULT_MAX_TOKENS, m.effective_execution_settings()['max_tokens']]))",
            ],
            cwd=tmp_path,
            env=run_env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert json.loads(out.stdout.strip().splitlines()[-1]) == [None, None]

    explicit = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json, papervault.knowledge.store.llm as m; "
            "print(json.dumps([m._DEFAULT_MAX_TOKENS, m.effective_execution_settings()['max_tokens']]))",
        ],
        cwd=tmp_path,
        env={**env, "KS_LLM_MAX_TOKENS": "65536"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(explicit.stdout.strip().splitlines()[-1]) == [65536, 65536]


@pytest.mark.parametrize("gateway", [False, True])
async def test_max_tokens_omitted_by_default_and_forwarded_when_explicit(
    tmp_path, monkeypatch, gateway,
):
    monkeypatch.setattr(config, "USE_GATEWAY", gateway)
    monkeypatch.setattr(config, "GATEWAY_URL", "http://gw.example/v1")
    monkeypatch.setattr(config, "GATEWAY_KEY", "test-key")
    f = tmp_path / "keys.json"
    _write(f, [_group("test-key", model="gpt-6.1-terra@high")])
    created = _install_fake_stream_client(monkeypatch, lambda key: list(_HELLO_STREAM))
    pool = KeyPool(f)

    # 1. Default (_DEFAULT_MAX_TOKENS is None) + omitted caller max_tokens -> omitted on wire
    monkeypatch.setattr(llm_mod, "_DEFAULT_MAX_TOKENS", None)
    assert await pool.complete("ping", model="gpt-6.1-terra@high") == "Hello"
    assert "max_tokens" not in created[-1]

    # 2. Explicit max_tokens=None passed by caller -> stripped, omitted on wire
    assert await pool.complete("ping", model="gpt-6.1-terra@high", max_tokens=None) == "Hello"
    assert "max_tokens" not in created[-1]

    # 3. KS_LLM_MAX_TOKENS configured (_DEFAULT_MAX_TOKENS=65536) -> forwarded on wire
    monkeypatch.setattr(llm_mod, "_DEFAULT_MAX_TOKENS", 65536)
    assert await pool.complete("ping", model="gpt-6.1-terra@high") == "Hello"
    assert created[-1]["max_tokens"] == 65536
    assert await pool.complete("ping", model="gpt-6.1-terra@high", max_tokens=None) == "Hello"
    assert created[-1]["max_tokens"] == 65536

    # 4. Caller max_tokens=<int> wins over _DEFAULT_MAX_TOKENS (whether None or int)
    assert await pool.complete("ping", model="gpt-6.1-terra@high", max_tokens=4096) == "Hello"
    assert created[-1]["max_tokens"] == 4096


@pytest.mark.parametrize("gateway", [False, True])
@pytest.mark.parametrize(
    "spec,expected_wire",
    [
        ("gpt-6.3-astra@xhigh", {"model": "gpt-6.3-astra", "reasoning_effort": "xhigh"}),
        ("gpt-6.2-astra@xhigh", {"model": "gpt-6.2-astra", "reasoning_effort": "xhigh"}),
        ("gpt-6-astra@xhigh", {"model": "gpt-6-astra", "reasoning_effort": "xhigh"}),
        ("gpt-6.1-terra@high", {"model": "gpt-6.1-terra", "reasoning_effort": "high"}),
        ("glm-5.3@max", {"model": "glm-5.3", "reasoning_effort": "max"}),
        ("glm-5.3", {"model": "glm-5.3"}),
        (
            "deepseek-v4@nothinking",
            {"model": "deepseek-v4", "extra_body": {"thinking": {"type": "disabled"}}},
        ),
        (
            "mimo-v2.6-pro@thinking",
            {"model": "mimo-v2.6-pro", "extra_body": {"thinking": {"type": "enabled"}}},
        ),
        ("gpt-4.1-mini", {"model": "gpt-4.1-mini"}),
    ],
)
async def test_request_applies_target_wire_kwargs_and_strips_caller_overrides(
    tmp_path, monkeypatch, gateway, spec, expected_wire,
):
    monkeypatch.setattr(config, "USE_GATEWAY", gateway)
    monkeypatch.setattr(config, "GATEWAY_URL", "http://gw.example/v1")
    monkeypatch.setattr(config, "GATEWAY_KEY", "test-key")
    monkeypatch.setattr(llm_mod, "_DEFAULT_MAX_TOKENS", None)
    f = tmp_path / "keys.json"
    _write(f, [_group("test-key", model="provider-model")])
    created = _install_fake_stream_client(monkeypatch, lambda key: list(_HELLO_STREAM))
    assert await KeyPool(f).complete(
        "ping",
        model=spec,
        reasoning_effort="low",
        extra_body={"model": "hijack", "thinking": {"type": "disabled"}, "stream": False},
    ) == "Hello"
    assert created == [
        {
            **expected_wire,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ]


# ---- issue #350/#352: caller-owned GLM -> GPT quota failover & cooldown --------------------------

@pytest.mark.parametrize(
    "primary_failure",
    [
        _FakeError(429),
        _FakeError(408),
        _FakeError(503),
        openai.APITimeoutError(request=httpx.Request("POST", "http://gw.example/v1/chat/completions")),
        [_chunk(content="par"), httpx.RemoteProtocolError("cut midstream")],
    ],
)
async def test_glm_primary_fails_over_immediately_to_gpt_without_same_target_retries(
    tmp_path, monkeypatch, caplog, _instant_gateway_backoff, primary_failure,
):
    _gateway_mode(monkeypatch)
    monkeypatch.setattr(llm_mod, "_DEFAULT_MAX_TOKENS", None)
    created = _install_sequenced_stream_client(monkeypatch, [primary_failure, list(_HELLO_STREAM)])
    pool = KeyPool(tmp_path / "unused.json")
    with caplog.at_level("INFO", logger="papervault.knowledge.store.llm"):
        out = await pool.complete("ping", model="glm-5.3@max,gpt-6.1-terra@high")
    assert out == "Hello"
    assert len(created) == 2
    assert created[0]["model"] == "glm-5.3"
    assert created[0]["reasoning_effort"] == "max"
    assert "extra_body" not in created[0]
    assert "max_tokens" not in created[0]
    assert created[1]["model"] == "gpt-6.1-terra"
    assert created[1]["reasoning_effort"] == "high"
    assert "extra_body" not in created[1]
    assert "max_tokens" not in created[1]
    assert any("glm-5.3 -> gpt-6.1-terra" in r.getMessage() for r in caplog.records)
    tok = [r.getMessage() for r in caplog.records if r.getMessage().startswith("LLMTOK ")]
    assert len(tok) == 1 and "model=gpt-6.1-terra" in tok[0]


async def test_active_cooldown_skips_primary_then_reprobes_after_expiry(
    tmp_path, monkeypatch, _instant_gateway_backoff,
):
    _gateway_mode(monkeypatch)
    clock = [1000.0]
    monkeypatch.setattr(llm_mod.time, "monotonic", lambda: clock[0])
    created = _install_sequenced_stream_client(
        monkeypatch,
        [
            _FakeError(429),       # call 1 primary (glm-5.3) -> 429, enters 120s cooldown
            list(_HELLO_STREAM),   # call 1 fallback (gpt-6.1-terra) -> ok
            list(_HELLO_STREAM),   # call 2 during cooldown -> skips glm-5.3, calls gpt-6.1-terra directly
            list(_HELLO_STREAM),   # call 3 after expiry -> probes glm-5.3 again -> ok
        ],
    )
    pool = KeyPool(tmp_path / "unused.json")
    route_spec = "glm-5.3@max,gpt-6.1-terra@high"

    assert await pool.complete("c1", model=route_spec) == "Hello"
    assert [c["model"] for c in created] == ["glm-5.3", "gpt-6.1-terra"]

    clock[0] = 1050.0  # still inside 120s cooldown
    assert await pool.complete("c2", model=route_spec) == "Hello"
    assert [c["model"] for c in created] == ["glm-5.3", "gpt-6.1-terra", "gpt-6.1-terra"]

    clock[0] = 1121.0  # past 120s cooldown -> probes primary again
    assert await pool.complete("c3", model=route_spec) == "Hello"
    assert [c["model"] for c in created] == [
        "glm-5.3",
        "gpt-6.1-terra",
        "gpt-6.1-terra",
        "glm-5.3",
    ]


async def test_cooldown_zero_disables_skipping(tmp_path, monkeypatch, _instant_gateway_backoff):
    _gateway_mode(monkeypatch)
    monkeypatch.setenv("PAPERVAULT_LLM_FALLBACK_COOLDOWN_S", "0")
    created = _install_sequenced_stream_client(
        monkeypatch,
        [
            _FakeError(429),
            list(_HELLO_STREAM),
            list(_HELLO_STREAM),
        ],
    )
    pool = KeyPool(tmp_path / "unused.json")
    route_spec = "glm-5.3@max,gpt-6.1-terra@high"
    assert await pool.complete("c1", model=route_spec) == "Hello"
    assert await pool.complete("c2", model=route_spec) == "Hello"
    assert [c["model"] for c in created] == ["glm-5.3", "gpt-6.1-terra", "glm-5.3"]


@pytest.mark.parametrize("code", [400, 401, 403, 422])
async def test_multi_target_does_not_fail_over_on_deterministic_4xx(
    tmp_path, monkeypatch, _instant_gateway_backoff, code,
):
    _gateway_mode(monkeypatch)
    created = _install_sequenced_stream_client(monkeypatch, [_FakeError(code), list(_HELLO_STREAM)])
    pool = KeyPool(tmp_path / "unused.json")
    with pytest.raises(_FakeError):
        await pool.complete("ping", model="glm-5.3@max,gpt-6.1-terra@high")
    assert [c["model"] for c in created] == ["glm-5.3"]


async def test_multi_target_does_not_fail_over_on_cancelled_error(
    tmp_path, monkeypatch, _instant_gateway_backoff,
):
    _gateway_mode(monkeypatch)
    calls: list[str] = []

    class _Completions:
        async def create(self, *, model, messages, **kw):
            calls.append(model)
            raise asyncio.CancelledError

    class _Fake:
        def __init__(self, *, api_key, base_url, timeout=None, max_retries=None):
            self.chat = type("Chat", (), {"completions": _Completions()})()

    monkeypatch.setattr(llm_mod, "AsyncOpenAI", _Fake)
    pool = KeyPool(tmp_path / "unused.json")
    with pytest.raises(asyncio.CancelledError):
        await pool.complete("ping", model="glm-5.3@max,gpt-6.1-terra@high")
    assert calls == ["glm-5.3"]


async def test_gateway_plain_connection_error_uses_unreachable_loop_without_cooling_down_primary(
    tmp_path, monkeypatch, _instant_gateway_backoff,
):
    _gateway_mode(monkeypatch)
    monkeypatch.setattr(llm_mod, "_GW_CONN_BACKOFF_CAP", 0.0)
    conn_err = openai.APIConnectionError(
        request=httpx.Request("POST", "http://gw.example/v1/chat/completions")
    )
    created = _install_sequenced_stream_client(monkeypatch, [conn_err, list(_HELLO_STREAM)])
    pool = KeyPool(tmp_path / "unused.json")
    assert await pool.complete("ping", model="glm-5.3@max,gpt-6.1-terra@high") == "Hello"
    assert [c["model"] for c in created] == ["glm-5.3", "glm-5.3"]


async def test_single_target_gpt_role_never_cross_model_falls_back(
    tmp_path, monkeypatch, _instant_gateway_backoff,
):
    _gateway_mode(monkeypatch)
    created = _install_sequenced_stream_client(
        monkeypatch, [_FakeError(429), _FakeError(429), _FakeError(429), list(_HELLO_STREAM)]
    )
    pool = KeyPool(tmp_path / "unused.json")
    with pytest.raises(_FakeError):
        await pool.complete("ping", model="gpt-6-astra@xhigh")
    assert [c["model"] for c in created] == ["gpt-6-astra", "gpt-6-astra", "gpt-6-astra"]


async def test_direct_pool_multi_target_route_fails_over_and_cools_down(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "USE_GATEWAY", False)
    monkeypatch.setattr(llm_mod, "_BASE_BACKOFF", 0.0)
    f = tmp_path / "keys.json"
    _write(f, [_group("k1")])
    created = _install_sequenced_stream_client(
        monkeypatch,
        [
            _FakeError(429),       # call 1 primary (glm-5.3-flash) -> 429, cools down
            list(_HELLO_STREAM),   # call 1 fallback (gpt-6.1-terra) -> ok
            list(_HELLO_STREAM),   # call 2 skips cooled-down primary -> gpt-6.1-terra directly
        ],
    )
    pool = KeyPool(f)
    route_spec = "glm-5.3-flash@high,gpt-6.1-terra@medium"
    assert await pool.complete("c1", model=route_spec) == "Hello"
    assert await pool.complete("c2", model=route_spec) == "Hello"
    assert [c["model"] for c in created] == [
        "glm-5.3-flash",
        "gpt-6.1-terra",
        "gpt-6.1-terra",
    ]


@pytest.mark.parametrize("gateway", [True, False])
@pytest.mark.parametrize(
    "relay_quota_error",
    [
        ("402", "HTTP 402 Payment Required", None),
        ("403_quota", "预扣费额度失败, 用户剩余额度不足 (insufficient_user_quota)", None),
        ("400_zhipu", "Zhipu error", {"error": {"code": "1308", "message": "limit"}}),
    ],
)
async def test_three_tier_glm_to_relay_quota_to_codex_failover_and_cooldown(
    tmp_path, monkeypatch, caplog, _instant_gateway_backoff, gateway, relay_quota_error,
):
    from papervault.llm_routing import is_model_cooled_down

    _, msg, body = relay_quota_error

    class _QuotaErr(Exception):
        def __init__(self, status_code: int, message: str, *, err_body=None):
            super().__init__(message)
            self.status_code = status_code
            self.body = err_body

    code = 402 if relay_quota_error[0] == "402" else (403 if relay_quota_error[0] == "403_quota" else 400)
    relay_err = _QuotaErr(code, msg, err_body=body)
    tier1_err = _QuotaErr(429, "weekly limit reached")

    f = tmp_path / "keys.json"
    if gateway:
        _gateway_mode(monkeypatch)
    else:
        monkeypatch.setattr(config, "USE_GATEWAY", False)
        monkeypatch.setattr(llm_mod, "_BASE_BACKOFF", 0.0)
        _write(f, [_group("shared-key")])

    clock = [2000.0]
    monkeypatch.setattr(llm_mod.time, "monotonic", lambda: clock[0])
    created = _install_sequenced_stream_client(
        monkeypatch,
        [
            tier1_err,             # Tier 1 glm-5.3 -> cools down
            relay_err,             # Tier 2 relay-glm-5.3 (402 / 403 quota / 1308) -> cools down
            list(_HELLO_STREAM),   # Tier 3 gpt-6.1-terra -> succeeds
            list(_HELLO_STREAM),   # Call 2 inside 120s cooldown -> skips Tier 1 & Tier 2 directly to Tier 3
        ],
    )
    pool = KeyPool(f)
    route_spec = "glm-5.3@max,relay-glm-5.3@max,gpt-6.1-terra@high"
    with caplog.at_level("WARNING", logger="papervault.knowledge.store.llm"):
        assert await pool.complete("c1", model=route_spec) == "Hello"
        assert is_model_cooled_down("glm-5.3", now=clock[0])
        assert is_model_cooled_down("relay-glm-5.3", now=clock[0])
        clock[0] = 2040.0
        assert await pool.complete("c2", model=route_spec) == "Hello"

    assert [c["model"] for c in created] == [
        "glm-5.3",
        "relay-glm-5.3",
        "gpt-6.1-terra",
        "gpt-6.1-terra",
    ]
    assert [c["reasoning_effort"] for c in created] == ["max", "max", "high", "high"]
    warnings = [r.getMessage() for r in caplog.records]
    assert any("glm-5.3 -> relay-glm-5.3" in w for w in warnings)
    assert any("relay-glm-5.3 -> gpt-6.1-terra" in w for w in warnings)
    if not gateway:
        # Quota-indicated 403 must NOT permanently disable the shared endpoint key in llm_keys.json:
        saved = json.loads(f.read_text())
        assert not saved[0].get("disabled")


def test_default_first_chunk_s_is_zero_when_env_unset(tmp_path):
    """Reasoning-heavy gateway models buffer tokens for >100 s before the first chunk;
    KS_LLM_FIRST_CHUNK_S must default to 0.0 (disabled) while preserving positive opt-in."""
    import subprocess
    import sys

    assert llm_mod._FIRST_CHUNK_S == 0.0
    assert llm_mod.effective_execution_settings()["first_chunk_seconds"] == 0.0

    env = {k: v for k, v in os.environ.items() if k != "KS_LLM_FIRST_CHUNK_S"}
    env["PYTHON_DOTENV_DISABLED"] = "1"
    out = subprocess.run(
        [sys.executable, "-c",
         "import papervault.knowledge.store.llm as m; print(m._FIRST_CHUNK_S)"],
        cwd=tmp_path, env=env, capture_output=True, text=True, check=True,
    )
    assert float(out.stdout.strip().splitlines()[-1]) == 0.0

    opt_in = subprocess.run(
        [sys.executable, "-c",
         "import papervault.knowledge.store.llm as m; print(m._FIRST_CHUNK_S)"],
        cwd=tmp_path, env={**env, "KS_LLM_FIRST_CHUNK_S": "42"},
        capture_output=True, text=True, check=True,
    )
    assert float(opt_in.stdout.strip().splitlines()[-1]) == 42.0


@pytest.mark.parametrize("gateway", [False, True])
@pytest.mark.parametrize("override", [None, -1.0])
async def test_slow_first_chunk_succeeds_when_first_chunk_cutoff_disabled(
    tmp_path, monkeypatch, gateway, override,
):
    """With the default _FIRST_CHUNK_S == 0.0 (or negative), pre-first-chunk reasoning delays
    in both create() and the first chunk read succeed without StreamTruncated."""
    if override is None:
        assert llm_mod._FIRST_CHUNK_S == 0.0
    else:
        monkeypatch.setattr(llm_mod, "_FIRST_CHUNK_S", override)
    if gateway:
        _gateway_mode(monkeypatch)
    else:
        monkeypatch.setattr(config, "USE_GATEWAY", False)
    f = tmp_path / "keys.json"
    _write(f, [_group("k-slow")])

    class _Completions:
        async def create(self, *, model, messages, **kw):
            await asyncio.sleep(0.05)

            async def _gen():
                await asyncio.sleep(0.05)
                for c in _HELLO_STREAM:
                    yield c

            return _gen()

    class _Fake:
        def __init__(self, *, api_key, base_url, timeout=None, max_retries=None):
            self.chat = type("Chat", (), {"completions": _Completions()})()

    monkeypatch.setattr(llm_mod, "AsyncOpenAI", _Fake)
    assert await KeyPool(f).complete("ping") == "Hello"


@pytest.mark.parametrize("stream_on", [True, False])
async def test_length_truncated_non_empty_returns_lightrag_truncated_response(
    tmp_path, monkeypatch, stream_on,
):
    """finish_reason='length' with non-empty content returns lightrag.utils.TruncatedResponse
    (a str subclass) so callers see str AND LightRAG 1.5.7 skips caching truncated outputs."""
    from lightrag.utils import TruncatedResponse, is_truncated_response

    _gateway_mode(monkeypatch)
    monkeypatch.setattr(llm_mod, "_STREAM", stream_on)
    if stream_on:
        _install_fake_stream_client(
            monkeypatch,
            lambda key: [_chunk(content="partial "), _chunk(content="body", finish="length")],
        )
    else:
        class _LenResp:
            choices = [type("C", (), {
                "message": type("M", (), {"content": "partial body"})(),
                "finish_reason": "length",
            })()]

        class _Completions:
            async def create(self, **kw):
                return _LenResp()

        class _Fake:
            def __init__(self, **kw):
                self.chat = type("Chat", (), {"completions": _Completions()})()

        monkeypatch.setattr(llm_mod, "AsyncOpenAI", _Fake)

    out = await KeyPool(tmp_path / "unused.json").complete("ping")
    assert isinstance(out, str)
    assert isinstance(out, TruncatedResponse)
    assert is_truncated_response(out) is True
    assert out == "partial body"


async def test_empty_content_after_thinking_fails_over_in_multi_target_chain(
    tmp_path, monkeypatch, _instant_gateway_backoff,
):
    _gateway_mode(monkeypatch)
    created = _install_sequenced_stream_client(
        monkeypatch,
        [
            [_chunk(reasoning="exhausted budget"), _chunk(content="", finish="length")],
            list(_HELLO_STREAM),
        ],
    )
    out = await KeyPool(tmp_path / "unused.json").complete(
        "ping", model="glm-5.3@max,gpt-6.1-terra@high",
    )
    assert out == "Hello"
    assert [c["model"] for c in created] == ["glm-5.3", "gpt-6.1-terra"]


async def test_hung_tier1_respects_caller_timeout_and_fails_over_to_tier2(
    tmp_path, monkeypatch, _instant_gateway_backoff,
):
    from papervault.llm_routing import is_model_cooled_down

    _gateway_mode(monkeypatch)
    seen_models: list[str] = []

    class _Completions:
        async def create(self, *, model, messages, **kw):
            seen_models.append(model)
            if model == "glm-5.3":
                await asyncio.sleep(5.0)
            async def _gen():
                for c in _HELLO_STREAM:
                    yield c
            return _gen()

    class _Fake:
        def __init__(self, **kw):
            self.chat = type("Chat", (), {"completions": _Completions()})()

    monkeypatch.setattr(llm_mod, "AsyncOpenAI", _Fake)
    t0 = time.monotonic()
    out = await KeyPool(tmp_path / "unused.json").complete(
        "ping", model="glm-5.3@max,gpt-6.1-terra@high", timeout=0.4,
    )
    elapsed = time.monotonic() - t0
    assert out == "Hello"
    assert seen_models == ["glm-5.3", "gpt-6.1-terra"]
    assert elapsed < 1.0
    assert is_model_cooled_down("glm-5.3")


async def test_quota_429_uses_quota_cooldown_and_skips_final_target_retries(
    tmp_path, monkeypatch, _instant_gateway_backoff,
):
    from papervault.llm_routing import is_model_cooled_down

    _gateway_mode(monkeypatch)
    clock = [5000.0]
    monkeypatch.setattr(llm_mod.time, "monotonic", lambda: clock[0])

    class _Quota429(Exception):
        status_code = 429

    # 1. Quota-429 on Tier 1 cools down for 600s (not 120s).
    created = _install_sequenced_stream_client(
        monkeypatch, [_Quota429("Weekly usage limit reached"), list(_HELLO_STREAM)],
    )
    pool = KeyPool(tmp_path / "unused.json")
    assert await pool.complete("c1", model="glm-5.3@max,gpt-6.1-terra@high") == "Hello"
    assert is_model_cooled_down("glm-5.3", now=5300.0)
    assert not is_model_cooled_down("glm-5.3", now=5601.0)
    assert [c["model"] for c in created] == ["glm-5.3", "gpt-6.1-terra"]

    # 2. Final target hitting quota-429 is NOT retried by _gateway_retry.
    created_final = _install_sequenced_stream_client(
        monkeypatch, [_Quota429("Weekly usage limit reached"), list(_HELLO_STREAM)],
    )
    pool_final = KeyPool(tmp_path / "unused.json")
    with pytest.raises(_Quota429):
        await pool_final.complete("c2", model="gpt-6-astra@xhigh")
    assert len(created_final) == 1


async def test_retries_zero_disables_inner_gateway_retries(
    tmp_path, monkeypatch, _instant_gateway_backoff,
):
    _gateway_mode(monkeypatch)
    created = _install_sequenced_stream_client(monkeypatch, [_FakeError(503), list(_HELLO_STREAM)])
    with pytest.raises(_FakeError):
        await KeyPool(tmp_path / "unused.json").complete("ping", model="gpt-6.3-astra@xhigh", retries=0)
    assert len(created) == 1


async def test_direct_multi_target_fails_over_on_connection_error(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "USE_GATEWAY", False)
    monkeypatch.setattr(llm_mod, "_BASE_BACKOFF", 0.0)
    f = tmp_path / "keys.json"
    _write(f, [_group("k1")])
    conn_err = openai.APIConnectionError(
        request=httpx.Request("POST", "https://sgp.example/v1/chat/completions")
    )
    created = _install_sequenced_stream_client(monkeypatch, [conn_err, list(_HELLO_STREAM)])
    out = await KeyPool(f).complete("ping", model="glm-5.3-flash@high,gpt-6.1-terra@medium")
    assert out == "Hello"
    assert [c["model"] for c in created] == ["glm-5.3-flash", "gpt-6.1-terra"]


async def test_caller_timeout_does_not_override_tighter_gateway_retry_budget(
    tmp_path, monkeypatch, _instant_gateway_backoff,
):
    """An explicit caller timeout must NOT expand a tighter KS_GATEWAY_RETRY_BUDGET_S (e.g. 0)."""
    _gateway_mode(monkeypatch)
    monkeypatch.setattr(llm_mod, "_GW_RETRY_BUDGET_S", 0.0)
    created = _install_sequenced_stream_client(monkeypatch, [_FakeError(503), list(_HELLO_STREAM)])
    with pytest.raises(_FakeError):
        await KeyPool(tmp_path / "unused.json").complete("ping", timeout=30.0)
    assert len(created) == 1


async def test_retries_zero_limits_gateway_connection_error_retries(
    tmp_path, monkeypatch, _instant_gateway_backoff,
):
    """Passing retries=0 disables inner gateway connection-error retries too (no 3x7 amplification)."""
    _gateway_mode(monkeypatch)
    monkeypatch.setattr(llm_mod, "_GW_CONN_BACKOFF_CAP", 0.0)
    monkeypatch.setattr(llm_mod, "_GW_CONN_MAX_RETRIES", 6)
    conn_err = openai.APIConnectionError(
        request=httpx.Request("POST", "http://gw.example/v1/chat/completions")
    )
    created = _install_sequenced_stream_client(monkeypatch, [conn_err, list(_HELLO_STREAM)])
    with pytest.raises(openai.APIConnectionError):
        await KeyPool(tmp_path / "unused.json").complete("ping", retries=0)
    assert len(created) == 1


async def test_direct_multi_target_fails_over_on_upstream_token_expired_without_disabling_key(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv("PAPERVAULT_LLM_GATEWAY", "0")
    monkeypatch.delenv("KS_USE_GATEWAY", raising=False)
    keys_file = tmp_path / "llm_keys.json"
    keys_file.write_text(json.dumps([
        {"model": "gpt-6.1-terra", "api_key": "gw-valid-key", "base_url": "http://gw/v1"}
    ]))

    class _UpstreamExpired(Exception):
        status_code = 401

    seen = []

    async def fake_create(client, model, messages, attempt_kwargs, leg_timeout):
        seen.append(model)
        if model == "gpt-6.1-terra":
            raise _UpstreamExpired(
                'ChatgptException - {"error": {"code": "token_expired", "message": "Your authentication token has expired."}}'
            )
        return llm_mod._Collected("fallback-ok", None, "stop")

    monkeypatch.setattr(llm_mod, "_create_completion_bounded", fake_create)
    out = await KeyPool(keys_file).complete("ping", model="gpt-6.1-terra@high,relay-glm-5.3@high")
    assert out == "fallback-ok"
    assert seen == ["gpt-6.1-terra", "relay-glm-5.3"]
    saved = json.loads(keys_file.read_text())
    assert not saved[0].get("disabled")


async def test_gateway_3hop_fails_over_past_disabled_model_400_with_quota_cooldown(
    tmp_path, monkeypatch, _instant_gateway_backoff,
):
    """If Tier 2 is disabled upstream (HTTP 400 已被网关禁用), advance to Tier 3 instead of aborting."""
    _gateway_mode(monkeypatch)
    clock = [5000.0]
    monkeypatch.setattr(llm_mod.time, "monotonic", lambda: clock[0])

    class _Quota429(Exception):
        status_code = 429

    class _Disabled400(Exception):
        status_code = 400

    created = _install_sequenced_stream_client(
        monkeypatch,
        [
            _Quota429("Zhipu 1310 weekly limit reached"),
            _Disabled400(
                "litellm.BadRequestError: Litellm_proxyException - 模型 glm-5.4 已被网关禁用（企业侧多出、当前不使用）"
            ),
            list(_HELLO_STREAM),
            list(_HELLO_STREAM),
        ],
    )
    pool = KeyPool(tmp_path / "unused.json")
    route_spec = "glm-5.4@max,relay-glm-5.4@max,gpt-6.1-terra@high"
    assert await pool.complete("c1", model=route_spec) == "Hello"
    assert await pool.complete("c2", model=route_spec) == "Hello"
    assert [c["model"] for c in created] == [
        "glm-5.4",
        "relay-glm-5.4",
        "gpt-6.1-terra",
        "gpt-6.1-terra",
    ]
    # Both exhausted GLM and disabled relay receive the 600s quota cooldown, not 120s.
    assert llm_mod.is_model_cooled_down("glm-5.4", now=5300.0)
    assert not llm_mod.is_model_cooled_down("glm-5.4", now=5601.0)
    assert llm_mod.is_model_cooled_down("relay-glm-5.4", now=5300.0)
    assert not llm_mod.is_model_cooled_down("relay-glm-5.4", now=5601.0)


async def test_synth_two_target_honors_caller_timeout_above_default_build_budget(
    tmp_path, monkeypatch,
):
    """Explicit 840s synth timeout must not be clamped to the 480s default build budget."""
    _gateway_mode(monkeypatch)
    monkeypatch.setattr(llm_mod, "_GW_RETRY_BUDGET_S", 480.0)
    monkeypatch.setattr(llm_mod, "_CLIENT_TIMEOUT", 900.0)
    clock = [1000.0]
    monkeypatch.setattr(llm_mod.time, "monotonic", lambda: clock[0])

    # 1. Under default 480s build budget, Tier 1 still gets 588s (70% of 840s) for deep synth,
    #    and a fast Tier 1 error (5s) leaves 835s (not 475s) for Tier 2 relay fallback.
    seen_fast_fail: list[tuple[str, float | None]] = []

    class _AuthExpired(Exception):
        status_code = 401

    async def fake_fast_fail(client, model, messages, attempt_kwargs, leg_timeout):
        seen_fast_fail.append((model, leg_timeout))
        if model == "gpt-6.3-astra":
            clock[0] += 5.0
            raise _AuthExpired('ChatgptException - {"error": {"code": "token_expired"}}')
        return llm_mod._Collected("relay-fast-ok", None, "stop")

    monkeypatch.setattr(llm_mod, "_create_completion_bounded", fake_fast_fail)
    out1 = await KeyPool(tmp_path / "unused.json").complete(
        "ping",
        model="gpt-6.3-astra@xhigh,relay-gpt-6.3-astra@xhigh",
        timeout=840.0,
        retries=0,
    )
    assert out1 == "relay-fast-ok"
    assert seen_fast_fail[0] == ("gpt-6.3-astra", pytest.approx(588.0))
    assert seen_fast_fail[1] == ("relay-gpt-6.3-astra", pytest.approx(835.0))

    # 2. With prod-sized retry budget (1800s), a hung Tier 1 times out at 588s and fails over
    #    to Tier 2 with the remaining 252s.
    llm_mod.clear_fallback_cooldowns()
    monkeypatch.setattr(llm_mod, "_GW_RETRY_BUDGET_S", 1800.0)
    clock[0] = 2000.0
    seen_hang: list[tuple[str, float | None]] = []

    async def fake_hang(client, model, messages, attempt_kwargs, leg_timeout):
        seen_hang.append((model, leg_timeout))
        if model == "gpt-6.3-astra":
            clock[0] += float(leg_timeout or 0.0)
            raise openai.APITimeoutError(
                request=httpx.Request("POST", "http://gw.example/v1/chat/completions")
            )
        return llm_mod._Collected("relay-hang-ok", None, "stop")

    monkeypatch.setattr(llm_mod, "_create_completion_bounded", fake_hang)
    out2 = await KeyPool(tmp_path / "unused.json").complete(
        "ping",
        model="gpt-6.3-astra@xhigh,relay-gpt-6.3-astra@xhigh",
        timeout=840.0,
        retries=0,
    )
    assert out2 == "relay-hang-ok"
    assert seen_hang[0] == ("gpt-6.3-astra", pytest.approx(588.0))
    assert seen_hang[1] == ("relay-gpt-6.3-astra", pytest.approx(252.0))
