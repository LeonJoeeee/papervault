"""Library transport regressions: deadlines, cut streams and bounded retries."""
import logging
import os
import threading
import time
from unittest.mock import MagicMock, patch

import httpx
import pytest
from openai.types.chat import ChatCompletionChunk

from papervault.library import llm as L

# LiteLLM defaults to development mode and loads dotenv at import. The main
# checkout's venv can otherwise inject live paths after conftest isolated them.
with patch.dict(os.environ, {"LITELLM_MODE": "PRODUCTION"}):
    import litellm
    from litellm import CustomStreamWrapper


def chunk(content=None, finish=None, *, index=0, reasoning=None, usage=None):
    return ChatCompletionChunk(
        id="test", model="test", created=0, object="chat.completion.chunk",
        choices=[{"index": index, "delta": {"content": content,
                  "reasoning_content": reasoning}, "finish_reason": finish}],
        usage=usage,
    )


class Stream:
    def __init__(self, chunks):
        self.chunks = iter(chunks)
        self.closed = threading.Event()

    def __iter__(self):
        return self

    def __next__(self):
        item = next(self.chunks)
        if isinstance(item, Exception):
            raise item
        return item

    def close(self):
        self.closed.set()


def wrapped(chunks):
    source = Stream(chunks)
    logging_obj = MagicMock()
    logging_obj.model_call_details = {"litellm_params": {}}
    logging_obj.messages = [{"role": "user", "content": "ping"}]
    logging_obj.optional_params = {}
    stream = CustomStreamWrapper(
        source, "test", logging_obj, custom_llm_provider="openai",
        stream_options={"include_usage": True},
    )
    return stream, source


def responses(monkeypatch, *items):
    calls = []
    pending = iter(items)

    def completion(**kwargs):
        calls.append(kwargs)
        item = next(pending)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(litellm, "completion", completion)
    return calls


@pytest.fixture(autouse=True)
def timing(monkeypatch):
    L.clear_fallback_cooldowns()
    monkeypatch.delenv("PAPERVAULT_LLM_FALLBACK_COOLDOWN_S", raising=False)
    monkeypatch.setattr(L, "_FIRST_CHUNK_S", 0.1, raising=False)
    monkeypatch.setattr(L, "_RETRY_BUDGET_S", 5.0, raising=False)
    monkeypatch.setattr(L.random, "random", lambda: 0.0)
    monkeypatch.setattr(litellm, "disable_streaming_logging", True)
    yield
    L.clear_fallback_cooldowns()


def test_real_wrapper_joins_content_and_retains_usage(monkeypatch, caplog):
    stream, source = wrapped([
        chunk(reasoning="private reasoning"), chunk("an"), chunk("swer"),
        chunk(finish="stop"),
        ChatCompletionChunk(id="test", model="test", created=0,
                            object="chat.completion.chunk", choices=[],
                            usage={"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}),
    ])
    calls = responses(monkeypatch, stream)
    with caplog.at_level(logging.INFO, logger=L.__name__):
        assert L.LLM("openai/test", base_url="https://example.test/v1", api_key="test",
                     max_tokens=123, num_retries=8).call("ping") == "answer"
    assert source.closed.is_set()
    assert len(calls) == 1
    assert calls[0]["stream"] is True
    assert calls[0]["stream_options"] == {"include_usage": True}
    assert calls[0]["num_retries"] == 0
    assert calls[0]["messages"] == [{"role": "user", "content": "ping"}]
    assert calls[0]["model"] == "openai/test"
    assert calls[0]["base_url"] == "https://example.test/v1"
    assert calls[0]["api_key"] == "test" and calls[0]["max_tokens"] == 123
    lines = [r.message for r in caplog.records if "LLMTOK" in r.message]
    assert len(lines) == 1
    assert "plane=pl model=test" in lines[0]
    assert "ptok=7 ctok=3 ttok=10" in lines[0]


@pytest.mark.parametrize("pieces", [[], [chunk("partial")]])
def test_real_wrapper_synthetic_stop_is_retried(monkeypatch, pieces):
    cut, cut_source = wrapped(pieces)
    good, good_source = wrapped([chunk("answer"), chunk(finish="stop")])
    calls = responses(monkeypatch, cut, good)
    assert L.LLM("openai/test").call("ping") == "answer"
    assert len(calls) == 2
    assert cut.received_finish_reason is None
    assert cut_source.closed.is_set() and good_source.closed.is_set()


@pytest.mark.parametrize("phase", ["create", "first_next"])
def test_first_chunk_deadline_retries_and_closes_late_stream(monkeypatch, phase, caplog):
    unblock_evt = threading.Event()
    source = Stream([chunk("late"), chunk(finish="stop")])

    class Blocked(Stream):
        def __next__(self):
            assert unblock_evt.wait(3)
            return next(source)

    late = source if phase == "create" else Blocked([])
    calls = []

    def completion(**kwargs):
        calls.append(time.monotonic())
        if len(calls) == 1:
            if phase == "create":
                assert unblock_evt.wait(3)
            return late
        return Stream([chunk("answer"), chunk(finish="stop")])

    monkeypatch.setattr(litellm, "completion", completion)
    started = time.monotonic()
    try:
        assert L.LLM("openai/test").call("ping") == "answer"
        assert len(calls) == 2
        # 0.1s deadline + 0.5s backoff, well before the blocked provider can return.
        assert 0.1 <= calls[1] - calls[0] < 1.5
        assert time.monotonic() - started < 1.5
        assert "StreamTruncated" in caplog.text
    finally:
        unblock_evt.set()
    assert late.closed.wait(1)


@pytest.mark.parametrize("code", [400, 401, 403, 404, 422])
@pytest.mark.parametrize("during_stream", [False, True])
def test_deterministic_4xx_is_not_retried(monkeypatch, code, during_stream):
    err = litellm.BadRequestError("bad request", model="test", llm_provider="openai")
    err.status_code = code
    stream = Stream([chunk("partial"), err])
    calls = responses(monkeypatch, stream if during_stream else err)
    with pytest.raises(type(err)) as caught:
        L.LLM("openai/test").call("ping")
    assert caught.value is err
    assert len(calls) == 1
    if during_stream:
        assert stream.closed.is_set()


@pytest.mark.parametrize("code", [408, 429, 500, 503])
def test_transient_http_failure_retried_once(monkeypatch, code):
    err = litellm.APIError(code, "temporary", llm_provider="openai", model="test")
    calls = responses(monkeypatch, err, Stream([chunk("answer"), chunk(finish="stop")]))
    assert L.LLM("openai/test").call("ping") == "answer"
    assert len(calls) == 2


def test_second_cut_raises_instead_of_retrying_again(monkeypatch):
    calls = responses(monkeypatch, Stream([]), Stream([]))
    with pytest.raises(L.StreamTruncated):
        L.LLM("openai/test").call("ping")
    assert len(calls) == 2


def test_no_retry_without_backoff_and_first_chunk_room(monkeypatch):
    monkeypatch.setattr(L, "_RETRY_BUDGET_S", 0.5)
    calls = responses(monkeypatch, Stream([]))
    with pytest.raises(L.StreamTruncated):
        L.LLM("openai/test").call("ping")
    assert len(calls) == 1


def test_read_failure_discards_partial_answer(monkeypatch):
    cut = Stream([chunk("discard"), httpx.ReadError("connection cut")])
    calls = responses(monkeypatch, cut, Stream([chunk("answer"), chunk(finish="stop")]))
    assert L.LLM("openai/test").call("ping") == "answer"
    assert len(calls) == 2 and cut.closed.is_set()


def test_usage_tail_failure_keeps_finished_answer(monkeypatch):
    source = Stream([chunk("answer"), chunk(finish="stop"), httpx.ReadError("tail cut")])
    calls = responses(monkeypatch, source)
    assert L.LLM("openai/test").call("ping") == "answer"
    assert len(calls) == 1 and source.closed.is_set()


def test_first_chunk_deadline_does_not_limit_generation(monkeypatch):
    def chunks():
        yield chunk(reasoning="thinking")
        time.sleep(0.15)
        yield chunk("answer")
        yield chunk(finish="length")

    responses(monkeypatch, Stream(chunks()))
    assert L.LLM("openai/test").call("ping") == "answer"


def test_only_first_choice_content_is_returned(monkeypatch):
    responses(monkeypatch, Stream([
        chunk("answer"), chunk("other", index=1), chunk(finish="stop"),
    ]))
    assert L.LLM("openai/test").call("ping") == "answer"


def test_creation_and_first_next_share_one_deadline(monkeypatch):
    monkeypatch.setattr(L, "_FIRST_CHUNK_S", 0.3)
    unblock_evt = threading.Event()
    first_started = threading.Event()

    class Blocked(Stream):
        def __next__(self):
            first_started.set()
            assert unblock_evt.wait(3)
            return chunk("late")

    source = Blocked([])

    def completion(**kwargs):
        time.sleep(0.2)
        return source

    monkeypatch.setattr(litellm, "completion", completion)
    started = time.monotonic()
    try:
        with pytest.raises(L.StreamTruncated, match="no first chunk"):
            L._create_completion(model="openai/test", messages=[])
        elapsed = time.monotonic() - started
        assert first_started.is_set()
        # A separate 0.3s allowance for next() would return at 0.5s or later.
        assert 0.28 <= elapsed < 0.45
    finally:
        unblock_evt.set()
    assert source.closed.wait(1)


def test_elapsed_attempt_time_counts_against_retry_budget(monkeypatch):
    from types import SimpleNamespace

    clock = [0.0]
    calls = []
    monkeypatch.setattr(L, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=time.sleep))

    def completion(**kwargs):
        calls.append(kwargs)
        clock[0] = 4.5  # Only 0.5s of the original 5s budget remains.
        raise litellm.InternalServerError("busy", model="test", llm_provider="openai")

    monkeypatch.setattr(litellm, "completion", completion)
    with pytest.raises(litellm.InternalServerError):
        L.LLM("openai/test").call("ping")
    assert len(calls) == 1


def test_unexpected_request_error_is_not_retried(monkeypatch):
    calls = responses(monkeypatch, ValueError("invalid local input"))
    with pytest.raises(ValueError, match="invalid local input"):
        L.LLM("openai/test").call("ping")
    assert len(calls) == 1


def test_default_first_chunk_s_is_zero_when_env_unset(tmp_path):
    import subprocess
    import sys

    env = {k: v for k, v in os.environ.items() if k != "PAPERVAULT_LIB_FIRST_CHUNK_S"}
    env["PYTHON_DOTENV_DISABLED"] = "1"
    out = subprocess.run(
        [sys.executable, "-c",
         "from papervault.library import llm as L; print(L._FIRST_CHUNK_S)"],
        cwd=tmp_path, env=env, capture_output=True, text=True, check=True,
    )
    assert float(out.stdout.strip().splitlines()[-1]) == 0.0

    opt_in = subprocess.run(
        [sys.executable, "-c",
         "from papervault.library import llm as L; print(L._FIRST_CHUNK_S)"],
        cwd=tmp_path, env={**env, "PAPERVAULT_LIB_FIRST_CHUNK_S": "35"},
        capture_output=True, text=True, check=True,
    )
    assert float(opt_in.stdout.strip().splitlines()[-1]) == 35.0


@pytest.mark.parametrize("first_chunk_s", [0.0, -1.0])
def test_nonpositive_first_chunk_disables_cutoff_in_open_stream(monkeypatch, first_chunk_s):
    monkeypatch.setattr(L, "_FIRST_CHUNK_S", first_chunk_s)

    def slow_chunks():
        time.sleep(0.08)
        yield chunk("answer")
        yield chunk(finish="stop")

    source = Stream(slow_chunks())
    calls = []

    def completion(**kwargs):
        calls.append(kwargs)
        time.sleep(0.08)
        return source

    monkeypatch.setattr(litellm, "completion", completion)
    assert L.LLM("openai/test").call("ping") == "answer"
    assert len(calls) == 1
    assert calls[0]["timeout"] == L._CLIENT_TIMEOUT_S == 900.0
    assert source.closed.is_set()


@pytest.mark.parametrize("first_chunk_s", [0.0, -1.0])
def test_sdk_timeout_keeps_type_when_first_chunk_cutoff_disabled(monkeypatch, first_chunk_s):
    monkeypatch.setattr(L, "_FIRST_CHUNK_S", first_chunk_s)
    monkeypatch.setattr(L, "_RETRY_BUDGET_S", 0.0)
    calls = responses(monkeypatch, TimeoutError("sdk transport timeout"))
    with pytest.raises(TimeoutError, match="sdk transport timeout") as exc_info:
        L.LLM("openai/test").call("ping")
    assert not isinstance(exc_info.value, L.StreamTruncated)
    assert len(calls) == 1


@pytest.mark.parametrize("first_chunk_s", [0.0, -10.0])
def test_nonpositive_first_chunk_admits_transient_retry_inside_budget_and_guards_negative(
    monkeypatch, first_chunk_s,
):
    monkeypatch.setattr(L, "_FIRST_CHUNK_S", first_chunk_s)
    monkeypatch.setattr(L, "_RETRY_BUDGET_S", 5.0)
    calls = responses(
        monkeypatch,
        Stream([chunk("partial")]),
        Stream([chunk("answer"), chunk(finish="stop")]),
    )
    assert L.LLM("openai/test").call("ping") == "answer"
    assert len(calls) == 2

    # With _RETRY_BUDGET_S == 0.5 and delay == 0.5, remaining - delay <= 0.0:
    # negative _FIRST_CHUNK_S must NOT allow retrying past the budget.
    monkeypatch.setattr(L, "_RETRY_BUDGET_S", 0.5)
    exhausted_calls = responses(monkeypatch, Stream([]), Stream([chunk("late"), chunk(finish="stop")]))
    with pytest.raises(L.StreamTruncated):
        L.LLM("openai/test").call("ping")
    assert len(exhausted_calls) == 1


@pytest.mark.parametrize(
    "primary_failure",
    [
        lambda: litellm.RateLimitError("quota", model="glm-5.3-flash", llm_provider="openai"),
        lambda: litellm.Timeout("timeout", model="glm-5.3-flash", llm_provider="openai"),
        lambda: TimeoutError("sdk transport timeout"),
        lambda: litellm.ServiceUnavailableError("503", model="glm-5.3-flash", llm_provider="openai"),
        lambda: Stream([chunk("partial")]),
    ],
)
def test_multi_target_glm_fails_over_immediately_to_gpt_with_litellm_wire_kwargs(
    monkeypatch, caplog, primary_failure,
):
    from papervault.llm_routing import parse_targets

    targets = parse_targets("glm-5.3-flash@high,gpt-6.1-terra@medium")
    slept = []
    monkeypatch.setattr(L.time, "sleep", slept.append)
    calls = responses(
        monkeypatch,
        primary_failure(),
        Stream([chunk("fallback-ok"), chunk(finish="stop")]),
    )
    observations = []
    with caplog.at_level(logging.INFO, logger=L.__name__), L.observe_llm_calls(observations.append):
        client = L.LLM("openai/glm-5.3-flash", targets=targets, max_tokens=512)
        assert client.call("ping") == "fallback-ok"

    assert slept == []
    assert len(calls) == 2
    assert calls[0]["model"] == "openai/glm-5.3-flash"
    assert calls[0]["extra_body"] == {"reasoning_effort": "high"}
    assert calls[0]["max_tokens"] == 512
    assert "reasoning_effort" not in calls[0]
    assert calls[1]["model"] == "openai/gpt-6.1-terra"
    assert calls[1]["extra_body"] == {"reasoning_effort": "medium"}
    assert calls[1]["max_tokens"] == 512
    assert "reasoning_effort" not in calls[1]
    assert any("glm-5.3-flash -> gpt-6.1-terra" in r.getMessage() for r in caplog.records)
    tok = [r.getMessage() for r in caplog.records if r.getMessage().startswith("LLMTOK ")]
    assert len(tok) == 1 and "plane=pl model=gpt-6.1-terra" in tok[0]
    assert len(observations) == 1 and observations[0].degraded is True


def test_library_llm_omits_max_tokens_on_wire_when_none_and_forwards_when_set(monkeypatch):
    from papervault.llm_routing import parse_targets

    calls = responses(
        monkeypatch,
        Stream([chunk("plain-ok"), chunk(finish="stop")]),
        Stream([chunk("target-ok"), chunk(finish="stop")]),
        Stream([chunk("direct-ok"), chunk(finish="stop")]),
        Stream([chunk("capped-ok"), chunk(finish="stop")]),
    )
    assert L.LLM("openai/gpt-6.1-terra").call("p1") == "plain-ok"
    assert "max_tokens" not in calls[0]

    assert L.LLM("openai/gpt-6.1-terra", targets=parse_targets("gpt-6.1-terra@medium")).call("p2") == "target-ok"
    assert "max_tokens" not in calls[1]

    res = L._create_completion(
        model="openai/gpt-6.1-terra",
        messages=[{"role": "user", "content": "p3"}],
        max_tokens=None,
    )
    assert res.choices[0].message.content == "direct-ok"
    assert "max_tokens" not in calls[2]

    assert L.LLM("openai/gpt-6.1-terra", max_tokens=2048).call("p4") == "capped-ok"
    assert calls[3]["max_tokens"] == 2048


def test_multi_target_cooldown_skips_primary_and_marks_degraded_until_expiry(monkeypatch):
    from types import SimpleNamespace
    from papervault.llm_routing import parse_targets

    monkeypatch.setattr(L, "_FIRST_CHUNK_S", 0.0)
    clock = [500.0]
    monkeypatch.setattr(L, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=lambda _: None))
    targets = parse_targets("glm-5.3-flash@high,gpt-6.1-terra@medium")
    calls = responses(
        monkeypatch,
        litellm.RateLimitError("too many requests", model="glm-5.3-flash", llm_provider="openai"),
        Stream([chunk("c1"), chunk(finish="stop")]),
        Stream([chunk("c2"), chunk(finish="stop")]),
        Stream([chunk("c3"), chunk(finish="stop")]),
    )
    client = L.LLM("openai/glm-5.3-flash", targets=targets)
    obs = []
    with L.observe_llm_calls(obs.append):
        assert client.call("p1") == "c1"
        clock[0] = 560.0  # inside 120s cooldown
        assert client.call("p2") == "c2"
        clock[0] = 621.0  # past 120s cooldown -> probe primary again
        assert client.call("p3") == "c3"

    assert [c["model"] for c in calls] == [
        "openai/glm-5.3-flash",
        "openai/gpt-6.1-terra",
        "openai/gpt-6.1-terra",
        "openai/glm-5.3-flash",
    ]
    assert all("max_tokens" not in c for c in calls)
    assert [o.degraded for o in obs] == [True, True, False]


def test_multi_target_fails_over_on_upstream_token_expired_with_quota_cooldown(monkeypatch):
    from types import SimpleNamespace
    from papervault.llm_routing import parse_targets

    monkeypatch.setattr(L, "_FIRST_CHUNK_S", 0.0)
    clock = [900.0]
    monkeypatch.setattr(L, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=lambda _: None))
    targets = parse_targets("gpt-6.1-terra@high,relay-glm-5.3@high")
    calls = responses(
        monkeypatch,
        litellm.BadRequestError(
            'ChatgptException - {"error": {"code": "token_expired", "message": "Your authentication token has expired."}}',
            model="gpt-6.1-terra",
            llm_provider="openai",
        ),
        Stream([chunk("fallback-1"), chunk(finish="stop")]),
        Stream([chunk("fallback-2"), chunk(finish="stop")]),
        Stream([chunk("recovered"), chunk(finish="stop")]),
    )
    client = L.LLM("openai/gpt-6.1-terra", targets=targets)
    assert client.call("p1") == "fallback-1"
    clock[0] = 1200.0  # 300s later: still inside 600s quota/auth-expiry cooldown
    assert client.call("p2") == "fallback-2"
    clock[0] = 1501.0  # past 600s cooldown -> probes primary again
    assert client.call("p3") == "recovered"
    assert [c["model"] for c in calls] == [
        "openai/gpt-6.1-terra",
        "openai/relay-glm-5.3",
        "openai/relay-glm-5.3",
        "openai/gpt-6.1-terra",
    ]


def test_key_pool_does_not_disable_key_on_upstream_token_expired(tmp_path, monkeypatch):
    import json

    keys_file = tmp_path / "llm_keys.json"
    keys_file.write_text(json.dumps([
        {"model": "openai/gpt-6.1-terra", "api_key": "gw-valid-key", "base_url": "http://gw/v1"}
    ]))
    pool = L.KeyPool(keys_file, model_override="gpt-6.1-terra@high")
    err = litellm.AuthenticationError(
        'ChatgptException - {"error": {"code": "token_expired", "message": "Your authentication token has expired."}}',
        model="gpt-6.1-terra",
        llm_provider="openai",
    )
    monkeypatch.setattr(L, "_create_completion", lambda **kwargs: (_ for _ in ()).throw(err))
    with pytest.raises(litellm.AuthenticationError):
        pool.call("ping")
    saved = json.loads(keys_file.read_text())
    assert not saved[0].get("disabled")


@pytest.mark.parametrize(
    "relay_failure",
    [
        lambda: _quota_err(402, "Payment Required: insufficient balance"),
        lambda: _quota_err(403, "预扣费额度失败, 用户剩余额度不足 (insufficient_user_quota)"),
        lambda: _quota_err(400, "Zhipu error", body={"error": {"code": "1308", "message": "limit"}}),
    ],
)
def test_three_tier_glm_to_relay_quota_to_codex_failover_and_cooldown(
    monkeypatch, caplog, relay_failure,
):
    from types import SimpleNamespace
    from papervault.llm_routing import is_model_cooled_down, parse_targets

    monkeypatch.setattr(L, "_FIRST_CHUNK_S", 0.0)
    clock = [700.0]
    monkeypatch.setattr(L, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=lambda _: None))
    targets = parse_targets(
        "glm-5.3-flash@high,relay-glm-5.3-flash@high,gpt-6.1-terra@medium"
    )
    calls = responses(
        monkeypatch,
        litellm.RateLimitError("weekly limit", model="glm-5.3-flash", llm_provider="openai"),
        relay_failure(),
        Stream([chunk("tier3-ok"), chunk(finish="stop")]),
        Stream([chunk("cached-tier3-ok"), chunk(finish="stop")]),
    )
    client = L.LLM("openai/glm-5.3-flash", targets=targets)
    obs = []
    with caplog.at_level(logging.INFO, logger=L.__name__), L.observe_llm_calls(obs.append):
        assert client.call("p1") == "tier3-ok"
        assert is_model_cooled_down("glm-5.3-flash", now=clock[0])
        assert is_model_cooled_down("relay-glm-5.3-flash", now=clock[0])
        clock[0] = 750.0  # inside 120s cooldown for both Tier 1 and Tier 2
        assert client.call("p2") == "cached-tier3-ok"

    assert [c["model"] for c in calls] == [
        "openai/glm-5.3-flash",
        "openai/relay-glm-5.3-flash",
        "openai/gpt-6.1-terra",
        "openai/gpt-6.1-terra",
    ]
    assert [c["extra_body"] for c in calls] == [
        {"reasoning_effort": "high"},
        {"reasoning_effort": "high"},
        {"reasoning_effort": "medium"},
        {"reasoning_effort": "medium"},
    ]
    assert [o.degraded for o in obs] == [True, True]
    msgs = [r.getMessage() for r in caplog.records]
    assert any("glm-5.3-flash -> relay-glm-5.3-flash" in m for m in msgs)
    assert any("relay-glm-5.3-flash -> gpt-6.1-terra" in m for m in msgs)


def _quota_err(status_code: int, message: str, *, body=None):
    err = litellm.APIError(
        status_code=status_code,
        message=message,
        llm_provider="openai",
        model="relay-glm-5.3-flash",
    )
    if body is not None:
        err.body = body
    return err


@pytest.mark.parametrize("code", [400, 401, 403, 422])
def test_multi_target_does_not_fail_over_on_deterministic_4xx(monkeypatch, code):
    from papervault.llm_routing import parse_targets

    err = litellm.BadRequestError("bad", model="glm-5.3-flash", llm_provider="openai")
    err.status_code = code
    calls = responses(monkeypatch, err, Stream([chunk("never"), chunk(finish="stop")]))
    client = L.LLM(
        "openai/glm-5.3-flash",
        targets=parse_targets("glm-5.3-flash@high,gpt-6.1-terra@medium"),
    )
    with pytest.raises(type(err)):
        client.call("ping")
    assert [c["model"] for c in calls] == ["openai/glm-5.3-flash"]


def test_single_target_gpt_role_never_cross_model_falls_back(monkeypatch):
    from papervault.llm_routing import parse_targets

    monkeypatch.setattr(L.time, "sleep", lambda _: None)
    err = litellm.RateLimitError("429", model="gpt-6.1-terra", llm_provider="openai")
    calls = responses(monkeypatch, err, err, Stream([chunk("never"), chunk(finish="stop")]))
    client = L.LLM("openai/gpt-6.1-terra", targets=parse_targets("gpt-6.1-terra@high"))
    with pytest.raises(litellm.RateLimitError):
        client.call("ping")
    assert [c["model"] for c in calls] == ["openai/gpt-6.1-terra", "openai/gpt-6.1-terra"]


@pytest.mark.parametrize("err_factory", [
    lambda: litellm.APIConnectionError("reset by peer", llm_provider="openai", model="glm-5.3-flash"),
    lambda: httpx.RemoteProtocolError("server disconnected"),
    lambda: httpx.ConnectError("connection refused"),
])
def test_multi_target_fails_over_on_connection_and_transport_errors(monkeypatch, err_factory):
    from papervault.llm_routing import parse_targets

    err = err_factory()
    calls = responses(monkeypatch, err, Stream([chunk("recovered"), chunk(finish="stop")]))
    client = L.LLM(
        "openai/glm-5.3-flash",
        targets=parse_targets("glm-5.3-flash@high,gpt-6.1-terra@medium"),
    )
    assert client.call("ping") == "recovered"
    assert [c["model"] for c in calls] == ["openai/glm-5.3-flash", "openai/gpt-6.1-terra"]


def test_llm_call_forwards_explicit_timeout_to_provider(monkeypatch):
    calls = responses(monkeypatch, Stream([chunk("ok"), chunk(finish="stop")]))
    client = L.LLM("openai/gpt-6.1-terra")
    assert client.call("ping", timeout=15.0) == "ok"
    assert len(calls) == 1
    assert 0 < calls[0]["timeout"] <= 15.0


def test_library_multi_target_fails_over_on_model_disabled_400_to_relay_gpt(monkeypatch):
    from papervault.llm_routing import is_model_cooled_down, parse_targets

    err = litellm.BadRequestError(
        "litellm.BadRequestError: Litellm_proxyException - 模型 glm-5.4 已被网关禁用（企业侧多出、当前不使用）",
        model="relay-glm-5.4",
        llm_provider="openai",
    )
    calls = responses(monkeypatch, err, Stream([chunk("relay-ok"), chunk(finish="stop")]))
    client = L.LLM(
        "openai/relay-glm-5.4",
        targets=parse_targets("relay-glm-5.4@max,relay-gpt-6.1-terra@high"),
    )
    assert client.call("ping") == "relay-ok"
    assert [c["model"] for c in calls] == ["openai/relay-glm-5.4", "openai/relay-gpt-6.1-terra"]
    assert is_model_cooled_down("relay-glm-5.4")


def test_library_two_target_hung_primary_bounded_inside_retry_budget_and_fails_over(monkeypatch):
    from types import SimpleNamespace

    from papervault.llm_routing import parse_targets

    clock = [1000.0]
    monkeypatch.setattr(L, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=lambda _: None))
    monkeypatch.setattr(L, "_RETRY_BUDGET_S", 480.0)
    monkeypatch.setattr(L, "_CLIENT_TIMEOUT_S", 900.0)
    monkeypatch.setattr(L, "_FIRST_CHUNK_S", 0.0)

    seen: list[tuple[str, float | None]] = []

    def fake_create(**kw):
        seen.append((kw["model"], kw.get("timeout")))
        if kw["model"] == "openai/gpt-6.1-terra":
            clock[0] += float(kw.get("timeout") or L._CLIENT_TIMEOUT_S)
            raise L.StreamTruncated("no first chunk")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="relay-intent-ok"), finish_reason="stop")],
            usage=None,
            model="relay-gpt-6.1-terra",
            provider="openai",
        )

    monkeypatch.setattr(L, "_create_completion", fake_create)
    client = L.LLM(
        "openai/gpt-6.1-terra",
        targets=parse_targets("gpt-6.1-terra@high,relay-gpt-6.1-terra@high"),
    )
    assert client.call("intent prompt") == "relay-intent-ok"
    assert seen[0] == ("openai/gpt-6.1-terra", pytest.approx(336.0))  # 70% of 480s budget
    assert seen[1][0] == "openai/relay-gpt-6.1-terra"
    assert seen[1][1] is None  # final leg retains default client timeout when caller omitted timeout
