"""MiMo (Xiaomi) LLM wrapper for LightRAG — central hot-reloaded key pool (2026-06-02).

pl and KS share ONE central key file (``PAPERVAULT_LLM_KEYS`` / legacy
``LLM_KEYS_FILE``, default ``<data>/llm_keys.json``) — a JSON array of
``{model, api_key, base_url}`` groups, optionally ``disabled``. Each ``mimo_complete``:
  * HOT-READS the file if its mtime changed (edit the file → next call sees it, no
    restart — add a group to add a key, delete/``disabled`` a group to drop one);
  * uses only ACTIVE groups (has ``api_key`` AND no ``disabled``), ``random.shuffle``s them
    per request and tries them in order, returning the first success — per-request random
    load-balancing, NO cross-request state (no round-robin counter, no cooldown);
  * routes failures by HTTP status: 429 / timeout / 5xx = TRANSIENT → just fail over;
    401 / 403 = PERMANENT (credential rejected) → on the FIRST occurrence AUTO-DISABLES
    that key by writing ``disabled: {at, code, reason}`` into the file (file-locked +
    atomic), so it (and pl, reading the same file) skip it thereafter.
On top of the per-request shuffle sits a small ``_MAX_ROUNDS`` retry-with-backoff (LightRAG
hammers this and has a 360s worker timeout). If the key file is missing/broken it falls back
to the old ``MIMO_API_KEY_*`` env (kept for config-slip resilience).

pl ALSO writes this file: we use the SAME lock filename (``<file>.lock``) and the SAME
``disabled`` schema so concurrent writes from both processes are safe + mutually understood.

Gateway mode (Phase 1B, ``KS_USE_GATEWAY=1``, DEFAULT OFF — docs/history/2026-06-04-gateway/2026-06-04-llm-gateway.md §9b):
when set, ``mimo_complete`` instead calls the running LiteLLM proxy (``KS_GATEWAY_URL``,
default ``http://127.0.0.1:4000/v1``, with virtual key ``KS_VIRTUAL_KEY``). The proxy owns the real
keys + key failover/cooldown/401-disable, so there is NO shuffle / _MAX_ROUNDS; KS adds only a
bounded, budgeted retry of TRANSIENT failures (issue #102) and the gateway-unreachable backoff,
all inside the caller's outer deadline. The default (unset / "0") path is BYTE-FOR-BYTE the
KeyPool behavior below; gateway mode is a thin, reversible branch (unset env + restart to fall back).

Streaming (issue #100, 2026-09-02): BOTH paths stream the completion and join the deltas back into
the returned str (``_create_completion``) — the relay behind the gateway kills any request that is
silent for ~120 s, which a long extraction chunk routinely is; a stream is never silent. Accounting
(LLMTOK) still gets real token counts via ``stream_options.include_usage``. ``KS_LLM_STREAM=0`` is
the boot-time kill switch back to the plain call. Since issue #102 the gateway path also retries
TRANSIENT failures a bounded number of times inside a wall-clock budget, and when a positive
``KS_LLM_FIRST_CHUNK_S`` is configured (default ``0``, disabled) gives up on a stream whose first
chunk does not arrive within that deadline.

Interface compatible with LightRAG's llm_model_func signature (DO NOT CHANGE):
    async def llm_func(prompt, system_prompt=None, history_messages=[], **kwargs) -> str
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import random
import threading
import time
from pathlib import Path
from typing import Any

import httpx
from openai import APIConnectionError, APITimeoutError, AsyncOpenAI

from papervault import config
from papervault.llm_routing import (
    ModelTarget,
    clear_fallback_cooldowns as clear_fallback_cooldowns,
    is_model_cooled_down,
    is_model_unavailable_error,
    is_quota_exhaustion_error,
    is_upstream_auth_expired_error,
    openai_wire_kwargs,
    parse_targets,
    record_model_cooldown,
    route,
)
from papervault.llm_usage import log_usage

logger = logging.getLogger(__name__)

# Central key file (shared with the library plane). Path + provider settings come from
# papervault.config (one .env). The key-pool file is a generic {model, api_key, base_url}
# array — nothing here is tied to a specific provider.
_KEYS_FILE = config.LLM_KEYS_FILE

# A litellm-form model may carry a provider prefix ("openai/<model>"); the raw OpenAI SDK
# (what the knowledge plane uses) wants the bare name, so we strip a leading provider prefix.
_DEFAULT_MODEL = route("synth")
_DEFAULT_BASE = config.LLM_BASE_URL

# Permanent (auto-disable) vs transient (just fail over) HTTP statuses.
_PERMANENT_CODES = {401, 403}

# Retry the full (re-shuffled) active set this many times, with exponential backoff (+ jitter)
# between rounds, before giving up — guards a transient all-endpoints-busy / 429 moment. Sits ON
# TOP of the per-request random.shuffle selection (NOT the old sequential round-robin counter).
# NOTE (gateway must-fix, docs/history/2026-06-04-gateway/2026-06-04-llm-gateway.md): the per-attempt timeout is now the
# CALLER's per-request `timeout=` (or the long _CLIENT_TIMEOUT backstop), and the REAL LightRAG
# extraction-worker cap is 2×default_llm_timeout = 480s (default 240), NOT the 360s an older
# comment claimed. Making `_MAX_ROUNDS × per_attempt + backoff < 480s` a proven invariant for the
# extraction path is tracked as a gateway must-fix; for now extraction passes no per-attempt
# timeout and relies on LightRAG's worker to cancel (which mimo_complete re-raises cleanly).
_MAX_ROUNDS = 2
_BASE_BACKOFF = 2.0

# Per-attempt observability (2026-06-03). A successful call slower than this is logged (INFO) so
# slow-under-contention calls are visible BEFORE they trip an outer worker timeout; failures +
# cancellations are always logged (WARNING). Grep `mimo ` to see them. env-tunable threshold.
_SLOW_CALL_S = float(os.getenv("KS_SLOW_CALL_LOG_S", "60"))

# Transport-level backstop (Phase 0, 2026-06-04 — see docs/history/2026-06-04-gateway/2026-06-04-llm-gateway.md). The
# AsyncOpenAI client timeout is a LONG dead-connection catch (~15min), NOT a business deadline:
# the SAME client serves short extraction AND a 16k-token synth, so a one-size-short value (the
# old hardcoded 120s) killed every long generation 100%. Per-call BUSINESS deadlines belong to
# the caller — passed as `timeout=` (already whitelisted → forwarded to .create()) or enforced
# by an outer asyncio.wait_for (LightRAG worker for extraction, synth_answer's timeout_s). env-tunable.
_CLIENT_TIMEOUT = float(os.getenv("KS_LLM_CLIENT_TIMEOUT", "900"))
def _optional_int_env(name: str) -> int | None:
    raw = os.getenv(name, "").strip()
    return int(raw) if raw else None


# Omit max_tokens on the wire by default (None) so the transparent LLM Gateway v0.7.3 injects each
# model's official output ceiling (131072 on glm-5.3* / mimo-v2.6-*, 393216 on deepseek-*) while
# codex-subscription ignores max_tokens. Setting KS_LLM_MAX_TOKENS=<int> opts into an explicit
# output ceiling; caller-supplied max_tokens=<int> still takes precedence over _DEFAULT_MAX_TOKENS.
_DEFAULT_MAX_TOKENS: int | None = _optional_int_env("KS_LLM_MAX_TOKENS")
# Jitter added to the inter-round backoff so concurrent workers don't retry in lockstep against
# the same endpoints (thundering-herd / retry-storm guard — the #1 naive-retry mistake).
_BACKOFF_JITTER = float(os.getenv("KS_LLM_BACKOFF_JITTER", "0.75"))
# GATEWAY-path only: when the proxy itself is UNREACHABLE (down/restarting), back off + wait for it
# to return instead of fast-failing (else a brief gateway restart = thundering herd of doc failures).
# Distinct from no-retry-on-slow-key: only APIConnectionError triggers this; timeout/4xx/5xx still surface.
_GW_CONN_MAX_RETRIES = int(os.getenv("KS_GATEWAY_CONN_RETRIES", "6"))
_GW_CONN_BACKOFF_CAP = float(os.getenv("KS_GATEWAY_CONN_BACKOFF_CAP", "15"))
# STREAM every completion and join the deltas back into the str the contract returns (issue #100,
# 2026-09-02). The relay behind the gateway closes any request that sends NO BYTES for ~120 s
# (measured: a plain call dies at 120 s direct, 367 s via the gateway after its 2 retries; a
# streamed call was still alive at 200 s on both paths). Extraction chunks routinely need
# 60–250 s, so a plain call fails ~13 % of the time and every retry re-bills the generation.
# Streaming keeps bytes flowing, so the same call completes. `stream_options.include_usage`
# asks for the trailing usage chunk so LLMTOK accounting keeps real token counts. Kill switch
# (boot-time, `KS_LLM_STREAM=0`) restores the plain call; callers cannot pick — the wrapper's
# return type is str either way.
_STREAM = os.getenv("KS_LLM_STREAM", "1") != "0"
# Transport keys the wrapper owns: stripped from the caller's kwargs AND from extra_body.
_RESERVED_TRANSPORT_KEYS = frozenset({"stream", "stream_options"})
# GATEWAY-path bounded retry of TRANSIENT failures (issue #102). The proxy's own retries cover a
# connection that never opens; what they cannot cover is one bad minute of the relay: a stream
# cut before its first byte, a 5xx / 429, a streamed error event. Measured 2026-09-02: 5 such
# attempts out of 1442 each failed a whole document at the merge stage. Retry those a few times
# with jittered backoff — but only while the whole call can still finish inside the caller's
# cap (`_GW_RETRY_BUDGET_S`, default = LightRAG's worker cap = 2 x KS_LLM_TIMEOUT, 480 s unless
# set). Deterministic 4xx are never retried; a transport timeout (APITimeoutError) is transient.
# ONE default for the per-extraction-call deadline (KS_LLM_TIMEOUT): graph.py derives LightRAG's
# per-worker cap as 2x it, and the retry budget below inherits it — so a clean install (env unset)
# retries only inside the 240 s the worker cap of 480 s leaves room for.
DEFAULT_LLM_TIMEOUT_S = 240
_GW_TRANSIENT_RETRIES = int(os.getenv("KS_GATEWAY_TRANSIENT_RETRIES", "2"))      # -> 3 attempts
_GW_TRANSIENT_BACKOFF_CAP = float(os.getenv("KS_GATEWAY_TRANSIENT_BACKOFF_CAP", "15"))
# ABSOLUTE deadline, measured from the first attempt, within which a retry may still be STARTED
# (with room for any opted-in first-chunk cutoff): elapsed + backoff + max(_FIRST_CHUNK_S, 0.0)
# must fit. It defaults to LightRAG's per-worker cap (2 x KS_LLM_TIMEOUT, the same derivation
# graph.py uses), so a retry can still start after a transport timeout that consumed a whole
# attempt — provided KS_LLM_CLIENT_TIMEOUT sits below that cap minus any positive first-chunk room.
# The attempt itself runs under the caller's cap like any other; sleeps are clipped to the
# remaining time; the gateway-unreachable loop honours the same deadline.


def _retry_budget_default(env) -> float:
    """KS_GATEWAY_RETRY_BUDGET_S, else 2 x KS_LLM_TIMEOUT (LightRAG's per-worker cap)."""
    if env.get("KS_GATEWAY_RETRY_BUDGET_S"):
        return float(env["KS_GATEWAY_RETRY_BUDGET_S"])
    return 2.0 * float(env.get("KS_LLM_TIMEOUT") or DEFAULT_LLM_TIMEOUT_S)


_GW_RETRY_BUDGET_S = _retry_budget_default(os.environ)
# Optional pre-first-chunk cutoff spanning create() AND the first chunk (applies to BOTH paths
# through _create_completion). Default 0 (disabled): reasoning-heavy models behind the gateway
# routinely buffer internal reasoning tokens for >100 s before emitting the first stream chunk,
# while outer deadlines (KS_SYNTH_TIMEOUT_S, KS_LLM_TIMEOUT, _CLIENT_TIMEOUT) govern. Set a
# positive KS_LLM_FIRST_CHUNK_S only behind a relay with a short silent-TCP idle drop.
_FIRST_CHUNK_S = float(os.getenv("KS_LLM_FIRST_CHUNK_S", "0"))
_TRANSIENT_STATUSES = frozenset({408, 429})


def effective_execution_settings() -> dict:
    """Snapshot the values this process actually uses, without credentials.

    These defaults are loaded at startup. Rereading the environment here would
    give a recipe values that the running wrapper does not execute.
    """
    return {
        "max_tokens": _DEFAULT_MAX_TOKENS,
        "client_timeout": _CLIENT_TIMEOUT,
        "stream": _STREAM,
        "first_chunk_seconds": _FIRST_CHUNK_S,
        "use_gateway": config.USE_GATEWAY,
        "direct_max_rounds": _MAX_ROUNDS,
        "direct_base_backoff": _BASE_BACKOFF,
        "direct_backoff_jitter": _BACKOFF_JITTER,
        "gateway_connection_retries": _GW_CONN_MAX_RETRIES,
        "gateway_connection_backoff_cap": _GW_CONN_BACKOFF_CAP,
        "gateway_transient_retries": _GW_TRANSIENT_RETRIES,
        "gateway_transient_backoff_cap": _GW_TRANSIENT_BACKOFF_CAP,
        "gateway_retry_budget_seconds": _GW_RETRY_BUDGET_S,
    }


def _retry_delay(attempt: int, cap: float) -> float:
    """Jittered exponential backoff for retry ``attempt`` (1-based), never above ``cap``."""
    return min((2.0 ** (attempt - 1)) * (0.5 + random.random()), cap)


def _endpoint_label(g: dict) -> str:
    """Short, secret-free endpoint id for logs: last-4 of the key + base-url host (no key body)."""
    k = (g.get("api_key") or "")
    host = (g.get("base_url") or "").split("//", 1)[-1].split("/", 1)[0]
    return f"…{k[-4:]}@{host}"

# OpenAI SDK ChatCompletions.create() accepted kwargs (whitelist).
# LightRAG's internal kwargs are discarded. Caller-supplied reasoning_effort and
# extra_body are excluded so only route-derived openai_wire_kwargs(target) govern them.
_OPENAI_STANDARD_KWARGS = {
    "model",
    "messages",
    "frequency_penalty",
    "logit_bias",
    "logprobs",
    "max_tokens",
    "max_completion_tokens",
    "n",
    "presence_penalty",
    "response_format",
    "seed",
    "stop",
    "stream",
    "temperature",
    "tools",
    "tool_choice",
    "top_logprobs",
    "top_p",
    "user",
    "extra_headers",
    "extra_query",
    "timeout",
}


def _env_fallback_groups() -> list[dict]:
    """Single-endpoint fallback (``PAPERVAULT_LLM_API_KEY`` + base + model) — used ONLY when
    the key-pool file is missing/broken, so the pipeline never hard-fails on a config slip.
    The key-pool file is the primary, multi-key path."""
    if config.LLM_API_KEY:
        return [{
            "model": _DEFAULT_MODEL,
            "api_key": config.LLM_API_KEY,
            "base_url": config.LLM_BASE_URL,
        }]
    return []


def _sdk_model(model: str | None) -> str:
    """Map a shared-file or route ``model`` to its primary bare model ID."""
    m = (model or _DEFAULT_MODEL).strip()
    if "," in m:
        m = m.split(",", 1)[0].strip()
    if "@" in m:
        m = m.split("@", 1)[0].strip()
    if "/" in m:
        m = m.split("/", 1)[1]
    return m


class StreamTruncated(RuntimeError):
    """The stream ended or broke before any chunk carried a ``finish_reason``: the relay's cut,
    a dropped connection (``httpx.ReadTimeout`` / ``RemoteProtocolError`` while iterating — the
    SDK does not normalise those), or a streamed error event. Raised instead of returning a
    partial / empty str, so the callers' existing failure routing (transient fail-over on the
    direct path, attempt-fail + re-raise on the gateway path, synth's bounded retry, LightRAG's
    own retry) sees ONE transient type. The original exception, when there is one, is chained as
    ``__cause__``. Measured 2026-09-02: a cut stream is otherwise indistinguishable from a
    normal end — no error event, just no more chunks."""


class _Collected:
    """A streamed completion joined back into the NON-stream response shape the two call
    paths already consume: ``.choices[0].message.content`` and ``.usage`` (for log_usage)."""

    def __init__(self, content: str, usage: Any, finish_reason: str | None):
        message = type("Message", (), {"content": content})()
        self.choices = [type("Choice", (), {"message": message, "finish_reason": finish_reason})()]
        self.usage = usage


async def _create_completion(client: AsyncOpenAI, model: str, messages: list[dict[str, str]],
                             openai_kwargs: dict[str, Any]) -> Any:
    """ONE chokepoint for the actual ``chat.completions.create``. With ``_STREAM`` (default) it
    streams and joins the ``delta.content`` pieces (reasoning deltas are NOT the answer and are
    dropped; the trailing usage-only chunk is kept for accounting); otherwise it is the plain
    call. A caller-supplied ``stream``/``stream_options`` is overridden either way — the
    contract returns str, never an iterator. A REQUEST-time error (raised by ``create()``
    itself) propagates unchanged, so the callers' status routing (401/403 auto-disable,
    transient fail-over, attempt-fail logging) is untouched; an error while ITERATING, or a
    stream that ends with no finish_reason, is normalised to ``StreamTruncated`` — except after
    the finish chunk, where the complete answer is kept and only the usage is lost."""
    kwargs = {
        k: v
        for k, v in openai_kwargs.items()
        if k not in _RESERVED_TRANSPORT_KEYS and not (k == "max_tokens" and v is None)
    }
    if not _STREAM:
        return await client.chat.completions.create(model=model, messages=messages, **kwargs)
    # One ABSOLUTE deadline for "the first chunk exists": it spans create() (the proxy sends the
    # response headers only once the upstream answers) and the first __anext__().
    t_first = time.monotonic() + _FIRST_CHUNK_S if _FIRST_CHUNK_S > 0 else None
    create = client.chat.completions.create(
        model=model, messages=messages, stream=True,
        stream_options={"include_usage": True}, **kwargs,
    )
    try:
        stream = await (asyncio.wait_for(create, timeout=_FIRST_CHUNK_S) if t_first else create)
    except asyncio.TimeoutError as e:
        raise StreamTruncated(
            f"no first chunk within {_FIRST_CHUNK_S:.0f}s (request not answered)"
        ) from e
    parts: list[str] = []
    usage: Any = None
    finish: str | None = None
    try:
        it = stream.__aiter__()
        waiting_first = t_first is not None
        while True:
            try:
                if waiting_first:
                    chunk = await asyncio.wait_for(it.__anext__(),
                                                   timeout=max(0.0, t_first - time.monotonic()))
                else:
                    chunk = await it.__anext__()
            except StopAsyncIteration:
                break
            except asyncio.TimeoutError as e:
                # Only the FIRST chunk is deadline-bound (see _FIRST_CHUNK_S); once bytes flow
                # the relay's idle timer is no longer the risk and the caller's cap governs.
                raise StreamTruncated(
                    f"no first chunk within {_FIRST_CHUNK_S:.0f}s (relay queue / first-token wait)"
                ) from e
            waiting_first = False
            u = getattr(chunk, "usage", None)
            if u is not None:
                usage = u
            for choice in getattr(chunk, "choices", None) or []:
                # Only the first alternative — the plain path returns choices[0]; with n>1 a
                # stream interleaves the alternatives' chunks and they must not be concatenated.
                if (getattr(choice, "index", 0) or 0) != 0:
                    continue
                piece = getattr(getattr(choice, "delta", None), "content", None)
                if piece:
                    parts.append(piece)
                fr = getattr(choice, "finish_reason", None)
                if fr:
                    finish = fr
    except StreamTruncated:
        raise
    except Exception as e:  # noqa: BLE001 — CancelledError is BaseException, never caught here
        # While ITERATING, openai's AsyncStream reads the body directly and lets transport
        # failures (httpx.ReadTimeout / RemoteProtocolError) and streamed error events (a
        # status-less APIError) through as-is — only request setup is normalised to
        # APIConnectionError. Normalise them here to the one transient type the callers'
        # classifiers know, with the cause chained for the log — UNLESS the answer was already
        # complete: the loop keeps reading past the finish chunk only to pick up the usage
        # chunk, and a failure in that tail must not discard (and re-bill via retry) a finished
        # answer. Then keep the answer and just lose the token counts (LLMTOK logs "?").
        if finish is None:
            raise StreamTruncated(
                f"stream broke after {len(parts)} content pieces: {type(e).__name__}: {e}"
            ) from e
        logger.warning("stream error after finish_reason=%s (%s: %s) — answer kept, usage unavailable",
                       finish, type(e).__name__, e)
    finally:
        # Release the HTTP connection promptly on error/cancellation (the SDK's AsyncStream
        # exposes an async close(); a plain async iterator has nothing to close).
        close = getattr(stream, "close", None)
        if close is not None:
            with contextlib.suppress(Exception):
                res = close()
                if asyncio.iscoroutine(res):
                    await res
    if finish is None:
        # Every completed OpenAI-style stream carries a finish_reason on its last content
        # chunk; none at all means the stream was cut. "" here would be a silent success.
        raise StreamTruncated(
            f"stream ended without a finish_reason after {len(parts)} content pieces "
            f"({sum(len(p) for p in parts)} chars)"
        )
    return _Collected("".join(parts), usage, finish)


def _extract_content(resp: Any, *, has_tools: bool = False) -> str:
    """Extract text content, guarding against empty-after-thinking and length truncation.

    - Empty content on a non-tool response (including ``finish_reason == "length"`` when
      reasoning exhausted the token budget before emitting visible text) raises
      ``StreamTruncated`` so multi-target routes fail over and retries engage rather than
      returning ``""`` and poisoning caches.
    - Non-empty content truncated by ``finish_reason == "length"`` is wrapped in LightRAG's
      ``TruncatedResponse`` (a ``str`` subclass) so callers still receive a ``str`` while
      LightRAG 1.5.7's ``is_truncated_response()`` skips persisting the partial payload.
    """
    choice = resp.choices[0]
    message = choice.message
    content = message.content or ""
    finish = getattr(choice, "finish_reason", None)
    tool_calls = getattr(message, "tool_calls", None)
    if not content.strip() and not has_tools and not tool_calls:
        if finish == "length":
            raise StreamTruncated(
                "response truncated by max_tokens before emitting content (finish_reason=length)"
            )
        raise StreamTruncated(f"empty content response (finish_reason={finish})")
    if finish == "length" and content:
        try:
            from lightrag.utils import TruncatedResponse

            return TruncatedResponse(content)
        except Exception:  # noqa: BLE001 — fallback to plain str if unavailable
            return content
    return content


def _per_target_timeout(
    *,
    is_final: bool,
    n_targets: int,
    caller_timeout: float | None,
    deadline: float,
    budget_s: float | None = None,
    call_deadline: float | None = None,
) -> float | None:
    """Bounded per-target timeout so a hung non-final tier raises APITimeoutError and fails over."""
    if n_targets <= 1:
        if caller_timeout is not None:
            return min(caller_timeout, _CLIENT_TIMEOUT)
        return None
    has_budget = budget_s is None or budget_s > 0
    leg_deadline = call_deadline if call_deadline is not None else deadline
    remaining = max(0.05, leg_deadline - time.monotonic())
    non_final_share = 0.70 if n_targets == 2 else 0.45
    rem_share = 0.70 if n_targets == 2 else 0.60
    if not is_final:
        if caller_timeout is not None:
            cap = min(caller_timeout * non_final_share, _CLIENT_TIMEOUT)
            return min(cap, remaining * rem_share) if has_budget else cap
        if _GW_RETRY_BUDGET_S > 0:
            return min(_GW_RETRY_BUDGET_S * non_final_share, remaining * rem_share, _CLIENT_TIMEOUT)
        return None
    if caller_timeout is not None:
        return min(remaining, _CLIENT_TIMEOUT) if has_budget else min(caller_timeout, _CLIENT_TIMEOUT)
    return None


async def _create_completion_bounded(
    client: AsyncOpenAI,
    model: str,
    messages: list[dict[str, str]],
    attempt_kwargs: dict[str, Any],
    leg_timeout: float | None,
) -> Any:
    """Run ``_create_completion`` with an optional per-target timeout translated to APITimeoutError."""
    if leg_timeout is None:
        return await _create_completion(client, model, messages, attempt_kwargs)
    call_kwargs = {**attempt_kwargs, "timeout": leg_timeout}
    try:
        return await asyncio.wait_for(
            _create_completion(client, model, messages, call_kwargs),
            timeout=leg_timeout,
        )
    except asyncio.TimeoutError as e:
        base_url = str(getattr(client, "base_url", None) or "http://llm-gateway/v1")
        raise APITimeoutError(request=httpx.Request("POST", base_url)) from e


def _error_code(exc: Exception) -> int | None:
    """Best-effort HTTP status from an openai/httpx exception; None if unknown.
    Falls back to the type name (``*AuthenticationError*`` → 401)."""
    code = getattr(exc, "status_code", None)
    if code is None:
        code = getattr(getattr(exc, "response", None), "status_code", None)
    if code is None and "authentication" in type(exc).__name__.lower():
        return 401
    try:
        return int(code) if code is not None else None
    except (ValueError, TypeError):
        return None


def _is_failover_eligible(exc: Exception) -> bool:
    """True iff ``exc`` is transient, quota-exhausted, OAuth-expired, or model-unavailable."""
    code = _error_code(exc)
    if (
        is_quota_exhaustion_error(exc, code)
        or is_upstream_auth_expired_error(exc, code)
        or is_model_unavailable_error(exc, code)
    ):
        return True
    if code is not None:
        return code in _TRANSIENT_STATUSES or 500 <= code <= 599
    return isinstance(exc, (StreamTruncated, APITimeoutError, APIConnectionError, TimeoutError))


class KeyPool:
    """Central hot-reloaded MiMo key pool (see module docstring). Mirrors paper-library's
    ``KeyPool``: mtime-cached hot-read, active-only selection, 401/403 auto-disable written
    back to the shared file with the SAME lock filename + ``disabled`` schema pl uses."""

    def __init__(self, path: Path | str):
        self._path = Path(path)
        self._lock = threading.Lock()
        self._mtime: float | None = -1.0   # sentinel: force the first load
        self._groups: list[dict] = []
        self._clients: dict[tuple, AsyncOpenAI] = {}
        # Gateway-mode (KS_USE_GATEWAY=1) cache: ONE AsyncOpenAI pointing at the LiteLLM proxy
        # (vs the per-(base,key) self._clients above). Lazily built on first gateway call.
        self._gw_client: AsyncOpenAI | None = None
        if not config.USE_GATEWAY:
            self._reload_if_changed()

    # ---- hot-read (mtime-cached) ----
    def _reload_if_changed(self) -> None:
        try:
            mtime: float | None = self._path.stat().st_mtime
        except OSError:
            mtime = None
        if mtime == self._mtime:
            return
        with self._lock:
            if mtime == self._mtime:
                return
            self._groups = self._read_active(mtime)
            self._mtime = mtime

    def _read_active(self, mtime: float | None) -> list[dict]:
        if mtime is None:
            groups = _env_fallback_groups()
            if not groups:
                logger.error("LLM key file %s missing and no PAPERVAULT_LLM_API_KEY fallback",
                             self._path)
            return groups
        try:
            data = json.loads(self._path.read_text())
            if not isinstance(data, list):
                raise ValueError("key file is not a JSON array")
        except Exception as e:  # noqa: BLE001
            logger.error("LLM key file %s unreadable (%s); falling back to env", self._path, e)
            return _env_fallback_groups()
        active = [g for g in data
                  if isinstance(g, dict) and g.get("api_key") and not g.get("disabled")]
        if not active:
            logger.error("LLM key file %s has no active (non-disabled) keys", self._path)
        return active

    def _client(self, g: dict) -> AsyncOpenAI:
        # NB: read AsyncOpenAI off the module (not the import binding) so probe_throughput.py's
        # monkeypatch of ``store.llm.AsyncOpenAI`` is honored.
        import papervault.knowledge.store.llm as _self_mod
        base = g["base_url"]
        key = g["api_key"]
        cache_key = (base, key)
        c = self._clients.get(cache_key)
        if c is None:
            # max_retries=0: the OpenAI SDK's built-in retry (default 2) would retry the SAME endpoint
            # and MULTIPLY the per-attempt timeout (2-3× _CLIENT_TIMEOUT → blows the LightRAG 480s
            # worker on a slow endpoint). We do our OWN cross-key failover (shuffle/_MAX_ROUNDS), so
            # the SDK must NOT retry — one try per endpoint, then mimo_complete fails over. (2026-06-04)
            c = _self_mod.AsyncOpenAI(api_key=key, base_url=base, timeout=_CLIENT_TIMEOUT, max_retries=0)
            self._clients[cache_key] = c
        return c

    def _gateway_client(self) -> AsyncOpenAI:
        # Gateway mode (KS_USE_GATEWAY=1): ONE cached client pointing at the LiteLLM proxy. The
        # proxy holds the real keys + does key failover/cooldown/401-disable; KS talks to it with
        # a virtual key and adds only the bounded transient retry of issue #102. base_url/key are read on first use (env-overridable); same
        # _CLIENT_TIMEOUT transport backstop as the direct path. Read AsyncOpenAI off the module
        # (not the import binding) so a monkeypatch of ``store.llm.AsyncOpenAI`` is honored.
        import papervault.knowledge.store.llm as _self_mod
        c = self._gw_client
        if c is None:
            base = config.GATEWAY_URL
            key = config.GATEWAY_KEY
            # max_retries=0: the OpenAI SDK's built-in retry (default 2) would retry the SAME endpoint
            # and MULTIPLY the per-attempt timeout (2-3× _CLIENT_TIMEOUT → blows the LightRAG 480s
            # worker on a slow endpoint). We do our OWN cross-key failover (shuffle/_MAX_ROUNDS), so
            # the SDK must NOT retry — one try per endpoint, then mimo_complete fails over. (2026-06-04)
            c = _self_mod.AsyncOpenAI(api_key=key, base_url=base, timeout=_CLIENT_TIMEOUT, max_retries=0)
            self._gw_client = c
        return c

    @property
    def active_groups(self) -> list[dict]:
        """The current ACTIVE groups (hot-reloaded). Snapshot copy; caller may shuffle."""
        self._reload_if_changed()
        return list(self._groups)

    # ---- the call: per-request random shuffle, stateless failover, on top a backoff loop ----
    async def complete(
        self,
        prompt: str,
        system_prompt: str | None = None,
        history_messages: list[dict] | None = None,
        **kwargs: Any,
    ) -> str:
        retries = kwargs.pop("retries", None)
        # Omit max_tokens on the wire when both caller max_tokens and _DEFAULT_MAX_TOKENS are None
        # (stripping max_tokens=None if passed); forward explicit caller or KS_LLM_MAX_TOKENS ints.
        effective_max_tokens = kwargs.get("max_tokens")
        if effective_max_tokens is None:
            effective_max_tokens = _DEFAULT_MAX_TOKENS
        if effective_max_tokens is None:
            kwargs.pop("max_tokens", None)
        else:
            kwargs["max_tokens"] = effective_max_tokens
        # Phase 1B (KS_USE_GATEWAY=1, default OFF — docs/history/2026-06-04-gateway/2026-06-04-llm-gateway.md §9b): route to
        # the LiteLLM proxy instead of the in-process KeyPool. The proxy owns key failover/
        # cooldown/401-disable, so gateway mode has no shuffle and no _MAX_ROUNDS — one endpoint,
        # with the bounded transient retry of issue #102. The default (OFF) path below is
        # UNCHANGED. Reversible: unset the env + restart to fall back.
        if config.USE_GATEWAY:
            return await self._complete_via_gateway(
                prompt, system_prompt=system_prompt,
                history_messages=history_messages, retries=retries, **kwargs,
            )
        self._reload_if_changed()
        base_groups = list(self._groups)
        if not base_groups:
            raise RuntimeError(
                f"No active LLM keys (file={self._path}; no PAPERVAULT_LLM_API_KEY fallback)."
            )

        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if history_messages:
            messages.extend(history_messages)
        messages.append({"role": "user", "content": prompt})

        # Standard request parameters only: caller-supplied reasoning_effort / extra_body
        # are excluded so only route-derived openai_wire_kwargs(target) govern them.
        base_kwargs = {k: v for k, v in kwargs.items() if k in _OPENAI_STANDARD_KWARGS}
        model_override = base_kwargs.pop("model", None)
        if model_override is not None:
            override_targets: tuple[ModelTarget, ...] | None = parse_targets(model_override)
            if len(override_targets) > 1:
                return await self._complete_direct_multi_target(
                    base_groups, messages, base_kwargs, override_targets, retries=retries,
                )
        else:
            override_targets = None

        max_rounds = _MAX_ROUNDS if retries is None else max(1, int(retries) + 1)
        last_error: Exception | None = None
        for round_idx in range(max_rounds):
            groups = list(base_groups)
            random.shuffle(groups)   # per-request random order; NO cross-request state
            for g in groups:
                target = (
                    override_targets[0]
                    if override_targets is not None
                    else parse_targets(g.get("model") or _DEFAULT_MODEL)[0]
                )
                wire = openai_wire_kwargs(target)
                model = wire.pop("model")
                attempt_kwargs = {**base_kwargs, **wire}
                ep = _endpoint_label(g)
                t0 = time.monotonic()
                try:
                    client = self._client(g)
                    resp = await _create_completion(client, model, messages, attempt_kwargs)
                    dt = time.monotonic() - t0
                    if dt >= _SLOW_CALL_S:
                        # Slow but OK — the call we want to see before an outer worker timeout kills it.
                        logger.info("mimo slow-ok %.0fs endpoint=%s round=%d", dt, ep, round_idx)
                    log_usage(logger, "ks", target.model, dt, resp)
                    return _extract_content(resp, has_tools=bool(attempt_kwargs.get("tools")))
                except asyncio.CancelledError:
                    # Killed from OUTSIDE (e.g. LightRAG's worker timeout cancels this still-running
                    # call). This is the slow-call-that-got-axed case — log WHERE + how long it ran,
                    # then RE-RAISE (never swallow cancellation).
                    logger.warning("mimo CANCELLED after %.0fs endpoint=%s round=%d "
                                   "(outer timeout / shutdown — call did not finish)",
                                   time.monotonic() - t0, ep, round_idx)
                    raise
                except Exception as e:  # noqa: BLE001 — fail over; auto-disable only on 401/403
                    dt = time.monotonic() - t0
                    last_error = e
                    code = _error_code(e)
                    # Always log the attempt outcome: elapsed + endpoint + HTTP code + error type,
                    # so a slow/timeout-prone build is diagnosable (429 rate-limit vs hung endpoint
                    # vs slow generation, and on which endpoint). Additive only — flow unchanged.
                    logger.warning("mimo attempt-fail %.0fs endpoint=%s code=%s err=%s round=%d",
                                   dt, ep, code, type(e).__name__, round_idx)
                    if (
                        code in _PERMANENT_CODES
                        and not is_quota_exhaustion_error(e, code)
                        and not is_upstream_auth_expired_error(e, code)
                    ):
                        # PERMANENT: disable on first occurrence + drop from this call's pool.
                        await self._disable_key(g["api_key"], code, type(e).__name__)
                        base_groups = [x for x in base_groups
                                       if x.get("api_key") != g["api_key"]]
                    # else TRANSIENT (429 / timeout / 5xx / quota): just fail over, nothing remembered.
                    continue
            if not base_groups:
                break
            if round_idx < max_rounds - 1:
                await asyncio.sleep(_BASE_BACKOFF * (2 ** round_idx) + random.uniform(0, _BACKOFF_JITTER))

        # Chained to the last upstream error so callers can classify it (build breaker, #143).
        raise RuntimeError(
            f"All configured LLM keys failed after {max_rounds} rounds. "
            f"Last error: {type(last_error).__name__}: {last_error}"
        ) from last_error

    async def _complete_direct_multi_target(
        self,
        base_groups: list[dict],
        messages: list[dict[str, str]],
        base_kwargs: dict[str, Any],
        targets: tuple[ModelTarget, ...],
        *,
        retries: int | None = None,
    ) -> str:
        """Multi-target route execution over direct KeyPool endpoints (PAPERVAULT_LLM_GATEWAY=0)."""
        raw_timeout = base_kwargs.pop("timeout", None)
        caller_timeout = float(raw_timeout) if raw_timeout is not None and float(raw_timeout) > 0 else None
        t_call = time.monotonic()
        budget_s = (
            min(caller_timeout, _GW_RETRY_BUDGET_S)
            if caller_timeout is not None
            else _GW_RETRY_BUDGET_S
        )
        deadline = t_call + budget_s
        call_deadline = (t_call + caller_timeout) if caller_timeout is not None else None
        max_rounds = _MAX_ROUNDS if retries is None else max(1, int(retries) + 1)
        for target_idx, target in enumerate(targets):
            is_final = target_idx == len(targets) - 1
            if not is_final and is_model_cooled_down(target.model, now=time.monotonic()):
                continue
            wire = openai_wire_kwargs(target)
            model = wire.pop("model")
            attempt_kwargs = {**base_kwargs, **wire}

            if not is_final:
                groups = list(base_groups)
                random.shuffle(groups)
                primary_failed_transient: Exception | None = None
                primary_t0 = time.monotonic()
                for g in groups:
                    ep = _endpoint_label(g)
                    t0 = time.monotonic()
                    leg_timeout = _per_target_timeout(
                        is_final=False,
                        n_targets=len(targets),
                        caller_timeout=caller_timeout,
                        deadline=deadline,
                        budget_s=budget_s,
                        call_deadline=call_deadline,
                    )
                    try:
                        client = self._client(g)
                        resp = await _create_completion_bounded(
                            client, model, messages, attempt_kwargs, leg_timeout,
                        )
                        dt = time.monotonic() - t0
                        if dt >= _SLOW_CALL_S:
                            logger.info("mimo slow-ok %.0fs endpoint=%s round=0", dt, ep)
                        log_usage(logger, "ks", target.model, dt, resp)
                        return _extract_content(resp, has_tools=bool(attempt_kwargs.get("tools")))
                    except asyncio.CancelledError:
                        logger.warning("mimo CANCELLED after %.0fs endpoint=%s round=0 "
                                       "(outer timeout / shutdown — call did not finish)",
                                       time.monotonic() - t0, ep)
                        raise
                    except Exception as e:  # noqa: BLE001
                        dt = time.monotonic() - t0
                        code = _error_code(e)
                        logger.warning("mimo attempt-fail %.0fs endpoint=%s code=%s err=%s round=0",
                                       dt, ep, code, type(e).__name__)
                        if (
                            code in _PERMANENT_CODES
                            and not is_quota_exhaustion_error(e, code)
                            and not is_upstream_auth_expired_error(e, code)
                        ):
                            await self._disable_key(g["api_key"], code, type(e).__name__)
                            base_groups = [x for x in base_groups
                                           if x.get("api_key") != g["api_key"]]
                            if base_groups:
                                continue
                            raise
                        if _is_failover_eligible(e):
                            primary_failed_transient = e
                            primary_t0 = t0
                            break
                        raise
                if primary_failed_transient is not None:
                    if self._failover_from_primary(
                        primary_failed_transient,
                        ep=f"direct:{target.model}",
                        primary=target.model,
                        fallback=targets[target_idx + 1].model,
                        t0=primary_t0,
                        deadline=deadline,
                        log_attempt=False,
                    ):
                        continue
                    raise primary_failed_transient
                continue

            last_error: Exception | None = None
            for round_idx in range(max_rounds):
                groups = list(base_groups)
                random.shuffle(groups)
                for g in groups:
                    ep = _endpoint_label(g)
                    t0 = time.monotonic()
                    leg_timeout = _per_target_timeout(
                        is_final=True,
                        n_targets=len(targets),
                        caller_timeout=caller_timeout,
                        deadline=deadline,
                        budget_s=budget_s,
                        call_deadline=call_deadline,
                    )
                    try:
                        client = self._client(g)
                        resp = await _create_completion_bounded(
                            client, model, messages, attempt_kwargs, leg_timeout,
                        )
                        dt = time.monotonic() - t0
                        if dt >= _SLOW_CALL_S:
                            logger.info("mimo slow-ok %.0fs endpoint=%s round=%d", dt, ep, round_idx)
                        log_usage(logger, "ks", target.model, dt, resp)
                        return _extract_content(resp, has_tools=bool(attempt_kwargs.get("tools")))
                    except asyncio.CancelledError:
                        logger.warning("mimo CANCELLED after %.0fs endpoint=%s round=%d "
                                       "(outer timeout / shutdown — call did not finish)",
                                       time.monotonic() - t0, ep, round_idx)
                        raise
                    except Exception as e:  # noqa: BLE001
                        dt = time.monotonic() - t0
                        last_error = e
                        code = _error_code(e)
                        logger.warning("mimo attempt-fail %.0fs endpoint=%s code=%s err=%s round=%d",
                                       dt, ep, code, type(e).__name__, round_idx)
                        if (
                            code in _PERMANENT_CODES
                            and not is_quota_exhaustion_error(e, code)
                            and not is_upstream_auth_expired_error(e, code)
                        ):
                            await self._disable_key(g["api_key"], code, type(e).__name__)
                            base_groups = [x for x in base_groups
                                           if x.get("api_key") != g["api_key"]]
                        continue
                if not base_groups:
                    break
                if round_idx < max_rounds - 1:
                    await asyncio.sleep(
                        _BASE_BACKOFF * (2 ** round_idx) + random.uniform(0, _BACKOFF_JITTER)
                    )
            raise RuntimeError(
                f"All configured LLM keys failed after {max_rounds} rounds. "
                f"Last error: {type(last_error).__name__}: {last_error}"
            ) from last_error

    # ---- gateway mode (KS_USE_GATEWAY=1): one proxy endpoint, no shuffle/rounds; bounded transient retry ----
    async def _complete_via_gateway(
        self,
        prompt: str,
        system_prompt: str | None = None,
        history_messages: list[dict] | None = None,
        *,
        retries: int | None = None,
        **kwargs: Any,
    ) -> str:
        """Thin path: build the same messages and whitelist standard request parameters
        as ``complete()``, then ``chat.completions.create`` against the transparent gateway.
        Multi-target routes fail over immediately from a throttled/timed-out non-final primary
        to the next target with process-local cooldown; the final target uses bounded,
        wall-clock-budgeted transient retries (issue #102)."""
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if history_messages:
            messages.extend(history_messages)
        messages.append({"role": "user", "content": prompt})

        base_kwargs = {k: v for k, v in kwargs.items() if k in _OPENAI_STANDARD_KWARGS}
        raw_model = base_kwargs.pop("model", None)
        targets = parse_targets(raw_model or _DEFAULT_MODEL)

        # Preserve caller timeout for bounded per-target budgeting (so a hung non-final target
        # raises APITimeoutError and fails over instead of letting an outer wait_for cancel the
        # whole chain); drop extra_headers intended for direct KeyPool endpoints.
        raw_timeout = base_kwargs.pop("timeout", None)
        caller_timeout = float(raw_timeout) if raw_timeout is not None and float(raw_timeout) > 0 else None
        base_kwargs.pop("extra_headers", None)

        max_transient_retries = _GW_TRANSIENT_RETRIES if retries is None else max(0, int(retries))
        max_conn_retries = (
            _GW_CONN_MAX_RETRIES
            if retries is None
            else min(_GW_CONN_MAX_RETRIES, max(0, int(retries)))
        )
        t_call = time.monotonic()
        budget_s = (
            min(caller_timeout, _GW_RETRY_BUDGET_S)
            if caller_timeout is not None
            else _GW_RETRY_BUDGET_S
        )
        deadline = t_call + budget_s   # ABSOLUTE: spans every attempt and every backoff
        call_deadline = (t_call + caller_timeout) if caller_timeout is not None else None
        for target_idx, target in enumerate(targets):
            is_final = target_idx == len(targets) - 1
            if not is_final and is_model_cooled_down(target.model, now=time.monotonic()):
                continue
            wire = openai_wire_kwargs(target)
            model = wire.pop("model")
            attempt_kwargs = {**base_kwargs, **wire}
            ep = f"gateway:{model}"
            conn_try = 0
            retry_state = {"tries": 0, "sleep": 0.0}   # bounded transient retries (issue #102)
            while True:
                t0 = time.monotonic()
                leg_timeout = _per_target_timeout(
                    is_final=is_final,
                    n_targets=len(targets),
                    caller_timeout=caller_timeout,
                    deadline=deadline,
                    budget_s=budget_s,
                    call_deadline=call_deadline,
                )
                try:
                    client = self._gateway_client()
                    resp = await _create_completion_bounded(
                        client, model, messages, attempt_kwargs, leg_timeout,
                    )
                    dt = time.monotonic() - t0
                    if dt >= _SLOW_CALL_S:
                        # Slow but OK — the call we want to see before an outer worker timeout kills it.
                        logger.info("mimo slow-ok %.0fs endpoint=%s", dt, ep)
                    log_usage(logger, "ks", target.model, dt, resp)
                    return _extract_content(resp, has_tools=bool(attempt_kwargs.get("tools")))
                except asyncio.CancelledError:
                    # Killed from OUTSIDE (LightRAG worker timeout / synth wait_for / shutdown). Log
                    # WHERE + how long, then RE-RAISE (never swallow cancellation).
                    logger.warning("mimo CANCELLED after %.0fs endpoint=%s "
                                   "(outer timeout / shutdown — call did not finish)",
                                   time.monotonic() - t0, ep)
                    raise
                except APIConnectionError as e:
                    # APITimeoutError SUBCLASSES APIConnectionError: transport timeout is an upstream
                    # transient (fails over immediately on non-final primary; bounded retry on final).
                    # Plain APIConnectionError = local gateway itself is unreachable: back off and wait
                    # without marking the primary model cooled down.
                    if isinstance(e, APITimeoutError):
                        if not is_final:
                            if self._failover_from_primary(
                                e,
                                ep=ep,
                                primary=target.model,
                                fallback=targets[target_idx + 1].model,
                                t0=t0,
                                deadline=deadline,
                            ):
                                break
                            raise
                        if not self._gateway_retry(
                            e, ep, t0, deadline, retry_state,
                            max_retries=max_transient_retries, budget_s=budget_s,
                        ):
                            raise
                        await asyncio.sleep(retry_state["sleep"])
                        continue
                    conn_try += 1
                    remaining = deadline - time.monotonic()
                    delay = _retry_delay(conn_try, _GW_CONN_BACKOFF_CAP)
                    if conn_try > max_conn_retries or remaining - delay <= max(_FIRST_CHUNK_S, 0.0):
                        logger.warning("mimo gateway UNREACHABLE after %d conn-retries endpoint=%s "
                                       "(%.0fs of %.0fs budget left) — giving up",
                                       conn_try - 1, ep, max(0.0, remaining), budget_s)
                        raise
                    logger.warning("mimo gateway unreachable (conn err) endpoint=%s — backoff %.1fs (try %d/%d)",
                                   ep, delay, conn_try, max_conn_retries)
                    await asyncio.sleep(delay)
                    continue
                except Exception as e:  # noqa: BLE001
                    if not is_final:
                        if self._failover_from_primary(
                            e,
                            ep=ep,
                            primary=target.model,
                            fallback=targets[target_idx + 1].model,
                            t0=t0,
                            deadline=deadline,
                        ):
                            break
                        raise
                    if not self._gateway_retry(
                        e, ep, t0, deadline, retry_state,
                        max_retries=max_transient_retries, budget_s=budget_s,
                    ):
                        raise
                    await asyncio.sleep(retry_state["sleep"])
                    continue
        raise AssertionError("unreachable: targets is non-empty")

    def _failover_from_primary(
        self,
        e: Exception,
        *,
        ep: str,
        primary: str,
        fallback: str,
        t0: float,
        deadline: float,
        log_attempt: bool = True,
    ) -> bool:
        """Record primary cooldown and decide whether to immediately advance to ``fallback``."""
        dt = time.monotonic() - t0
        code = _error_code(e)
        if log_attempt:
            logger.warning("mimo attempt-fail %.0fs endpoint=%s code=%s err=%s",
                           dt, ep, code, type(e).__name__)
        if not _is_failover_eligible(e):
            return False
        now = time.monotonic()
        ttl = record_model_cooldown(
            primary,
            now=now,
            quota=(
                is_quota_exhaustion_error(e, code)
                or is_upstream_auth_expired_error(e, code)
                or is_model_unavailable_error(e, code)
            ),
        )
        remaining = deadline - now
        if remaining <= max(_FIRST_CHUNK_S, 0.0):
            logger.warning("mimo primary failover skipped (budget exhausted: %.1fs left) "
                           "%s -> %s code=%s err=%s",
                           max(0.0, remaining), primary, fallback, code, type(e).__name__)
            return False
        logger.warning("mimo primary failover %.0fs %s -> %s code=%s err=%s cooldown=%.0fs",
                       dt, primary, fallback, code, type(e).__name__, ttl)
        return True

    def _gateway_retry(
        self,
        e: Exception,
        ep: str,
        t0: float,
        deadline: float,
        state: dict,
        *,
        max_retries: int | None = None,
        budget_s: float | None = None,
    ) -> bool:
        """Log the failed attempt; decide whether it gets one of the bounded TRANSIENT retries
        (issue #102): a stream cut before/while answering (``StreamTruncated``), a transport
        timeout (``APITimeoutError``), non-quota 408/429, 5xx. Deterministic 4xx (400 validation /
        401 / 403 / 404 / 422) and quota-exhaustion responses never do. A retry is granted only if,
        after the backoff, there is still room for its first chunk inside the absolute budget —
        otherwise it would just eat the caller's cap. On True, ``state["sleep"]`` carries the
        backoff to wait before retrying."""
        dt = time.monotonic() - t0
        code = _error_code(e)
        logger.warning("mimo attempt-fail %.0fs endpoint=%s code=%s err=%s",
                       dt, ep, code, type(e).__name__)
        if is_quota_exhaustion_error(e, code):
            return False
        limit = _GW_TRANSIENT_RETRIES if max_retries is None else max_retries
        transient = isinstance(e, (StreamTruncated, APITimeoutError, TimeoutError)) or (
            code is not None and (code in _TRANSIENT_STATUSES or 500 <= code <= 599))
        remaining = deadline - time.monotonic()
        delay = _retry_delay(state["tries"] + 1, _GW_TRANSIENT_BACKOFF_CAP)
        if not (transient and state["tries"] < limit
                and remaining - delay > max(_FIRST_CHUNK_S, 0.0)):
            return False
        state["tries"] += 1
        state["sleep"] = delay
        eff_budget = _GW_RETRY_BUDGET_S if budget_s is None else budget_s
        logger.warning("mimo gateway transient failure (%s) endpoint=%s — retrying in %.1fs "
                       "(try %d/%d, %.0fs of %.0fs budget left)",
                       type(e).__name__, ep, delay, state["tries"], limit,
                       remaining, eff_budget)
        return True

    # ---- 401/403 auto-disable: the only persistent state, written to the shared file ----
    async def _disable_key(self, api_key: str, code: int, reason: str) -> None:
        """Write ``disabled: {at, code, reason}`` for this key. KS is async + this write is
        rare, so we hop to a thread (file lock + atomic replace are blocking I/O)."""
        await asyncio.to_thread(self._disable_key_sync, api_key, code, reason)
        # File changed → force a re-read on the next call (this process + pl both skip it).
        self._mtime = -1.0

    def _disable_key_sync(self, api_key: str, code: int, reason: str) -> None:
        try:
            try:
                from filelock import FileLock
                lock_ctx: Any = FileLock(str(self._path) + ".lock", timeout=10)
            except ImportError:
                lock_ctx = contextlib.nullcontext()
            with lock_ctx:
                data = json.loads(self._path.read_text())
                changed = False
                for g in data:
                    if (isinstance(g, dict) and g.get("api_key") == api_key
                            and not g.get("disabled")):
                        g["disabled"] = {
                            "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            "code": code,
                            "reason": reason,
                        }
                        changed = True
                if changed:
                    tmp = self._path.with_name(self._path.name + ".tmp")
                    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
                    os.replace(tmp, self._path)
                    logger.warning("auto-disabled LLM key …%s in %s (code=%s reason=%s)",
                                   api_key[-4:], self._path.name, code, reason)
        except Exception as e:  # noqa: BLE001 — disabling is best-effort; never crash the call
            logger.error("failed to auto-disable LLM key …%s: %s", api_key[-4:], e)


# One process-wide pool (hot-reloads internally; no cross-request state besides the file).
_pool: KeyPool | None = None
_pool_lock = threading.Lock()


def get_pool() -> KeyPool:
    global _pool
    if _pool is None:
        with _pool_lock:
            if _pool is None:
                _pool = KeyPool(_KEYS_FILE)
    return _pool


def active_endpoint_count() -> int:
    """Number of ACTIVE groups in the central key file (or env fallback). Hot-reloaded.
    This is what ``CONFIG.mimo.valid_endpoint_count`` now reports."""
    return len(get_pool().active_groups)


def pool_model() -> str:
    """The bare model name the SDK should use, from the first active group (or env default).
    This is what ``CONFIG.mimo.model`` now reports (used as LightRAG's ``llm_model_name``)."""
    groups = get_pool().active_groups
    if groups:
        return _sdk_model(groups[0].get("model"))
    return _sdk_model(_DEFAULT_MODEL)


async def mimo_complete(
    prompt: str,
    system_prompt: str | None = None,
    history_messages: list[dict] | None = None,
    **kwargs: Any,
) -> str:
    """Run a chat completion against the central MiMo key pool.

    LightRAG-compatible signature (DO NOT CHANGE). Per request: shuffles the ACTIVE keys and
    tries them in order, returning the first success; 401/403 auto-disables a key in the
    shared file; 429/timeout/5xx just fail over. Raises only if every active key fails.

    If ``KS_USE_GATEWAY=1`` (default off), routes the call to the LiteLLM proxy instead (the
    proxy owns key failover/cooldown; KS retries transient failures a bounded number of times,
    issue #102); same signature, whitelist, and str return.
    """
    return await get_pool().complete(
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        **kwargs,
    )
