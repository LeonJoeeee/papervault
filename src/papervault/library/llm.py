"""LLM configuration — central hot-reloaded key pool (2026-06-02).

The XIAOMI/MiMo path reads a CENTRAL key file (``PAPERVAULT_LLM_KEYS`` / legacy
``LLM_KEYS_FILE``, default ``<data>/llm_keys.json``) shared with
KS — a JSON array of ``{model, api_key, base_url}`` groups. Each ``.call()``:
  * HOT-READS the file if its mtime changed (edit the file → next call sees it,
    no restart — add a group to add a key, delete/``disabled`` a group to drop one);
  * RANDOM-shuffles the ACTIVE (non-``disabled``) groups and tries them in order,
    returning the first success — per-request random load-balancing, NO
    cross-request state (no cooldown);
  * on a PERMANENT error (HTTP 401/403 = bad/expired credential) AUTO-DISABLES that
    key by writing ``disabled: {at, code, reason}`` into the file (file-locked +
    atomic), so it (and KS, reading the same file) skip it thereafter; a TRANSIENT
    error (429 / timeout / 5xx) just fails over with nothing remembered.
If the key file is missing/broken it falls back to the old ``XIAOMI_API_KEY*`` env.
"""

import atexit
import contextlib
import contextvars
import json
import logging
import os
import random
import threading
import time
from concurrent.futures import Future, InvalidStateError
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import httpx
from openai import APIConnectionError, APITimeoutError, OpenAI

from papervault import config
from papervault.llm_routing import (
    ModelTarget,
    clear_fallback_cooldowns as clear_fallback_cooldowns,
    format_targets,
    http_status_code,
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


# Same transport policy as knowledge.store.llm: pre-first-chunk cutoff is disabled
# by default (0) so reasoning-heavy gateway calls are governed by _CLIENT_TIMEOUT_S;
# positive PAPERVAULT_LIB_FIRST_CHUNK_S opts into an early first-chunk deadline for
# short-idle relays. The absolute retry budget admits a retry only when its backoff
# and any positive first-chunk allowance still fit.
_FIRST_CHUNK_S = float(os.getenv("PAPERVAULT_LIB_FIRST_CHUNK_S", "0"))
_RETRY_BUDGET_S = float(os.getenv("PAPERVAULT_LIB_RETRY_BUDGET_S", "480"))
_CLIENT_TIMEOUT_S = 900.0


@dataclass(frozen=True)
class CallObservation:
    """Response disclosure, never a reconstruction from requested routing."""

    model: str
    provider: str
    latency_ms: float
    degraded: bool
    code: str | None = None


_call_observer = contextvars.ContextVar("library_llm_call_observer", default=None)


@contextlib.contextmanager
def observe_llm_calls(callback):
    """Observe calls in this execution context, including copied worker contexts."""
    token = _call_observer.set(callback)
    try:
        yield
    finally:
        _call_observer.reset(token)


def _disclosed(value):
    return value.strip()[:256] if isinstance(value, str) and value.strip() else "unknown"


def _bare_model(model: str) -> str:
    """Strip any legacy ``openai/`` litellm provider prefix for the raw OpenAI SDK."""
    if not model:
        return model
    return model[7:] if model.lower().startswith("openai/") else model


_sdk_clients: dict[tuple[str | None, str | None], OpenAI] = {}
_sdk_clients_lock = threading.Lock()


def _get_openai_client(base_url: str | None, api_key: str | None) -> OpenAI:
    """Return a pooled synchronous OpenAI SDK client (zero litellm thread-pool overhead)."""
    cache_key = (base_url, api_key)
    with _sdk_clients_lock:
        client = _sdk_clients.get(cache_key)
        if client is None:
            client = OpenAI(
                api_key=api_key,
                base_url=base_url,
                timeout=_CLIENT_TIMEOUT_S,
                max_retries=0,
            )
            _sdk_clients[cache_key] = client
        return client


def _close_sdk_clients() -> None:
    with _sdk_clients_lock:
        clients = list(_sdk_clients.values())
        _sdk_clients.clear()
    for client in clients:
        with contextlib.suppress(Exception):
            client.close()


atexit.register(_close_sdk_clients)


def _sdk_create_stream(*, base_url: str | None = None, api_key: str | None = None, **call_kwargs):
    """Open a raw streaming chat completion via the pooled OpenAI SDK client."""
    client = _get_openai_client(base_url, api_key)
    return client.chat.completions.create(**call_kwargs)


class StreamTruncated(RuntimeError):
    """The provider did not finish its streamed answer."""


def _close_stream(stream):
    close = getattr(stream, "close", None)
    if close is not None:
        with contextlib.suppress(Exception):
            close()


def _open_stream(kwargs):
    """Open a streamed completion and read its first chunk on a daemon worker.

    When ``_FIRST_CHUNK_S > 0``, completion creation plus first ``next()`` share one
    wall-clock deadline; when ``<= 0`` (default), no pre-first-chunk cutoff is applied
    and ``_CLIENT_TIMEOUT_S`` governs. An abandoned read closes its late stream itself
    so no executor shutdown can block the timeout or the retry.
    """
    ready = Future()

    def open_first():
        stream = None
        try:
            stream = _sdk_create_stream(**kwargs)
            iterator = iter(stream)
            try:
                first = next(iterator, None)
            except Exception as exc:  # noqa: BLE001 — normalize first-event SSE/read errors
                code = _error_code(exc)
                if (
                    isinstance(exc, (TimeoutError, APITimeoutError, StreamTruncated))
                    or (code is not None and 400 <= code < 500 and code not in {408, 429})
                ):
                    raise
                raise StreamTruncated(
                    f"stream broke before first chunk ({type(exc).__name__})"
                ) from exc
        except BaseException as exc:
            _close_stream(stream)
            with contextlib.suppress(InvalidStateError):
                ready.set_exception(exc)
        else:
            try:
                ready.set_result((stream, iterator, first))
            except InvalidStateError:
                _close_stream(stream)

    first_chunk_s = _FIRST_CHUNK_S
    req_timeout = kwargs.get("timeout")
    if isinstance(req_timeout, (int, float)) and req_timeout > 0:
        first_chunk_s = min(first_chunk_s, req_timeout) if first_chunk_s > 0 else req_timeout
    deadline = time.monotonic() + first_chunk_s if first_chunk_s > 0 else None
    context = contextvars.copy_context()
    threading.Thread(target=context.run, args=(open_first,), daemon=True).start()
    handed_off = False
    try:
        timeout = max(0.0, deadline - time.monotonic()) if deadline is not None else None
        result = ready.result(timeout=timeout)
        handed_off = True
        return result
    except TimeoutError as exc:
        if deadline is None or ready.done():  # A timeout raised by the SDK itself keeps its type.
            raise
        raise StreamTruncated(f"no first chunk within {first_chunk_s:g}s") from exc
    finally:
        if not handed_off and not ready.cancel() and ready.exception() is None:
            # The worker won the race with cancellation: this caller owns cleanup.
            _close_stream(ready.result()[0])


def _create_completion(**kwargs):
    """Join answer deltas and usage, rejecting an EOF without a provider finish."""
    if kwargs.get("max_tokens") is None:
        kwargs.pop("max_tokens", None)
    kwargs.pop("num_retries", None)
    if "model" in kwargs and isinstance(kwargs["model"], str):
        kwargs["model"] = _bare_model(kwargs["model"])
    req_timeout = kwargs.pop("timeout", None)
    effective_timeout = (
        float(req_timeout)
        if isinstance(req_timeout, (int, float)) and req_timeout > 0
        else _CLIENT_TIMEOUT_S
    )
    stream_deadline = (
        time.monotonic() + float(req_timeout)
        if isinstance(req_timeout, (int, float)) and req_timeout > 0
        else None
    )
    stream, iterator, chunk = _open_stream({
        **kwargs, "stream": True, "stream_options": {"include_usage": True},
        "timeout": effective_timeout,
    })
    parts = []
    usage = None
    finish = None
    model = provider = "unknown"
    try:
        while chunk is not None:
            if _disclosed(getattr(chunk, "model", None)) != "unknown":
                model = _disclosed(chunk.model)
            if _disclosed(getattr(chunk, "provider", None)) != "unknown":
                provider = _disclosed(chunk.provider)
            if getattr(chunk, "usage", None) is not None:
                usage = chunk.usage
            for choice in getattr(chunk, "choices", None) or []:
                if (getattr(choice, "index", 0) or 0) != 0:
                    continue
                piece = getattr(getattr(choice, "delta", None), "content", None)
                if piece:
                    parts.append(piece)
                reason = getattr(choice, "finish_reason", None)
                if reason:
                    finish = reason
            if stream_deadline is not None and time.monotonic() >= stream_deadline and finish is None:
                raise TimeoutError(f"stream exceeded timeout of {effective_timeout:g}s")
            chunk = next(iterator, None)
    except Exception as exc:  # noqa: BLE001 — normalize transport/stream errors only
        code = _error_code(exc)
        if code is not None and 400 <= code < 500 and code not in {408, 429}:
            raise
        if finish is None:
            raise StreamTruncated(
                f"stream broke after {len(parts)} content pieces ({type(exc).__name__})"
            ) from exc
        logger.warning("library stream error after finish_reason=%s (%s); answer kept",
                       finish, type(exc).__name__)
    finally:
        _close_stream(stream)
    if finish is None:
        raise StreamTruncated(f"stream ended without a provider finish after {len(parts)} pieces")
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="".join(parts)),
                                 finish_reason=finish)], usage=usage,
        model=model, provider=provider,
    )


def _is_transient(exc):
    code = _error_code(exc)
    if code is not None:
        return code in {408, 429} or 500 <= code <= 599
    return isinstance(
        exc,
        (
            StreamTruncated,
            TimeoutError,
            APITimeoutError,
            APIConnectionError,
            httpx.TimeoutException,
            httpx.TransportError,
        ),
    )


def _is_failover_eligible(exc: Exception) -> bool:
    code = _error_code(exc)
    if (
        is_quota_exhaustion_error(exc, code)
        or is_upstream_auth_expired_error(exc, code)
        or is_model_unavailable_error(exc, code)
    ):
        return True
    if code is not None:
        return code in {408, 429} or 500 <= code <= 599
    return isinstance(
        exc,
        (
            StreamTruncated,
            TimeoutError,
            APITimeoutError,
            APIConnectionError,
            httpx.TimeoutException,
            httpx.TransportError,
        ),
    )


class LLM:
    """Thin native OpenAI-SDK chat client for the library plane.

    Replaces the legacy ``litellm.completion`` wrapper (whose import instantiated
    a permanent 100-worker ``ThreadPoolExecutor``). Uses pooled ``openai.OpenAI``
    clients directly with ``max_retries=0``, matching ``knowledge.store.llm``'s
    wire contract (``openai_wire_kwargs``), response disclosure, streaming join,
    and per-target cooldown failover.
    """

    def __init__(self, model, *, base_url=None, api_key=None, max_tokens=None,
                 num_retries=0, targets: tuple[ModelTarget, ...] | None = None,
                 **_ignored):
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.num_retries = num_retries
        self.targets = tuple(targets) if targets is not None else None

    def call(self, messages, *, timeout: float | None = None, **_ignored):
        started = time.monotonic()
        response = None
        degraded = True
        try:
            response, degraded = self._call(messages, timeout=timeout)
            return response.choices[0].message.content or ""
        finally:
            callback = _call_observer.get()
            if callback is not None:
                observation = CallObservation(
                    model=_disclosed(getattr(response, "model", None)),
                    provider=_disclosed(getattr(response, "provider", None)),
                    latency_ms=(time.monotonic() - started) * 1000,
                    degraded=degraded,
                    code="llm_call_failed" if response is None else None,
                )
                try:
                    callback(observation)
                except Exception:
                    logger.warning("LLM call observation unavailable")

    def _call(self, messages, *, timeout: float | None = None):
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        t0 = time.monotonic()
        budget_s = (
            min(_RETRY_BUDGET_S, float(timeout))
            if isinstance(timeout, (int, float)) and timeout > 0
            else _RETRY_BUDGET_S
        )
        deadline = t0 + budget_s
        call_deadline = (
            t0 + float(timeout)
            if isinstance(timeout, (int, float)) and timeout > 0
            else None
        )

        def _timeout_kw(*, non_final: bool = False) -> dict:
            if non_final and self.targets and len(self.targets) > 1:
                share = 0.70 if len(self.targets) == 2 else 0.45
                if call_deadline is not None:
                    rem = call_deadline - time.monotonic()
                    if rem <= 0:
                        raise TimeoutError(f"LLM call budget of {float(timeout):g}s exhausted")
                    cap = min(float(timeout) * share, _CLIENT_TIMEOUT_S)
                    return {"timeout": min(cap, rem * share) if budget_s > 0 else min(cap, rem)}
                if budget_s > 0:
                    rem = max(0.05, deadline - time.monotonic())
                    return {"timeout": min(budget_s * share, rem * share, _CLIENT_TIMEOUT_S)}
            if call_deadline is None:
                return {}
            rem = call_deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"LLM call budget of {float(timeout):g}s exhausted")
            return {"timeout": min(_CLIENT_TIMEOUT_S, rem)}

        mt_kw = {"max_tokens": self.max_tokens} if self.max_tokens is not None else {}
        if self.targets is None:
            bare_model = _bare_model(self.model)
            for attempt in range(2):
                try:
                    resp = _create_completion(
                        model=bare_model, messages=messages, base_url=self.base_url,
                        api_key=self.api_key, **mt_kw, **_timeout_kw(),
                    )
                    break
                except Exception as exc:  # noqa: BLE001 — retain pool status handling
                    delay = 0.5 + random.random()
                    remaining = deadline - time.monotonic()
                    if (attempt == 1 or not _is_transient(exc)
                            or remaining - delay <= max(_FIRST_CHUNK_S, 0.0)):
                        raise
                    logger.warning("library transient failure (%s); retrying once in %.1fs "
                                   "(%.1fs budget left)", type(exc).__name__, delay, remaining)
                    time.sleep(delay)
            log_usage(logger, "pl", bare_model, time.monotonic() - t0, resp)
            return resp, attempt > 0

        for target_idx, target in enumerate(self.targets):
            is_final = target_idx == len(self.targets) - 1
            if not is_final and is_model_cooled_down(target.model, now=time.monotonic()):
                continue
            wire = openai_wire_kwargs(target)
            if not is_final:
                try:
                    resp = _create_completion(
                        **wire, messages=messages, base_url=self.base_url,
                        api_key=self.api_key, **mt_kw, **_timeout_kw(non_final=True),
                    )
                    log_usage(logger, "pl", target.model, time.monotonic() - t0, resp)
                    return resp, target_idx > 0
                except Exception as exc:  # noqa: BLE001
                    if not _is_failover_eligible(exc):
                        raise
                    now = time.monotonic()
                    code = _error_code(exc)
                    ttl = record_model_cooldown(
                        target.model,
                        now=now,
                        quota=(
                            is_quota_exhaustion_error(exc, code)
                            or is_upstream_auth_expired_error(exc, code)
                            or is_model_unavailable_error(exc, code)
                        ),
                    )
                    remaining = deadline - now
                    fallback_model = self.targets[target_idx + 1].model
                    if remaining <= max(_FIRST_CHUNK_S, 0.0):
                        logger.warning(
                            "library primary failover skipped (budget exhausted: %.1fs left) "
                            "%s -> %s code=%s err=%s",
                            max(0.0, remaining), target.model, fallback_model,
                            code, type(exc).__name__,
                        )
                        raise
                    logger.warning(
                        "library primary failover %s -> %s code=%s err=%s cooldown=%.0fs",
                        target.model, fallback_model, code, type(exc).__name__, ttl,
                    )
                    continue

            for attempt in range(2):
                try:
                    resp = _create_completion(
                        **wire, messages=messages, base_url=self.base_url,
                        api_key=self.api_key, **mt_kw, **_timeout_kw(),
                    )
                    log_usage(logger, "pl", target.model, time.monotonic() - t0, resp)
                    return resp, (target_idx > 0 or attempt > 0)
                except Exception as exc:  # noqa: BLE001
                    delay = 0.5 + random.random()
                    remaining = deadline - time.monotonic()
                    if (attempt == 1 or not _is_transient(exc)
                            or remaining - delay <= max(_FIRST_CHUNK_S, 0.0)):
                        raise
                    logger.warning("library transient failure (%s); retrying once in %.1fs "
                                   "(%.1fs budget left)", type(exc).__name__, delay, remaining)
                    time.sleep(delay)
        raise AssertionError("unreachable: self.targets is non-empty")


def _optional_int_env(name: str) -> int | None:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else None


# Omit max_tokens by default (None) unless PAPERVAULT_LIB_MAX_TOKENS is explicitly set.
_DEFAULT_MAX_TOKENS: int | None = _optional_int_env("PAPERVAULT_LIB_MAX_TOKENS")
_DEFAULT_MODEL = openai_wire_kwargs(parse_targets(route("judge"))[0])["model"]
_DEFAULT_BASE = config.LLM_BASE_URL
_KEYS_FILE = config.LLM_KEYS_FILE

# Permanent (auto-disable) vs transient (just fail over) HTTP statuses.
_PERMANENT_CODES = {401, 403}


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


def _error_code(exc: Exception):
    """Best-effort HTTP status from an LLM/litellm exception; None if unknown.
    Falls back to ``response.status_code`` and type name (``*AuthenticationError*`` → 401)."""
    return http_status_code(exc)


class KeyPool:
    """Central hot-reloaded MiMo key pool (see module docstring). ``.call`` mirrors
    :class:`LLM`.call (parse_intent / judge_* go through ``llm.call``); other attribute
    access delegates to a representative client."""

    def __init__(
        self,
        path,
        max_tokens: int | None = None,
        model_override: str | None = None,
        *,
        targets: tuple[ModelTarget, ...] | None = None,
    ):
        self._path = Path(path)
        self._max_tokens = max_tokens
        self._model_override = model_override   # force a specific route/model (else per-group/default)
        self._targets = (
            tuple(targets)
            if targets is not None
            else (parse_targets(model_override) if model_override is not None else None)
        )
        self._lock = threading.Lock()
        self._mtime = -1.0            # sentinel: force the first load
        self._groups: list[dict] = []
        self._clients: dict[tuple, LLM] = {}
        self._reload_if_changed()

    @property
    def max_tokens(self) -> int | None:
        return self._max_tokens

    # ---- hot-read (mtime-cached) ----
    def _reload_if_changed(self) -> None:
        try:
            mtime = self._path.stat().st_mtime
        except OSError:
            mtime = None
        if mtime == self._mtime:
            return
        with self._lock:
            if mtime == self._mtime:
                return
            self._groups = self._read_active(mtime)
            self._mtime = mtime

    def _read_active(self, mtime) -> list[dict]:
        if mtime is None:
            groups = _env_fallback_groups()
            if not groups:
                logger.error("LLM key file %s missing and no env fallback keys", self._path)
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

    def _client(self, g: dict) -> LLM:
        with self._lock:
            if self._targets is not None:
                wire_model = openai_wire_kwargs(self._targets[0])["model"]
                key = (wire_model, g["base_url"], g["api_key"], self._targets)
                c = self._clients.get(key)
                if c is None:
                    c = LLM(
                        model=wire_model,
                        base_url=g["base_url"],
                        api_key=g["api_key"],
                        max_tokens=self._max_tokens,
                        targets=self._targets,
                    )
                    self._clients[key] = c
                return c
            key = (g.get("model") or _DEFAULT_MODEL, g["base_url"], g["api_key"])
            c = self._clients.get(key)
            if c is None:
                c = LLM(model=key[0], base_url=key[1], api_key=key[2], max_tokens=self._max_tokens)
                self._clients[key] = c
            return c

    # ---- the call: random failover, stateless ----
    def call(self, *args, **kwargs):
        self._reload_if_changed()
        groups = list(self._groups)
        if not groups:
            raise RuntimeError(f"no active LLM keys (file={self._path})")
        random.shuffle(groups)                       # per-request random order; stateless
        last_exc: Exception | None = None
        for g in groups:
            try:
                return self._client(g).call(*args, **kwargs)
            except Exception as e:  # noqa: BLE001 — fail over; auto-disable only on genuine key 401/403
                last_exc = e
                code = _error_code(e)
                if (
                    code in _PERMANENT_CODES
                    and not is_quota_exhaustion_error(e, code)
                    and not is_upstream_auth_expired_error(e, code)
                ):
                    self._disable_key(g["api_key"], code, type(e).__name__)
        raise last_exc                               # every active key failed this call

    # ---- 401 auto-disable: the only persistent state, written to the shared file ----
    def _disable_key(self, api_key: str, code: int, reason: str) -> None:
        try:
            import contextlib
            try:
                from filelock import FileLock
                lock_ctx = FileLock(str(self._path) + ".lock", timeout=10)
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
                            "code": code, "reason": reason,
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

    def __getattr__(self, name):
        if name.startswith("_") or "_path" not in self.__dict__:
            raise AttributeError(name)
        if self._groups:
            return getattr(self._client(self._groups[0]), name)
        raise AttributeError(name)


# One pool per distinct (max_tokens, model) combo, reused (hot-reloads internally).
_pools: dict[tuple, KeyPool] = {}
_pools_lock = threading.Lock()

# Gateway-mode (PAPERVAULT_LLM_GATEWAY=1) cache: one :class:`LLM` per (max_tokens, group) pointed at the
# LiteLLM proxy — same reuse shape as the direct-path pool cache. Phase 3, docs/history/2026-06-04-gateway/2026-06-04-llm-gateway.md.
_gw_llms: dict[tuple, "LLM"] = {}
_gw_lock = threading.Lock()


def _get_llm_via_gateway(mt: int | None, spec: str, targets: tuple[ModelTarget, ...]):
    """PAPERVAULT_LLM_GATEWAY=1 path: an :class:`LLM` pointed at the transparent LLM Gateway.
    Same :class:`LLM` interface + max_tokens passthrough as the direct path, cached per
    ``(max_tokens, spec, base_url)``. ``num_retries=0`` avoids hidden SDK retry stacking."""
    base = config.GATEWAY_URL
    key = config.GATEWAY_KEY
    wire_model = openai_wire_kwargs(targets[0])["model"]
    cache_key = (mt, spec, base)
    with _gw_lock:
        c = _gw_llms.get(cache_key)
        if c is None:
            c = LLM(
                model=wire_model,
                base_url=base,
                api_key=key,
                max_tokens=mt,
                num_retries=0,
                targets=targets,
            )
            _gw_llms[cache_key] = c
        return c


def get_llm(*, max_tokens: int | None = None, model: str | None = None):
    """Shared LLM handle, defaulting to the ``judge`` route; ``intent``, ``gate``, and ``verify``
    pass their own resolved ``route(role)`` target chains.

    ``model`` is parsed via :func:`papervault.llm_routing.parse_targets` into one or more
    concrete :class:`ModelTarget` entries with per-target thinking/effort wire parameters
    and caller-owned primary cooldown failover. Direct :class:`KeyPool` retains its hot
    reload, key failover, and 401/403 credential auto-disable behavior.
    """
    mt = max_tokens if max_tokens is not None else _DEFAULT_MAX_TOKENS
    targets = parse_targets(model or route("judge"))
    spec = format_targets(targets)
    if config.USE_GATEWAY:
        return _get_llm_via_gateway(mt, spec, targets)
    if _KEYS_FILE.exists() or config.LLM_API_KEY:
        with _pools_lock:
            pkey = (mt, spec)
            pool = _pools.get(pkey)
            if pool is None:
                pool = KeyPool(_KEYS_FILE, mt, model_override=spec, targets=targets)
                _pools[pkey] = pool
            return pool
    raise RuntimeError(
        "No LLM credentials. Set PAPERVAULT_LLM_API_KEY (+ PAPERVAULT_LLM_BASE_URL) or "
        "provide a key-pool file at PAPERVAULT_LLM_KEYS. See .env.example."
    )
