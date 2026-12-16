"""On-demand local BGE embedder & reranker worker subprocess (Plan B).

In production (`KS_BGE_WORKER_MODE=subprocess`, the default), the long-lived
`papervault-mcp` server process never imports `torch`, `transformers`,
`sentence_transformers`, or `FlagEmbedding` and never initializes a CUDA
context. Instead, `_BGEWorkerClient` spawns this module as an isolated local
worker (`sys.executable -m papervault.knowledge.store.bge_worker`) on first
embedding or reranking demand and communicates over stdin/stdout using a
strictly non-pickle binary-framed RPC protocol:

    Frame layout:
      [4-byte big-endian uint32 header_len]
      [header_len bytes of UTF-8 JSON header]
      [optional payload_bytes raw bytes (float32 C-contiguous ndarray)]

When idle (`KS_BGE_IDLE_UNLOAD=1`), shutting down the worker process releases
100% of its PyTorch CPU RAM, glibc arenas, and CUDA context (0 MiB idle VRAM)
immediately back to the OS.

CRITICAL: Keep top-level imports in this module strictly lightweight stdlib so
importing `_BGEWorkerClient` in the parent process never loads PyTorch or CUDA,
and so `main()` can redirect fd 1 -> fd 2 before any ML library is imported.
"""
from __future__ import annotations

import atexit
import inspect
import io
import json
import logging
import math
import os
import select
import struct
import subprocess
import sys
import threading
import time
from typing import Any, BinaryIO

log = logging.getLogger("ks.store.bge_worker")

_HEADER_STRUCT = struct.Struct(">I")
_MAX_HEADER_BYTES = 256 * 1024 * 1024
_MAX_PAYLOAD_BYTES = 512 * 1024 * 1024
_EMBED_DIM = 1024
_PIPE_WRITE_CHUNK = 4096
_DEATH_FD_ENV = "_KS_BGE_WORKER_DEATH_FD"
_WORKER_ROLE_ENV = "_KS_BGE_WORKER_ROLE"
_DEFAULT_EMBED_TIMEOUT_S = 180.0
_DEFAULT_RERANK_TIMEOUT_S = 600.0
_DEFAULT_PING_TIMEOUT_S = 30.0
_DEFAULT_CPU_EMBED_THREADS = 6
_CUDA_EMBED_MAX_BATCH_TOKENS = 16384
_CPU_EMBED_MAX_BATCH_TOKENS = 4096
_UNSET = object()


def embed_backend_mode() -> str:
    """Embedding backend (`automodel` default, or `flagembedding` rollback)."""
    raw = os.getenv("KS_BGE_EMBED_BACKEND", "automodel").strip().lower()
    if not raw:
        return "automodel"
    if raw not in ("automodel", "flagembedding"):
        log.warning(
            "Invalid KS_BGE_EMBED_BACKEND=%r (expected 'automodel' or 'flagembedding'); "
            "using 'automodel'",
            raw,
        )
        return "automodel"
    return raw


def is_cpu_device(device: str | None) -> bool:
    """Return True when ``device`` targets CPU execution."""
    return (device or "").strip().lower() == "cpu"


def _read_positive_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
        if value <= 0:
            raise ValueError("must be positive")
        return value
    except ValueError:
        log.warning("Invalid %s=%r; using default %d", name, raw, default)
        return default


def _is_cuda_oom(exc: RuntimeError) -> bool:
    return (
        "out of memory" in str(exc).lower()
        or any(cls.__name__ == "OutOfMemoryError" for cls in type(exc).__mro__)
    )


def _cuda_empty_cache_best_effort() -> None:
    """Release cached PyTorch CUDA allocator blocks without importing torch."""
    torch = sys.modules.get("torch")
    if torch is None:
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 — best-effort cache drop
        pass


def _read_timeout_env(name: str, default: float) -> float | None:
    """Read a positive request timeout from env; <=0 disables; invalid falls back to default."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError("timeout must be finite")
    except ValueError:
        log.warning("Invalid %s=%r; using default %.1fs", name, raw, default)
        return default
    if value <= 0:
        return None
    return value


def _stream_fileno(stream: BinaryIO) -> int | None:
    fileno_fn = getattr(stream, "fileno", None)
    if not callable(fileno_fn):
        return None
    try:
        return int(fileno_fn())
    except (OSError, ValueError, io.UnsupportedOperation):
        return None


# ---------------------------------------------------------------------------
# Binary-framed JSON + raw-bytes RPC helpers (strictly zero-pickle)
# ---------------------------------------------------------------------------

def _write_all(
    stream: BinaryIO,
    data: bytes | memoryview,
    *,
    deadline: float | None = None,
) -> None:
    view = memoryview(data)
    total = view.nbytes
    sent = 0
    fd = _stream_fileno(stream) if deadline is not None else None
    while sent < total:
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Timed out writing BGE worker frame ({sent}/{total} bytes)"
                )
            if fd is not None:
                _, writable, _ = select.select([], [fd], [], remaining)
                if not writable:
                    raise TimeoutError(
                        f"Timed out writing BGE worker frame ({sent}/{total} bytes)"
                    )
                chunk = view[sent : sent + _PIPE_WRITE_CHUNK]
                written = os.write(fd, chunk)
            else:
                written = stream.write(view[sent:])
        else:
            written = stream.write(view[sent:])
        if written is None:
            break
        if written <= 0:
            raise BrokenPipeError("BGE worker pipe closed during write")
        sent += written


def _read_exact(
    stream: BinaryIO,
    n: int,
    *,
    allow_empty_eof: bool = False,
    deadline: float | None = None,
) -> bytes:
    if n == 0:
        return b""
    buf = bytearray()
    fd = _stream_fileno(stream) if deadline is not None else None
    while len(buf) < n:
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Timed out reading BGE worker frame ({len(buf)}/{n} bytes)"
                )
            if fd is not None:
                readable, _, _ = select.select([fd], [], [], remaining)
                if not readable:
                    raise TimeoutError(
                        f"Timed out reading BGE worker frame ({len(buf)}/{n} bytes)"
                    )
                chunk = os.read(fd, n - len(buf))
            else:
                chunk = stream.read(n - len(buf))
        else:
            chunk = stream.read(n - len(buf))
        if not chunk:
            if allow_empty_eof and not buf:
                return b""
            raise EOFError(
                f"Unexpected EOF reading BGE worker frame ({len(buf)}/{n} bytes)"
            )
        buf.extend(chunk)
    return bytes(buf)


def write_frame(
    stream: BinaryIO,
    header: dict[str, Any],
    payload: bytes | bytearray | memoryview = b"",
    *,
    timeout_s: float | None = None,
) -> None:
    """Write one length-prefixed JSON header + optional raw byte payload."""
    payload_view = memoryview(payload) if payload else memoryview(b"")
    if payload_view.nbytes:
        if header.get("payload_bytes") != payload_view.nbytes:
            header = {**header, "payload_bytes": payload_view.nbytes}
    elif header.get("payload_bytes", 0) != 0:
        raise ValueError(
            f"Header payload_bytes={header.get('payload_bytes')!r} with empty payload"
        )
    header_bytes = json.dumps(
        header, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    if len(header_bytes) > _MAX_HEADER_BYTES:
        raise ValueError(
            f"BGE worker frame header too large: {len(header_bytes)} bytes"
        )
    if payload_view.nbytes > _MAX_PAYLOAD_BYTES:
        raise ValueError(
            f"BGE worker frame payload too large: {payload_view.nbytes} bytes"
        )
    deadline = (time.monotonic() + timeout_s) if timeout_s is not None else None
    _write_all(stream, _HEADER_STRUCT.pack(len(header_bytes)) + header_bytes, deadline=deadline)
    if payload_view.nbytes:
        _write_all(stream, payload_view, deadline=deadline)
    stream.flush()


def read_frame(
    stream: BinaryIO,
    *,
    timeout_s: float | None = None,
) -> tuple[dict[str, Any], bytes] | None:
    """Read one frame. Returns None on clean EOF at a frame boundary."""
    deadline = (time.monotonic() + timeout_s) if timeout_s is not None else None
    len_bytes = _read_exact(
        stream, _HEADER_STRUCT.size, allow_empty_eof=True, deadline=deadline
    )
    if not len_bytes:
        return None
    (header_len,) = _HEADER_STRUCT.unpack(len_bytes)
    if header_len <= 0 or header_len > _MAX_HEADER_BYTES:
        raise ValueError(f"Invalid BGE worker frame header_len={header_len}")
    header_raw = _read_exact(stream, header_len, deadline=deadline)
    header = json.loads(header_raw.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"BGE worker frame header must be dict, got {type(header).__name__}")
    payload_bytes = int(header.get("payload_bytes", 0))
    if payload_bytes < 0 or payload_bytes > _MAX_PAYLOAD_BYTES:
        raise ValueError(f"Invalid BGE worker frame payload_bytes={payload_bytes}")
    payload = _read_exact(stream, payload_bytes, deadline=deadline) if payload_bytes else b""
    return header, payload


# ---------------------------------------------------------------------------
# Shared rerank OOM-retry helper (used by both worker and in-process fallback)
# ---------------------------------------------------------------------------

def _predict_supports_kwarg(model: Any, kwarg: str) -> bool:
    try:
        sig = inspect.signature(model.predict)
    except (TypeError, ValueError):
        return False
    return kwarg in sig.parameters or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def predict_with_oom_retry(model: Any, pairs: list[tuple[str, str]], initial_batch_size: int) -> Any:
    """CrossEncoder.predict with CUDA-OOM survival (Fix B).

    Starts at `initial_batch_size` (clamped >= 1) and on a CUDA OOM RuntimeError
    exits the exception frame (releasing GPU tensors bound in the traceback),
    empties the CUDA cache, and steps down through smaller power-of-two batch sizes
    (32->16->8->4->2->1). Non-OOM errors propagate immediately. If even batch_size=1
    OOMs, re-raise that OOM.
    """
    initial = max(1, int(initial_batch_size))
    ladder = list(dict.fromkeys([initial, *(b for b in (32, 16, 8, 4, 2, 1) if b < initial)]))
    extra_kwargs = (
        {"show_progress_bar": False}
        if _predict_supports_kwarg(model, "show_progress_bar")
        else {}
    )
    for idx, bs in enumerate(ladder):
        is_last = idx == len(ladder) - 1
        try:
            return model.predict(pairs, batch_size=bs, **extra_kwargs)
        except RuntimeError as e:  # torch.cuda.OutOfMemoryError is a RuntimeError subclass
            if not _is_cuda_oom(e) or is_last:
                raise
        # Outside `except`: traceback frames and their GPU tensors are now eligible for release.
        _cuda_empty_cache_best_effort()
    raise AssertionError("unreachable: ladder is non-empty")


# ---------------------------------------------------------------------------
# Parent-side thread-safe worker client
# ---------------------------------------------------------------------------

class _BGEWorkerClient:
    """Thread-safe lifecycle & RPC manager for a local BGE worker subprocess."""

    def __init__(
        self,
        *,
        module_name: str = "papervault.knowledge.store.bge_worker",
        role: str = "shared",
    ) -> None:
        self._module_name = module_name
        self._role = role
        self._io_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._death_w: int | None = None
        self._next_id = 0
        self._shutdown_epoch = 0
        self._closing_count = 0

    @property
    def role(self) -> str:
        return self._role

    @property
    def pid(self) -> int | None:
        with self._io_lock:
            proc = self._proc
            if proc is not None and proc.poll() is None:
                return proc.pid
            return None

    def is_running(self) -> bool:
        proc = self._proc
        return proc is not None and proc.poll() is None

    def _effective_device(self) -> str:
        if self._role == "embed":
            return os.getenv("BGE_M3_DEVICE", "cuda:0")
        if self._role == "rerank":
            return os.getenv("BGE_RERANKER_DEVICE", "cuda:0")
        return os.getenv("BGE_M3_DEVICE", "cuda:0")

    def _build_env(self, *, death_fd: int) -> dict[str, str]:
        env = {
            **os.environ,
            "MALLOC_ARENA_MAX": "2",
            "TOKENIZERS_PARALLELISM": "false",
            _DEATH_FD_ENV: str(death_fd),
            _WORKER_ROLE_ENV: self._role,
        }
        if self._role == "embed" and is_cpu_device(self._effective_device()):
            cpu_threads = str(
                _read_positive_int_env("KS_BGE_EMBED_CPU_THREADS", _DEFAULT_CPU_EMBED_THREADS)
            )
            # Hide GPUs completely so a CPU embed worker never initializes a CUDA context (0 MiB VRAM).
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["OMP_NUM_THREADS"] = cpu_threads
            env["OPENBLAS_NUM_THREADS"] = cpu_threads
            env["MKL_NUM_THREADS"] = cpu_threads
            env["TORCH_NUM_THREADS"] = cpu_threads
        else:
            env["OMP_NUM_THREADS"] = "1"
            env["OPENBLAS_NUM_THREADS"] = "1"
            env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        return env

    def _close_death_pipe(self) -> None:
        """Close the parent-death pipe write end at most once (thread-safe)."""
        with self._state_lock:
            fd = self._death_w
            self._death_w = None
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass

    def _ensure_started_locked(self) -> subprocess.Popen[bytes]:
        if self._proc is not None:
            if self._proc.poll() is None:
                return self._proc
            self._close_death_pipe()
            self._close_pipes(self._proc)
            self._proc = None
        death_r, death_w = os.pipe()
        cmd = [sys.executable, "-m", self._module_name]
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=None,
                bufsize=0,
                env=self._build_env(death_fd=death_r),
                pass_fds=(death_r,),
                start_new_session=False,
                close_fds=True,
            )
        except Exception:
            for fd in (death_r, death_w):
                try:
                    os.close(fd)
                except OSError:
                    pass
            raise
        try:
            os.close(death_r)
        except OSError:
            pass
        with self._state_lock:
            self._death_w = death_w
        self._proc = proc
        log.info("spawned BGE %s worker subprocess (pid=%d)", self._role, proc.pid)
        return proc

    @staticmethod
    def _close_pipes(proc: subprocess.Popen[bytes]) -> None:
        for pipe in (proc.stdin, proc.stdout):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass

    def _terminate_and_cleanup_locked(self) -> int | None:
        proc = self._proc
        if proc is None:
            self._close_death_pipe()
            return None
        try:
            self._close_death_pipe()
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=2.0)
                except (OSError, subprocess.TimeoutExpired):
                    try:
                        proc.kill()
                        proc.wait(timeout=2.0)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
            self._close_pipes(proc)
            if proc.poll() is None:
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass
            return proc.returncode
        finally:
            # Only clear self._proc after termination & reaping have completed.
            self._proc = None

    def _request(
        self,
        op: str,
        *,
        timeout_s: float | None = None,
        **params: Any,
    ) -> tuple[dict[str, Any], bytes]:
        # Snapshot shutdown state BEFORE waiting on _io_lock so a request queued
        # behind an active call aborts instead of spawning a new worker after shutdown.
        with self._state_lock:
            if self._closing_count > 0:
                raise RuntimeError(f"BGE worker is shutting down; refusing {op}")
            epoch = self._shutdown_epoch

        with self._io_lock:
            with self._state_lock:
                if self._closing_count > 0 or self._shutdown_epoch != epoch:
                    raise RuntimeError(
                        f"BGE worker shut down while {op} request was queued"
                    )
            reused = self._proc is not None and self._proc.poll() is None
            for attempt in range(2):
                proc = self._ensure_started_locked()
                self._next_id += 1
                req_id = self._next_id
                header = {"id": req_id, "op": op, **params}
                assert proc.stdin is not None and proc.stdout is not None
                try:
                    started = time.monotonic()
                    write_frame(proc.stdin, header, timeout_s=timeout_s)
                    remaining = (
                        max(0.0, timeout_s - (time.monotonic() - started))
                        if timeout_s is not None
                        else None
                    )
                    frame = read_frame(proc.stdout, timeout_s=remaining)
                    if frame is None:
                        raise EOFError("BGE worker closed stdout unexpectedly")
                except TimeoutError as exc:
                    rc = self._terminate_and_cleanup_locked()
                    log.error(
                        "BGE worker timed out after %.1fs during %s (killed, rc=%s)",
                        timeout_s or 0.0,
                        op,
                        rc,
                    )
                    raise TimeoutError(
                        f"BGE worker subprocess timed out after {timeout_s}s during {op}"
                    ) from exc
                except (BrokenPipeError, EOFError, OSError) as exc:
                    rc = self._terminate_and_cleanup_locked()
                    with self._state_lock:
                        shutting_down = (
                            self._closing_count > 0 or self._shutdown_epoch != epoch
                        )
                    if shutting_down:
                        raise RuntimeError(
                            f"BGE worker shut down during {op} (rc={rc})"
                        ) from exc
                    if reused and attempt == 0:
                        log.warning(
                            "BGE worker died before completing %s (rc=%s, %s); "
                            "restarting worker once",
                            op, rc, exc,
                        )
                        reused = False
                        continue
                    raise RuntimeError(
                        f"BGE worker subprocess failed during {op} (rc={rc}): {exc}"
                    ) from exc

                resp, payload = frame
                if resp.get("id") != req_id:
                    rc = self._terminate_and_cleanup_locked()
                    raise RuntimeError(
                        f"BGE worker protocol desync on {op}: expected id={req_id}, "
                        f"got {resp.get('id')!r} (rc={rc})"
                    )
                if not resp.get("ok", False):
                    err_type = resp.get("error_type", "RuntimeError")
                    message = resp.get("message", "unknown error")
                    raise RuntimeError(
                        f"BGE worker {op} error ({err_type}): {message}"
                    )
                return resp, payload
            raise RuntimeError(f"BGE worker subprocess failed during {op}")

    def ping(self, *, timeout_s: float | None | object = _UNSET) -> dict[str, Any]:
        resolved_timeout = (
            _DEFAULT_PING_TIMEOUT_S if timeout_s is _UNSET else timeout_s
        )
        resp, _ = self._request("ping", timeout_s=resolved_timeout)
        return resp

    def embed(
        self,
        texts: list[str],
        *,
        batch_size: int = 32,
        max_length: int = 8192,
        timeout_s: float | None | object = _UNSET,
    ) -> Any:
        import numpy as np

        resolved_timeout = (
            _read_timeout_env("KS_BGE_WORKER_EMBED_TIMEOUT_S", _DEFAULT_EMBED_TIMEOUT_S)
            if timeout_s is _UNSET
            else timeout_s
        )
        resp, payload = self._request(
            "embed",
            timeout_s=resolved_timeout,
            texts=list(texts),
            batch_size=int(batch_size),
            max_length=int(max_length),
        )
        shape = tuple(int(dim) for dim in resp["shape"])
        dtype_name = resp.get("dtype", "float32")
        if dtype_name != "float32":
            raise RuntimeError(f"Unexpected BGE worker embed dtype: {dtype_name!r}")
        expected_bytes = int(np.prod(shape, dtype=np.int64)) * np.dtype(np.float32).itemsize
        if len(payload) != expected_bytes:
            raise RuntimeError(
                f"BGE worker embed payload size mismatch: got {len(payload)} bytes, "
                f"expected {expected_bytes} for shape {shape}"
            )
        return np.frombuffer(payload, dtype=np.float32).reshape(shape).copy()

    def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int | None = None,
        batch_size: int = 32,
        max_length: int = 4096,
        timeout_s: float | None | object = _UNSET,
    ) -> list[dict[str, int | float]]:
        resolved_timeout = (
            _read_timeout_env("KS_BGE_WORKER_RERANK_TIMEOUT_S", _DEFAULT_RERANK_TIMEOUT_S)
            if timeout_s is _UNSET
            else timeout_s
        )
        resp, _ = self._request(
            "rerank",
            timeout_s=resolved_timeout,
            query=query,
            documents=list(documents),
            top_n=top_n,
            batch_size=int(batch_size),
            max_length=int(max_length),
        )
        results = resp.get("results")
        if not isinstance(results, list):
            raise RuntimeError(f"Invalid BGE worker rerank results: {type(results).__name__}")
        return [
            {"index": int(item["index"]), "relevance_score": float(item["relevance_score"])}
            for item in results
        ]

    def _shutdown_locked(self, timeout: float = 5.0) -> bool:
        proc = self._proc
        if proc is None:
            self._close_death_pipe()
            return False
        try:
            was_alive = proc.poll() is None
            if was_alive:
                if proc.stdin is not None:
                    try:
                        self._next_id += 1
                        write_frame(
                            proc.stdin,
                            {"id": self._next_id, "op": "shutdown"},
                            timeout_s=min(timeout, 2.0),
                        )
                    except (BrokenPipeError, OSError, ValueError, TimeoutError):
                        pass
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass
                try:
                    proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    log.warning(
                        "BGE worker (pid=%d) did not exit within %.1fs; closing death pipe + SIGTERM",
                        proc.pid, timeout,
                    )
                    self._close_death_pipe()
                    try:
                        proc.terminate()
                    except OSError:
                        pass
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        log.warning(
                            "BGE worker (pid=%d) ignored SIGTERM; sending SIGKILL",
                            proc.pid,
                        )
                        try:
                            proc.kill()
                            proc.wait(timeout=2.0)
                        except (OSError, subprocess.TimeoutExpired):
                            pass
            self._close_death_pipe()
            self._close_pipes(proc)
            if proc.poll() is None:
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass
            if was_alive:
                log.info(
                    "BGE %s worker subprocess shut down cleanly (pid=%d, rc=%s)",
                    self._role, proc.pid, proc.returncode,
                )
            return was_alive
        finally:
            # Only clear self._proc after the child process has been reaped.
            self._proc = None

    def shutdown(self, timeout: float = 5.0, *, force_if_busy: bool = False) -> bool:
        """Cleanly terminate and reap the worker subprocess. Returns True if it was alive."""
        with self._state_lock:
            self._shutdown_epoch += 1
            self._closing_count += 1
        try:
            acquired = (
                self._io_lock.acquire(timeout=timeout)
                if force_if_busy
                else self._io_lock.acquire()
            )
            if not acquired:
                self._close_death_pipe()
                proc = self._proc
                if proc is not None and proc.poll() is None:
                    log.warning(
                        "BGE worker busy during forced shutdown (pid=%d); terminating",
                        proc.pid,
                    )
                    try:
                        proc.terminate()
                    except OSError:
                        pass
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        try:
                            proc.kill()
                            proc.wait(timeout=2.0)
                        except (OSError, subprocess.TimeoutExpired):
                            pass
                    return True
                return False
            try:
                return self._shutdown_locked(timeout=timeout)
            finally:
                self._io_lock.release()
        finally:
            with self._state_lock:
                self._closing_count -= 1


_EMBED_WORKER = _BGEWorkerClient(role="embed")
_RERANK_WORKER = _BGEWorkerClient(role="rerank")
_DEFAULT_WORKER = _EMBED_WORKER


def get_embed_worker() -> _BGEWorkerClient:
    """Return the process-wide BGE embed worker client singleton."""
    return _EMBED_WORKER


def get_rerank_worker() -> _BGEWorkerClient:
    """Return the process-wide BGE rerank worker client singleton."""
    return _RERANK_WORKER


def get_default_worker() -> _BGEWorkerClient:
    """Return the default (embed) BGE worker client singleton for legacy callers."""
    return _DEFAULT_WORKER


def _atexit_shutdown() -> None:
    for worker in (_EMBED_WORKER, _RERANK_WORKER):
        try:
            worker.shutdown(timeout=5.0, force_if_busy=True)
        except Exception:  # noqa: BLE001 — never fail interpreter exit
            pass


atexit.register(_atexit_shutdown)


# ---------------------------------------------------------------------------
# Worker subprocess implementation (runs ONLY when executed as __main__)
# ---------------------------------------------------------------------------

def _emit_test_stdout_noise(stage: str) -> None:
    """Test-only helper verifying fd-1 stdout redirection protects RPC framing."""
    if (
        os.getenv("KS_BGE_WORKER_TEST_FAKE") == "1"
        and os.getenv("KS_BGE_WORKER_TEST_NOISY_STDOUT") == "1"
    ):
        print(f"[bge_worker noisy python stdout] {stage}", flush=True)
        os.write(1, f"[bge_worker noisy raw fd1 stdout] {stage}\n".encode("utf-8"))


class _FakeEmbedModel:
    """Lightweight deterministic embedder enabled ONLY when KS_BGE_WORKER_TEST_FAKE=1."""

    def encode(
        self, texts: list[str], batch_size: int = 32, max_length: int = 8192
    ) -> dict[str, Any]:
        import numpy as np

        _emit_test_stdout_noise("embed")
        arr = np.full((len(texts), _EMBED_DIM), 0.25, dtype=np.float32)
        for i, text in enumerate(texts):
            if text == "__TEST_RAISE__":
                raise ValueError("simulated worker embed failure")
            if text == "__TEST_OSERROR__":
                raise FileNotFoundError("simulated missing checkpoint")
            if text.startswith("__TEST_SLEEP__:"):
                time.sleep(float(text.split(":", 1)[1]))
            arr[i, 0] = float(len(text))
            arr[i, 1] = float(sum(text.encode("utf-8")) % 1000) / 1000.0
        return {"dense_vecs": arr}


class _FakeRerankModel:
    """Lightweight deterministic reranker enabled ONLY when KS_BGE_WORKER_TEST_FAKE=1."""

    def predict(
        self,
        pairs: list[tuple[str, str]],
        batch_size: int = 32,
        show_progress_bar: bool = False,
    ) -> Any:
        import numpy as np

        _emit_test_stdout_noise("rerank")
        scores: list[float] = []
        for query, doc in pairs:
            if query == "__TEST_RAISE__" or doc == "__TEST_RAISE__":
                raise ValueError("simulated worker rerank failure")
            if query.startswith("__TEST_SLEEP__:"):
                time.sleep(float(query.split(":", 1)[1]))
            elif doc.startswith("__TEST_SLEEP__:"):
                time.sleep(float(doc.split(":", 1)[1]))
            if doc.startswith("score="):
                scores.append(float(doc.split("=", 1)[1].split()[0]))
                continue
            q_words = set(query.lower().split())
            d_words = set(doc.lower().split())
            overlap = len(q_words & d_words) / max(1, len(q_words))
            scores.append(float(overlap))
        return np.array(scores, dtype=np.float32)


def _resolve_local_hf_snapshot(model_path: str) -> str | None:
    """Resolve a HuggingFace repo ID to its cached local snapshot directory with zero network I/O."""
    if os.path.isdir(model_path):
        return model_path
    try:
        from huggingface_hub import snapshot_download

        local_dir = snapshot_download(model_path, local_files_only=True)
        if local_dir and os.path.isdir(local_dir):
            return local_dir
    except Exception:  # noqa: BLE001 — cache miss or offline hub error falls back below
        pass
    return None


def _load_hf_local_first(loader: Any, model_path: str, **kwargs: Any) -> Any:
    """Load strictly from the resolved local HF snapshot first (zero network I/O when cached).

    Passing a local snapshot directory prevents Transformers 4.57+ from making auxiliary
    Hub HTTP probes (`model_info`, `adapter_config.json`, `additional_chat_templates`).
    Falls back to online Hub download when the cache is missing or incomplete (including
    Transformers' `AttributeError` on partial caches with config but missing weights).
    """
    is_explicit_local_dir = os.path.isdir(model_path)
    local_source = _resolve_local_hf_snapshot(model_path)
    if local_source is not None:
        try:
            return loader(local_source, local_files_only=True, **kwargs)
        except (OSError, ValueError, AttributeError):
            if is_explicit_local_dir:
                raise
    else:
        try:
            return loader(model_path, local_files_only=True, **kwargs)
        except (OSError, ValueError, AttributeError):
            if is_explicit_local_dir:
                raise
    return loader(model_path, local_files_only=False, **kwargs)


def _apply_torch_num_threads() -> None:
    raw = os.getenv("TORCH_NUM_THREADS", "").strip()
    if not raw:
        return
    try:
        n = int(raw)
        if n > 0:
            import torch
            torch.set_num_threads(n)
    except Exception:  # noqa: BLE001 — best-effort thread pinning
        pass


class _AutoModelDenseEmbedder:
    """Direct transformers AutoModel dense embedder for BAAI/bge-m3.

    Computes normalized CLS embeddings (numerically identical to
    ``BGEM3FlagModel.encode()['dense_vecs']``) without FlagEmbedding's unused
    sparse/ColBERT heads, tqdm log spam, or its OOM-probe double forward pass.
    """

    def __init__(self, model_path: str, device: str) -> None:
        from transformers import AutoModel, AutoTokenizer

        _apply_torch_num_threads()
        self.device = device
        self.use_fp16 = not is_cpu_device(device)
        self.max_batch_tokens = (
            _CPU_EMBED_MAX_BATCH_TOKENS if is_cpu_device(device) else _CUDA_EMBED_MAX_BATCH_TOKENS
        )
        self.tokenizer = _load_hf_local_first(AutoTokenizer.from_pretrained, model_path)
        model = _load_hf_local_first(AutoModel.from_pretrained, model_path)
        if self.use_fp16:
            model = model.half()
        model.to(device)
        model.eval()
        self.model = model

    def _encode_microbatch(self, batch_texts: list[str], max_length: int) -> Any:
        import torch

        encoded = self.tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        with torch.inference_mode():
            outputs = self.model(**encoded)
            cls_emb = outputs.last_hidden_state[:, 0]
            cls_emb = torch.nn.functional.normalize(cls_emb, p=2, dim=-1)
            return cls_emb.float().cpu().numpy()

    def _encode_group_with_oom_retry(self, group: list[str], max_length: int) -> Any:
        import numpy as np

        try:
            return self._encode_microbatch(group, max_length)
        except RuntimeError as exc:
            if not _is_cuda_oom(exc) or len(group) <= 1:
                raise
        # Outside `except`: failed forward-pass tensors bound in exc.__traceback__ are freed
        # BEFORE emptying CUDA cache and retrying smaller sub-batches.
        _cuda_empty_cache_best_effort()
        mid = len(group) // 2
        left = self._encode_group_with_oom_retry(group[:mid], max_length)
        right = self._encode_group_with_oom_retry(group[mid:], max_length)
        return np.vstack([left, right])

    def _measure_token_lengths(self, texts: list[str], max_length: int) -> list[int]:
        tokenizer = getattr(self, "tokenizer", None)
        if tokenizer is not None:
            encoded = tokenizer(
                texts,
                add_special_tokens=True,
                truncation=True,
                max_length=max_length,
                padding=False,
            )
            return [max(1, len(ids)) for ids in encoded["input_ids"]]
        return [min(max_length, max(1, len(t))) for t in texts]

    def encode(
        self,
        texts: list[str],
        batch_size: int = 32,
        max_length: int = 8192,
    ) -> dict[str, Any]:
        import numpy as np

        if not texts:
            return {"dense_vecs": np.empty((0, _EMBED_DIM), dtype=np.float32)}

        max_bs = max(1, int(batch_size))
        tok_lengths = self._measure_token_lengths(texts, max_length)
        # Group by exact token length (ascending) to minimize padding waste, then unsort back.
        order = sorted(range(len(texts)), key=lambda idx: tok_lengths[idx])

        # Build exact token-budgeted micro-batches (never exceeds max_batch_tokens for multi-item batches).
        batches: list[list[str]] = []
        current: list[str] = []
        current_max_tok = 0
        for orig_idx in order:
            text = texts[orig_idx]
            tok_len = tok_lengths[orig_idx]
            next_max_tok = max(current_max_tok, tok_len)
            if current and (
                len(current) >= max_bs
                or next_max_tok * (len(current) + 1) > self.max_batch_tokens
            ):
                batches.append(current)
                current = [text]
                current_max_tok = tok_len
            else:
                current.append(text)
                current_max_tok = next_max_tok
        if current:
            batches.append(current)

        parts = [self._encode_group_with_oom_retry(batch, max_length) for batch in batches]
        packed = np.vstack(parts).astype(np.float32, copy=False)
        out = np.empty_like(packed)
        for sorted_pos, orig_idx in enumerate(order):
            out[orig_idx] = packed[sorted_pos]
        return {"dense_vecs": out}


def build_embed_model(model_path: str, device: str) -> Any:
    """Construct the configured local BGE-M3 dense embedder (automodel or flagembedding)."""
    backend = embed_backend_mode()
    if backend == "flagembedding":
        _apply_torch_num_threads()
        from FlagEmbedding import BGEM3FlagModel

        return BGEM3FlagModel(
            model_path,
            use_fp16=not is_cpu_device(device),
            devices=[device],
        )
    return _AutoModelDenseEmbedder(model_path, device)


class _WorkerState:
    """Lazy model holder inside the worker subprocess."""

    def __init__(self) -> None:
        self.embed_model: Any = None
        self.rerank_model: Any = None
        self.use_fake = os.getenv("KS_BGE_WORKER_TEST_FAKE") == "1"

    def get_embedder(self) -> Any:
        if self.embed_model is not None:
            return self.embed_model
        if self.use_fake:
            _emit_test_stdout_noise("load_embedder")
            self.embed_model = _FakeEmbedModel()
            return self.embed_model
        from papervault.knowledge.config import CONFIG

        started = time.perf_counter()
        device = os.getenv("BGE_M3_DEVICE", CONFIG.bge_m3.device)
        backend = embed_backend_mode()
        self.embed_model = build_embed_model(CONFIG.bge_m3.model_path, device)
        log.info(
            "bge embedder loaded in %.3fs (backend=%s, device=%s, worker pid=%d)",
            time.perf_counter() - started,
            backend,
            device,
            os.getpid(),
        )
        return self.embed_model

    def get_reranker(self, max_length: int) -> Any:
        if self.rerank_model is not None:
            return self.rerank_model
        if self.use_fake:
            _emit_test_stdout_noise("load_reranker")
            self.rerank_model = _FakeRerankModel()
            return self.rerank_model
        import torch
        from sentence_transformers import CrossEncoder
        from papervault.knowledge.config import CONFIG

        started = time.perf_counter()
        dtype_name = os.getenv("KS_RERANK_DTYPE", "float32")
        device = os.getenv("BGE_RERANKER_DEVICE", CONFIG.bge_reranker.device)
        model_kwargs = (
            {"torch_dtype": getattr(torch, dtype_name)} if dtype_name != "float32" else None
        )
        model = _load_hf_local_first(
            CrossEncoder,
            CONFIG.bge_reranker.model_path,
            device=device,
            max_length=max_length,
            model_kwargs=model_kwargs,
        )
        score = model.predict(
            [("preflight query", "preflight passage")],
            show_progress_bar=False,
        )
        _cuda_empty_cache_best_effort()
        log.info(
            "bge reranker preflight OK (model=%s, device=%s, max_length=%d, dtype=%s, sample_score=%.4f)",
            CONFIG.bge_reranker.model_path,
            device,
            max_length,
            next(model.model.parameters()).dtype,
            float(score[0]),
        )
        log.info(
            "bge reranker loaded in %.3fs (worker pid=%d)",
            time.perf_counter() - started,
            os.getpid(),
        )
        self.rerank_model = model
        return self.rerank_model


def _install_parent_death_guard() -> None:
    """Exit immediately if the parent process dies (including SIGKILL) without polling.

    The parent keeps the write end of an anonymous `os.pipe()` open and passes
    the read end fd via `pass_fds` + `_KS_BGE_WORKER_DEATH_FD`. A daemon thread
    blocks in a single `os.read(death_fd, 1)` syscall (0% CPU, releases the GIL).
    The instant the parent process dies (even via SIGKILL) or closes the pipe,
    `os.read` returns `b""` and the thread immediately calls `os._exit(1)` — even
    if the worker's main thread is blocked inside native C++/CUDA code, and with
    zero false exits when a short-lived spawning thread in the parent terminates.
    """
    raw_fd = os.getenv(_DEATH_FD_ENV, "").strip()
    if not raw_fd.isdigit():
        return
    death_fd = int(raw_fd)

    def _watch_parent_death() -> None:
        try:
            while True:
                data = os.read(death_fd, 1)
                if not data:
                    break
        except OSError:
            pass
        os._exit(1)

    watcher = threading.Thread(
        target=_watch_parent_death,
        name="bge-parent-death-watch",
        daemon=True,
    )
    watcher.start()


def _execute_request(
    state: _WorkerState,
    req: dict[str, Any],
) -> tuple[dict[str, Any], bytes, bool]:
    """Execute one RPC request and return `(response_header, payload_bytes, keep_running)`."""
    req_id = req.get("id")
    op = req.get("op")

    if op == "shutdown":
        return {"id": req_id, "ok": True}, b"", False

    if op == "ping":
        return (
            {
                "id": req_id,
                "ok": True,
                "pid": os.getpid(),
                "role": os.getenv(_WORKER_ROLE_ENV, "shared"),
                "embed_loaded": state.embed_model is not None,
                "rerank_loaded": state.rerank_model is not None,
            },
            b"",
            True,
        )

    if op == "embed":
        import numpy as np

        texts = req.get("texts")
        if not isinstance(texts, list):
            raise TypeError(f"embed texts must be list[str], got {type(texts).__name__}")
        batch_size = int(req.get("batch_size", 32))
        max_length = int(req.get("max_length", 8192))
        if not texts:
            dense = np.empty((0, _EMBED_DIM), dtype=np.float32)
        else:
            model = state.get_embedder()
            try:
                result = model.encode(texts, batch_size=batch_size, max_length=max_length)
                dense = np.ascontiguousarray(result["dense_vecs"], dtype=np.float32)
                if dense.ndim == 1:
                    dense = dense.reshape(1, -1)
            finally:
                _cuda_empty_cache_best_effort()
        raw = dense.tobytes()
        return (
            {
                "id": req_id,
                "ok": True,
                "shape": list(dense.shape),
                "dtype": "float32",
                "payload_bytes": len(raw),
            },
            raw,
            True,
        )

    if op == "rerank":
        query = req.get("query")
        documents = req.get("documents")
        top_n = req.get("top_n")
        batch_size = int(req.get("batch_size", os.getenv("KS_RERANK_BATCH_SIZE", "32")))
        max_length = int(req.get("max_length", os.getenv("KS_RERANK_MAX_LENGTH", "4096")))
        if not isinstance(query, str) or not isinstance(documents, list):
            raise TypeError("rerank requires str query and list[str] documents")
        if not documents:
            return {"id": req_id, "ok": True, "results": []}, b"", True
        model = state.get_reranker(max_length=max_length)
        pairs = [(query, d) for d in documents]
        try:
            scores = predict_with_oom_retry(model, pairs, initial_batch_size=batch_size)
        finally:
            _cuda_empty_cache_best_effort()
        ranked = sorted(range(len(documents)), key=lambda i: float(scores[i]), reverse=True)
        if top_n:
            ranked = ranked[: int(top_n)]
        results = [
            {"index": int(i), "relevance_score": float(scores[i])} for i in ranked
        ]
        return {"id": req_id, "ok": True, "results": results}, b"", True

    raise ValueError(f"Unknown BGE worker op: {op!r}")


def serve_loop(rpc_in: BinaryIO, rpc_out: BinaryIO) -> int:
    """Main stdin/stdout framing loop for the BGE worker."""
    state = _WorkerState()
    while True:
        try:
            frame = read_frame(rpc_in)
        except (EOFError, OSError):
            return 0
        if frame is None:
            return 0
        req, _payload = frame
        req_id = req.get("id")
        try:
            resp_header, resp_payload, keep_running = _execute_request(state, req)
        except Exception as exc:  # noqa: BLE001 — return structured error frame to client
            log.exception("BGE worker error handling op=%r", req.get("op"))
            resp_header = {
                "id": req_id,
                "ok": False,
                "error_type": type(exc).__name__,
                "message": str(exc),
            }
            resp_payload = b""
            keep_running = True
        try:
            write_frame(rpc_out, resp_header, resp_payload)
        except (BrokenPipeError, OSError):
            return 0
        if not keep_running:
            return 0


def main() -> None:
    """Worker entrypoint: isolate RPC fd 1 before importing any heavy libraries."""
    sys.stdout.flush()
    rpc_out_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    logging.basicConfig(
        stream=sys.stderr,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    _install_parent_death_guard()
    _emit_test_stdout_noise("startup")

    rpc_out = os.fdopen(rpc_out_fd, "wb")
    rpc_in = sys.stdin.buffer
    try:
        rc = serve_loop(rpc_in, rpc_out)
    except KeyboardInterrupt:
        rc = 0
    finally:
        try:
            rpc_out.close()
        except OSError:
            pass
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
