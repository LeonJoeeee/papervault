"""Tests for the on-demand local BGE embed & rerank worker subprocess (Plan B).

Runs completely offline with no GPU and no Hugging Face downloads via the
test-only `KS_BGE_WORKER_TEST_FAKE=1` hook. Verifies:
  - Binary-framed JSON + raw float32 RPC round-trips (strictly zero-pickle)
  - OS fd 1 + sys.stdout redirection protects binary framing from noisy libraries
  - Parent process never imports torch / transformers / sentence_transformers / FlagEmbedding
  - Real subprocess embed (exact float32 values + empty batch) and rerank (top_n + pool_cap)
  - Worker error propagation and rerank_failure_count() accounting
  - Thread-safe concurrent embed & rerank serialization
  - Idle unload terminates and reaps the worker PID; next call respawns
  - Worker crash recovery (both already-dead and mid-pipe race), bounded without infinite retry
  - Short-lived spawning thread exit does NOT kill the worker
  - Parent stdin EOF exits the worker cleanly with code 0 (zero orphans)
  - Seamless compatibility with KS_BGE_WORKER_MODE=inprocess and monkeypatched models/getters
"""
from __future__ import annotations

import asyncio
import io
import logging
import os
import struct
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from papervault.knowledge.store import bge_worker, lightrag_init


@pytest.fixture
def isolated_worker(monkeypatch):
    """Provide fresh, isolated embed + rerank worker clients wired into lightrag_init."""
    monkeypatch.setenv("KS_BGE_WORKER_MODE", "subprocess")
    monkeypatch.setenv("KS_BGE_WORKER_TEST_FAKE", "1")
    monkeypatch.delenv("KS_BGE_WORKER_TEST_NOISY_STDOUT", raising=False)

    embed_worker = bge_worker._BGEWorkerClient(role="embed")
    rerank_worker = bge_worker._BGEWorkerClient(role="rerank")
    monkeypatch.setattr(lightrag_init, "_EMBED_WORKER", embed_worker)
    monkeypatch.setattr(lightrag_init, "_RERANK_WORKER", rerank_worker)
    monkeypatch.setattr(lightrag_init, "_BGE_MODEL", None)
    monkeypatch.setattr(lightrag_init, "_BGE_RERANKER", None)
    monkeypatch.setattr(lightrag_init, "_IDLE_UNLOAD_ENABLED", False)
    monkeypatch.setattr(lightrag_init, "_IDLE_UNLOAD_TIMEOUT", 600.0)
    monkeypatch.setattr(lightrag_init, "_EMBED_IDLE_TIMEOUT", None)
    monkeypatch.setattr(lightrag_init, "_RERANK_IDLE_TIMEOUT", None)
    monkeypatch.setattr(lightrag_init, "_EMBED_SEM", None)
    monkeypatch.setattr(lightrag_init, "_RERANK_SEM", None)
    lightrag_init.reset_rerank_failures(reset_sem=True)

    yield embed_worker

    for slot in (lightrag_init._EMBED_IDLE, lightrag_init._RERANK_IDLE):
        with slot.lock:
            slot.cancel_timer_locked()
    embed_worker.shutdown(timeout=5.0, force_if_busy=True)
    rerank_worker.shutdown(timeout=5.0, force_if_busy=True)


# ---------------------------------------------------------------------------
# 1. Binary-framed RPC protocol (zero-pickle)
# ---------------------------------------------------------------------------

def test_framing_roundtrip_json_and_float32_payload():
    arr = np.array([[1.25, -0.5, 3.0], [0.0, 42.5, -7.75]], dtype=np.float32)
    raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
    buf = io.BytesIO()

    bge_worker.write_frame(
        buf,
        {"id": 7, "ok": True, "shape": [2, 3], "dtype": "float32", "payload_bytes": len(raw)},
        raw,
    )
    wire = buf.getvalue()
    # Verify exact wire framing: 4-byte big-endian uint32 header_len + UTF-8 JSON + raw bytes.
    (header_len,) = struct.unpack(">I", wire[:4])
    assert wire[4 : 4 + header_len].startswith(b"{")
    assert wire[4 + header_len :] == raw

    buf.seek(0)
    frame = bge_worker.read_frame(buf)
    assert frame is not None
    header, payload = frame
    assert header["id"] == 7
    assert header["ok"] is True
    assert header["shape"] == [2, 3]
    assert header["payload_bytes"] == len(raw)
    reconstructed = np.frombuffer(payload, dtype=np.float32).reshape(header["shape"]).copy()
    np.testing.assert_array_equal(reconstructed, arr)
    # Clean EOF at next frame boundary returns None.
    assert bge_worker.read_frame(buf) is None


def test_framing_empty_payload_and_truncation_errors():
    buf = io.BytesIO()
    bge_worker.write_frame(buf, {"id": 1, "op": "ping"})
    buf.seek(0)
    header, payload = bge_worker.read_frame(buf)
    assert header == {"id": 1, "op": "ping"}
    assert payload == b""

    # Truncated length prefix (2 of 4 bytes) -> EOFError.
    with pytest.raises(EOFError):
        bge_worker.read_frame(io.BytesIO(b"\x00\x01"))

    # Truncated JSON header -> EOFError.
    with pytest.raises(EOFError):
        bge_worker.read_frame(io.BytesIO(struct.pack(">I", 20) + b'{"id":1'))

    # Truncated binary payload -> EOFError.
    short_hdr = b'{"id":1,"payload_bytes":16}'
    with pytest.raises(EOFError):
        bge_worker.read_frame(io.BytesIO(struct.pack(">I", len(short_hdr)) + short_hdr + b"1234"))

    # Invalid header_len=0 -> ValueError.
    with pytest.raises(ValueError):
        bge_worker.read_frame(io.BytesIO(struct.pack(">I", 0)))

    # Mismatched payload_bytes with empty payload -> ValueError.
    with pytest.raises(ValueError):
        bge_worker.write_frame(io.BytesIO(), {"id": 1, "payload_bytes": 8}, b"")


# ---------------------------------------------------------------------------
# 2. Stdout-redirection guard (Python sys.stdout + raw OS fd 1)
# ---------------------------------------------------------------------------

def test_worker_stdout_redirection_protects_rpc_framing(isolated_worker, monkeypatch):
    monkeypatch.setenv("KS_BGE_WORKER_TEST_NOISY_STDOUT", "1")

    vecs = lightrag_init._bge_encode_sync(["alpha", "beta gamma"])
    assert vecs.shape == (2, 1024)
    assert vecs.dtype == np.float32
    assert vecs[0, 0] == pytest.approx(5.0)
    assert vecs[1, 0] == pytest.approx(10.0)

    ranked = lightrag_init._bge_rerank_sync(
        "solar energetic particles",
        ["unrelated chunk", "solar energetic particles transport", "solar wind"],
        top_n=2,
    )
    assert [r["index"] for r in ranked] == [1, 2]
    assert ranked[0]["relevance_score"] == pytest.approx(1.0)
    assert ranked[1]["relevance_score"] == pytest.approx(1.0 / 3.0)


# ---------------------------------------------------------------------------
# 3. Parent-process torch isolation (clean child interpreter proof)
# ---------------------------------------------------------------------------

def test_parent_process_never_imports_torch_in_subprocess_mode():
    """Prove in a clean Python process that subprocess mode never imports ML stacks."""
    script = """
import asyncio
import sys
import time
import numpy as np
from papervault.knowledge.store import lightrag_init as li

li._IDLE_UNLOAD_ENABLED = True
li._IDLE_UNLOAD_TIMEOUT = 0.05

# Sync + async embed and rerank via real worker subprocess.
v1 = li._bge_encode_sync(["hello world", "space physics"])
assert v1.shape == (2, 1024) and v1.dtype == np.float32
r1 = li._bge_rerank_sync("space physics", ["unrelated", "space physics notes"], top_n=1)
assert r1[0]["index"] == 1

v2 = asyncio.run(li._bge_embed(["async probe"]))
assert v2.shape == (1, 1024) and v2.dtype == np.float32
r2 = asyncio.run(li._bge_rerank("async probe", ["none", "async probe match"], top_n=1))
assert r2[0]["index"] == 1

# Wait for idle unload to terminate both workers without touching torch.
deadline = time.monotonic() + 5.0
while (li._EMBED_WORKER.is_running() or li._RERANK_WORKER.is_running()) and time.monotonic() < deadline:
    time.sleep(0.02)
assert not li._EMBED_WORKER.is_running(), "idle unload did not shut down embed worker"
assert not li._RERANK_WORKER.is_running(), "idle unload did not shut down rerank worker"

# Explicitly shut down after another call too.
v3 = li._bge_encode_sync(["post-reload"])
assert v3.shape == (1, 1024)
assert li.shutdown_bge_worker() is True

forbidden = ("torch", "transformers", "sentence_transformers", "FlagEmbedding")
loaded = [m for m in forbidden if m in sys.modules]
assert not loaded, f"Parent imported forbidden ML modules: {loaded}"
"""
    env = {
        **os.environ,
        "KS_BGE_WORKER_MODE": "subprocess",
        "KS_BGE_WORKER_TEST_FAKE": "1",
    }
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


# ---------------------------------------------------------------------------
# 4. Real subprocess embed, rerank, error propagation, concurrency
# ---------------------------------------------------------------------------

def test_subprocess_embed_exact_values_and_empty_input(isolated_worker):
    texts = ["abc", "solar wind"]
    arr = lightrag_init._bge_encode_sync(texts)
    assert arr.shape == (2, 1024)
    assert arr.dtype == np.float32
    assert arr.flags.writeable  # reconstructed via .copy(), owns its buffer
    for i, text in enumerate(texts):
        assert arr[i, 0] == pytest.approx(float(len(text)))
        expected_c1 = float(sum(text.encode("utf-8")) % 1000) / 1000.0
        assert arr[i, 1] == pytest.approx(expected_c1)
        assert arr[i, 2] == pytest.approx(0.25)

    # Empty input round-trips cleanly to (0, 1024) float32.
    empty = lightrag_init._bge_encode_sync([])
    assert empty.shape == (0, 1024)
    assert empty.dtype == np.float32


def test_subprocess_rerank_respects_top_n_and_pool_cap(isolated_worker, monkeypatch):
    docs = [
        "score=0.20 d0",
        "score=0.95 d1",
        "score=0.50 d2",
        "score=0.99 d3",  # beyond pool_cap=3
        "score=0.88 d4",  # beyond pool_cap=3
    ]
    monkeypatch.setattr(lightrag_init, "_RERANK_POOL_CAP", 3)

    out = lightrag_init._bge_rerank_sync("q", docs, top_n=2)
    assert [r["index"] for r in out] == [1, 2]
    assert [r["relevance_score"] for r in out] == pytest.approx([0.95, 0.50])
    assert all(isinstance(r["index"], int) for r in out)
    assert all(isinstance(r["relevance_score"], float) for r in out)

    # Pool cap never truncates below top_n.
    out_four = asyncio.run(lightrag_init._bge_rerank("q", docs, top_n=4))
    assert [r["index"] for r in out_four] == [3, 1, 2, 0]
    assert len(out_four) == 4

    # top_n=None and top_n=0 keep all documents (within cap).
    monkeypatch.setattr(lightrag_init, "_RERANK_POOL_CAP", 0)
    assert len(lightrag_init._bge_rerank_sync("q", docs, top_n=None)) == 5
    assert len(lightrag_init._bge_rerank_sync("q", docs, top_n=0)) == 5

    # Empty documents short-circuits cleanly.
    assert lightrag_init._bge_rerank_sync("q", [], top_n=5) == []


def test_subprocess_error_propagation_and_rerank_failure_counter(isolated_worker, caplog):
    # Warm up worker to record its PID.
    lightrag_init._bge_encode_sync(["warmup"])
    pid = isolated_worker.pid
    assert pid is not None

    # Embed exceptions (including OSError subclasses like FileNotFoundError) propagate
    # as descriptive RuntimeErrors without killing or exiting the worker.
    with pytest.raises(RuntimeError, match="ValueError.*simulated worker embed failure"):
        lightrag_init._bge_encode_sync(["__TEST_RAISE__"])
    assert isolated_worker.pid == pid
    with pytest.raises(RuntimeError, match="FileNotFoundError.*simulated missing checkpoint"):
        lightrag_init._bge_encode_sync(["__TEST_OSERROR__"])
    assert isolated_worker.pid == pid
    assert lightrag_init._bge_encode_sync(["after error"]).shape == (1, 1024)

    # Async _bge_rerank catches worker failure, bumps rerank_failure_count, logs LOUD, returns [].
    rerank_worker = lightrag_init._RERANK_WORKER
    assert lightrag_init.rerank_failure_count() == 0
    with caplog.at_level(logging.ERROR, logger="ks.store.lightrag_init"):
        out = asyncio.run(lightrag_init._bge_rerank("__TEST_RAISE__", ["d0", "d1"]))
    assert out == []
    assert lightrag_init.rerank_failure_count() == 1
    assert any("bge rerank FAILED" in r.getMessage() for r in caplog.records)
    # Rerank worker remains healthy on its own PID, independent from embed worker.
    rerank_pid = rerank_worker.pid
    assert rerank_pid is not None and rerank_pid != pid
    ok = asyncio.run(lightrag_init._bge_rerank("hello", ["world", "hello world"], top_n=1))
    assert ok[0]["index"] == 1
    assert rerank_worker.pid == rerank_pid


def test_concurrent_threads_serialize_cleanly_over_worker_pipes(isolated_worker):
    def task(i: int):
        if i % 2 == 0:
            text = f"embed-item-{i}"
            arr = lightrag_init._bge_encode_sync([text])
            assert arr.shape == (1, 1024)
            assert arr[0, 0] == pytest.approx(float(len(text)))
        else:
            res = lightrag_init._bge_rerank_sync(
                f"topic{i}",
                [f"other {i}", f"topic{i} match"],
                top_n=1,
            )
            assert res[0]["index"] == 1
        return i

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(task, range(24)))
    assert results == list(range(24))


# ---------------------------------------------------------------------------
# 5. Idle unload, explicit shutdown, server.stop_background, crash recovery
# ---------------------------------------------------------------------------

def test_idle_unload_terminates_and_reaps_worker_and_respawns(isolated_worker, monkeypatch):
    monkeypatch.setattr(lightrag_init, "_IDLE_UNLOAD_ENABLED", True)
    monkeypatch.setattr(lightrag_init, "_IDLE_UNLOAD_TIMEOUT", 0.05)

    lightrag_init._bge_encode_sync(["first"])
    proc1 = isolated_worker._proc
    pid1 = isolated_worker.pid
    assert proc1 is not None and pid1 is not None

    deadline = time.monotonic() + 5.0
    while isolated_worker.is_running() and time.monotonic() < deadline:
        time.sleep(0.02)

    assert not isolated_worker.is_running()
    assert proc1.poll() is not None
    assert proc1.returncode == 0

    # Next call respawns a fresh embed worker with a new PID.
    arr = lightrag_init._bge_encode_sync(["respawned"])
    assert arr.shape == (1, 1024)
    pid2 = isolated_worker.pid
    assert pid2 is not None and pid2 != pid1


def test_explicit_unload_and_server_stop_background_shut_down_worker(isolated_worker, monkeypatch):
    from papervault.knowledge.ledger import store as ledger_store
    from papervault.knowledge.mcp import server
    from papervault.knowledge.store import graph

    lightrag_init._bge_encode_sync(["a"])
    proc1 = isolated_worker._proc
    assert proc1 is not None and proc1.poll() is None

    assert lightrag_init.unload_bge_models() is True
    assert proc1.poll() is not None
    assert isolated_worker.is_running() is False
    # Idempotent when nothing is loaded.
    assert lightrag_init.unload_bge_models() is False

    # Respawn and verify server.stop_background() shuts down and reaps the worker.
    lightrag_init._bge_encode_sync(["b"])
    proc2 = isolated_worker._proc
    assert proc2 is not None and proc2.poll() is None

    async def noop():
        pass

    monkeypatch.setattr(graph, "close_graph", noop)
    monkeypatch.setattr(ledger_store, "close_pool", noop)
    monkeypatch.setattr(server, "_query_stopping", False)
    monkeypatch.setattr(server, "_bg_task", None)
    monkeypatch.setattr(server, "_startup_task", None)
    monkeypatch.setattr(server, "_embed_probe_task", None)

    asyncio.run(server.stop_background())
    assert proc2.poll() is not None
    assert isolated_worker.is_running() is False


def test_worker_crash_recovers_cleanly_on_next_call(isolated_worker, monkeypatch):
    lightrag_init._bge_encode_sync(["before crash"])
    proc1 = isolated_worker._proc
    pid1 = isolated_worker.pid
    assert proc1 is not None and pid1 is not None

    # Hard kill while idle -> dead process detected and replaced on next call.
    proc1.kill()
    proc1.wait(timeout=5)
    assert proc1.poll() is not None

    arr = lightrag_init._bge_encode_sync(["after crash"])
    assert arr.shape == (1, 1024)
    pid2 = isolated_worker.pid
    assert pid2 is not None and pid2 != pid1

    # Genuine pipe-error recovery branch: keep proc2 alive so _ensure_started_locked()
    # reuses it, then kill proc2 right as write_frame() fires on attempt 0 so
    # write_frame/read_frame genuinely hits BrokenPipeError/EOFError and retries ONCE.
    proc2 = isolated_worker._proc
    assert proc2 is not None and proc2.poll() is None

    real_write_frame = bge_worker.write_frame
    real_cleanup = isolated_worker._terminate_and_cleanup_locked
    write_calls = {"n": 0}
    cleanup_calls = {"n": 0}

    def kill_on_first_write(stream, header, payload=b"", **kwargs):
        write_calls["n"] += 1
        if write_calls["n"] == 1:
            proc2.kill()
            proc2.wait(timeout=5)
        return real_write_frame(stream, header, payload, **kwargs)

    def tracked_cleanup():
        cleanup_calls["n"] += 1
        return real_cleanup()

    monkeypatch.setattr(bge_worker, "write_frame", kill_on_first_write)
    monkeypatch.setattr(isolated_worker, "_terminate_and_cleanup_locked", tracked_cleanup)

    arr2 = lightrag_init._bge_encode_sync(["after pipe error"])
    assert arr2.shape == (1, 1024)
    assert write_calls["n"] == 2
    assert cleanup_calls["n"] == 1
    pid3 = isolated_worker.pid
    assert pid3 is not None and pid3 != pid2


def test_queued_request_aborts_instead_of_respawning_during_shutdown(isolated_worker, monkeypatch):
    """A request queued behind an active call must abort if shutdown() runs, never respawn."""
    lightrag_init._bge_encode_sync(["warmup"])
    assert isolated_worker.is_running()

    real_write_frame = bge_worker.write_frame
    active_in_worker = threading.Event()

    def spy_write(stream, header, payload=b"", **kwargs):
        if header.get("op") == "embed" and header.get("texts") == ["__TEST_SLEEP__:5.0"]:
            active_in_worker.set()
        return real_write_frame(stream, header, payload, **kwargs)

    monkeypatch.setattr(bge_worker, "write_frame", spy_write)

    errors: dict[str, BaseException] = {}

    def run_active():
        try:
            lightrag_init._bge_encode_sync(["__TEST_SLEEP__:5.0"])
        except BaseException as exc:  # noqa: BLE001
            errors["active"] = exc

    def run_queued():
        try:
            lightrag_init._bge_encode_sync(["queued-after-active"])
        except BaseException as exc:  # noqa: BLE001
            errors["queued"] = exc

    t_active = threading.Thread(target=run_active)
    t_active.start()
    assert active_in_worker.wait(5.0), "active request did not reach worker"

    t_queued = threading.Thread(target=run_queued)
    t_queued.start()
    # Wait until the queued thread has entered _slot_activity() and is blocked on _io_lock.
    deadline = time.monotonic() + 5.0
    while lightrag_init._EMBED_IDLE.active < 2 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert lightrag_init._EMBED_IDLE.active == 2
    time.sleep(0.03)  # Ensure t_queued has snapshotted _shutdown_epoch and blocked on _io_lock.

    assert lightrag_init.shutdown_bge_worker(timeout=0.05) is True

    t_active.join(timeout=5.0)
    t_queued.join(timeout=5.0)
    assert not t_active.is_alive() and not t_queued.is_alive()
    assert isinstance(errors.get("active"), RuntimeError)
    assert "shut down" in str(errors["active"]).lower()
    assert isinstance(errors.get("queued"), RuntimeError)
    assert "shut down" in str(errors["queued"]).lower()
    assert isolated_worker.is_running() is False
    assert isolated_worker._proc is None


def test_hung_worker_times_out_gets_reaped_and_next_call_recovers(isolated_worker, monkeypatch):
    """A hung inference exceeds its deadline, kills+reaps the worker, and next call recovers."""
    monkeypatch.setenv("KS_BGE_WORKER_EMBED_TIMEOUT_S", "0.15")
    lightrag_init._bge_encode_sync(["warmup"])
    proc1 = isolated_worker._proc
    pid1 = isolated_worker.pid
    assert proc1 is not None and pid1 is not None

    started = time.monotonic()
    with pytest.raises(TimeoutError, match="timed out"):
        lightrag_init._bge_encode_sync(["__TEST_SLEEP__:30.0"])
    elapsed = time.monotonic() - started
    assert elapsed < 3.0, f"timeout took too long ({elapsed:.2f}s)"
    assert proc1.poll() is not None, "hung worker was not reaped after timeout"
    assert isolated_worker.is_running() is False
    assert isolated_worker._proc is None

    monkeypatch.setenv("KS_BGE_WORKER_EMBED_TIMEOUT_S", "10")
    arr = lightrag_init._bge_encode_sync(["recovered"])
    assert arr.shape == (1, 1024)
    pid2 = isolated_worker.pid
    assert pid2 is not None and pid2 != pid1


def test_parent_death_pipe_kills_worker_blocked_in_native_call():
    """Closing parent-death pipe kills worker immediately even while blocked in native sleep."""
    death_r, death_w = os.pipe()
    env = {
        **os.environ,
        "KS_BGE_WORKER_TEST_FAKE": "1",
        bge_worker._DEATH_FD_ENV: str(death_r),
    }
    proc = subprocess.Popen(
        [sys.executable, "-m", "papervault.knowledge.store.bge_worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
        env=env,
        pass_fds=(death_r,),
    )
    os.close(death_r)
    death_w_closed = False
    try:
        assert proc.stdin is not None and proc.stdout is not None
        bge_worker.write_frame(proc.stdin, {"id": 1, "op": "ping"})
        frame = bge_worker.read_frame(proc.stdout, timeout_s=5.0)
        assert frame is not None and frame[0]["ok"] is True

        # Start a 30s blocking native sleep in the worker's main thread without closing stdin.
        bge_worker.write_frame(
            proc.stdin,
            {"id": 2, "op": "embed", "texts": ["__TEST_SLEEP__:30.0"]},
        )
        time.sleep(0.1)
        assert proc.poll() is None

        # Simulate parent SIGKILL by closing ONLY the parent-death pipe write end.
        started = time.monotonic()
        os.close(death_w)
        death_w_closed = True
        rc = proc.wait(timeout=2.0)
        elapsed = time.monotonic() - started
        assert rc == 1
        assert elapsed < 2.0
    finally:
        if not death_w_closed:
            try:
                os.close(death_w)
            except OSError:
                pass
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass


def test_unload_bge_models_skips_active_call_even_when_idle_unload_disabled(
    isolated_worker, monkeypatch
):
    """With KS_BGE_IDLE_UNLOAD=0, unload_bge_models(force=False) still sees active work."""
    monkeypatch.setattr(lightrag_init, "_IDLE_UNLOAD_ENABLED", False)
    lightrag_init._bge_encode_sync(["warmup"])
    pid1 = isolated_worker.pid
    assert pid1 is not None

    results: list[np.ndarray] = []
    worker_thread = threading.Thread(
        target=lambda: results.append(lightrag_init._bge_encode_sync(["__TEST_SLEEP__:0.4"]))
    )
    worker_thread.start()
    deadline = time.monotonic() + 5.0
    while lightrag_init._EMBED_IDLE.active < 1 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert lightrag_init._EMBED_IDLE.active == 1

    started = time.monotonic()
    unloaded = lightrag_init.unload_bge_models(force=False)
    elapsed = time.monotonic() - started
    assert unloaded is False
    assert elapsed < 0.15, f"unload_bge_models(force=False) blocked for {elapsed:.2f}s"
    assert isolated_worker.is_running() is True

    worker_thread.join(timeout=5.0)
    assert not worker_thread.is_alive()
    assert len(results) == 1 and results[0].shape == (1, 1024)
    assert lightrag_init._EMBED_IDLE.active == 0
    assert lightrag_init._EMBED_IDLE.timer is None

    # Once idle, explicit unload succeeds and reaps the worker cleanly.
    assert lightrag_init.unload_bge_models(force=False) is True
    assert isolated_worker.is_running() is False


def test_fresh_worker_fatal_crash_does_not_retry_infinitely(monkeypatch):
    worker = bge_worker._BGEWorkerClient()
    spawns = {"n": 0}

    def spawn_crashing():
        spawns["n"] += 1
        proc = subprocess.Popen(
            [sys.executable, "-c", "import sys; sys.exit(42)"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        worker._proc = proc
        return proc

    monkeypatch.setattr(worker, "_ensure_started_locked", spawn_crashing)
    with pytest.raises(RuntimeError, match="BGE worker subprocess failed during embed"):
        worker.embed(["boom"])
    assert spawns["n"] == 1
    assert not worker.is_running()


def test_short_lived_spawning_thread_does_not_kill_worker(isolated_worker):
    """Spawning from a thread that subsequently exits must NOT trigger false PDEATHSIG death."""
    out: list[np.ndarray] = []

    def run_in_thread():
        out.append(lightrag_init._bge_encode_sync(["from thread"]))

    t = threading.Thread(target=run_in_thread)
    t.start()
    t.join(timeout=10)
    assert len(out) == 1
    pid1 = isolated_worker.pid
    assert pid1 is not None

    time.sleep(0.15)
    assert isolated_worker.is_running(), "worker died when spawning thread exited"
    assert isolated_worker.pid == pid1
    ping = isolated_worker.ping()
    assert ping["pid"] == pid1
    assert ping["embed_loaded"] is True


def test_eof_on_parent_stdin_exits_worker_cleanly():
    env = {
        **os.environ,
        "KS_BGE_WORKER_TEST_FAKE": "1",
    }
    proc = subprocess.Popen(
        [sys.executable, "-m", "papervault.knowledge.store.bge_worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    try:
        assert proc.stdin is not None and proc.stdout is not None
        bge_worker.write_frame(proc.stdin, {"id": 1, "op": "ping"})
        frame = bge_worker.read_frame(proc.stdout)
        assert frame is not None
        resp, _ = frame
        assert resp["ok"] is True
        assert resp["pid"] == proc.pid

        # Close stdin (EOF) -> worker must exit cleanly with code 0 (zero orphans).
        proc.stdin.close()
        rc = proc.wait(timeout=5.0)
        assert rc == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass


# ---------------------------------------------------------------------------
# 6. Compatibility with in-process mode & monkeypatched singletons/getters
# ---------------------------------------------------------------------------

def test_inprocess_mode_uses_inprocess_path_without_spawning_worker(isolated_worker, monkeypatch):
    monkeypatch.setenv("KS_BGE_WORKER_MODE", "inprocess")
    assert lightrag_init._use_subprocess_embedder() is False
    assert lightrag_init._use_subprocess_reranker() is False

    class _FakeInProcessEmbed:
        def encode(self, texts, **kwargs):
            return {"dense_vecs": np.ones((len(texts), 4), dtype=np.float32)}

    class _FakeInProcessRerank:
        def predict(self, pairs, **kwargs):
            return np.array([0.1, 0.9][: len(pairs)], dtype=np.float32)

    monkeypatch.setattr(lightrag_init, "_BGE_MODEL", _FakeInProcessEmbed())
    monkeypatch.setattr(lightrag_init, "_BGE_RERANKER", _FakeInProcessRerank())

    vecs = lightrag_init._bge_encode_sync(["x"])
    assert vecs.shape == (1, 4)
    ranked = lightrag_init._bge_rerank_sync("q", ["d0", "d1"], top_n=1)
    assert ranked[0]["index"] == 1
    assert isolated_worker.is_running() is False


def test_monkeypatched_getter_or_singleton_bypasses_worker_in_subprocess_mode(
    isolated_worker, monkeypatch
):
    monkeypatch.setenv("KS_BGE_WORKER_MODE", "subprocess")

    class _FakeEmbed:
        def encode(self, texts, **kwargs):
            return {"dense_vecs": np.zeros((len(texts), 3), dtype=np.float32)}

    class _FakeRerank:
        def predict(self, pairs, **kwargs):
            return np.array([0.7] * len(pairs), dtype=np.float32)

    # Patching _get_bge_model / _get_bge_reranker bypasses worker transparently.
    monkeypatch.setattr(lightrag_init, "_get_bge_model", lambda: _FakeEmbed())
    monkeypatch.setattr(lightrag_init, "_get_bge_reranker", lambda: _FakeRerank())
    assert lightrag_init._bge_encode_sync(["a"]).shape == (1, 3)
    assert lightrag_init._bge_rerank_sync("q", ["d"])[0]["relevance_score"] == pytest.approx(0.7)
    assert isolated_worker.is_running() is False


def test_invalid_worker_mode_warns_and_defaults_to_subprocess(monkeypatch, caplog):
    monkeypatch.setenv("KS_BGE_WORKER_MODE", "invalid-mode")
    with caplog.at_level(logging.WARNING, logger="ks.store.lightrag_init"):
        mode = lightrag_init._worker_mode()
    assert mode == "subprocess"
    assert any("Invalid KS_BGE_WORKER_MODE" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------------------
# 7. Split embed/rerank isolation, independent idle timers, CPU slicing, contract
# ---------------------------------------------------------------------------

def test_slow_rerank_does_not_block_concurrent_embed(isolated_worker):
    """Separate embed and rerank subprocesses eliminate head-of-line blocking."""
    rerank_worker = lightrag_init._RERANK_WORKER
    # Warm up both workers so we measure pure concurrent execution.
    assert lightrag_init._bge_encode_sync(["warm"]).shape == (1, 1024)
    assert lightrag_init._bge_rerank_sync("q", ["score=0.5 a"], top_n=1)[0]["index"] == 0
    assert isolated_worker.pid != rerank_worker.pid

    rerank_done = threading.Event()
    rerank_out: list = []

    def slow_rerank():
        rerank_out.append(
            lightrag_init._bge_rerank_sync("__TEST_SLEEP__:1.2", ["score=0.9 doc"], top_n=1)
        )
        rerank_done.set()

    t = threading.Thread(target=slow_rerank)
    t.start()
    time.sleep(0.1)  # let rerank enter its 1.2s worker sleep
    t0 = time.monotonic()
    arr = lightrag_init._bge_encode_sync(["fast interactive embed"])
    embed_elapsed = time.monotonic() - t0
    assert arr.shape == (1, 1024)
    assert embed_elapsed < 0.6, f"embed waited on slow rerank ({embed_elapsed:.2f}s)"
    assert not rerank_done.is_set(), "rerank should still be running when fast embed finished"

    t.join(timeout=5.0)
    assert len(rerank_out) == 1


def test_independent_rerank_idle_unload_runs_despite_active_embed_and_skips_parent_gc(
    isolated_worker, monkeypatch
):
    """Continuous embed traffic must not prevent GPU reranker idle exit, and worker unload skips gc.collect."""
    rerank_worker = lightrag_init._RERANK_WORKER
    monkeypatch.setattr(lightrag_init, "_IDLE_UNLOAD_ENABLED", True)
    monkeypatch.setattr(lightrag_init, "_EMBED_IDLE_TIMEOUT", 60.0)
    monkeypatch.setattr(lightrag_init, "_RERANK_IDLE_TIMEOUT", 0.05)

    gc_calls = {"n": 0}
    real_gc = lightrag_init.gc.collect

    def spy_gc():
        gc_calls["n"] += 1
        return real_gc()

    monkeypatch.setattr(lightrag_init.gc, "collect", spy_gc)

    lightrag_init._bge_encode_sync(["ingest-1"])
    lightrag_init._bge_rerank_sync("q", ["score=0.8 a"], top_n=1)
    assert isolated_worker.is_running() and rerank_worker.is_running()

    # Keep embedding periodically while rerank stays idle -> rerank must still unload!
    deadline = time.monotonic() + 3.0
    while rerank_worker.is_running() and time.monotonic() < deadline:
        lightrag_init._bge_encode_sync(["ingest-keepalive"])
        time.sleep(0.02)

    assert not rerank_worker.is_running(), "rerank worker did not unload independently"
    assert isolated_worker.is_running(), "embed worker should remain warm under its own timeout"
    assert gc_calls["n"] == 0, "subprocess worker unload must not trigger full-heap parent gc.collect()"


def test_worker_env_isolates_cpu_embed_from_cuda_and_sets_threads(monkeypatch):
    monkeypatch.setenv("BGE_M3_DEVICE", "cpu")
    monkeypatch.setenv("KS_BGE_EMBED_CPU_THREADS", "6")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    embed_client = bge_worker._BGEWorkerClient(role="embed")
    embed_env = embed_client._build_env(death_fd=99)
    assert embed_env["CUDA_VISIBLE_DEVICES"] == ""
    assert embed_env["OMP_NUM_THREADS"] == "6"
    assert embed_env["OPENBLAS_NUM_THREADS"] == "6"
    assert embed_env["TORCH_NUM_THREADS"] == "6"
    assert embed_env[bge_worker._WORKER_ROLE_ENV] == "embed"

    monkeypatch.setenv("BGE_RERANKER_DEVICE", "cuda:0")
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    rerank_client = bge_worker._BGEWorkerClient(role="rerank")
    rerank_env = rerank_client._build_env(death_fd=99)
    assert rerank_env["CUDA_VISIBLE_DEVICES"] == "1"
    assert rerank_env["OMP_NUM_THREADS"] == "1"
    assert rerank_env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    assert rerank_env[bge_worker._WORKER_ROLE_ENV] == "rerank"


def test_cpu_embed_slicing_yields_semaphore_to_interactive_caller(monkeypatch):
    """On CPU, bulk _bge_embed slices across _EMBED_SEM so interactive embeds interleave."""
    monkeypatch.setenv("BGE_M3_DEVICE", "cpu")
    monkeypatch.setenv("KS_BGE_CPU_SLICE_MAX_CHARS", "100")
    monkeypatch.setenv("KS_BGE_CPU_SLICE_MAX_TEXTS", "2")
    monkeypatch.setattr(lightrag_init, "_EMBED_OFFLOAD", True)
    monkeypatch.setattr(lightrag_init, "_EMBED_SEM", None)

    order: list[str] = []
    first_slice_started = threading.Event()
    allow_first_slice = threading.Event()

    def fake_encode(texts):
        tag = "interactive" if texts == ["short-query"] else f"bulk:{len(texts)}"
        order.append(tag)
        if len(order) == 1:
            first_slice_started.set()
            assert allow_first_slice.wait(2.0)
        return np.ones((len(texts), 4), dtype=np.float32)

    monkeypatch.setattr(lightrag_init, "_bge_encode_sync", fake_encode)

    async def drive():
        bulk_texts = ["x" * 60 for _ in range(6)]  # 6 x 60 chars -> 6 slices under max_chars=100
        bulk_task = asyncio.create_task(lightrag_init._bge_embed(bulk_texts))
        await asyncio.to_thread(first_slice_started.wait, 2.0)
        inter_task = asyncio.create_task(lightrag_init._bge_embed(["short-query"]))
        await asyncio.sleep(0.01)  # let inter_task queue on _EMBED_SEM
        allow_first_slice.set()
        inter_res = await inter_task
        bulk_res = await bulk_task
        return inter_res, bulk_res

    inter_res, bulk_res = asyncio.run(drive())
    assert inter_res.shape == (1, 4)
    assert bulk_res.shape == (6, 4)
    assert "interactive" in order
    assert order.index("interactive") < len(order) - 1, f"interactive starved until end: {order}"


def test_effective_embedding_contract_reflects_backend_device_and_both_files(monkeypatch):
    from papervault.knowledge.scheduler.catalog_intake import effective_embedding_contract
    from papervault.store.knowledge import retrieval_contract

    monkeypatch.setenv("KS_BGE_EMBED_BACKEND", "automodel")
    monkeypatch.setenv("BGE_M3_DEVICE", "cpu")
    cpu_auto = effective_embedding_contract()
    assert cpu_auto["use_fp16"] is False
    assert cpu_auto["representation"] == "AutoModel.cls:dense_vecs:cosine"
    assert set(cpu_auto["packages"]) == {"transformers", "torch"}
    # Passes store/knowledge.py schema validator.
    assert retrieval_contract({
        "output_contract": {"full_text": {"required": ["chunks_vdb"]}},
        "embedding_contract": cpu_auto,
    }) == cpu_auto

    monkeypatch.setenv("KS_BGE_EMBED_BACKEND", "flagembedding")
    monkeypatch.setenv("BGE_M3_DEVICE", "cuda:0")
    gpu_flag = effective_embedding_contract()
    assert gpu_flag["use_fp16"] is True
    assert gpu_flag["representation"] == "BGEM3FlagModel.encode:dense_vecs:cosine"
    assert "FlagEmbedding" in gpu_flag["packages"]
    assert cpu_auto != gpu_flag


def test_automodel_embedder_unsorts_length_grouped_outputs_and_survives_oom():
    """Verify length-sorted batching restores input order, releases failed tensors, and obeys exact token budgets."""
    import gc
    import weakref

    class _DummyTensor:
        pass

    embedder = bge_worker._AutoModelDenseEmbedder.__new__(bge_worker._AutoModelDenseEmbedder)
    embedder.max_batch_tokens = 10
    # Fake tokenizer where every character is 2 tokens (simulating dense CJK/math).
    embedder.tokenizer = lambda texts, **kw: {"input_ids": [[1] * (len(t) * 2) for t in texts]}
    oom_triggered = {"n": 0}
    refs: list[weakref.ref] = []
    seen_batches: list[list[str]] = []

    def fake_microbatch(batch_texts, max_length):
        seen_batches.append(list(batch_texts))
        gc.collect()
        assert sum(r() is not None for r in refs) == 0, "OOM retry retained failed-batch locals"
        if len(batch_texts) > 1 and oom_triggered["n"] == 0:
            oom_triggered["n"] += 1
            holder = _DummyTensor()
            refs.append(weakref.ref(holder))
            raise RuntimeError("CUDA out of memory")
        return np.array([[float(len(t)), 1.0] for t in batch_texts], dtype=np.float32)

    embedder._encode_microbatch = fake_microbatch
    # Token lengths: 12, 4, 4, 2 -> "aaaaaa"(12) must be isolated; ("bb","cc","a") -> max 4 * 3 = 12 > 10 so split!
    texts = ["aaaaaa", "bb", "cc", "a"]
    out = embedder.encode(texts, batch_size=4, max_length=512)["dense_vecs"]
    assert oom_triggered["n"] == 1
    assert out.shape == (4, 2)
    assert [out[i, 0] for i in range(4)] == [float(len(t)) for t in texts]
    # Every multi-item micro-batch respects max_batch_tokens=10 under exact tokenizer lengths.
    for batch in seen_batches:
        if len(batch) > 1:
            assert max(len(t) * 2 for t in batch) * len(batch) <= 10


def test_predict_with_oom_retry_releases_failed_frame_tensors_before_retry():
    import gc
    import weakref

    class _DummyTensor:
        pass

    refs: list[weakref.ref] = []

    class _OomModel:
        def predict(self, pairs, batch_size=32, show_progress_bar=False):
            gc.collect()
            assert sum(r() is not None for r in refs) == 0, "rerank OOM retry retained failed locals"
            if batch_size > 1:
                holder = _DummyTensor()
                refs.append(weakref.ref(holder))
                raise RuntimeError("CUDA out of memory")
            return np.array([0.5] * len(pairs), dtype=np.float32)

    scores = bge_worker.predict_with_oom_retry(_OomModel(), [("q", "d")], initial_batch_size=4)
    assert list(scores) == [0.5]


def test_load_hf_local_first_falls_back_on_partial_cache_attribute_error(monkeypatch):
    calls: list[tuple[str, bool]] = []
    monkeypatch.setattr(bge_worker, "_resolve_local_hf_snapshot", lambda model_path: "/tmp/fake-snap")

    def fake_loader(source, *, local_files_only):
        calls.append((source, local_files_only))
        if local_files_only:
            raise AttributeError("'NoneType' object has no attribute 'endswith'")
        return "loaded-online"

    assert bge_worker._load_hf_local_first(fake_loader, "BAAI/bge-m3") == "loaded-online"
    assert calls == [("/tmp/fake-snap", True), ("BAAI/bge-m3", False)]


def test_construct_graph_uses_small_embed_batch_on_cpu(tmp_path, monkeypatch):
    from papervault.knowledge.store import graph
    import lightrag.kg.shared_storage as shared

    monkeypatch.setenv("BGE_M3_DEVICE", "cpu")
    monkeypatch.delenv("KS_EMBED_BATCH_NUM", raising=False)
    monkeypatch.setattr(graph, "assert_safe_workspace", lambda: "l0_probe")
    monkeypatch.setattr(graph, "apply_ks_extraction_prompt", lambda **kw: None)

    class ConfiguredRAG:
        def __init__(self, **kwargs):
            self.options = kwargs

        async def initialize_storages(self):
            pass

    async def initialize_status():
        pass

    monkeypatch.setattr(graph, "LightRAG", ConfiguredRAG)
    monkeypatch.setattr(shared, "initialize_pipeline_status", initialize_status)
    rag = asyncio.run(graph._construct_graph(working_dir=str(tmp_path)))
    assert rag.options["embedding_batch_num"] == 2
