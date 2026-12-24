"""Worker lifecycle: spawn, progress, soft interrupt, hard kill, OOM recovery."""

import time

import pytest

from conftest import requires_cuda
from lunar.core import env
from lunar.server.worker_client import WorkerClient, WorkerError, WorkerState


def wait_for(predicate, timeout=10.0, interval=0.05):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


# ---------------------------------------------------------------------------
# spawn / ping
# ---------------------------------------------------------------------------
def test_spawn_and_ping(worker: WorkerClient):
    assert worker.state is WorkerState.IDLE
    assert worker.is_alive()

    result = worker.call("ping", timeout=10.0)
    assert result["pong"] is True
    assert result["pid"] == worker.pid


def test_unknown_command_is_an_error_not_a_crash(worker: WorkerClient):
    with pytest.raises(WorkerError):
        worker.call("not_a_command", timeout=10.0)
    assert worker.is_alive()
    assert worker.call("ping", timeout=10.0)["pong"] is True


# ---------------------------------------------------------------------------
# progress events
# ---------------------------------------------------------------------------
def test_dummy_job_emits_progress(worker: WorkerClient):
    result = worker.call("dummy_job", 30.0, job_id="p", steps=5, sleep=0.01)
    assert result == {"status": "completed", "job_id": "p", "steps_done": 5}

    assert wait_for(lambda: len(_progress(worker)) >= 5, timeout=5.0)
    steps = [e["step"] for e in _progress(worker)]
    assert steps == [1, 2, 3, 4, 5]
    assert _progress(worker)[-1]["progress"] == 1.0


def _progress(worker):
    return [
        e
        for e in worker.events  # type: ignore[attr-defined]
        if e.get("type") == "progress" and e.get("job_id") == "p"
    ]


# ---------------------------------------------------------------------------
# soft interrupt
# ---------------------------------------------------------------------------
def test_soft_interrupt_stops_within_one_step(worker: WorkerClient):
    future = worker.submit("dummy_job", job_id="i", steps=200, sleep=0.05)
    assert wait_for(
        lambda: any(
            e.get("type") == "progress" and e.get("job_id") == "i"
            for e in worker.events  # type: ignore[attr-defined]
        ),
        timeout=10.0,
    )

    # The parent's event list lags the worker, so measure the flag-to-stop
    # latency directly: one step is 0.05s, and the job must end inside that
    # plus IPC overhead -- not after the remaining ~190 steps.
    flagged = time.time()
    worker.interrupt()

    result = future.result(timeout=10.0)
    latency = time.time() - flagged

    assert result["status"] == "interrupted"
    assert latency < 1.0, f"took {latency:.2f}s to notice the interrupt"
    assert result["steps_done"] < 200

    assert wait_for(lambda: worker.state is WorkerState.IDLE, timeout=5.0)
    assert worker.call("ping", timeout=10.0)["pong"] is True


def test_interrupt_flag_is_cleared_for_the_next_job(worker: WorkerClient):
    worker.interrupt()
    result = worker.call("dummy_job", 30.0, job_id="c", steps=3, sleep=0.01)
    assert result["status"] == "completed"


# ---------------------------------------------------------------------------
# stop & unload
# ---------------------------------------------------------------------------
def test_stop_unload_takes_the_soft_path_when_the_worker_answers(
    worker: WorkerClient,
):
    worker.submit("dummy_job", job_id="s", steps=200, sleep=0.05)
    time.sleep(0.3)

    result = worker.stop_unload(ack_timeout=3.0)
    assert result["path"] == "soft"
    assert result["elapsed"] < 3.0
    # The unload reply comes back over the pipe; the worker's matching "idle"
    # event comes back over the event queue, drained by another thread. So the
    # state can legitimately still read "busy" for a few milliseconds after
    # stop_unload() returns -- trust result["path"], then wait for the state.
    assert wait_for(lambda: worker.state is WorkerState.IDLE, timeout=5.0)


def test_hung_job_falls_back_to_a_hard_kill_and_respawn(worker: WorkerClient):
    old_pid = worker.pid
    worker.submit("dummy_job", job_id="h", steps=10, sleep=0.05, hang=True)
    assert wait_for(lambda: worker.state is WorkerState.BUSY, timeout=10.0)

    started = time.time()
    result = worker.stop_unload(ack_timeout=3.0)
    elapsed = time.time() - started

    assert result["path"] == "hard"
    assert result["respawned"] is True
    assert elapsed < 10.0, f"stop_unload took {elapsed:.1f}s"

    assert wait_for(lambda: worker.state is WorkerState.IDLE, timeout=10.0)
    assert worker.pid != old_pid
    assert worker.call("ping", timeout=10.0)["pid"] == worker.pid


def test_unload_clears_held_allocations(worker: WorkerClient):
    result = worker.call("unload", 30.0)
    assert "unloaded" in result


# ---------------------------------------------------------------------------
# CUDA
# ---------------------------------------------------------------------------
@requires_cuda
def test_worker_sees_the_gpu(worker: WorkerClient):
    info = worker.call("info", timeout=120.0)
    assert info["cuda_available"] is True
    assert info["device_name"]
    assert info["capability"].startswith("sm_")
    # The worker must inherit the platform-correct allocator hint, not the
    # Linux-only one (see lunar.core.env.default_alloc_conf).
    assert (info["alloc_conf"] or "") == env.default_alloc_conf()


@requires_cuda
def test_alloc_then_unload_frees_vram(worker: WorkerClient):
    import pynvml

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)

    worker.call("dummy_job", 120.0, job_id="a", steps=1, sleep=0.01, alloc_mb=2048)
    busy = pynvml.nvmlDeviceGetMemoryInfo(handle).used

    worker.call("unload", 60.0)
    time.sleep(1.0)
    after = pynvml.nvmlDeviceGetMemoryInfo(handle).used

    assert busy - after > 1_000_000_000, "unload did not free the 2 GB allocation"


@requires_cuda
def test_oom_is_reported_and_the_worker_recovers(worker: WorkerClient):
    import pynvml

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    before = pynvml.nvmlDeviceGetMemoryInfo(handle).used

    result = worker.call("dummy_job", 300.0, job_id="o", steps=1, oom=True)
    assert result["status"] == "error"
    assert result["oom"] is True
    assert result["error"]

    assert wait_for(lambda: worker.state is WorkerState.IDLE, timeout=10.0)
    assert worker.call("ping", timeout=10.0)["pong"] is True

    worker.call("unload", 60.0)
    time.sleep(1.5)
    after = pynvml.nvmlDeviceGetMemoryInfo(handle).used
    assert after - before < 2_000_000_000, "VRAM was not released after OOM"
