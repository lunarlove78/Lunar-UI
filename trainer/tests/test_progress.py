from __future__ import annotations

import pytest

from app.runner import Job, Runner, parse_progress_line


def test_tqdm_steps_line():
    line = (
        "steps:  12%|#####     | 120/1000 [01:23<09:12,  1.59it/s, avr_loss=0.0821]"
    )
    got = parse_progress_line(line)
    assert got["step"] == 120
    assert got["total"] == 1000
    assert got["it_per_s"] == pytest.approx(1.59)
    assert got["pct"] == pytest.approx(12.0)
    assert got["elapsed_s"] == pytest.approx(83.0)
    assert got["eta_s"] == pytest.approx(552.0)
    assert got["avr_loss"] == pytest.approx(0.0821)


def test_seconds_per_iteration_is_inverted():
    got = parse_progress_line("steps: 1%| | 5/500 [00:10<16:30,  2.00s/it]")
    assert got["it_per_s"] == pytest.approx(0.5)


def test_hours_in_timestamps():
    got = parse_progress_line("steps: 50%| | 500/1000 [1:00:00<1:00:00,  0.14it/s]")
    assert got["elapsed_s"] == pytest.approx(3600.0)
    assert got["eta_s"] == pytest.approx(3600.0)


def test_unknown_eta_is_none():
    got = parse_progress_line("steps: 0%| | 0/1000 [00:00<?, ?it/s]")
    assert got is None  # no rate yet -> nothing worth recording


def test_loss_only_line():
    got = parse_progress_line("epoch 3/10 - loss=0.1234")
    assert got["loss"] == pytest.approx(0.1234)
    assert got["epoch"] == 3
    assert got["epochs_total"] == 10


def test_scientific_notation_lr():
    got = parse_progress_line("steps: 10%| | 1/10 [00:01<00:09,  1.00it/s, lr=1.0e-04]")
    assert got["lr"] == pytest.approx(1e-4)


@pytest.mark.parametrize(
    "line",
    [
        "",
        "INFO     prepare optimizer, data loader etc.",
        "Loading settings from D:\\x\\config.toml...",
        "caching latents: 100%|##########| 42/42",
    ],
)
def test_non_progress_lines(line):
    got = parse_progress_line(line)
    # "42/42" with no rate must not be mistaken for training progress
    assert got is None or "step" not in got


# ---------------------------------------------------------------- event kinds


def test_replayed_tail_keeps_the_kind_of_the_job_that_made_it():
    """A finished tool's output must not reach a new subscriber as training."""
    r = Runner(tail=10)
    r._queue.append(Job(name="lora_resize", mode="Resize LoRA", kind="tool",
                        run_dir="x"))
    job = r._queue.popleft()
    r._active = job
    r._tail_kind = job.kind
    r._tail.append("resizing 1/12")
    # the job ends and the runner goes idle
    r._active = None

    q = r.subscribe()
    event = q.get_nowait()
    assert event == {"type": "log", "line": "resizing 1/12", "kind": "tool"}


def test_a_training_job_defaults_to_the_train_kind():
    assert Job(name="run", mode="sdxl_lora", run_dir="x").kind == "train"
