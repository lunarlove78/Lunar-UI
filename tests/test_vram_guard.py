"""Training has first claim on the card. No GPU: every reading is made up."""

from __future__ import annotations

import sys
import types

import pytest

from lunar.server import vram_guard
from lunar.server.vram_guard import GB, VramGuard, VramRefused


class FakeWorker:
    def __init__(self, holding=(), busy=()):
        self.holding = set(holding)
        self.busy = set(busy)
        self.calls: list[str] = []

    def busy_scopes(self):
        return set(self.busy)

    def unload(self, scope="all"):
        self.calls.append(f"unload:{scope}")
        self.holding = set() if scope == "all" else self.holding - {scope}

    def stop_unload(self):
        self.calls.append("stop_unload")
        self.holding, self.busy = set(), set()


class Rig:
    def __init__(self, worker, free_gb=20.0, training=True):
        self.worker = worker
        self.free_gb = free_gb
        self.training = training
        self.now = 100.0
        self.events: list[dict] = []
        self.cleared: list[str] = []
        self.guard = VramGuard(
            worker,
            read_vram=lambda: (int((32 - self.free_gb) * GB), 32 * GB),
            training_active=lambda: self.training,
            emit=self.events.append,
            clear_queue=lambda reason: self.cleared.append(reason) or 0,
            clock=lambda: self.now,
        )

    @property
    def levels(self):
        return [event["level"] for event in self.events]


@pytest.fixture
def policy(monkeypatch):
    values = {"training.vram_policy": "unload"}

    class Settings:
        def get_float(self, key, default=0.0):
            return float(values.get(key, default))

        def get_str(self, key, default=""):
            return str(values.get(key, default))

    monkeypatch.setattr(vram_guard, "get_settings", Settings)
    return values


# -- a run starts -----------------------------------------------------------
def test_starting_a_run_unloads_idle_models(policy):
    rig = Rig(FakeWorker(holding={"gen", "tagger"}))
    rig.guard.before_training()
    assert rig.worker.calls == ["unload:all"]
    assert rig.levels == ["info"]


def test_starting_a_run_leaves_a_busy_job_alone_but_says_so(policy):
    rig = Rig(FakeWorker(holding={"gen"}, busy={"gen"}))
    rig.guard.before_training()
    assert rig.worker.calls == []
    assert rig.levels == ["warn"]


def test_starting_a_run_with_nothing_loaded_is_silent(policy):
    rig = Rig(FakeWorker())
    rig.guard.before_training()
    assert (rig.worker.calls, rig.events) == ([], [])


# -- a job starts during a run ----------------------------------------------
def test_a_job_is_never_checked_when_nothing_trains(policy):
    rig = Rig(FakeWorker(), free_gb=0.1, training=False)
    rig.guard.before_job("txt2img", {})
    assert rig.guard.reserve_gb() is None


def test_a_job_with_no_room_left_is_refused(policy):
    rig = Rig(FakeWorker(), free_gb=2.0)
    with pytest.raises(VramRefused, match="2.0 GB"):
        rig.guard.before_job("txt2img", {})


def test_a_job_with_room_runs_with_a_reserve(policy):
    rig = Rig(FakeWorker(), free_gb=12.0)
    rig.guard.before_job("txt2img", {})
    assert rig.guard.reserve_gb() == 2.0


def test_a_job_whose_models_are_already_loaded_is_not_refused(policy):
    rig = Rig(FakeWorker(holding={"gen"}), free_gb=2.0)
    rig.guard.before_job("txt2img", {})


def test_captioning_needs_its_whole_model_to_fit(policy):
    rig = Rig(FakeWorker(), free_gb=12.0)
    rig.guard.before_job("tag_batch", {"config": {"mode": "anime"}})
    with pytest.raises(VramRefused):
        rig.guard.before_job("tag_batch", {"config": {"mode": "anime+caption"}})


def test_the_other_side_is_unloaded_first(policy):
    rig = Rig(FakeWorker(holding={"tagger"}), free_gb=12.0)
    rig.guard.before_job("txt2img", {})
    assert rig.worker.calls == ["unload:tagger"]


# -- the card fills up ------------------------------------------------------
def test_a_full_card_unloads_idle_models(policy):
    rig = Rig(FakeWorker(holding={"gen"}), free_gb=0.4)
    rig.guard.tick()
    assert rig.worker.calls == ["unload:all"]


def test_a_full_card_warns_then_stops_a_busy_job(policy):
    rig = Rig(FakeWorker(holding={"gen"}, busy={"gen"}), free_gb=0.4)
    rig.guard.tick()
    rig.now += 5
    rig.guard.tick()
    assert (rig.worker.calls, rig.levels) == ([], ["warn"])
    rig.now += 4
    rig.guard.tick()
    assert rig.worker.calls == ["stop_unload"]
    assert rig.levels == ["warn", "error"]
    assert len(rig.cleared) == 1


def test_a_job_started_on_a_full_card_gets_the_whole_notice(policy):
    rig = Rig(FakeWorker(), free_gb=0.4)
    rig.guard.tick()
    rig.now += 60
    rig.worker.busy = {"gen"}
    rig.guard.tick()
    rig.now += 5
    rig.guard.tick()
    assert rig.worker.calls == []
    rig.now += 4
    rig.guard.tick()
    assert rig.worker.calls == ["stop_unload"]


def test_a_short_spike_does_not_stop_the_job(policy):
    rig = Rig(FakeWorker(holding={"gen"}, busy={"gen"}), free_gb=0.4)
    rig.guard.tick()
    rig.free_gb = 3.0
    rig.now += 6
    rig.guard.tick()
    rig.free_gb = 0.4
    rig.now += 6
    rig.guard.tick()
    assert rig.worker.calls == []


def test_training_filling_the_card_alone_warns_once(policy):
    rig = Rig(FakeWorker(), free_gb=0.4)
    for _ in range(5):
        rig.guard.tick()
        rig.now += 1
    assert rig.levels == ["warn"]


def test_nothing_happens_without_a_run(policy):
    rig = Rig(FakeWorker(holding={"gen"}), free_gb=0.1, training=False)
    rig.guard.tick()
    assert (rig.worker.calls, rig.events) == ([], [])


def test_warn_policy_never_acts(policy):
    policy["training.vram_policy"] = "warn"
    rig = Rig(FakeWorker(holding={"gen"}, busy={"gen"}), free_gb=0.4)
    rig.guard.before_training()
    rig.guard.before_job("tag_batch", {})
    for _ in range(20):
        rig.guard.tick()
        rig.now += 1
    rig.worker.busy = set()
    rig.guard.tick()
    assert rig.worker.calls == []
    assert set(rig.levels) == {"warn"}


# -- the engine's side ------------------------------------------------------
def test_sharing_drops_high_vram_mode_and_puts_it_back(monkeypatch):
    from lunar.engine import models, vram

    states = types.SimpleNamespace(HIGH_VRAM=4, NORMAL_VRAM=3)
    mm = types.ModuleType("comfy.model_management")
    mm.VRAMState, mm.vram_state, mm.EXTRA_RESERVED_VRAM = states, 4, 1 * GB
    comfy = types.ModuleType("comfy")
    comfy.model_management = mm
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_management", mm)
    unloads = []
    monkeypatch.setattr(models, "unload_all", lambda: unloads.append(1))
    monkeypatch.setattr(vram, "_before_training", None)

    vram.share_with_training(None)
    assert (mm.vram_state, mm.EXTRA_RESERVED_VRAM) == (4, 1 * GB)
    vram.share_with_training(2.0)
    vram.share_with_training(2.0)  # the next job of the same run adds nothing
    assert (mm.vram_state, mm.EXTRA_RESERVED_VRAM) == (3, 3 * GB)
    vram.share_with_training(None)
    assert (mm.vram_state, mm.EXTRA_RESERVED_VRAM) == (4, 1 * GB)
    assert len(unloads) == 2
