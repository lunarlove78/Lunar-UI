from __future__ import annotations

import pytest

from app import runs as R


@pytest.fixture(autouse=True)
def runs_dir(tmp_path, monkeypatch):
    d = tmp_path / "runs"
    d.mkdir()
    monkeypatch.setattr(R, "LEGACY_RUNS_DIR", d)
    monkeypatch.setattr(R, "current_train_dir", lambda: "")
    monkeypatch.setattr(R, "runs_root", lambda _: d)
    return d


def test_create_read_and_load_values(runs_dir):
    R.create_run("demo-1", "sdxl_lora", {"network_dim": 8, "wandb_api_key": "s3cret"}, ["py"])
    data = R.read_run("demo-1")
    assert data["mode"] == "sdxl_lora"
    assert data["state"] == "queued"
    assert data["values"] == {"network_dim": 8}
    assert "s3cret" not in (runs_dir / "demo-1" / "run.json").read_text(encoding="utf-8")

    assert R.load_values("demo-1") == {"mode": "sdxl_lora", "values": {"network_dim": 8}}

    R.update_run("demo-1", state="done", exit_code=0)
    assert R.read_run("demo-1")["state"] == "done"

    listed = R.list_runs()
    assert [r["name"] for r in listed] == ["demo-1"]
    assert listed[0]["state"] == "done"


@pytest.mark.parametrize(
    "bad", ["..", "../outside", "a/b", "a\\b", "", ".hidden", "C:\\Windows"]
)
def test_invalid_run_names_are_refused(bad):
    with pytest.raises(R.RunError):
        R.run_dir(bad)


def test_delete_only_touches_its_own_dir(runs_dir):
    R.create_run("keepme", "sdxl_lora", {}, [])
    R.create_run("killme", "sdxl_lora", {}, [])
    sibling = runs_dir.parent / "not-a-run"
    sibling.mkdir()

    R.delete_run("killme")
    assert not (runs_dir / "killme").exists()
    assert (runs_dir / "keepme").is_dir()
    assert sibling.is_dir()

    with pytest.raises(R.RunError):
        R.delete_run("killme")
    with pytest.raises(R.RunError):
        R.delete_run("..")


def test_sample_path_is_confined_to_the_run(runs_dir):
    d = runs_dir / "r1" / "samples"
    d.mkdir(parents=True)
    (d / "a.png").write_bytes(b"x")
    (runs_dir / "secret.png").write_bytes(b"x")

    assert R.sample_path("r1", "a.png").name == "a.png"
    assert [s["path"] for s in R.list_samples("r1")] == ["a.png"]

    for bad in ("../../secret.png", "..\\secret.png", "a.txt", "missing.png"):
        with pytest.raises(R.RunError):
            R.sample_path("r1", bad)


def test_read_metrics_downsamples(runs_dir):
    d = runs_dir / "r2"
    d.mkdir()
    (d / "metrics.jsonl").write_text(
        "\n".join(f'{{"step": {i}}}' for i in range(100)) + "\nnot json\n",
        encoding="utf-8",
    )
    assert len(R.read_metrics("r2")) == 100
    assert len(R.read_metrics("r2", limit=10)) <= 10


def test_sample_epoch_and_step_markers_are_kept_distinct(runs_dir):
    d = runs_dir / "samples-test" / "samples"
    d.mkdir(parents=True)
    names = {
        "my_model_e000002_00_20261010153000_42.png": (2, None),
        "my_model_000200_01_20261010153000.png": (None, 200),
        "e000003_00_20261010153000_-1.png": (3, None),
        "unknown_e000004.png": (None, None),
    }
    for name in names:
        (d / name).write_bytes(b"image")
    actual = {s["path"]: (s["epoch"], s["step"]) for s in R.list_samples("samples-test")}
    assert actual == names


def test_new_run_name_is_slugged_and_timestamped():
    name = R.new_run_name("My Model!")
    assert name.startswith("My_Model-")
    R.run_dir(name)  # must be a valid run name
