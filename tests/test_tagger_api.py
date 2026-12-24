"""The Tagger's four routes, against an app with no worker.

``/tagger/options`` and ``/tagger/scan`` answer entirely in the server process,
so they are asserted properly. ``/tagger/preview`` and ``/tagger/start`` need
the GPU worker, so a 503 is the *success* case here: it means the request got
all the way through validation.
"""

import base64
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from lunar.core import settings_schema
from lunar.server.app import create_app
from lunar.tagger import schemas as tagger_schemas


@pytest.fixture
def client():
    with TestClient(create_app(start_worker=False)) as test_client:
        yield test_client


def png_base64(width: int = 16, height: int = 16) -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (120, 90, 40)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def image(folder, name: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(b"not really an image")


# ---------------------------------------------------------------------------
# GET /api/tagger/options
# ---------------------------------------------------------------------------
def test_options_lists_every_mode(client):
    body = client.get("/api/tagger/options").json()
    assert body["modes"] == list(tagger_schemas.MODES)


def test_options_says_which_backends_each_mode_needs(client):
    body = client.get("/api/tagger/options").json()
    assert body["mode_backends"]["furry+caption"] == ["furry", "caption"]
    assert body["mode_backends"]["anime"] == ["anime"]


def test_options_reports_whether_each_model_is_downloaded(client):
    models = client.get("/api/tagger/options").json()["models"]
    assert set(models) == {"furry", "anime", "taggerine", "caption"}
    for entry in models.values():
        assert isinstance(entry["downloaded"], bool)
        assert entry["repo_id"] and entry["label"] and entry["path"]


def test_options_reports_whether_the_furry_backend_can_run_at_all(client):
    """It needs pyvips, which Lunar does not install for you."""
    import importlib.util

    furry = client.get("/api/tagger/options").json()["models"]["furry"]
    expected = importlib.util.find_spec("pyvips") is not None
    assert furry["usable"] is expected
    if not expected:
        assert "pyvips" in furry["unusable_reason"]


def test_options_carries_the_furry_choices(client):
    body = client.get("/api/tagger/options").json()
    assert "threshold" in body["furry"]["calibrations"]
    assert "inherit" in body["furry"]["implications"]
    assert "meta" in body["furry"]["categories"]
    assert set(body["models"]["furry"]["models"]) == {
        "jtp-3-hydra.safetensors",
        "hydra-3.5.safetensors",
    }


def test_options_carries_the_caption_controls(client):
    caption = client.get("/api/tagger/options").json()["caption"]
    assert "Descriptive" in caption["types"]
    assert "long" in caption["lengths"] and "any" in caption["lengths"]
    assert len(caption["extra_options"]) > 10
    assert caption["name_option"] in caption["extra_options"]


def test_options_defaults_are_a_whole_config(client):
    defaults = client.get("/api/tagger/options").json()["defaults"]
    assert defaults["mode"] in tagger_schemas.MODES
    assert defaults["existing_txt"] in ("skip", "overwrite", "merge")
    # Every block the form edits is present, so the UI never has to guess.
    for block in ("furry", "anime", "caption", "combine", "operators"):
        assert isinstance(defaults[block], dict)
    assert 0.0 <= defaults["anime"]["general_threshold"] <= 1.0


def test_the_stock_config_overwrites():
    """The two defaults a first run is judged on, off the model itself."""
    config = tagger_schemas.TaggerConfig()
    assert config.existing_txt == "overwrite"
    assert config.merge_position == "append"


def test_options_lists_the_image_extensions_it_will_pick_up(client):
    extensions = client.get("/api/tagger/options").json()["image_extensions"]
    assert ".png" in extensions and ".webp" in extensions


# ---------------------------------------------------------------------------
# POST /api/tagger/scan
# ---------------------------------------------------------------------------
def test_scan_counts_the_images(client, tmp_path):
    image(tmp_path / "1_x", "a.png")
    image(tmp_path / "2_y", "b.jpg")
    body = client.post(
        "/api/tagger/scan", json={"input_dir": str(tmp_path)}
    ).json()
    assert body["ok"] is True
    assert body["count"] == 2
    assert body["sample"] == ["1_x/a.png", "2_y/b.jpg"]


def test_scan_counts_the_txt_files_that_are_already_there(client, tmp_path):
    image(tmp_path / "1_x", "a.png")
    image(tmp_path / "1_x", "b.png")
    (tmp_path / "1_x" / "b.txt").write_text("solo", encoding="utf-8")
    body = client.post(
        "/api/tagger/scan", json={"input_dir": str(tmp_path)}
    ).json()
    assert body["count"] == 2 and body["with_txt"] == 1


def test_scan_needs_no_worker(client, tmp_path):
    """The whole point of this route: it answers with the GPU side absent."""
    image(tmp_path / "1_x", "a.png")
    assert client.post(
        "/api/tagger/scan", json={"input_dir": str(tmp_path)}
    ).status_code == 200


def test_scan_rejects_a_missing_folder(client, tmp_path):
    response = client.post(
        "/api/tagger/scan", json={"input_dir": str(tmp_path / "nope")}
    )
    assert response.status_code == 400
    assert "does not exist" in response.json()["detail"]


def test_scan_rejects_an_empty_folder_name(client):
    assert client.post("/api/tagger/scan", json={"input_dir": ""}).status_code == 400


# ---------------------------------------------------------------------------
# POST /api/tagger/preview
# ---------------------------------------------------------------------------
def test_preview_needs_a_worker(client):
    response = client.post(
        "/api/tagger/preview", json={"image": png_base64(), "config": {"mode": "anime"}}
    )
    assert response.status_code == 503


def test_preview_rejects_a_missing_image(client):
    assert client.post("/api/tagger/preview", json={"image": ""}).status_code == 400


def test_preview_rejects_something_that_is_not_an_image(client):
    response = client.post(
        "/api/tagger/preview",
        json={"image": base64.b64encode(b"not an image").decode()},
    )
    assert response.status_code == 400


def test_preview_rejects_a_mode_that_does_not_exist(client):
    response = client.post(
        "/api/tagger/preview",
        json={"image": png_base64(), "config": {"mode": "nonsense"}},
    )
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# POST /api/tagger/start
# ---------------------------------------------------------------------------
def test_start_needs_a_worker(client, tmp_path):
    image(tmp_path / "1_x", "a.png")
    response = client.post(
        "/api/tagger/start",
        json={"config": {"mode": "anime", "input_dir": str(tmp_path)}},
    )
    assert response.status_code == 503


def test_start_checks_the_folder_before_the_worker(client, tmp_path):
    """A mistyped folder is a 400 about the folder, not a 503 about the GPU."""
    response = client.post(
        "/api/tagger/start",
        json={"config": {"mode": "anime", "input_dir": str(tmp_path / "nope")}},
    )
    assert response.status_code == 400


def test_start_rejects_an_empty_input_folder(client):
    response = client.post("/api/tagger/start", json={"config": {"mode": "anime"}})
    assert response.status_code == 400


def test_start_rejects_an_existing_txt_policy_it_does_not_know(client, tmp_path):
    response = client.post(
        "/api/tagger/start",
        json={
            "config": {
                "mode": "anime",
                "input_dir": str(tmp_path),
                "existing_txt": "explode",
            }
        },
    )
    assert response.status_code == 422


def test_start_rejects_a_threshold_out_of_range(client, tmp_path):
    response = client.post(
        "/api/tagger/start",
        json={
            "config": {
                "mode": "anime",
                "input_dir": str(tmp_path),
                "anime": {"general_threshold": 4.0},
            }
        },
    )
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# the worker's side of the contract, without starting one
# ---------------------------------------------------------------------------
def test_the_worker_knows_both_tagger_commands():
    from lunar.worker import main as worker_main

    assert "tag_preview" in worker_main.COMMANDS
    assert "tag_batch" in worker_main.COMMANDS
    # Both start fresh work, so both clear the interrupt flag and re-read
    # settings first.
    assert "tag_preview" in worker_main.JOB_COMMANDS
    assert "tag_batch" in worker_main.JOB_COMMANDS


def test_the_tagger_settings_live_in_their_own_section():
    section_ids = {section_id for section_id, _ in settings_schema.SECTIONS}
    assert "tagger" in section_ids
    keys = set(settings_schema.keys())
    assert "paths.taggers" in keys
    assert "tagger.mode" in keys


def test_a_batch_hands_the_tagger_models_back_when_it_is_done(monkeypatch):
    """Whether it finished or failed: the next job gets the card either way."""
    from lunar.tagger import registry as tagger_registry
    from lunar.tagger import runner as tagger_runner
    from lunar.worker import main as worker_main

    unloads = []
    monkeypatch.setattr(tagger_registry, "unload_all", lambda: unloads.append(True))
    monkeypatch.setattr(worker_main, "_empty_cache", lambda: None)
    monkeypatch.setattr(tagger_runner, "batch", lambda *a, **k: {"status": "done"})

    result = worker_main.cmd_tag_batch(lambda _event: None, None, config={"mode": "anime"})
    assert result == {"status": "done"}
    assert len(unloads) == 1

    def explode(*_args, **_kwargs):
        raise RuntimeError("no")

    monkeypatch.setattr(tagger_runner, "batch", explode)
    with pytest.raises(RuntimeError):
        worker_main.cmd_tag_batch(lambda _event: None, None, config={"mode": "anime"})
    assert len(unloads) == 2
