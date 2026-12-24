"""Keeping an image: POST /api/save-image and the saved-folder button.

The outputs and saved folders are both redirected into a tmp_path for the
duration, so a test run never touches the pictures on the machine it runs on.
"""

import pytest
from fastapi.testclient import TestClient

from lunar.core.settings import get_settings
from lunar.server.app import create_app


@pytest.fixture
def folders(tmp_path, monkeypatch):
    """A throwaway outputs folder with one image in it, and its saved twin."""
    from lunar.server import api

    outputs = tmp_path / "outputs"
    saved = tmp_path / "outputs-saved"
    day = outputs / "260102"
    day.mkdir(parents=True)
    monkeypatch.setattr(api, "_outputs_root", lambda: outputs.resolve())
    monkeypatch.setattr(api, "_outputs_saved_root", lambda: saved.resolve())
    return {"outputs": outputs, "saved": saved, "day": day}


@pytest.fixture
def client(folders):
    with TestClient(create_app(start_worker=False)) as test_client:
        yield test_client


def image(folders, name: str, data: bytes = b"a png, near enough"):
    path = folders["day"] / name
    path.write_bytes(data)
    return str(path)


# ---------------------------------------------------------------------------
# saving
# ---------------------------------------------------------------------------
def test_a_saved_image_lands_in_the_mirrored_day_folder(client, folders):
    source = image(folders, "00001-1234.png")

    body = client.post("/api/save-image", json={"paths": [source]})
    assert body.status_code == 200, body.text
    assert body.json()["saved"] == 1 and body.json()["already"] == 0

    copy = folders["saved"] / "260102" / "00001-1234.png"
    assert copy.read_bytes() == (folders["day"] / "00001-1234.png").read_bytes()


def test_an_image_in_an_old_nested_folder_still_mirrors(client, folders):
    """Files written before the layout changed are still saveable."""
    legacy = folders["outputs"] / "251201" / "text2img"
    legacy.mkdir(parents=True)
    source = legacy / "t2i-251201-42.png"
    source.write_bytes(b"an older png")

    body = client.post("/api/save-image", json={"paths": [str(source)]})
    assert body.status_code == 200, body.text
    copy = folders["saved"] / "251201" / "text2img" / "t2i-251201-42.png"
    assert copy.read_bytes() == b"an older png"


def test_saving_the_same_image_twice_reports_it_as_already_saved(client, folders):
    source = image(folders, "00001-1234.png")
    client.post("/api/save-image", json={"paths": [source]})

    body = client.post("/api/save-image", json={"paths": [source]}).json()
    assert (body["saved"], body["already"]) == (0, 1)


def test_a_batch_counts_the_new_and_the_already_saved_apart(client, folders):
    first = image(folders, "00001-1234.png")
    second = image(folders, "00002-5678.png")
    client.post("/api/save-image", json={"paths": [first]})

    body = client.post("/api/save-image", json={"paths": [first, second]}).json()
    assert (body["saved"], body["already"]) == (1, 1)


def test_the_folder_comes_back_relative_to_the_project_root(client, folders, tmp_path):
    """Outside the project it is absolute; either way it is a name to show."""
    source = image(folders, "00001-1234.png")
    folder = client.post("/api/save-image", json={"paths": [source]}).json()["folder"]
    assert folder.endswith("outputs-saved")


def test_a_path_outside_outputs_is_refused_and_nothing_is_copied(client, folders):
    good = image(folders, "00001-1234.png")

    body = client.post("/api/save-image", json={"paths": [good, "../../etc/passwd"]})
    assert body.status_code == 400
    assert not folders["saved"].exists()


def test_a_missing_source_is_a_404(client, folders):
    body = client.post(
        "/api/save-image",
        json={"paths": [str(folders["day"] / "nope.png")]},
    )
    assert body.status_code == 404
    assert not folders["saved"].exists()


def test_an_empty_list_is_rejected(client):
    assert client.post("/api/save-image", json={"paths": []}).status_code == 422


# ---------------------------------------------------------------------------
# opening the saved folder
# ---------------------------------------------------------------------------
def test_opening_the_saved_folder_is_refused_for_a_non_local_client(client):
    body = client.post("/api/open_folder", json={"target": "saved"})
    # TestClient's client host is "testclient", which is not localhost.
    assert body.status_code == 403


@pytest.fixture
def local_client(folders, monkeypatch):
    from lunar.server import api

    monkeypatch.setattr(api, "_is_local", lambda request: True)
    opened: list[tuple] = []
    monkeypatch.setattr(
        api, "_reveal", lambda path, select=None: opened.append((path, select))
    )
    with TestClient(create_app(start_worker=False)) as local:
        local.opened = opened  # type: ignore[attr-defined]
        yield local


def test_opening_the_saved_folder_creates_it_first(local_client, folders):
    assert not folders["saved"].exists()

    body = local_client.post("/api/open_folder", json={"target": "saved"})
    assert body.status_code == 200, body.text
    assert folders["saved"].is_dir()
    assert local_client.opened == [(folders["saved"].resolve(), None)]


def test_the_saved_setting_has_a_default(client):
    assert get_settings().defaults()["paths"]["outputs_saved"] == "outputs-saved"


# ---------------------------------------------------------------------------
# saving a picture that was never generated: POST /api/save-upload
# ---------------------------------------------------------------------------
def a_png(size=(8, 6)) -> str:
    """One tiny PNG as a data URL, which is what the Sketch tab would send."""
    import base64
    import io

    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", size, (30, 90, 160)).save(out, format="PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode("ascii")


@pytest.fixture
def upload_client(folders, monkeypatch):
    """A client whose outputs root is the throwaway one on both sides.

    ``output.save_image`` reads the root from the settings itself, so the
    engine module is redirected as well as the API module: pointing only one
    of them at tmp_path would write the picture into the real outputs folder.
    """
    from lunar.engine import output as output_module

    monkeypatch.setattr(output_module, "outputs_root", lambda: folders["outputs"])
    monkeypatch.setattr(output_module, "always_jpg", lambda: False)
    with TestClient(create_app(start_worker=False)) as test_client:
        yield test_client


def test_an_uploaded_picture_is_written_to_outputs_and_kept(upload_client, folders):
    body = upload_client.post(
        "/api/save-upload", json={"image": a_png(), "infotext": "a drawn cat"}
    )
    assert body.status_code == 200, body.text
    answer = body.json()
    assert (answer["saved"], answer["already"]) == (1, 0)
    assert answer["folder"].endswith("outputs-saved")

    # the house naming: <prefix>-<day>-<seed tail>.png in the day folder
    written = folders["outputs"] / answer["relative"].removeprefix("outputs/")
    assert written.is_file()
    assert written.name.startswith("skt-") and written.suffix == ".png"
    assert answer["relative"].startswith("outputs/")

    from PIL import Image

    with Image.open(written) as picture:
        assert picture.info["parameters"] == "a drawn cat"

    copy = folders["saved"] / written.relative_to(folders["outputs"])
    assert copy.read_bytes() == written.read_bytes()


def test_an_upload_can_request_jpeg(upload_client, folders):
    from PIL import Image

    body = upload_client.post(
        "/api/save-upload",
        json={"image": a_png(), "kind": "validation", "jpeg": True},
    )
    assert body.status_code == 200, body.text
    answer = body.json()
    written = folders["outputs"] / answer["relative"].removeprefix("outputs/")
    assert written.suffix == ".jpg"
    with Image.open(written) as picture:
        assert picture.format == "JPEG"
        assert picture.size == (8, 6)
    copy = folders["saved"] / written.relative_to(folders["outputs"])
    assert copy.read_bytes() == written.read_bytes()


def test_the_kind_chooses_the_filename_prefix(upload_client, folders):
    answer = upload_client.post(
        "/api/save-upload", json={"image": a_png(), "kind": "extras"}
    ).json()
    assert answer["name"].startswith("ext-")


def test_a_second_upload_does_not_overwrite_the_first(upload_client, folders):
    first = upload_client.post("/api/save-upload", json={"image": a_png()}).json()
    second = upload_client.post("/api/save-upload", json={"image": a_png()}).json()

    assert first["name"] != second["name"]
    day = folders["outputs"] / first["relative"].removeprefix("outputs/")
    assert len(list(day.parent.glob("skt-*.png"))) == 2


def test_an_upload_that_is_not_an_image_is_refused(upload_client, folders):
    import base64

    rubbish = "data:image/png;base64," + base64.b64encode(b"not a png").decode("ascii")
    assert upload_client.post("/api/save-upload", json={"image": rubbish}).status_code == 400
    assert upload_client.post("/api/save-upload", json={"image": ""}).status_code == 400
    assert not folders["saved"].exists()
