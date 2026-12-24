"""Native dialogs are always mocked; no test opens a window."""

import os
import sys
from threading import Event, Thread
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from lunar.server import pickfolder


@pytest.fixture
def app():
    instance = FastAPI()
    instance.include_router(pickfolder.router)
    return instance


@pytest.fixture
def client(app):
    with TestClient(app, client=("127.0.0.1", 50000)) as connection:
        yield connection


def test_pick_normalizes_path(client, monkeypatch):
    starts = []
    monkeypatch.setattr(pickfolder, "_dialog", lambda start: starts.append(start) or "C:/data/../loras")
    response = client.post("/api/pick-folder", json={"start": "C:/current"})
    assert response.status_code == 200
    assert response.json() == {"path": os.path.normpath("C:/data/../loras")}
    assert starts == ["C:/current"]


def test_cancel(client, monkeypatch):
    monkeypatch.setattr(pickfolder, "_dialog", lambda start: None)
    assert client.post("/api/pick-folder", json={}).json() == {"path": None}


def test_busy_until_dialog_finishes(client, monkeypatch):
    opened, finish = Event(), Event()

    def dialog(start):
        opened.set()
        assert finish.wait(5)
        return None

    monkeypatch.setattr(pickfolder, "_dialog", dialog)
    responses = []
    thread = Thread(target=lambda: responses.append(client.post("/api/pick-folder", json={})))
    thread.start()
    try:
        assert opened.wait(5)
        response = client.post("/api/pick-folder", json={})
        assert response.status_code == 409
        assert response.json()["detail"] == "A folder dialog is already open"
    finally:
        finish.set()
        thread.join(5)
    assert responses[0].status_code == 200
    assert client.post("/api/pick-folder", json={}).status_code == 200


def test_non_local_cannot_open_dialog(app, monkeypatch):
    monkeypatch.setattr(pickfolder, "_dialog", lambda start: pytest.fail("remote dialog"))
    with TestClient(app, client=("192.168.1.8", 50000)) as remote:
        assert remote.post("/api/pick-folder", json={}).status_code == 403
        assert remote.get("/api/pick-folder").json() == {"available": False}


@pytest.mark.parametrize("available", [True, False])
def test_availability(client, monkeypatch, available):
    monkeypatch.setattr(pickfolder, "_tk_available", lambda: available)
    assert client.get("/api/pick-folder").json() == {"available": available}


@pytest.mark.parametrize("exists", [True, False])
def test_start_directory_and_root_cleanup(tmp_path, monkeypatch, exists):
    calls = []
    start = str(tmp_path if exists else tmp_path / "missing")
    root = SimpleNamespace(
        withdraw=lambda: calls.append("withdraw"),
        attributes=lambda *args: calls.append(args),
        destroy=lambda: calls.append("destroy"),
    )

    def askdirectory(**kwargs):
        assert kwargs["initialdir"] == (start if exists else None)
        assert kwargs["mustexist"] is True
        assert kwargs["parent"] is root
        return str(tmp_path)

    fake = SimpleNamespace(Tk=lambda: root, filedialog=SimpleNamespace(askdirectory=askdirectory), TclError=RuntimeError)
    monkeypatch.setitem(sys.modules, "tkinter", fake)
    assert pickfolder._dialog(start) == os.path.normpath(str(tmp_path))
    assert calls == ["withdraw", ("-topmost", True), "destroy"]


def test_failed_dialog_releases_lock(client, monkeypatch):
    def fail(start):
        raise RuntimeError("no display")

    monkeypatch.setattr(pickfolder, "_dialog", fail)
    assert client.post("/api/pick-folder", json={}).status_code == 503
    monkeypatch.setattr(pickfolder, "_dialog", lambda start: None)
    assert client.post("/api/pick-folder", json={}).status_code == 200


def test_root_destroyed_when_dialog_fails(monkeypatch):
    destroyed = []

    def fail(**kwargs):
        raise RuntimeError("dialog failed")

    root = SimpleNamespace(withdraw=lambda: None, attributes=lambda *args: None,
                           destroy=lambda: destroyed.append(True))
    monkeypatch.setitem(sys.modules, "tkinter", SimpleNamespace(
        Tk=lambda: root, filedialog=SimpleNamespace(askdirectory=fail), TclError=RuntimeError))
    with pytest.raises(RuntimeError):
        pickfolder._dialog("")
    assert destroyed == [True]
