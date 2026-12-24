"""POST /api/restart, the boot token, and the Explorer "select this file" line.

Nothing here starts a server or a worker: the restart route is handed a stand-in
for the uvicorn server and only ever sets a flag on it, and the reveal test
builds a command string without running it.
"""

import os
import sys

import pytest
from fastapi.testclient import TestClient

import launch
from lunar.server import api
from lunar.server.app import create_app


class FakeServer:
    """What the route needs of uvicorn.Server: one attribute it can set."""

    def __init__(self) -> None:
        self.should_exit = False


@pytest.fixture
def client():
    with TestClient(create_app(start_worker=False)) as test_client:
        yield test_client


# ---------------------------------------------------------------------------
# the route
# ---------------------------------------------------------------------------
def test_a_server_nobody_supervises_refuses_in_words_not_in_a_status(client):
    body = client.post("/api/restart")
    assert body.status_code == 200, body.text
    payload = body.json()
    assert payload["ok"] is False
    # A 404 would reach the UI as "this build has no restart route" and the
    # button would quietly turn into a page reload for the wrong reason.
    assert payload["reason"]


def test_the_restart_stops_the_server_it_was_given(client):
    server = FakeServer()
    client.app.state.server = server
    client.app.state.restart_requested = False

    body = client.post("/api/restart")
    assert body.status_code == 200, body.text
    assert body.json() == {"ok": True}
    assert client.app.state.restart_requested is True
    # The shutdown is a background task, so it has run by the time the client
    # hands the response back.
    assert server.should_exit is True


def test_health_carries_a_token_for_this_process(client):
    payload = client.get("/api/health").json()
    assert payload["status"] == "ok"
    assert payload["boot"] == api._BOOT
    assert payload["boot"]


# ---------------------------------------------------------------------------
# revealing a file
# ---------------------------------------------------------------------------
def test_a_path_with_spaces_keeps_its_quotes_inside_the_select_argument(tmp_path):
    target = tmp_path / "some folder" / "a picture.png"
    line = api.explorer_select_command(target)
    assert line == f'explorer /select,"{os.path.normpath(str(target))}"'
    # The quotes go around the path only: /select, has to stay unquoted or
    # Explorer reads the whole thing as a folder name and opens Documents.
    assert line.startswith('explorer /select,"')
    assert line.endswith('"')


@pytest.mark.skipif(sys.platform != "win32", reason="the select line is Explorer's")
def test_a_file_that_went_away_falls_back_to_opening_the_folder(tmp_path, monkeypatch):
    opened: list[str] = []
    monkeypatch.setattr(api.os, "startfile", lambda path: opened.append(path), raising=False)
    monkeypatch.setattr(
        api.subprocess, "Popen", lambda *a, **k: pytest.fail("explorer was launched")
    )

    api._reveal(tmp_path, tmp_path / "gone.png")
    assert opened == [str(tmp_path)]


# ---------------------------------------------------------------------------
# the supervisor loop
# ---------------------------------------------------------------------------
def test_the_restart_code_relaunches_once_with_no_browser(monkeypatch):
    runs: list[list[str]] = []
    codes = [launch.RESTART_EXIT_CODE, launch.RESTART_EXIT_CODE, 0]

    def fake_run(argv: list[str]) -> int:
        runs.append(list(argv))
        return codes.pop(0)

    monkeypatch.setattr(launch, "_run_child", fake_run)
    assert launch.supervise(["--port", "7999"]) == 0
    assert runs == [
        ["--port", "7999"],
        ["--port", "7999", "--no-browser"],
        # not twice: the flag is already there
        ["--port", "7999", "--no-browser"],
    ]


def test_any_other_exit_code_is_the_launcher_s_own(monkeypatch):
    monkeypatch.setattr(launch, "_run_child", lambda argv: 3)
    assert launch.supervise([]) == 3
