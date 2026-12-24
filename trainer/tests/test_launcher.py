from __future__ import annotations

import asyncio
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import pytest
import uvicorn
from fastapi.testclient import TestClient

from app import server
from app.launcher import BrowserServer, reserve_port


def test_occupied_ports_are_skipped_and_selected_port_stays_reserved():
    with socket.socket() as occupied:
        occupied.bind(('127.0.0.1', 0))
        occupied.listen()
        start = occupied.getsockname()[1]
        with reserve_port('127.0.0.1', start) as second:
            assert second.getsockname()[1] > start
            second.listen()
            with reserve_port('127.0.0.1', start) as third:
                assert third.getsockname()[1] > second.getsockname()[1]
            with socket.socket() as contender, pytest.raises(OSError):
                contender.bind(second.getsockname())


@pytest.mark.parametrize('port', [-1, 0, 65536])
def test_invalid_starting_ports_are_rejected(port):
    with pytest.raises(ValueError):
        reserve_port('127.0.0.1', port)


def test_host_guard_follows_chosen_port(monkeypatch):
    monkeypatch.setattr(server.app.state, 'port', 8123, raising=False)
    with TestClient(server.app, base_url='http://127.0.0.1:8123', client=('127.0.0.1', 50000)) as client:
        assert client.get('/api/modes').status_code == 200
        assert client.get('/api/modes', headers={'Host': 'localhost:8123'}).status_code == 200
        assert client.get('/api/modes', headers={'Host': '127.0.0.1:7870'}).status_code == 403
        assert client.get('/api/modes', headers={'Host': 'example.com:8123'}).status_code == 403


def test_cross_site_posts_are_refused(monkeypatch):
    # /api/stop changes state; another site's page must not be able to call it.
    monkeypatch.setattr(server.app.state, 'port', 8123, raising=False)
    with TestClient(server.app, base_url='http://127.0.0.1:8123', client=('127.0.0.1', 50000)) as client:
        assert client.post('/api/stop').status_code == 200
        assert client.post('/api/stop', headers={'Origin': 'http://127.0.0.1:8123'}).status_code == 200
        assert client.post('/api/stop', headers={'Origin': 'http://localhost:8123'}).status_code == 200
        for bad in ('https://evil.example', 'http://127.0.0.1:9999', 'null'):
            assert client.post('/api/stop', headers={'Origin': bad}).status_code == 403, bad
        assert client.post('/api/stop', headers={'Sec-Fetch-Site': 'cross-site'}).status_code == 403
        # Reading stays open to the page; CORS already keeps other sites from reading.
        assert client.get('/api/modes', headers={'Origin': 'https://evil.example'}).status_code == 200


def test_web_files_are_revalidated(monkeypatch):
    # A stale app.js after an update hid new UI until a hard refresh.
    monkeypatch.setattr(server.app.state, 'port', 8123, raising=False)
    with TestClient(server.app, base_url='http://127.0.0.1:8123', client=('127.0.0.1', 50000)) as client:
        for path in ('/', '/app.js', '/style.css'):
            r = client.get(path)
            assert r.status_code == 200, path
            assert r.headers['cache-control'] == 'no-cache', path
        etag = client.get('/app.js').headers['etag']
        again = client.get('/app.js', headers={'If-None-Match': etag})
        assert again.status_code == 304


def test_browser_opens_selected_port_only_after_server_starts(monkeypatch):
    opened = []
    async def started(self, sockets=None):
        self.started = True
    monkeypatch.setattr(uvicorn.Server, 'startup', started)
    monkeypatch.setattr('app.launcher.webbrowser.open', opened.append)
    launcher = BrowserServer(uvicorn.Config(server.app, port=8123), True)
    asyncio.run(launcher.startup())
    assert opened == ['http://127.0.0.1:8123/']
    async def failed(self, sockets=None):
        self.started = False
    monkeypatch.setattr(uvicorn.Server, 'startup', failed)
    asyncio.run(launcher.startup())
    assert len(opened) == 1


def test_live_server_starts_above_occupied_port(tmp_path):
    root = Path(__file__).resolve().parent.parent
    with socket.socket() as occupied:
        occupied.bind(('127.0.0.1', 0))
        occupied.listen()
        start = occupied.getsockname()[1]
        with (tmp_path / 'server.log').open('w+', encoding='utf-8') as log:
            process = subprocess.Popen([sys.executable, '-m', 'app.server', '--port', str(start)],
                                       cwd=root, stdout=log, stderr=log)
            try:
                deadline = time.monotonic() + 15
                url = None
                while time.monotonic() < deadline:
                    log.seek(0)
                    for line in log.read().splitlines():
                        if line.startswith('Starting LunarTrain on '):
                            url = line.split(' on ', 1)[1]
                    if url:
                        try:
                            with urlopen(url + 'api/modes', timeout=0.5) as response:
                                assert response.status == 200
                            break
                        except (URLError, TimeoutError):
                            pass
                    if process.poll() is not None:
                        pytest.fail('Server exited during startup')
                    time.sleep(0.05)
                else:
                    pytest.fail('Server did not become ready')
                assert int(url.split(':')[-1].rstrip('/')) > start
            finally:
                process.terminate()
                process.wait(timeout=10)
