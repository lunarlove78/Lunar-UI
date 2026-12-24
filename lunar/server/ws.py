"""WebSocket fan-out for job progress and worker state.

Worker events arrive on a background thread (see ``worker_client``), so they
are handed to the event loop with ``call_soon_threadsafe`` and broadcast from
an asyncio task.
"""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from ..core.log import get_logger

log = get_logger(__name__)

router = APIRouter()

MAX_BACKLOG = 512


class WSManager:
    """Tracks connected clients and broadcasts worker events to them."""

    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._queue: asyncio.Queue[dict] | None = None
        self._pump: asyncio.Task | None = None
        self._last_state: dict[str, Any] = {"type": "worker_state", "state": "unknown"}

    # -- lifecycle ---------------------------------------------------------
    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._queue = asyncio.Queue(maxsize=MAX_BACKLOG)
        self._pump = asyncio.create_task(self._pump_loop(), name="ws-pump")

    async def stop(self) -> None:
        if self._pump is not None:
            self._pump.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._pump
            self._pump = None
        for client in list(self._clients):
            with contextlib.suppress(Exception):
                await client.close()
        self._clients.clear()

    # -- producing ---------------------------------------------------------
    def push(self, event: dict) -> None:
        """Thread-safe entry point. Called from the worker event thread."""
        if event.get("type") == "worker_state":
            self._last_state = dict(event)
        loop, queue_ = self._loop, self._queue
        if loop is None or queue_ is None or loop.is_closed():
            return

        def _put() -> None:
            try:
                queue_.put_nowait(event)
            except asyncio.QueueFull:
                log.debug("ws backlog full, dropping event %s", event.get("type"))

        try:
            loop.call_soon_threadsafe(_put)
        except RuntimeError:  # pragma: no cover - loop shutting down
            pass

    async def _pump_loop(self) -> None:
        assert self._queue is not None
        while True:
            event = await self._queue.get()
            await self.broadcast(event)

    # -- consuming ---------------------------------------------------------
    async def broadcast(self, event: dict) -> None:
        if not self._clients:
            return
        dead: list[WebSocket] = []
        for client in list(self._clients):
            try:
                await client.send_json(event)
            except Exception:
                dead.append(client)
        for client in dead:
            self._clients.discard(client)

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self._clients.add(websocket)
        with contextlib.suppress(Exception):
            await websocket.send_json(self._last_state)

    def disconnect(self, websocket: WebSocket) -> None:
        self._clients.discard(websocket)

    @property
    def client_count(self) -> int:
        return len(self._clients)


@router.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    manager: WSManager = websocket.app.state.ws
    await manager.connect(websocket)
    try:
        while True:
            # We do not accept commands over the socket; reading keeps the
            # connection alive and detects disconnects promptly.
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    except Exception:  # pragma: no cover
        pass
    finally:
        manager.disconnect(websocket)
