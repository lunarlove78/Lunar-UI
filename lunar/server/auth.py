"""HTTP basic auth, for when Lunar is not on localhost.

The default bind is ``127.0.0.1`` and needs no auth. The moment ``--listen``
opens the port to the network, every route -- REST, WebSocket, the UI and the
generated images -- is behind a password, because those routes can load
arbitrary model files, write to disk and read back anything under
``outputs/``.

``--listen`` without ``--auth`` is allowed but prints a loud warning: telling
someone their setup is unprotected is more useful than refusing to start and
having them work around it.
"""

from __future__ import annotations

import base64
import hmac
import secrets

from fastapi.responses import JSONResponse, Response

from ..core.log import get_logger

log = get_logger(__name__)

#: paths that stay open so a browser can show a login prompt / health check
OPEN_PATHS = frozenset({"/api/health"})


def parse_credentials(value: str) -> tuple[str, str] | None:
    """``"user:pass"`` -> ``("user", "pass")``."""
    if not value or ":" not in value:
        return None
    user, _, password = value.partition(":")
    user = user.strip()
    if not user or not password:
        return None
    return user, password


class BasicAuthMiddleware:
    """Checks every request, including ``/ws`` upgrades and static files.

    Written as raw ASGI rather than on top of ``BaseHTTPMiddleware`` for one
    reason: ``BaseHTTPMiddleware`` only sees ``http`` scopes, so a WebSocket
    would walk straight past it -- and ``/ws`` carries the same previews and
    progress as the REST API.
    """

    def __init__(self, app, user: str, password: str, realm: str = "Lunar WebUI"):
        self.app = app
        self._user = user
        self._password = password
        self._realm = realm

    def _ok(self, header: str | None) -> bool:
        if not header or not header.lower().startswith("basic "):
            return False
        try:
            raw = base64.b64decode(header[6:].strip()).decode("utf-8")
        except Exception:
            return False
        user, _, password = raw.partition(":")
        # Compare both halves in constant time so a wrong username and a wrong
        # password take the same time to reject.
        return (
            hmac.compare_digest(user, self._user)
            and hmac.compare_digest(password, self._password)
        )

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        if scope.get("path") in OPEN_PATHS:
            await self.app(scope, receive, send)
            return

        header = None
        for key, value in scope.get("headers", ()):
            if key.lower() == b"authorization":
                header = value.decode("latin-1")
                break

        if self._ok(header):
            await self.app(scope, receive, send)
            return

        if scope["type"] == "websocket":
            # 1008 is "policy violation", which is what a browser shows for a
            # rejected upgrade. There is no way to send a 401 challenge here.
            await send({"type": "websocket.close", "code": 1008})
            return

        response = Response(
            status_code=401,
            content="Authentication required.",
            headers={"WWW-Authenticate": f'Basic realm="{self._realm}"'},
        )
        await response(scope, receive, send)


def warn_if_open(listen: bool, auth: str | None) -> None:
    """Shout about an unprotected LAN bind. Called once, at startup."""
    if not listen or auth:
        return
    line = "!" * 72
    log.warning("%s", line)
    log.warning(
        "Lunar is listening on the network WITHOUT authentication. Anyone who "
        "can reach this port can load models, generate images, change your "
        "settings and read everything under outputs/."
    )
    log.warning("Restart with --auth user:password to lock it down.")
    log.warning("%s", line)


def suggest_password() -> str:
    """A throwaway password for the warning message."""
    return secrets.token_urlsafe(12)


def unauthorized_json() -> JSONResponse:  # pragma: no cover - helper for tests
    return JSONResponse({"detail": "unauthorized"}, status_code=401)
