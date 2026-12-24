"""Reserve an available loopback port and launch LunarTrain on that socket."""

from __future__ import annotations

import argparse
import errno
import socket
import webbrowser

import uvicorn


def reserve_port(host: str, start_port: int) -> socket.socket:
    """Keep the chosen socket open so another app cannot take its port."""
    if not 1 <= start_port <= 65535:
        raise ValueError("The starting port must be between 1 and 65535.")
    for port in range(start_port, 65536):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            sock.bind((host, port))
            return sock
        except OSError as exc:
            sock.close()
            if exc.errno not in (errno.EADDRINUSE, errno.EACCES):
                raise
    raise OSError(f"No available port between {start_port} and 65535.")


class BrowserServer(uvicorn.Server):
    def __init__(self, config: uvicorn.Config, open_browser: bool) -> None:
        super().__init__(config)
        self.open_browser = open_browser

    async def startup(self, sockets=None) -> None:
        await super().startup(sockets=sockets)
        if self.started and self.open_browser:
            url = f"http://127.0.0.1:{self.config.port}/"
            try:
                webbrowser.open(url)
            except (OSError, webbrowser.Error) as exc:
                print(f"Could not open the browser: {exc}. Open {url} manually.", flush=True)


def main(app, host: str, default_port: int) -> None:
    parser = argparse.ArgumentParser(description="Start LunarTrain on an available local port.")
    parser.add_argument("--port", type=int, default=default_port,
                        help="First port to try (default: %(default)s).")
    parser.add_argument("--open-browser", action="store_true",
                        help="Open the browser once the server is ready.")
    args = parser.parse_args()
    try:
        sock = reserve_port(host, args.port)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Could not start LunarTrain: {exc}\n")
    with sock:
        port = sock.getsockname()[1]
        app.state.port = port
        print(f"Starting LunarTrain on http://{host}:{port}/", flush=True)
        config = uvicorn.Config(app, host=host, port=port, log_level="info", access_log=False)
        BrowserServer(config, args.open_browser).run(sockets=[sock])
