"""Lunar WebUI launcher.

Users never run this directly -- ``RunLunarMaster.bat`` (Windows) or ``lunar.sh``
(Linux/macOS) prepares the environment and calls it.

Run without ``--serve`` it is a supervisor: it starts itself again with that
flag and waits. The server child asks for a restart by exiting with
``RESTART_EXIT_CODE``, which is the only code the parent reacts to -- every
other one is the parent's own exit code, so the .bat still sees a failure as
a failure.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

# The very first thing: redirect every cache into the project root, before
# anything imports torch or touches a cache directory.
from lunar.core.env import setup_env

setup_env()

from lunar.core import paths  # noqa: E402
from lunar.core.log import get_logger, setup_logging  # noqa: E402
from lunar.core.settings import get_settings  # noqa: E402
from lunar import version  # noqa: E402

#: the exit code the server uses to ask the supervisor for a fresh process
RESTART_EXIT_CODE = 75

#: internal: "you are the server, not the supervisor"
SERVE_FLAG = "--serve"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="Lunar", description="Lunar WebUI")
    parser.add_argument("--host", default=None, help="bind address")
    parser.add_argument("--port", type=int, default=None, help="bind port")
    parser.add_argument(
        "--listen",
        action="store_true",
        help="bind 0.0.0.0 so other machines on your LAN can connect",
    )
    parser.add_argument(
        "--auth",
        default=None,
        metavar="USER:PASSWORD",
        help="require HTTP basic auth on every route (use this with --listen)",
    )
    parser.add_argument(
        "--no-browser", action="store_true", help="do not open a browser"
    )
    parser.add_argument("--log-level", default=None, help="DEBUG, INFO, WARNING, ...")
    parser.add_argument(SERVE_FLAG, action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def print_banner(log) -> None:
    log.info("Lunar WebUI %s (phase %s)", version.__version__, version.PHASE)
    log.info("root: %s", paths.ROOT)
    log.info("python: %s", sys.version.split()[0])


def check_torch(log) -> None:
    """Sanity check. A CPU-only machine gets a warning, not a hard failure."""
    try:
        import torch
    except Exception as exc:
        log.warning("torch could not be imported (%s); GPU features unavailable", exc)
        return

    log.info("torch %s (cuda %s)", torch.__version__, getattr(torch.version, "cuda", "-"))
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        log.info(
            "gpu: %s (sm_%s%s, %.1f GB)",
            torch.cuda.get_device_name(0),
            major,
            minor,
            torch.cuda.get_device_properties(0).total_memory / 1024**3,
        )
    else:
        log.warning("no CUDA device found - running on CPU will be very slow")


def _open_browser_when_ready(url: str, log, timeout: float = 60.0) -> None:
    deadline = time.time() + timeout
    health = url.rstrip("/") + "/api/health"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(health, timeout=1.0) as response:
                if response.status == 200:
                    break
        except (urllib.error.URLError, OSError):
            time.sleep(0.25)
    else:
        log.warning("server did not answer in time; not opening a browser")
        return

    import webbrowser

    log.info("opening %s", url)
    webbrowser.open(url)


def _run_child(argv: list[str]) -> int:
    """Run one server process and wait for it. Ctrl+C is not ours to handle.

    The child shares this console, so the same Ctrl+C already reached it; all
    the parent has to do is keep waiting for it to finish rather than die with
    a traceback of its own.
    """
    script = os.path.abspath(__file__)
    child = subprocess.Popen([sys.executable, script, SERVE_FLAG, *argv])
    while True:
        try:
            return child.wait()
        except KeyboardInterrupt:
            continue


def clean_on_exit(code: int) -> None:
    """Tidy up after a session that is over. A restart is not over.

    The only true-exit path there is: the server child always comes back here,
    and ``RESTART_EXIT_CODE`` is the one code that means another one is about
    to start. Nothing in here imports torch or the engine, and nothing in here
    is allowed to raise -- the exit code the .bat sees is the child's.
    """
    from lunar.server import clear_cache as clear_cache_module

    if not clear_cache_module.wanted_on_exit(code, RESTART_EXIT_CODE):
        return
    clear_cache_module.clean_on_exit(get_settings())


def supervise(argv: list[str]) -> int:
    """Keep a server running, relaunching it whenever it asks to restart."""
    command = list(argv)
    while True:
        code = _run_child(command)
        if code != RESTART_EXIT_CODE:
            clean_on_exit(code)
            return code
        # Only the first launch opens a browser: the tab that asked for the
        # restart is still sitting there waiting for the server to come back.
        if "--no-browser" not in command:
            command.append("--no-browser")


def serve(args: argparse.Namespace) -> int:
    settings = get_settings()

    level = args.log_level or settings.get_str("logging.level", "INFO")
    setup_logging(level, tag="server")
    log = get_logger("launch")
    print_banner(log)
    check_torch(log)

    host = args.host or (
        "0.0.0.0"
        if (args.listen or settings.get_bool("server.listen"))
        else settings.get_str("server.host", "127.0.0.1")
    )
    port = args.port or settings.get_int("server.port", 7860)

    from lunar.server import auth as auth_module

    listening = host not in {"127.0.0.1", "localhost", "::1"}
    auth_module.warn_if_open(listening, args.auth)
    if listening and not args.auth:
        log.warning(
            "suggestion: --auth lunar:%s", auth_module.suggest_password()
        )

    autolaunch = settings.get_bool("server.autolaunch_browser", True)
    if args.no_browser:
        autolaunch = False

    display_host = "127.0.0.1" if host == "0.0.0.0" else host
    url = f"http://{display_host}:{port}"

    if autolaunch:
        threading.Thread(
            target=_open_browser_when_ready,
            args=(url, log),
            name="open-browser",
            daemon=True,
        ).start()

    import uvicorn

    from lunar.server.app import create_app

    log.info("serving on %s", url)
    app = create_app(auth_credentials=args.auth)
    app.state.training.set_port(port)
    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_config=None,
        access_log=False,
        # A connection that will not close must not hold a restart up forever.
        timeout_graceful_shutdown=3,
    )
    server = uvicorn.Server(config)
    # Where POST /api/restart looks: without these it answers that it cannot
    # restart, which is the truth when create_app was used on its own.
    app.state.server = server
    app.state.training.set_closing(lambda: server.should_exit)
    app.state.restart_requested = False
    try:
        server.run()
    except KeyboardInterrupt:  # pragma: no cover - uvicorn usually handles it
        log.info("interrupted")
    if getattr(app.state, "restart_requested", False):
        log.info("restarting")
        return RESTART_EXIT_CODE
    log.info("bye")
    return 0


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(raw)
    if args.serve:
        return serve(args)
    return supervise(raw)


if __name__ == "__main__":
    raise SystemExit(main())
