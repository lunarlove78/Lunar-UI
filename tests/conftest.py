import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from lunar.core import env, paths  # noqa: E402

env.setup_env()


def _cuda_available() -> bool:
    try:
        import pynvml

        pynvml.nvmlInit()
        return pynvml.nvmlDeviceGetCount() > 0
    except Exception:
        return False


HAS_CUDA = _cuda_available()

requires_cuda = pytest.mark.skipif(not HAS_CUDA, reason="no CUDA device")


def pytest_addoption(parser):
    parser.addoption(
        "--keep-test-models",
        action="store_true",
        default=False,
        help="do not delete the synthetic checkpoints in tmp/test_models afterwards",
    )


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "gpu: needs a real CUDA device and the synthetic checkpoints"
    )


@pytest.fixture(scope="session")
def project_root() -> Path:
    return paths.ROOT


@pytest.fixture
def worker():
    """A live worker process, torn down whatever the test does to it."""
    from lunar.server.worker_client import WorkerClient

    events = []
    client = WorkerClient(on_event=events.append, heartbeat_interval=3600.0)
    assert client.start(timeout=60.0), "worker did not come up"
    client.events = events  # type: ignore[attr-defined]
    try:
        yield client
    finally:
        client.stop(timeout=5.0)
