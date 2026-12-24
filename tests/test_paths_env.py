"""The hard rule: nothing Lunar touches lives outside the project root."""

import os
import sys

from lunar.core import env, paths


def test_root_is_the_project_folder():
    assert (paths.ROOT / "pyproject.toml").is_file()
    assert (paths.ROOT / "RunLunarMaster.bat").is_file()
    assert paths.LUNAR_DIR == paths.ROOT / "lunar"


def test_every_cache_var_points_inside_the_root():
    env.setup_env(force=True)
    for name in env.cache_var_names():
        value = os.environ[name]
        assert paths.is_inside_root(value), f"{name}={value} escapes the root"


def test_alloc_conf_is_set_for_torch():
    """The allocator hint has to be one torch actually honours here.

    ``expandable_segments`` is Linux-only; on Windows torch warns and ignores
    it, so Lunar asks for cudaMallocAsync there instead.
    """
    env.setup_env(force=True)
    value = os.environ["PYTORCH_CUDA_ALLOC_CONF"]
    assert value == env.default_alloc_conf()
    if sys.platform == "win32":
        assert "cudaMallocAsync" in value
    else:
        assert "expandable_segments" in value


def test_setup_env_is_idempotent():
    first = env.setup_env(force=True)
    second = env.setup_env()
    assert first == second


def test_ensure_dirs_creates_everything():
    paths.ensure_dirs()
    for directory in paths.RUNTIME_DIRS:
        assert directory.is_dir(), directory


def test_resolve_and_is_inside_root():
    assert paths.resolve("models/lora") == paths.MODELS_DIR / "lora"
    assert paths.is_inside_root(paths.OUTPUTS_DIR / "x.png")
    assert not paths.is_inside_root(os.path.expanduser("~"))


def test_tempdir_is_in_root():
    import tempfile

    env.setup_env(force=True)
    tempfile.tempdir = None
    assert paths.is_inside_root(tempfile.gettempdir())
