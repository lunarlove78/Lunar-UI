"""Re-vendor ComfyUI's headless core into ``vendor/comfyui``.

Reproducible: given the same tag it always produces the same file set.

    python vendor/update_comfy.py v0.37.1
    python vendor/update_comfy.py v0.37.1 --check   # verify, change nothing

The clone lands in ``tmp/`` (gitignored, inside the project root, like
everything else Lunar creates) and is reused if it is already there.

What is vendored
----------------
* ``comfy/``          -- the whole engine package (models, samplers, loaders)
* ``node_helpers.py`` -- the only module ``comfy/`` imports from outside itself
* ``folder_paths.py`` -- comfy's path table; ``lunar.engine.comfy_boot``
                         rewrites every entry to point inside our root

Everything else in the upstream tree is server / node-graph / frontend code
that a headless engine never touches, so it is deliberately left out. Nothing
is patched: what lands in ``vendor/comfyui`` is byte-identical to the tag.
"""

from __future__ import annotations

import argparse
import filecmp
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR_DIR = ROOT / "vendor" / "comfyui"
CLONE_DIR = ROOT / "tmp" / "ComfyUI"
REPO = "https://github.com/comfyanonymous/ComfyUI.git"

#: (source path relative to the clone, kind). Order matters only for logging.
FILE_SET: tuple[tuple[str, str], ...] = (
    ("comfy", "tree"),
    ("node_helpers.py", "file"),
    ("folder_paths.py", "file"),
    ("LICENSE", "file"),
)

#: never copied, even from inside a vendored tree
EXCLUDE_DIR_NAMES = {"__pycache__", ".git", "examples"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".png", ".jpg"}


def _run(*args: str, cwd: Path | None = None) -> str:
    result = subprocess.run(
        args,
        cwd=str(cwd) if cwd else None,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def ensure_clone(tag: str) -> Path:
    CLONE_DIR.parent.mkdir(parents=True, exist_ok=True)
    if not (CLONE_DIR / ".git").is_dir():
        print(f"[vendor] cloning {REPO} -> {CLONE_DIR}")
        _run("git", "clone", "--filter=blob:none", REPO, str(CLONE_DIR))
    else:
        print(f"[vendor] reusing clone at {CLONE_DIR}")
        _run("git", "fetch", "--tags", "--force", cwd=CLONE_DIR)
    _run("git", "checkout", "--force", tag, cwd=CLONE_DIR)
    commit = _run("git", "rev-parse", "HEAD", cwd=CLONE_DIR)
    print(f"[vendor] {tag} -> {commit}")
    return CLONE_DIR


def _wanted(path: Path) -> bool:
    if path.suffix.lower() in EXCLUDE_SUFFIXES:
        return False
    return not any(part in EXCLUDE_DIR_NAMES for part in path.parts)


def _iter_sources(clone: Path) -> list[tuple[Path, Path]]:
    """[(absolute source, path relative to vendor/comfyui)] sorted."""
    pairs: list[tuple[Path, Path]] = []
    for name, kind in FILE_SET:
        source = clone / name
        if not source.exists():
            raise SystemExit(f"[vendor] missing in the clone: {name}")
        if kind == "file":
            pairs.append((source, Path(name)))
            continue
        for child in sorted(source.rglob("*")):
            if not child.is_file():
                continue
            relative = child.relative_to(clone)
            if not _wanted(relative):
                continue
            pairs.append((child, relative))
    return sorted(pairs, key=lambda pair: pair[1].as_posix())


def copy(clone: Path, check: bool) -> tuple[int, list[str]]:
    pairs = _iter_sources(clone)
    differences: list[str] = []

    if check:
        existing = {
            p.relative_to(VENDOR_DIR).as_posix()
            for p in VENDOR_DIR.rglob("*")
            if p.is_file() and _wanted(p.relative_to(VENDOR_DIR))
        }
        expected = {relative.as_posix() for _, relative in pairs}
        differences += [f"only in vendor/: {n}" for n in sorted(existing - expected)]
        differences += [f"missing from vendor/: {n}" for n in sorted(expected - existing)]
        for source, relative in pairs:
            target = VENDOR_DIR / relative
            if target.is_file() and not filecmp.cmp(source, target, shallow=False):
                differences.append(f"differs: {relative.as_posix()}")
        return len(pairs), differences

    if VENDOR_DIR.exists():
        shutil.rmtree(VENDOR_DIR)
    for source, relative in pairs:
        target = VENDOR_DIR / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    return len(pairs), differences


def file_set_hash() -> str:
    """Hash of the vendored tree; goes into VENDOR.md so drift is visible."""
    digest = hashlib.sha256()
    for path in sorted(VENDOR_DIR.rglob("*")):
        if not path.is_file():
            continue
        digest.update(path.relative_to(VENDOR_DIR).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", help="upstream tag, e.g. v0.37.1")
    parser.add_argument(
        "--check",
        action="store_true",
        help="compare vendor/comfyui against the tag without writing anything",
    )
    args = parser.parse_args(argv)

    clone = ensure_clone(args.tag)
    count, differences = copy(clone, args.check)

    if args.check:
        if differences:
            print(f"[vendor] {len(differences)} difference(s):")
            for line in differences[:50]:
                print(f"  {line}")
            return 1
        print(f"[vendor] vendor/comfyui matches {args.tag} ({count} files)")
        return 0

    commit = _run("git", "rev-parse", "HEAD", cwd=clone)
    print(f"[vendor] copied {count} files into {VENDOR_DIR}")
    print(f"[vendor] tag {args.tag} commit {commit} tree-hash {file_set_hash()}")
    print("[vendor] remember to update vendor/VENDOR.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
