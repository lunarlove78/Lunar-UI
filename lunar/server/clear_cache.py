"""Throw away what the session left behind: scratch files and unkept images.

Two roots, two rules:

* everything under ``tmp/`` goes, because nothing in there outlives a run;
* every image under ``outputs/`` goes, saved or not: Save already copied the
  keepers into ``outputs-saved/``, and that folder is the only thing left
  standing, even when it sits inside ``outputs/``.

Nothing else is ever touched. ``cache/`` holds model downloads worth gigabytes
and hours, ``outputs-saved/`` is the keep pile itself, and both are left alone
even when a root is mis-set to point at one.

The walking is here rather than in the route so it can be pointed at throwaway
folders in a test: every root arrives as an argument. Links are never followed
and never deleted -- a junction into someone's photo library is exactly the
thing this must not walk into -- and a file that will not delete is counted and
stepped over rather than aborting the run half done.

:func:`clean_on_exit` is the one function here that reads settings, because the
launcher calling it on the way out has nothing else to read them for. Its three
roots can still be named explicitly, which is how a test points it at a
throwaway folder.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from ..core.log import get_logger

log = get_logger(__name__)

#: what counts as a generated image under the outputs root
IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp"})

#: an image's parameters, if a build or a plugin wrote them beside it
SIDECAR_SUFFIX = ".txt"


@dataclass
class ClearReport:
    """What went, or what would go on a dry run."""

    images: int = 0
    temp_files: int = 0
    bytes: int = 0
    skipped: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "images": self.images,
            "temp_files": self.temp_files,
            "bytes": self.bytes,
            "skipped": self.skipped,
        }


def is_link(path: Path) -> bool:
    """A symlink or, on Windows, a junction. Neither is ours to follow."""
    try:
        if path.is_symlink():
            return True
    except OSError:  # pragma: no cover - a path the OS will not even stat
        return True
    junction = getattr(os.path, "isjunction", None)
    if junction is not None:
        try:
            return bool(junction(path))
        except OSError:  # pragma: no cover
            return True
    return False


def inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _files(root: Path, skip: Path | None = None) -> Iterator[tuple[Path, bool]]:
    """Every file under *root*, with a flag saying it is a link to step over.

    *skip* is a folder whose whole subtree is left out of the walk: the keep
    pile, when it sits inside the folder being cleared.
    """
    for folder, dirs, names in os.walk(root, followlinks=False):
        here = Path(folder)
        # os.walk reports a junction as a directory; drop it before descending
        dirs[:] = [
            name
            for name in dirs
            if not is_link(here / name) and not (skip is not None and inside(here / name, skip))
        ]
        for name in names:
            path = here / name
            yield path, is_link(path)


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _prune(root: Path, skip: Path | None = None) -> None:
    """Remove the folders left empty under *root*. The root itself stays.

    Nothing in or at *skip* is removed, even when it is empty.
    """
    # os.walk's lists predate the folders pruned on the way back up, so
    # emptiness is asked of the filesystem rather than of the snapshot.
    for folder, _dirs, _names in os.walk(root, topdown=False, followlinks=False):
        here = Path(folder)
        if here == root or is_link(here):
            continue
        if skip is not None and inside(here, skip):
            continue
        if not inside(here, root):  # pragma: no cover - os.walk cannot leave
            continue
        try:
            if any(here.iterdir()):
                continue
        except OSError:  # pragma: no cover - vanished under us
            continue
        try:
            here.rmdir()
        except OSError:
            pass


def _walk_temp(tmp: Path | None, report: ClearReport, dry_run: bool) -> None:
    """Count, and unless *dry_run* delete, every file under the scratch root.

    Folded into *report* rather than returning one of its own, so the one
    pass :func:`clear` makes over two roots still answers with one tally.
    """
    if tmp is None or not tmp.is_dir() or is_link(tmp):
        return
    for path, link in _files(tmp):
        if link:
            report.skipped += 1
            continue
        if not inside(path, tmp):  # pragma: no cover - belt and braces
            report.skipped += 1
            continue
        weight = _size(path)
        if dry_run:
            report.temp_files += 1
            report.bytes += weight
            continue
        try:
            path.unlink()
        except OSError:
            # locked by whatever wrote it: leave it and say so
            report.skipped += 1
            continue
        report.temp_files += 1
        report.bytes += weight


def clear_temp(tmp_root: Path | None, dry_run: bool = False) -> ClearReport:
    """Delete only the scratch files, leaving every picture where it is.

    What the exit pass runs when ``system.clear_temp_on_exit`` is on, and the
    half of :func:`clear` that can never cost anybody an image.
    """
    report = ClearReport()
    tmp = tmp_root.resolve() if tmp_root else None
    _walk_temp(tmp, report, dry_run)
    if not dry_run and tmp is not None and tmp.is_dir() and not is_link(tmp):
        _prune(tmp)
    return report


def clear(
    *,
    outputs_root: Path | None,
    saved_root: Path | None,
    tmp_root: Path | None,
    dry_run: bool = True,
) -> ClearReport:
    """Count, and unless *dry_run* delete, everything the two rules name."""
    report = ClearReport()

    outputs = outputs_root.resolve() if outputs_root else None
    saved = saved_root.resolve() if saved_root else None
    tmp = tmp_root.resolve() if tmp_root else None

    # An outputs root that IS the keep pile, or sits inside it, would have this
    # deleting the very files it is supposed to protect. Refuse the whole pass.
    if outputs is not None and saved is not None and inside(outputs, saved):
        outputs = None

    if outputs is not None and outputs.is_dir() and not is_link(outputs):
        for path, link in _files(outputs, skip=saved):
            if link:
                report.skipped += 1
                continue
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            if not inside(path, outputs):  # pragma: no cover - belt and braces
                report.skipped += 1
                continue
            sidecar = path.with_suffix(SIDECAR_SUFFIX)
            keep_sidecar = sidecar.is_file() and not is_link(sidecar)

            weight = _size(path)
            if dry_run:
                report.images += 1
                report.bytes += weight + (_size(sidecar) if keep_sidecar else 0)
                continue

            if keep_sidecar:
                weight += _size(sidecar)
            try:
                path.unlink()
            except OSError:
                # locked by a viewer, or read-only: leave it and say so
                report.skipped += 1
                continue
            report.images += 1
            report.bytes += weight
            if keep_sidecar:
                try:
                    sidecar.unlink()
                except OSError:
                    report.skipped += 1

    _walk_temp(tmp, report, dry_run)

    if not dry_run:
        for root in (outputs, tmp):
            if root is not None and root.is_dir() and not is_link(root):
                _prune(root, skip=saved if root is outputs else None)

    return report


# ---------------------------------------------------------------------------
# the pass the launcher makes on the way out
# ---------------------------------------------------------------------------
def wanted_on_exit(exit_code: int, restart_code: int) -> bool:
    """True when *exit_code* means the session is over, not restarting.

    The whole decision, in one place with no filesystem in it, so the rule
    "a restart never cleans" is a thing a test can state rather than a thing
    a test has to spawn a process to observe.
    """
    return int(exit_code) != int(restart_code)


def clean_on_exit(
    settings: Any,
    *,
    outputs_root: Path | None = None,
    saved_root: Path | None = None,
    tmp_root: Path | None = None,
) -> ClearReport:
    """Throw away what ``system.clear_*_on_exit`` says to, and nothing else.

    Two independent switches. ``clear_temp_on_exit`` empties the scratch
    folder, which costs nobody anything and is on by default;
    ``clear_unsaved_on_exit`` runs the same pass the Clear cache button runs,
    which does cost pictures, and is off unless it was asked for.

    Never raises: this is called while the process is shutting down, where an
    exception would turn a tidy exit into a traceback and a non-zero code the
    .bat would report as a crash. Named roots override what the settings say,
    which is how a test points the pass at a throwaway folder.
    """
    report = ClearReport()
    try:
        temp_wanted = bool(settings.get_bool("system.clear_temp_on_exit", True))
        unsaved_wanted = bool(settings.get_bool("system.clear_unsaved_on_exit", False))
        if not temp_wanted and not unsaved_wanted:
            return report

        from ..core import paths

        tmp = tmp_root if tmp_root is not None else paths.TMP_DIR
        if temp_wanted:
            part = clear_temp(tmp, dry_run=False)
            report.temp_files += part.temp_files
            report.bytes += part.bytes
            report.skipped += part.skipped

        if unsaved_wanted:
            outputs = (
                outputs_root
                if outputs_root is not None
                else settings.get_path("paths.outputs", "outputs")
            )
            saved = (
                saved_root
                if saved_root is not None
                else settings.get_path("paths.outputs_saved", "outputs-saved")
            )
            part = clear(
                outputs_root=outputs, saved_root=saved, tmp_root=None, dry_run=False
            )
            report.images += part.images
            report.bytes += part.bytes
            report.skipped += part.skipped

        log.info(
            "exit cleanup: %s image(s), %s temp file(s), %s byte(s), %s skipped",
            report.images,
            report.temp_files,
            report.bytes,
            report.skipped,
        )
    except Exception as exc:  # noqa: BLE001 - a tidy exit outranks this pass
        log.warning("exit cleanup skipped: %s", exc)
    return report
