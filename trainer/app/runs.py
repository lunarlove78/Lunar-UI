"""Training saves: one folder per run, inside the train folder.

    <train_dir>/_runs/<name>/
        run.json            mode, values snapshot (no secrets), command, state
        config.toml         training arguments handed to sd-scripts
        dataset.toml        dataset definition
        sample_prompts.txt  (if sample prompts were given)
        train.log           full stdout/stderr
        metrics.jsonl       parsed progress, step loss and one row per epoch
        checkpoints.jsonl   one row per saved model
        tensorboard/        the logging_dir handed to sd-scripts

The checkpoints and the sample images themselves are *not* in there: the
layout is flat, so they sit in the train folder beside the dataset folders,
the way kohya_ss leaves them. A run claims the ones that carry its
``output_name`` and were written at or after it started.

Runs made before this layout live in ``<project>/runs``. They are listed and
read exactly as before and never written to again.
"""

from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path
from typing import Any

from .paths import LEGACY_RUNS_DIR, clean_dir, runs_root, sample_root
from .schema.common import LORA_ALL, SECRET_KEYS
from .settings import current_train_dir

_SAFE_RUN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")
_IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp"}

# A sample or a checkpoint written in the second before run.json recorded the
# start time still belongs to the run; clock granularity is not a reason to
# hide a file.
_CLAIM_SLACK_S = 5.0


class RunError(Exception):
    pass


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", (text or "").strip()).strip("_")


def new_run_name(base: str) -> str:
    stem = slug(base) or "run"
    return f"{stem}-{time.strftime('%Y%m%d-%H%M%S')}"


# ---------------------------------------------------------------- roots


def roots() -> list[Path]:
    """Every folder that may hold a run folder, newest layout first.

    The current train folder's ``_runs`` plus the legacy project folder. A
    run saved under a train folder you are no longer pointing at is not
    listed, which is the same rule as "the runs live with the dataset".
    """
    out: list[Path] = []
    seen: set[str] = set()
    for cand in (runs_root(current_train_dir()), LEGACY_RUNS_DIR):
        try:
            key = str(cand.resolve())
        except OSError:
            continue
        if key in seen:
            continue
        seen.add(key)
        out.append(cand)
    return out


def _check_name(name: str) -> str:
    if not _SAFE_RUN_NAME.match(name or ""):
        raise RunError(f"invalid run name: {name!r}")
    return name


def _inside(root: Path, name: str) -> Path:
    """``root/name``, proved to be inside ``root``."""
    _check_name(name)
    base = root.resolve()
    path = (base / name).resolve()
    if path == base or base not in path.parents:
        raise RunError(f"run path escapes the runs folder: {name!r}")
    return path


def new_run_dir(name: str, train_dir: Any) -> Path:
    """Where a run that is about to start will keep its bookkeeping."""
    return _inside(runs_root(train_dir), name)


def run_dir(name: str) -> Path:
    """Resolve an existing run's folder, in either runs root.

    Falls back to the first root so a caller that is about to create the
    folder still gets a usable path.
    """
    _check_name(name)
    first: Path | None = None
    for root in roots():
        path = _inside(root, name)
        if first is None:
            first = path
        if (path / "run.json").is_file() or path.is_dir():
            return path
    if first is None:
        raise RunError(f"run not found: {name}")
    return first


def strip_secrets(values: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in (values or {}).items() if k not in SECRET_KEYS}


# ---------------------------------------------------------------- write


def write_run_json(name: str, payload: dict[str, Any], target: Path | None = None) -> Path:
    d = target if target is not None else run_dir(name)
    d.mkdir(parents=True, exist_ok=True)
    path = d / "run.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def create_run(
    name: str,
    mode: str,
    values: dict[str, Any],
    command: list[str],
    target: Path | None = None,
) -> dict[str, Any]:
    clean = strip_secrets(values)
    payload = {
        "name": name,
        "mode": mode,
        "values": clean,
        "command": command,
        # Written so a run stays readable even once the form moves on: these
        # two are what identifies its checkpoints and samples in the flat
        # train folder.
        "train_dir": clean_dir(clean.get("train_dir")),
        "output_name": clean_dir(clean.get("output_name")),
        "state": "queued",
        "exit_code": None,
        "created_at": time.time(),
        "started_at": None,
        "finished_at": None,
    }
    write_run_json(name, payload, target)
    return payload


def update_run(name: str, target: Path | None = None, **fields: Any) -> dict[str, Any]:
    payload = (json.loads((target / "run.json").read_text(encoding="utf-8"))
               if target is not None else read_run(name))
    payload.update(fields)
    write_run_json(name, payload, target=target)
    return payload


# ---------------------------------------------------------------- read


def read_run(name: str) -> dict[str, Any]:
    path = run_dir(name) / "run.json"
    if not path.is_file():
        raise RunError(f"run not found: {name}")
    return json.loads(path.read_text(encoding="utf-8"))


def _run_meta(d: Path) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "name": d.name, "mode": None, "state": "unknown",
        "train_dir": "", "output_name": "",
    }
    rj = d / "run.json"
    if rj.is_file():
        try:
            data = json.loads(rj.read_text(encoding="utf-8"))
            meta.update(
                mode=data.get("mode"),
                state=data.get("state", "unknown"),
                exit_code=data.get("exit_code"),
                created_at=data.get("created_at"),
                finished_at=data.get("finished_at"),
                train_dir=clean_dir(data.get("train_dir")),
                output_name=clean_dir(data.get("output_name")),
            )
        except (OSError, json.JSONDecodeError):
            meta["state"] = "unreadable"
    meta["has_log"] = (d / "train.log").is_file()
    meta["n_checkpoints"] = len(read_checkpoints(d))
    meta["n_samples"] = len(_samples_in(d)) if _SAFE_RUN_NAME.match(d.name) else 0
    return meta


def list_runs() -> list[dict[str, Any]]:
    """Every run in either runs root, newest first, no name listed twice."""
    found: dict[str, dict[str, Any]] = {}
    for root in roots():
        if not root.is_dir():
            continue
        try:
            children = sorted(root.iterdir(), reverse=True)
        except OSError:
            continue
        for d in children:
            if not d.is_dir() or d.name in found:
                continue
            found[d.name] = _run_meta(d)
    return sorted(
        found.values(),
        key=lambda m: (m.get("created_at") or 0, m["name"]),
        reverse=True,
    )


def load_values(name: str) -> dict[str, Any]:
    """Values snapshot, for refilling the form from a past run."""
    data = read_run(name)
    return {"mode": data.get("mode"), "values": data.get("values") or {}}


def read_metrics(name: str, limit: int | None = None) -> list[dict[str, Any]]:
    rows = _read_jsonl(run_dir(name) / "metrics.jsonl")
    if limit is not None and len(rows) > limit:
        step = max(1, len(rows) // limit)
        rows = rows[::step]
    return rows


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def read_log(name: str, tail: int = 500) -> list[str]:
    path = run_dir(name) / "train.log"
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return lines[-tail:]


# ---------------------------------------------------------------- epochs


def read_checkpoints(d: Path) -> list[dict[str, Any]]:
    return _read_jsonl(d / "checkpoints.jsonl")


def epochs_for(name: str) -> dict[str, Any]:
    """The per-epoch loss curve and the checkpoints that go with it.

    The checkpoint rows are re-checked against the disk on every read: the
    log line that names a file is printed before the write finishes, and a
    file can be deleted later, so ``exists`` and ``size`` here are what is
    true now rather than what was true when the line was parsed.
    """
    d = run_dir(name)
    epochs: list[dict[str, Any]] = []
    metrics = _read_jsonl(d / "metrics.jsonl")
    for row in metrics:
        if row.get("epoch_loss") is None or row.get("epoch") is None:
            continue
        try:
            epochs.append({
                "epoch": int(row["epoch"]),
                "loss": float(row["epoch_loss"]),
                "step": int(row["step"]) if row.get("step") is not None else None,
            })
        except (TypeError, ValueError):
            continue
    if not epochs:
        # Older runs recorded epoch boundaries and step loss, before the
        # runner wrote explicit epoch averages. Recover their last reading
        # at each boundary so existing saved curves remain useful.
        from .runner import EpochWatch
        watch = EpochWatch()
        recovered = []
        for row in metrics:
            try:
                completed = watch.feed(row)
            except (TypeError, ValueError):
                continue
            if completed:
                recovered.append(completed)
        try:
            state = json.loads((d / "run.json").read_text(encoding="utf-8")).get("state")
        except (OSError, ValueError):
            state = None
        if state == "done":
            last = watch.finish()
            if last:
                recovered.append(last)
        epochs = [{"epoch": r["epoch"], "loss": r["epoch_loss"], "step": r["step"]}
                  for r in recovered]
    # One row per epoch; a later row for the same epoch wins.
    by_epoch: dict[int, dict[str, Any]] = {}
    for row in epochs:
        by_epoch[row["epoch"]] = row

    checkpoints: list[dict[str, Any]] = []
    for row in read_checkpoints(d):
        path = clean_dir(row.get("path"))
        size = row.get("size")
        exists = False
        if path:
            try:
                st = Path(path).stat()
                exists = True
                size = st.st_size
            except OSError:
                exists = False
        checkpoints.append({
            "epoch": row.get("epoch"),
            "step": row.get("step"),
            "file": row.get("file") or (Path(path).name if path else ""),
            "path": path,
            "size": size,
            "exists": exists,
            "t": row.get("t"),
        })

    return {
        "epochs": [by_epoch[k] for k in sorted(by_epoch)],
        "checkpoints": checkpoints,
    }


# ---------------------------------------------------------------- samples


def _claim_after(d: Path) -> float:
    """The moment a run started, as a floor for claiming flat output."""
    rj = d / "run.json"
    try:
        data = json.loads(rj.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return 0.0
    for key in ("started_at", "created_at"):
        val = data.get(key)
        if isinstance(val, (int, float)) and val > 0:
            return float(val) - _CLAIM_SLACK_S
    return 0.0


def _sample_base(d: Path) -> tuple[Path | None, str, float]:
    """Where this run's sample images are, and how to tell them apart.

    Returns the folder, the ``output_name`` prefix a file must carry (empty
    means take everything) and the earliest mtime that counts.
    """
    rj = d / "run.json"
    train_dir = ""
    output_name = ""
    try:
        data = json.loads(rj.read_text(encoding="utf-8"))
        train_dir = clean_dir(data.get("train_dir"))
        output_name = clean_dir(data.get("output_name"))
    except (OSError, json.JSONDecodeError):
        pass

    if train_dir:
        base = sample_root(train_dir)
        return base, output_name, _claim_after(d)
    # A run from the old layout kept its samples inside the run folder.
    legacy = d / "samples"
    return (legacy if legacy.is_dir() else None), "", 0.0


def _samples_in(d: Path) -> list[dict[str, Any]]:
    base, prefix, after = _sample_base(d)
    if base is None or not base.is_dir():
        return []
    out: list[dict[str, Any]] = []
    try:
        entries = sorted(base.rglob("*"))
    except OSError:
        return []
    for p in entries:
        try:
            if not p.is_file() or p.suffix.lower() not in _IMAGE_EXT:
                continue
            st = p.stat()
        except OSError:
            continue
        if prefix and not p.name.startswith(prefix):
            continue
        if st.st_mtime < after:
            continue
        # sd-scripts uses e000001 for epochs and 000001 for steps.
        # Never infer an epoch from file time or a step-only sample.
        marker = re.search(r"(?:^|_)(e?\d{6,})_\d+_\d{14}(?:_-?\d+)?$", p.stem)
        epoch = int(marker[1][1:]) if marker and marker[1].startswith("e") else None
        step = int(marker[1]) if marker and not marker[1].startswith("e") else None
        out.append({
            "path": p.relative_to(base).as_posix(),
            "size": st.st_size,
            "mtime": st.st_mtime,
            "epoch": epoch,
            "step": step,
        })
    out.sort(key=lambda s: s["mtime"])
    return out


def list_samples(name: str) -> list[dict[str, Any]]:
    return _samples_in(run_dir(name))


def sample_path(name: str, rel: str) -> Path:
    """Resolve one sample image, refusing anything outside the sample folder."""
    base, prefix, after = _sample_base(run_dir(name))
    if base is None:
        raise RunError(f"sample not found: {rel}")
    base = base.resolve()
    if ".." in Path(rel).parts or Path(rel).is_absolute():
        raise RunError(f"invalid sample path: {rel!r}")
    path = (base / rel).resolve()
    if base not in path.parents and path != base:
        raise RunError(f"sample path escapes the sample folder: {rel!r}")
    if not path.is_file() or path.suffix.lower() not in _IMAGE_EXT:
        raise RunError(f"sample not found: {rel}")
    if prefix and not path.name.startswith(prefix):
        raise RunError(f"sample not found: {rel}")
    return path


# ---------------------------------------------------------------- delete


# ---------------------------------------------------------------- continue


def _newest(paths: list[Path]) -> Path | None:
    best: tuple[float, Path] | None = None
    for p in paths:
        try:
            t = p.stat().st_mtime
        except OSError:
            continue
        if best is None or t > best[0]:
            best = (t, p)
    return best[1] if best else None


def _free_name(out_dir: Path, base: str) -> str:
    """An output name no file in the folder starts with yet."""
    try:
        taken = [p.name for p in out_dir.iterdir()]
    except OSError:
        taken = []
    n = 1
    while True:
        cand = f"{base}-cont" + ("" if n == 1 else str(n))
        if not any(t == cand or t.startswith(cand + ".") or t.startswith(cand + "-")
                   for t in taken):
            return cand
        n += 1


def continue_plan(name: str) -> dict[str, Any]:
    """The values that pick a finished run back up.

    A saved training state is resumed as is. Without one, the newest
    checkpoint becomes the starting weights of a fresh run. Whenever the
    epoch count starts over, the output name changes, so the new run never
    writes over the old run's checkpoints.
    """
    d = run_dir(name)
    data = read_run(name)
    mode = data.get("mode") or ""
    values = data.get("values") or {}
    out_name = clean_dir(data.get("output_name")) or clean_dir(values.get("output_name"))
    train_dir = clean_dir(data.get("train_dir"))
    out_dir = Path(train_dir) if train_dir else d
    after = _claim_after(d)
    lora = mode in LORA_ALL

    state_dir: Path | None = None
    if out_name and out_dir.is_dir():
        pat = re.compile(r"^" + re.escape(out_name) + r"(?:-\d{3,6}|-step\d{8})?-state$")
        try:
            found = [p for p in out_dir.iterdir()
                     if p.is_dir() and pat.match(p.name) and p.stat().st_mtime >= after]
        except OSError:
            found = []
        state_dir = _newest(found)

    if state_dir is not None:
        plan: dict[str, Any] = {"kind": "resume", "from": str(state_dir),
                                "values": {"resume": str(state_dir)}}
        if lora:
            plan["note"] = ("Resuming from " + state_dir.name +
                            ". Optimizer, step and epoch carry on; raise Epochs to train further.")
        else:
            plan["values"]["output_name"] = _free_name(out_dir, out_name)
            plan["note"] = ("Resuming optimizer state from " + state_dir.name +
                            ". Fine-tune scripts restart the epoch count, so the output is renamed.")
        return plan

    ckpt: Path | None = None
    rows = [r for r in read_checkpoints(d) if r.get("path")]
    for r in reversed(rows):
        p = Path(str(r["path"]))
        if p.is_file():
            ckpt = p
            break
    if ckpt is None and out_name:
        final = out_dir / f"{out_name}.safetensors"
        try:
            if final.is_file() and final.stat().st_mtime >= after:
                ckpt = final
        except OSError:
            pass
    if ckpt is None:
        raise RunError("this run left no saved state and no checkpoint to continue from")

    new_values: dict[str, Any] = {"resume": None}
    if lora:
        new_values.update(network_weights=str(ckpt), dim_from_weights=True)
    else:
        new_values["pretrained_model_name_or_path"] = str(ckpt)
    if out_name:
        new_values["output_name"] = _free_name(out_dir, out_name)
    return {
        "kind": "weights",
        "from": str(ckpt),
        "values": new_values,
        "note": ("Starting from " + ckpt.name + " with a fresh optimizer and schedule. "
                 "Epochs now count the extra training."),
    }


def delete_run(name: str) -> dict[str, Any]:
    """Remove one run folder. Never a checkpoint, never a sample image."""
    path = run_dir(name)
    ok = False
    for root in roots():
        if root.resolve() in path.parents:
            ok = True
            break
    if not ok:
        raise RunError("refusing to delete anything outside a runs folder")
    if not path.is_dir():
        raise RunError(f"run not found: {name}")
    shutil.rmtree(path)
    return {"deleted": name}
