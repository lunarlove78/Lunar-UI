"""Finding, hashing, loading and unloading model files.

One model is resident at a time, plus an optional external VAE, plus -- when
``engine.keep_previous_model`` is on and the machine has the RAM -- one more
parked in system RAM so that switching back to it costs nothing. A model is
either a full checkpoint or a split diffusion model, which is a UNet on its
own and needs a text encoder and a VAE named alongside it; the two are told
apart by the ``diffusion_models/`` prefix on the name. Hashes
are computed lazily -- the first generation with a new checkpoint pays for one
sha256 pass, everything after that reads ``cache/hashes.json`` -- because a
10 GB file takes seconds to hash and nobody wants that on startup.

The hash format is A1111's: the first 10 hex characters of the file's sha256
for ``Model hash``, 12 for ``Lora hashes``. That is what makes an image
generated here recognisable to civitai and to other WebUIs.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..core import paths
from ..core.log import get_logger
from ..core.settings import get_settings
from . import archs

log = get_logger(__name__)

MODEL_SUFFIXES = (".safetensors", ".ckpt", ".pt", ".pth", ".sft", ".bin")

#: which settings key holds each folder
FOLDER_SETTINGS = {
    "checkpoints": ("paths.checkpoints", "models/checkpoints"),
    "diffusion_models": ("paths.diffusion_models", "models/diffusion_models"),
    "text_encoders": ("paths.text_encoders", "models/text_encoders"),
    "lora": ("paths.lora", "models/lora"),
    "vae": ("paths.vae", "models/vae"),
    "embeddings": ("paths.embeddings", "models/embeddings"),
    "upscale": ("paths.upscale", "models/upscale"),
    "taesd": ("paths.taesd", "models/taesd"),
}

#: subfolder(s) of ``paths.models_root`` that hold each kind. The names match
#: the layout of the bundled ``models/`` folder, so pointing ``models_root``
#: at a second ComfyUI-style tree picks everything up without more settings.
#: Two kinds have a second, older ComfyUI spelling: a split UNet lives in
#: ``diffusion_models`` on a current tree and in ``unet`` on an older one, and
#: a standalone text encoder lives in ``text_encoders`` or in ``clip``.
MODELS_ROOT_SUBFOLDERS: dict[str, tuple[str, ...]] = {
    "checkpoints": ("checkpoints",),
    "diffusion_models": ("diffusion_models", "unet"),
    "text_encoders": ("text_encoders", "clip"),
    "lora": ("lora",),
    "vae": ("vae",),
    "embeddings": ("embeddings",),
    "upscale": ("upscale",),
    "taesd": ("taesd",),
}

#: How the UI and every job name a split diffusion model. One flat list of
#: models is presented, so the two kinds need telling apart in a single
#: string: a plain name is a checkpoint, ``diffusion_models/<name>`` is a
#: split UNet. The prefix is stripped before the file is looked up, so a
#: checkpoint really sitting in a subfolder called ``diffusion_models`` is the
#: one ambiguous case; put it anywhere else.
DIFFUSION_PREFIX = "diffusion_models/"

_lock = threading.RLock()
_scan_cache: dict[str, list[str]] = {}
_hash_cache: dict[str, dict[str, Any]] | None = None
_hash_lock = threading.Lock()


# ---------------------------------------------------------------------------
# scanning
# ---------------------------------------------------------------------------
def models_root() -> Path | None:
    """The optional second models tree, or ``None`` when it is not set."""
    settings = get_settings()
    if not settings.get_str("paths.models_root", "").strip():
        return None
    return settings.get_path("paths.models_root", "")


def models_root_subfolder(name: str) -> Path | None:
    """``models_root/<name>``, but only when it is set and really a folder.

    For the kinds that have no per-type setting of their own -- ``tags`` and
    ``taggers`` -- so they share one definition of the second tree with
    :func:`folders` instead of re-reading the setting themselves.
    """
    root = models_root()
    if root is None:
        return None
    extra = root / name
    return extra if extra.is_dir() else None


def folders(kind: str) -> list[Path]:
    """Every folder searched for *kind*, the per-type one first.

    The per-type setting is the primary folder and always present, even when
    it does not exist yet. ``paths.models_root``, when set, contributes its
    matching subfolder as a second place to look, but only if that subfolder
    is really there: an empty models_root tree should not change anything.
    """
    key, default = FOLDER_SETTINGS[kind]
    primary = get_settings().get_path(key, default)
    found = [primary]
    seen = {_resolved(primary)}

    root = models_root()
    if root is not None:
        for name in MODELS_ROOT_SUBFOLDERS[kind]:
            extra = root / name
            if extra.is_dir() and _resolved(extra) not in seen:
                found.append(extra)
                seen.add(_resolved(extra))
    return found


def split_model_ref(name: str) -> tuple[str, str]:
    """``"diffusion_models/foo.safetensors"`` -> ``("diffusion_models", "foo.safetensors")``.

    Anything without the prefix is a checkpoint under its own name, which is
    what every job, preset and infotext written before this existed carries.
    """
    text = (name or "").replace("\\", "/")
    if text.startswith(DIFFUSION_PREFIX):
        return "diffusion_models", text[len(DIFFUSION_PREFIX) :]
    return "checkpoints", text


def is_diffusion_ref(name: str) -> bool:
    return split_model_ref(name)[0] == "diffusion_models"


def diffusion_ref(name: str) -> str:
    """The listed name for a diffusion model file, prefix and all."""
    text = (name or "").replace("\\", "/")
    return text if text.startswith(DIFFUSION_PREFIX) else DIFFUSION_PREFIX + text


def _resolved(path: Path) -> str:
    try:
        return str(path.resolve()).lower()
    except OSError:  # pragma: no cover - an unresolvable path is still a path
        return str(path).lower()


def folder(kind: str) -> Path:
    """The primary (per-type) folder for *kind*."""
    return folders(kind)[0]


def scan(kind: str, refresh: bool = False) -> list[str]:
    """Relative, forward-slashed names of every model file under *kind*.

    Subfolders are kept in the name (``anime/foo.safetensors``) so that people
    who organise their checkpoints can still tell them apart in a flat list.
    Every folder of the kind is merged into one list; when two folders hold
    the same relative name, the per-type folder wins.
    """
    with _lock:
        if not refresh and kind in _scan_cache:
            return list(_scan_cache[kind])

        names: list[str] = []
        seen: set[str] = set()
        for root in folders(kind):
            if not root.is_dir():
                continue
            for path in root.rglob("*"):
                if not path.is_file() or path.suffix.lower() not in MODEL_SUFFIXES:
                    continue
                name = path.relative_to(root).as_posix()
                if name.lower() in seen:
                    continue
                seen.add(name.lower())
                names.append(name)
        names.sort(key=str.lower)
        _scan_cache[kind] = names
        return list(names)


def refresh_all() -> dict[str, int]:
    """Rescan every folder. Returns how many files each one holds."""
    from . import prompt as prompt_module

    with _lock:
        _scan_cache.clear()
    prompt_module.invalidate_embedding_cache()
    return {kind: len(scan(kind, refresh=True)) for kind in FOLDER_SETTINGS}


def rescan(kind: str) -> list[str]:
    """Force one folder to be re-read, and drop caches keyed off it.

    Called when a lookup misses: a file dropped into ``models/`` while Lunar
    was running is the common case, and making the user hit Refresh first is
    a worse experience than one extra directory walk.
    """
    names = scan(kind, refresh=True)
    if kind == "embeddings":
        from . import prompt as prompt_module

        prompt_module.invalidate_embedding_cache()
    return names


def resolve(kind: str, name: str) -> Path:
    """Turn a listed name back into a path, refusing anything outside.

    A miss triggers one rescan of that folder before giving up, so a model
    added since startup is found without a manual Refresh.
    """
    if not name:
        raise FileNotFoundError(f"no {kind} named ''")

    roots = folders(kind)
    inside_one = False
    for root in roots:
        candidate = (root / name).resolve()
        try:
            candidate.relative_to(root.resolve())
        except ValueError:
            continue
        inside_one = True
        if candidate.is_file():
            return candidate
    if not inside_one:
        raise ValueError(f"{name!r} escapes the {kind} folder")

    # tolerate a name given without its extension
    stem = Path(name).stem.lower()
    for known in scan(kind):
        if Path(known).stem.lower() == stem:
            found = _in_any_folder(roots, known)
            if found is not None:
                return found

    # Nothing matched the cached listing: the file may have appeared since.
    for known in rescan(kind):
        if Path(known).stem.lower() == stem:
            found = _in_any_folder(folders(kind), known)
            if found is not None:
                return found
    raise FileNotFoundError(f"no {kind} named {name!r}")


def _in_any_folder(roots: list[Path], name: str) -> Path | None:
    """The first of *roots* that really holds *name*."""
    for root in roots:
        candidate = root / name
        if candidate.is_file():
            return candidate
    return None


# ---------------------------------------------------------------------------
# hashing
# ---------------------------------------------------------------------------
def _hash_file() -> Path:
    return paths.CACHE_DIR / "hashes.json"


def _load_hashes() -> dict[str, dict[str, Any]]:
    global _hash_cache
    if _hash_cache is None:
        path = _hash_file()
        try:
            _hash_cache = json.loads(path.read_text("utf-8")) if path.is_file() else {}
        except Exception:  # pragma: no cover - a corrupt cache is not fatal
            log.warning("hash cache at %s is unreadable; starting a new one", path)
            _hash_cache = {}
    return _hash_cache


def _save_hashes() -> None:
    path = _hash_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(_load_hashes(), indent=1, sort_keys=True), "utf-8")
    tmp.replace(path)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def short_hash(path: Path | str, length: int = 10) -> str:
    """A1111's short sha256, cached on (path, size, mtime)."""
    path = Path(path)
    try:
        stat = path.stat()
    except OSError:
        return ""

    try:
        key = path.resolve().relative_to(paths.ROOT).as_posix()
    except ValueError:
        key = str(path.resolve())

    with _hash_lock:
        cache = _load_hashes()
        entry = cache.get(key)
        if (
            entry
            and entry.get("size") == stat.st_size
            and abs(float(entry.get("mtime", 0)) - stat.st_mtime) < 1e-6
        ):
            return entry["sha256"][:length]

    started = time.time()
    digest = file_sha256(path)
    log.info(
        "hashed %s (%.1f MB) in %.1fs", path.name, stat.st_size / 1e6, time.time() - started
    )

    with _hash_lock:
        _load_hashes()[key] = {
            "sha256": digest,
            "size": stat.st_size,
            "mtime": stat.st_mtime,
        }
        _save_hashes()
    return digest[:length]


def checkpoint_hash(name: str) -> str:
    """The short hash of whatever *name* points at, checkpoint or split UNet."""
    kind, bare = split_model_ref(name)
    try:
        return short_hash(resolve(kind, bare), 10)
    except Exception:  # pragma: no cover
        return ""


def lora_path(name: str) -> Path:
    """The file behind a LoRA tag's name.

    A job that was given LoRAs by full path maps their aliases to the files
    in :mod:`lora_cache`; every other name is looked up in the LoRA folders.
    """
    from . import lora_cache

    override = lora_cache.override_path(name)
    if override is not None:
        return override
    return resolve("lora", name)


def lora_hash(name: str) -> str:
    try:
        return short_hash(lora_path(name), 12)
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# the resident model
# ---------------------------------------------------------------------------
@dataclass
class LoadedCheckpoint:
    """Everything one checkpoint contributes to a generation."""

    name: str
    path: Path
    model: Any
    clip: Any
    vae: Any
    arch: archs.ArchInfo
    hash: str = ""
    #: ``"checkpoints"`` or ``"diffusion_models"``: where ``path`` came from
    kind: str = "checkpoints"
    #: the text encoder file this model was loaded with: always set for a split
    #: diffusion model, set on a full checkpoint only when its own one was
    #: overridden, "" when the checkpoint supplied its own
    text_encoder_name: str = ""
    #: that file, so a park can be sized without another lookup
    text_encoder_path: Path | None = None
    #: VAE override currently in force: "Automatic", "None" or a file name
    vae_name: str = "Automatic"
    #: the external VAE file behind ``vae_name``, and the mtime it had when it
    #: was read, so asking for the same VAE again -- which every job does --
    #: does not build a second copy of it. Both are unset while the VAE is the
    #: checkpoint's own or switched off.
    vae_path: Path | None = None
    vae_mtime: float = 0.0
    #: LoRA set already patched into ``model``/``clip``
    loras: tuple = ()
    #: ``(name, path)`` for each LoRA in that set that was a full-path
    #: override (see lora_cache), so the same alias meaning another file in
    #: a later job is not mistaken for the set already applied
    lora_sources: tuple = ()
    #: untouched originals, so LoRAs can be swapped without reloading
    base_model: Any = None
    base_clip: Any = None
    baked_vae: Any = None

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "hash": self.hash,
            "kind": self.kind,
            "text_encoder": self.text_encoder_name,
            "vae": self.vae_name,
            "arch": self.arch.as_dict(),
            "loras": [
                {"name": n, "unet": u, "te": t} for n, u, t in self.loras
            ],
        }


_current: LoadedCheckpoint | None = None

#: At most one model waits in system RAM, so that switching back to the model
#: you came from does not read gigabytes off disk again. See :func:`park`.
_parked: LoadedCheckpoint | None = None

#: System RAM that must still be free after a park, in bytes. Below this the
#: previous model is released as it always was: a parked model is a
#: convenience, and pushing the machine into its page file is not one.
PARK_MIN_FREE_RAM = 8 * 1024**3


def current() -> LoadedCheckpoint | None:
    return _current


def current_name() -> str:
    return _current.name if _current is not None else ""


def parked() -> LoadedCheckpoint | None:
    """The model waiting in system RAM, if there is one."""
    return _parked


def parked_name() -> str:
    return _parked.name if _parked is not None else ""


def _identity(name: str, text_encoder: str) -> tuple[str, str]:
    """What makes two loads the same model.

    A model loaded with a text encoder beside it -- a split model, which has no
    choice, or a checkpoint whose own one was overridden -- is both its files.
    A requested identity and a stored one are built by this one function and
    normalised the same way, so no model is ever reloaded because the two were
    spelled differently: ``("sdxl.safetensors", "")`` means a checkpoint on its
    own at both ends.
    """
    return ((name or "").strip(), (text_encoder or "").strip())


def _load_text_encoder(path: Path, embeddings: list[str]) -> Any:
    """The clip built from one standalone text encoder file.

    The text encoder family is detected from the file's own keys
    (``comfy.sd.detect_te_model``), and the branch that recognises Anima's
    Qwen3-0.6B ignores ``clip_type`` entirely, so the default is the right
    thing to pass rather than a guess.

    *embeddings* is every embeddings folder, primary first: comfy's
    ``load_embed`` takes a list as happily as a single directory.
    """
    import comfy.sd

    return comfy.sd.load_clip(
        [str(path)],
        embedding_directory=embeddings,
        clip_type=comfy.sd.CLIPType.STABLE_DIFFUSION,
    )


def load_checkpoint(
    name: str, force: bool = False, text_encoder: str = ""
) -> LoadedCheckpoint:
    """Make *name* the resident model, parking or unloading what was there.

    *name* is a checkpoint name, or ``diffusion_models/<name>`` for a split
    diffusion model, which needs *text_encoder* to name a file under
    ``paths.text_encoders`` as well: there is no text encoder in the file
    itself. A split model also has no VAE of its own, so an external one has
    to be picked -- :func:`set_vae` is where that is enforced.

    A full checkpoint takes *text_encoder* too, as an override: given one, the
    checkpoint's own text encoder is not even built and the named file is used
    in its place. Left empty -- which is the normal case -- the checkpoint
    supplies its own, exactly as it always did.
    """
    global _current, _parked

    with _lock:
        wanted = _identity(name, text_encoder)
        if (
            _current is not None
            and _identity(_current.name, _current.text_encoder_name) == wanted
            and not force
        ):
            return _current

        kind, bare = split_model_ref(name)
        if kind == "diffusion_models" and not (text_encoder or "").strip():
            raise RuntimeError(
                f"{bare} is a diffusion model and has no text encoder of its "
                "own: pick a text encoder as well"
            )

        restored = None
        if not force and _parked is not None:
            if _identity(_parked.name, _parked.text_encoder_name) == wanted:
                restored = _parked
                _parked = None

        path = restored.path if restored is not None else resolve(kind, bare)
        settings = get_settings()

        if _current is not None:
            previous, _current = _current, None
            # Restoring the parked model empties the slot, so the model being
            # left can take it: going back and forth between two models reads
            # neither of them off disk twice.
            # Either way the previous model's weights are in system RAM and
            # one collect-and-empty has run by the time this returns -- park()
            # and release() both end with it -- so the load below starts from
            # an empty card rather than fighting the model it just replaced.
            if _can_park(previous):
                park(previous)
            else:
                log.info("unloading %s", previous.name)
                release(previous)
                unload_all()

        if restored is not None:
            _current = restored
            log.info("restored %s from system RAM", restored.name)
            return restored

        import comfy.sd

        started = time.time()
        # The primary folder is created if it is not there yet; every folder of
        # the kind, that one first, is what comfy is told to search.
        folder("embeddings").mkdir(parents=True, exist_ok=True)
        embeddings = [str(p) for p in folders("embeddings")]

        # The requested text encoder, normalised the same way _identity() does
        # it, so what is stored below compares equal to what was asked for.
        wanted_te = wanted[1]

        text_encoder_path: Path | None = None
        if kind == "diffusion_models":
            model = comfy.sd.load_diffusion_model(str(path))
            text_encoder_path = resolve("text_encoders", wanted_te)
            clip = _load_text_encoder(text_encoder_path, embeddings)
            vae = None
        elif wanted_te:
            # An override on a full checkpoint. The file's own text encoder is
            # not built at all -- output_clip=False -- so nothing is read off
            # disk and then thrown away.
            text_encoder_path = resolve("text_encoders", wanted_te)
            model, _, vae, _ = comfy.sd.load_checkpoint_guess_config(
                str(path),
                output_vae=True,
                output_clip=False,
                output_clipvision=False,
                embedding_directory=embeddings,
            )
            clip = _load_text_encoder(text_encoder_path, embeddings)
        else:
            model, clip, vae, _ = comfy.sd.load_checkpoint_guess_config(
                str(path),
                output_vae=True,
                output_clip=True,
                output_clipvision=False,
                embedding_directory=embeddings,
            )
            if clip is None:
                raise RuntimeError(
                    f"{bare} has no text encoder of its own: pick a Text "
                    "encoder in the top bar as well"
                )

        model = archs.apply_overrides(
            model,
            prediction=settings.get_str("engine.prediction", "auto"),
            ztsnr=settings.get_str("engine.ztsnr", "auto"),
        )
        arch = archs.describe(model)

        loaded = LoadedCheckpoint(
            name=name,
            path=path,
            model=model,
            clip=clip,
            vae=vae,
            arch=arch,
            kind=kind,
            text_encoder_name=wanted_te,
            text_encoder_path=text_encoder_path,
            base_model=model,
            base_clip=clip,
            baked_vae=vae,
        )
        _current = loaded
        log.info(
            "loaded %s in %.1fs: %s, %s%s",
            name,
            time.time() - started,
            arch.label,
            arch.prediction,
            ", ZTSNR" if arch.ztsnr else "",
        )

        # Hashing is deferred: it reads the whole file again and the first
        # generation should not wait for it unless infotext needs it.
        loaded.hash = ""
        return loaded


# ---------------------------------------------------------------------------
# the one parked model
#
# "Keep one checkpoint in RAM if space allows": switching model is the slowest
# thing Lunar does, and going back and forth between two of them is the common
# way to work. So the model being switched away from is not released, it is
# pushed out of VRAM and left in system RAM, ready to be handed back.
#
# Exactly one model is parked. Parking a second releases the first, so the
# ceiling is two models' worth of RAM and never more. A parked model keeps
# whatever LoRA set it was patched with: the next job's set is applied on
# restore exactly as it would be on a model that never left, and a different
# set rebuilds from the clean base copy the park also kept.
# ---------------------------------------------------------------------------
def _patchers(loaded: LoadedCheckpoint) -> list[Any]:
    """Every distinct ModelPatcher *loaded* holds, each one once.

    A LoRA-patched model is a clone of the base patcher, and the CLIP and the
    VAE wrap a patcher of their own rather than being one, so the six fields
    collapse to between two and four real patchers.
    """
    seen: set[int] = set()
    found: list[Any] = []
    for candidate in (
        loaded.model,
        loaded.base_model,
        loaded.clip,
        loaded.base_clip,
        loaded.vae,
        loaded.baked_vae,
    ):
        if candidate is None:
            continue
        # CLIP and VAE wrap their ModelPatcher; a model *is* one.
        patcher = getattr(candidate, "patcher", candidate)
        if patcher is None or not hasattr(patcher, "detach"):
            continue
        if id(patcher) in seen:
            continue
        seen.add(id(patcher))
        found.append(patcher)
    return found


def _patcher_to_system_ram(patcher: Any) -> None:
    """Put one patcher's weights in system RAM whatever comfy would prefer.

    comfy moves a model it unloads to the patcher's *offload device*, and on a
    card with 20 GB or more Lunar runs with ``--highvram``, where that offload
    device is the card itself: ``unload_all_models()`` and ``detach()`` then
    leave every byte of the UNet exactly where it was. A park or a release has
    to be unconditional, so the move is made here by hand.
    """
    import comfy.model_management as mm

    load_device = getattr(patcher, "load_device", None)
    if load_device is not None and mm.is_device_cpu(load_device):
        # Nothing was ever on a card, and the dynamic patcher below refuses to
        # unload a CPU load device at all.
        return

    is_dynamic = getattr(patcher, "is_dynamic", None)
    if callable(is_dynamic) and is_dynamic():
        # The dynamic patcher keeps its weights in pinned host buffers and
        # lends slices of them to the card through a vbar; its own
        # unpatch_model() deliberately passes device_to=None rather than ever
        # calling .to() on the module. So its unload path is the only correct
        # way to get the VRAM back here too.
        patcher.partially_unload(None, 1e32)
        return

    module = getattr(patcher, "model", None)
    if module is None or not hasattr(module, "to"):
        return
    module.to("cpu")
    # comfy reads these two back when it decides what to load and how much
    # room it needs, so they have to agree with where the weights really are.
    # ModelPatcher.unpatch_model() sets the same pair when it moves a model.
    if hasattr(module, "device"):
        import torch

        module.device = torch.device("cpu")
    if hasattr(module, "model_loaded_weight_memory"):
        module.model_loaded_weight_memory = 0


def _to_system_ram(loaded: LoadedCheckpoint | None) -> None:
    """Move everything *loaded* holds off the card, failures and all.

    One patcher that cannot be moved must never be what breaks a model
    switch, so each one is tried on its own and a failure is only logged.
    """
    if loaded is None:
        return
    for patcher in _patchers(loaded):
        try:
            _patcher_to_system_ram(patcher)
        except Exception:  # pragma: no cover - never fail a switch on this
            log.debug("a patcher could not be moved to system RAM", exc_info=True)


def _reclaim_vram() -> None:
    """Collect the dropped patchers and hand the freed blocks back to the driver.

    comfy's ``soft_empty_cache`` is ``torch.cuda.empty_cache()`` plus an
    ``ipc_collect()``, and neither sees a tensor the garbage collector has not
    reached yet, so the order matters.
    """
    import gc

    gc.collect()
    try:
        import comfy.model_management as mm

        mm.soft_empty_cache(force=True)
    except Exception:  # pragma: no cover - torch may not even be up yet
        log.debug("could not empty the VRAM cache", exc_info=True)


def _park_size(loaded: LoadedCheckpoint) -> int:
    """Roughly what parking *loaded* costs in RAM: its files on disk."""
    total = 0
    for path in (loaded.path, loaded.text_encoder_path):
        if path is None:
            continue
        try:
            total += path.stat().st_size
        except OSError:  # pragma: no cover - a file that vanished
            pass
    return total


def free_ram() -> int:
    """Available system RAM in bytes, or 0 when psutil cannot say."""
    try:
        import psutil
    except Exception:  # pragma: no cover - psutil is a dependency
        return 0
    try:
        return int(psutil.virtual_memory().available)
    except Exception:  # pragma: no cover - defensive
        return 0


def _can_park(loaded: LoadedCheckpoint) -> bool:
    if not get_settings().get_bool("engine.keep_previous_model", True):
        return False
    available = free_ram()
    if available <= 0:
        return False
    if available - _park_size(loaded) < PARK_MIN_FREE_RAM:
        log.info(
            "not keeping %s in RAM: only %.1f GB free",
            loaded.name,
            available / 1024**3,
        )
        return False
    return True


def park(loaded: LoadedCheckpoint) -> None:
    """Push *loaded* out of VRAM and keep it in system RAM as the one spare."""
    global _parked

    with _lock:
        if _parked is not None and _parked is not loaded:
            log.info("releasing the parked %s", _parked.name)
            previous, _parked = _parked, None
            release(previous)

        _parked = loaded

    # comfy's own unload moves every resident model's weights to its offload
    # device and forgets it was loaded; the ModelPatcher stays valid and
    # reloads itself the next time it is used, which is exactly what a park
    # is. Nothing is detached, so nothing has to be read off disk again.
    #
    # Under --highvram that offload device is the card, so the weights have to
    # be walked to system RAM by hand afterwards. Handing the model back is
    # unaffected: load_models_gpu() finds no LoadedModel for the patcher, so
    # it builds a fresh one and model_load() -> partially_load(self.device)
    # loads the weights onto the card again on first use.
    try:
        import comfy.model_management as mm

        mm.unload_all_models()
    except Exception:  # pragma: no cover - torch may not even be up yet
        log.debug("could not push the parked model out of VRAM", exc_info=True)
    _to_system_ram(loaded)
    _reclaim_vram()
    log.info("keeping %s in system RAM", loaded.name)


def drop_parked() -> str:
    """Release the parked model, if any. Returns its name, or ``""``."""
    global _parked

    with _lock:
        if _parked is None:
            return ""
        previous, _parked = _parked, None
    name = previous.name
    release(previous)
    return name


def ensure_hash(loaded: LoadedCheckpoint) -> str:
    if not loaded.hash:
        loaded.hash = short_hash(loaded.path, 10)
    return loaded.hash


def set_vae(name: str) -> str:
    """``"Automatic"`` (the checkpoint's own), ``"None"``, or a file name."""
    global _current
    with _lock:
        if _current is None:
            raise RuntimeError("no checkpoint is loaded")

        choice = (name or "Automatic").strip()
        split = _current.kind == "diffusion_models"
        if choice.lower() in {"", "automatic", "auto", "none"}:
            if split:
                # There is nothing to fall back to: a split diffusion model
                # ships without a VAE, so one has to be named.
                raise RuntimeError(
                    f"{_current.name} is a diffusion model and has no VAE of "
                    "its own: pick a VAE as well"
                )
            _drop_external_vae(_current)
            if choice.lower() == "none":
                _current.vae = None
                _current.vae_name = "None"
            else:
                _current.vae = _current.baked_vae
                _current.vae_name = "Automatic"
            return _current.vae_name

        import comfy.sd
        import comfy.utils

        path = resolve("vae", choice)
        mtime = _mtime(path)
        # Every job asks for its VAE, so the same external file is requested
        # over and over; reading it again each time builds a second VAE and
        # leaves the first one on the card. The mtime is part of the identity
        # so that editing the file in place still picks the new one up.
        if (
            _current.vae is not None
            and _current.vae is not _current.baked_vae
            and _current.vae_path == path
            and _current.vae_mtime == mtime
        ):
            return _current.vae_name

        _drop_external_vae(_current)
        state_dict = comfy.utils.load_torch_file(str(path))
        _current.vae = comfy.sd.VAE(sd=state_dict)
        _current.vae_name = choice
        _current.vae_path = path
        _current.vae_mtime = mtime
        log.info("external VAE: %s", choice)
        return _current.vae_name


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:  # pragma: no cover - a file that vanished
        return 0.0


def _drop_external_vae(loaded: LoadedCheckpoint) -> None:
    """Let go of the external VAE on *loaded*, never of the baked one.

    ``baked_vae`` is the checkpoint's own and belongs to the checkpoint for as
    long as it is resident; only a VAE this module read off a separate file is
    ours to throw away.
    """
    vae = loaded.vae
    loaded.vae_path = None
    loaded.vae_mtime = 0.0
    if vae is None or vae is loaded.baked_vae:
        return

    patcher = getattr(vae, "patcher", vae)
    try:
        _patcher_to_system_ram(patcher)
    except Exception:  # pragma: no cover - never fail a VAE switch on this
        log.debug("the old VAE could not be moved to system RAM", exc_info=True)
    loaded.vae = None
    _reclaim_vram()


# ---------------------------------------------------------------------------
# LoRA
# ---------------------------------------------------------------------------
def apply_loras(loaded: LoadedCheckpoint, specs) -> LoadedCheckpoint:
    """Patch a LoRA set onto the resident checkpoint.

    Patching is not free, so the set currently applied is remembered and a
    repeat generation with the same LoRAs is a no-op. Changing the set
    rebuilds from the unpatched originals rather than stacking patches.
    """
    from . import lora_cache

    wanted = tuple(sorted((s.name, round(s.unet, 4), round(s.te, 4)) for s in specs))
    sources = lora_cache.sources(name for name, _, _ in wanted)
    if wanted == loaded.loras and sources == loaded.lora_sources:
        return loaded

    import comfy.sd

    model = loaded.base_model
    clip = loaded.base_clip
    applied: list[tuple[str, float, float]] = []

    for name, unet, te in wanted:
        try:
            path = lora_path(name)
        except Exception:
            log.warning("lora %r not found, ignoring", name)
            continue
        if unet == 0.0 and te == 0.0:
            continue
        try:
            # The job's preload cache when there is one, else the file, read
            # exactly as it always was.
            state_dict = lora_cache.state_dict(path)
            model, clip = comfy.sd.load_lora_for_models(
                model, clip, state_dict, unet, te
            )
        except Exception:
            log.exception("lora %r could not be applied", name)
            continue
        applied.append((name, unet, te))

    # The clones the last set was patched into are replaced here, and each one
    # carries a dict of original weights so its patch could be undone. They
    # are only dropped, not detached: a clone shares the base model's module,
    # so unpatch_model() on it would move the base's weights to the offload
    # device and zero its loaded-weight bookkeeping, which means reading the
    # whole checkpoint back onto the card every time a LoRA slider moves.
    # comfy does the same thing itself -- load_models_gpu() detaches a stale
    # clone with unpatch_all=False when the new one is loaded -- so letting go
    # and collecting is both correct and the cheaper half.
    stale = [
        patcher
        for patcher in (loaded.model, loaded.clip)
        if patcher is not None
        and patcher is not loaded.base_model
        and patcher is not loaded.base_clip
        and patcher is not model
        and patcher is not clip
    ]
    loaded.model = model
    loaded.clip = clip
    loaded.loras = tuple(applied)
    loaded.lora_sources = sources
    if stale:
        import gc

        stale.clear()
        gc.collect()
    if applied:
        log.info("loras applied: %s", ", ".join(n for n, _, _ in applied))
    return loaded


def forget_job_loras(force: bool = False) -> bool:
    """Put the resident model back on its unpatched originals after a job.

    For a job whose LoRAs only meant something inside it: full-path aliases
    (always), or LoRAs whose tensors were preloaded onto the card (*force*),
    which the patched clone would otherwise keep holding until the next job
    changed the set. Returns True when anything was dropped.
    """
    loaded = _current
    if loaded is None or not loaded.loras and not loaded.lora_sources:
        return False
    if not force and not loaded.lora_sources:
        return False
    if loaded.base_model is not None:
        loaded.model = loaded.base_model
    if loaded.base_clip is not None:
        loaded.clip = loaded.base_clip
    loaded.loras = ()
    loaded.lora_sources = ()
    _reclaim_vram()
    return True


# ---------------------------------------------------------------------------
# unloading
# ---------------------------------------------------------------------------
def release(loaded: LoadedCheckpoint | None) -> None:
    """Hand back everything one checkpoint holds, before the next one loads.

    Only one main checkpoint may be resident, and "resident" is more than the
    UNet: a LoRA-patched model is a *clone* of the base ModelPatcher carrying
    a dict of original weights so the patch can be undone, and the CLIP and
    VAE have patchers of their own. Dropping the Python references alone
    leaves comfy holding all of it until its own garbage collection notices,
    which is how a second checkpoint ends up sharing the card with the first.
    Detaching each patcher explicitly makes the handover deterministic.
    """
    if loaded is None:
        return

    for patcher in _patchers(loaded):
        try:
            patcher.detach(unpatch_all=True)
        except Exception:  # pragma: no cover - never fail an unload on this
            log.debug("a patcher could not be detached", exc_info=True)

    # detach() moves each model to its offload device, which under --highvram
    # is the card, so on its own it frees no VRAM at all. This is the step
    # that actually empties the card.
    _to_system_ram(loaded)

    loaded.model = None
    loaded.clip = None
    loaded.vae = None
    loaded.base_model = None
    loaded.base_clip = None
    loaded.baked_vae = None
    loaded.vae_path = None
    loaded.vae_mtime = 0.0
    loaded.loras = ()
    loaded.lora_sources = ()

    # Only now, with the last reference gone, is there anything for the
    # collector to find and anything for the allocator to hand back.
    _reclaim_vram()


def unload_all() -> dict[str, Any]:
    """Drop everything -- the resident model and the parked one -- and hand
    the VRAM and the RAM back."""
    global _current

    with _lock:
        had = _current.name if _current is not None else None
        previous, _current = _current, None
    release(previous)
    dropped = drop_parked()

    try:
        import comfy.model_management as mm

        mm.unload_all_models()
    except Exception:  # pragma: no cover - torch may not even be up yet
        pass
    # After unload_all_models(), not before it: a patcher comfy was still
    # holding is only collectable once it has let go of it.
    _reclaim_vram()
    return {"unloaded": had, "unparked": dropped or None}


# ---------------------------------------------------------------------------
# listing for the API
# ---------------------------------------------------------------------------
def _arch_marks() -> dict[str, str]:
    """Base type per listed model, for the marks in the model picker.

    Keyed the way the UI names a model: a checkpoint under its own name, a
    split diffusion model under its ``diffusion_models/`` ref. Only recognised
    files appear. A file that cannot be read is simply left out -- a mark is a
    nicety and must never be what breaks the listing.
    """
    from . import modelinfo

    marks: dict[str, str] = {}
    for kind, ref in (("checkpoints", lambda n: n), ("diffusion_models", diffusion_ref)):
        for name in scan(kind):
            try:
                found = modelinfo.base_type(resolve(kind, name))
            except Exception:  # pragma: no cover - a missing file is not fatal
                continue
            if found:
                marks[ref(name)] = found
    return marks


def listing(refresh: bool = False) -> dict[str, Any]:
    if refresh:
        refresh_all()
    from . import upscalers

    loaded = current()
    return {
        "checkpoints": scan("checkpoints"),
        # Listed under their bare names; the UI and every job refer to one as
        # ``diffusion_models/<name>`` so that a single model field can carry
        # either kind. See DIFFUSION_PREFIX.
        "diffusion_models": scan("diffusion_models"),
        "text_encoders": scan("text_encoders"),
        "vae": ["Automatic", "None"] + scan("vae"),
        "loras": scan("lora"),
        "embeddings": scan("embeddings"),
        "upscalers": upscalers.upscaler_list(),
        # base type per model ref, for the marks in the model picker; only the
        # recognised ones are here, so a missing key means "unknown"
        "arch": _arch_marks(),
        "current": loaded.summary() if loaded is not None else None,
        "parked": parked_name() or None,
    }
