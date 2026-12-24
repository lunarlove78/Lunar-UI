"""Where the tagger models live, and how they get there.

One folder per backend under ``paths.taggers`` (``models/taggers`` by
default), each holding exactly the files that backend needs -- the repos also
contain benchmark PDFs, screenshots and alternate checkpoints, and none of
that is worth the download. The folder is created on first use, never at
startup: an install that only ever generates images should not grow an empty
``models/taggers`` tree.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from ..core.log import get_logger

log = get_logger(__name__)

#: backend id -> (repo, the files to fetch, the files that must exist afterwards)
REPOS: dict[str, dict[str, object]] = {
    "furry": {
        # Was RedRocket/JTP-3; the repo is now RedRocket/Hydra and carries
        # both checkpoints. These lists are the default model's, JTP-3 Hydra:
        # FURRY_MODELS holds each one's own.
        "repo_id": "RedRocket/Hydra",
        # The legacy JTP-3 checkpoint keeps its tag table outside the
        # safetensors, in data/<model name>-tags.csv, so both come down.
        "allow_patterns": [
            "models/jtp-3-hydra.safetensors",
            "data/jtp-3-hydra-tags.csv",
            "data/jtp-3-hydra-val.csv",
        ],
        "required": [
            "models/jtp-3-hydra.safetensors",
            "data/jtp-3-hydra-tags.csv",
            "data/jtp-3-hydra-val.csv",
        ],
        "label": "JTP-3 Hydra (furry / e621)",
        "size": "~1.0 GB",
    },
    "anime": {
        "repo_id": "pixai-labs/pixai-tagger-v1.0",
        # config.json carries all 30,877 tag names and the per-category
        # thresholds, so it is not optional.
        "allow_patterns": ["model.safetensors", "config.json"],
        "required": ["model.safetensors", "config.json"],
        "label": "PixAI Tagger v1.0 (anime / danbooru)",
        "size": "~2.5 GB",
    },
    "taggerine": {
        "repo_id": "lodestones/taggerine",
        # The vocabulary with categories and aliases: the categories decide
        # which tags are wanted, and the aliases are the names worth writing.
        "allow_patterns": [
            "tagger_proto.safetensors",
            "tagger_vocab_with_categories_and_alias_updated.json",
        ],
        "required": [
            "tagger_proto.safetensors",
            "tagger_vocab_with_categories_and_alias_updated.json",
        ],
        "label": "Taggerine (furry + anime / e621 + danbooru)",
        "size": "~5.3 GB",
    },
    "caption": {
        "repo_id": "fancyfeast/llama-joycaption-beta-one-hf-llava",
        # Left to transformers: a LLaVA checkpoint is a dozen files and
        # from_pretrained already knows which.
        "allow_patterns": None,
        "required": ["config.json"],
        "label": "JoyCaption Beta One (captions)",
        "size": "~17 GB",
    },
}


#: The furry repo's checkpoints, by file name -- what ``FurryConfig.model_file``
#: picks. Both sit in the one ``furry`` folder; each fetches only its own files.
FURRY_MODELS: dict[str, dict[str, object]] = {
    "jtp-3-hydra.safetensors": {
        "label": "JTP-3 Hydra",
        "size": "~1.0 GB",
        "required": [
            "models/jtp-3-hydra.safetensors",
            "data/jtp-3-hydra-tags.csv",
            "data/jtp-3-hydra-val.csv",
        ],
    },
    "hydra-3.5.safetensors": {
        "label": "Hydra 3.5",
        # Not published in the README; the same So400m backbone as JTP-3, so
        # the same order of size. An estimate, not a measured number.
        "size": "~1.0 GB",
        # The tag table, implications and validation counts live inside the
        # safetensors' own metadata, so the checkpoint is the whole download.
        "required": ["models/hydra-3.5.safetensors"],
    },
}
FURRY_DEFAULT = "jtp-3-hydra.safetensors"


def _spec(name: str, variant: str | None = None) -> dict[str, object] | None:
    """*name*'s download spec, narrowed to one furry checkpoint when asked.

    An unknown variant falls back to the backend's default lists, which is
    what every call did before there was a second checkpoint.
    """
    spec = REPOS.get(name)
    if spec is None or name != "furry" or variant is None:
        return spec
    model = FURRY_MODELS.get(variant)
    if model is None:
        return spec
    files = list(model["required"])  # type: ignore[call-overload]
    return {
        **spec,
        "allow_patterns": files,
        "required": files,
        "label": f"{model['label']} (furry / e621)",
        "size": model["size"],
    }


def root() -> Path:
    """The taggers folder, from settings. Not created here."""
    from ..core.settings import get_settings

    return get_settings().get_path("paths.taggers", "models/taggers")


def secondary_root() -> Path | None:
    """``paths.models_root``'s ``taggers`` subfolder, when it is really there.

    A read-only second place to look: a backend already sitting in someone's
    shared models tree is used from there instead of downloaded again. Nothing
    is ever written into it.
    """
    from ..engine.models import models_root_subfolder  # noqa: PLC0415 - lazy

    return models_root_subfolder("taggers")


def _complete(folder: Path, spec: dict[str, object]) -> bool:
    required = spec["required"]
    assert isinstance(required, list)
    return all((folder / relative).exists() for relative in required)


def backend_dir(name: str, variant: str | None = None) -> Path:
    """Where *name*'s files are.

    The primary folder whenever it already holds the backend, mirroring the
    way a per-type models folder wins over ``paths.models_root``. The secondary
    tree only when it really holds a complete backend, so a download always
    lands in the primary folder -- including when the secondary tree holds a
    half-finished copy.
    """
    primary = root() / name
    spec = _spec(name, variant)
    if spec is not None and not _complete(primary, spec):
        secondary = secondary_root()
        if secondary is not None and _complete(secondary / name, spec):
            return secondary / name
    return primary


def is_downloaded(name: str, variant: str | None = None) -> bool:
    """True when every file the backend (or that furry checkpoint) needs is on disk."""
    spec = _spec(name, variant)
    if spec is None:
        return False
    return _complete(backend_dir(name, variant), spec)


def status() -> dict[str, dict[str, object]]:
    """What ``GET /api/tagger/options`` reports about each model.

    The furry entry also lists its checkpoints under ``models``, each with its
    own size and whether it is on disk, so the form can pick between them.
    """
    out: dict[str, dict[str, object]] = {
        name: {
            "repo_id": spec["repo_id"],
            "label": spec["label"],
            "size": spec["size"],
            "downloaded": is_downloaded(name),
            "path": str(backend_dir(name)),
        }
        for name, spec in REPOS.items()
    }
    out["furry"]["models"] = {
        file: {
            "label": model["label"],
            "size": model["size"],
            "downloaded": is_downloaded("furry", file),
        }
        for file, model in FURRY_MODELS.items()
    }
    return out


def ensure(
    name: str,
    log_fn: Callable[[str], None] | None = None,
    variant: str | None = None,
) -> Path:
    """Make sure *name*'s files are on disk, downloading what is missing.

    *variant* names one furry checkpoint, so only its files come down.
    Returns the folder. The first call for a backend is a multi-gigabyte
    download; every call after it is a cheap existence check, because
    ``snapshot_download`` is skipped entirely once the files are there.
    """
    spec = _spec(name, variant)
    if spec is None:
        raise ValueError(f"no tagger backend called {name!r}")

    folder = backend_dir(name, variant)
    if is_downloaded(name, variant):
        return folder

    say = log_fn or (lambda message: log.info("%s", message))
    say(
        f"[{name}] fetching {spec['repo_id']} ({spec['size']}) into "
        f"{folder} -- first run only"
    )
    folder.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import snapshot_download  # noqa: PLC0415 - lazy

    snapshot_download(
        repo_id=str(spec["repo_id"]),
        local_dir=str(folder),
        allow_patterns=spec["allow_patterns"],  # type: ignore[arg-type]
    )

    missing = [
        relative
        for relative in spec["required"]  # type: ignore[union-attr]
        if not (folder / relative).exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"{spec['repo_id']} downloaded but is missing: {', '.join(missing)}"
        )
    say(f"[{name}] ready")
    return folder


def resolve_device(requested: str) -> str:
    """``cuda`` when there is a card, ``cpu`` otherwise.

    A tagger run on the CPU is slow but not useless -- for JoyCaption it is
    hopeless, and that backend says so itself.
    """
    if requested == "cpu":
        return "cpu"
    import torch  # noqa: PLC0415 - lazy: the server process has no torch

    if not torch.cuda.is_available():
        log.warning("no CUDA device; the tagger will run on the CPU")
        return "cpu"
    return "cuda"
