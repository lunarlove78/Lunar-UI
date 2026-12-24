# Vendored ComfyUI core

`vendor/comfyui/` is a pinned, headless subset of
[ComfyUI](https://github.com/comfyanonymous/ComfyUI). Lunar's engine
(`lunar/engine/`) wraps it; nothing outside `lunar/engine/` imports it.

Vendoring this code is why Lunar is GPL-3.0. The upstream licence is kept at
`vendor/comfyui/LICENSE`.

## Pin

| | |
| --- | --- |
| Upstream | https://github.com/comfyanonymous/ComfyUI |
| Tag | `v0.37.1` |
| Commit | `3f767e7f67bc587e88d6de6668eb424f725d4649` |
| Vendored | 370 files |
| Tree hash | `3020698c52924f30` (sha256 over sorted path+bytes, first 16 hex) |

## File set

| Path | Why |
| --- | --- |
| `comfy/` | the whole engine package: model detection, loaders, samplers, schedulers, TAESD, text encoders, LoRA |
| `node_helpers.py` | the only module `comfy/` imports from outside itself (`comfy/hooks.py`) |
| `folder_paths.py` | comfy's path table; `lunar.engine.comfy_boot` rewrites every entry to a directory inside the Lunar root |
| `LICENSE` | upstream GPL-3.0 text |

Excluded while copying: `__pycache__`, `*.pyc`/`*.pyo`, and the documentation
screenshots under `comfy/comfy_types/examples/`.

Everything else upstream ships -- `server.py`, `nodes.py`, `execution.py`,
`app/`, `api_server/`, `comfy_extras/`, the frontend packages, the database
layer -- is server / node-graph / UI code that a headless engine never
touches, so it is deliberately not vendored. Where Lunar needs behaviour that
upstream implements as a node (RescaleCFG, latent upscaling, spandrel
upscalers, Align Your Steps sigmas) it is reimplemented in `lunar/engine/`
against the vendored core rather than pulled in from `comfy_extras/`.

## Local patches

**None.** Every file under `vendor/comfyui/` is byte-identical to the tag.
`python vendor/update_comfy.py v0.37.1 --check` verifies that and exits
non-zero on any drift.

If a patch ever becomes unavoidable it must be listed here, one row per file,
with the reason and a link to the upstream issue.

## Runtime dependencies this pulls in

Added to `pyproject.toml` because the vendored code imports them on the SDXL
path: `torchsde`, `einops`, `transformers`, `tokenizers`, `sentencepiece`,
`scipy`, `tqdm`, `comfy-aimdo`, `comfy-kitchen`, and `spandrel` for the
upscaler models. `comfy-aimdo` and `comfy-kitchen` are unguarded imports in
`comfy/model_management.py`, `comfy/ops.py`, `comfy/model_patcher.py`,
`comfy/utils.py` and `comfy/storage.py`, so they are not optional at this pin.

Not vendored dependencies: `kornia`, `opencv`, `av`, `alembic`, `SQLAlchemy`,
`aiohttp` -- nothing in the vendored file set imports them outside model
families Lunar does not load (`comfy/ldm/sam3`, video VAEs).

## Re-vendoring

```
python vendor/update_comfy.py <tag>          # re-copy the same file set
python vendor/update_comfy.py <tag> --check  # verify, change nothing
```

The clone lands in `tmp/ComfyUI` (gitignored, inside the root). After a bump:
update the table above, re-run the engine tests, and re-check the sampler and
scheduler name maps in `lunar/engine/samplers.py` -- upstream adds samplers
regularly and any new one needs an A1111 display name.
