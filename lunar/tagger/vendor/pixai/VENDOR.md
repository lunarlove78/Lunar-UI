# Vendored PixAI Tagger v1.0 model code

`tagger_pipeline.py` is the model file from
[pixai-labs/pixai-tagger-v1.0](https://huggingface.co/pixai-labs/pixai-tagger-v1.0),
copied verbatim so that `lunar/tagger/pixai.py` can build the network and load
the weights without `trust_remote_code=True`.

| | |
| --- | --- |
| Upstream | https://huggingface.co/pixai-labs/pixai-tagger-v1.0 |
| Licence | Apache-2.0 (`LICENSE`) |
| Vendored | 1 file |

## What Lunar uses from it

| Symbol | Why |
| --- | --- |
| `ViTDetClsConfig` | the config class the repo's `config.json` describes |
| `ViTDetCls` | the SAM3-backbone ViTDet classifier, 30,877 labels |
| `rescale_pad` | the 1008x1008 aspect-preserving resize-and-pad |

`RescalePadProcessor` and `TaggerPipeline` are transformers plumbing (an
`AutoImageProcessor` and a registered `Pipeline`). Lunar does the two lines of
preprocessing and the per-category thresholding itself, in `pixai.py`, so that
a transformers release moving `BaseImageProcessor` or `PIPELINE_REGISTRY`
cannot break the backend.

Importing this module calls `register_for_auto_class()` on the three classes
and registers a `"tagger"` pipeline, which is why `lunar/tagger/pixai.py`
imports it lazily, inside `load()`, rather than at module scope.

## Local patches

**None.** The file is byte-identical to upstream.

## Runtime dependencies this pulls in

`timm` (for `timm.layers.DropPath` / `trunc_normal_`) and `torchvision`, plus
`transformers`, `numpy` and `pillow`, which Lunar already had. `timm` was
added to `pyproject.toml` for this.
