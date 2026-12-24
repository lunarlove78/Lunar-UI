# Vendored Taggerine model code

`inference_tagger_standalone.py` is the standalone inference script from
[lodestones/taggerine](https://huggingface.co/lodestones/taggerine), copied
verbatim so that `lunar/tagger/taggerine.py` can build the network and load the
weights without running anything fetched at runtime.

| | |
| --- | --- |
| Upstream | https://huggingface.co/lodestones/taggerine |
| Revision | `ba76a13a17a9d1844298a68c142c5aae6191505d` |
| Licence | Apache-2.0 (`LICENSE`) |
| Vendored | 1 file |

## What Lunar uses from it

`DINOv3Tagger` (the DINOv3 ViT-H/16+ backbone and its head slot),
`_split_and_clean_state_dict`, `_build_head_from_checkpoint`, and the
constants `FEATURE_DIM`, `PATCH_SIZE`, `_IMAGENET_MEAN` and `_IMAGENET_STD`.

Not used: the `Tagger` wrapper (it prints, reads images from paths and URLs,
and picks its own device), `preprocess_image`, `embed_pca`, and the CLI.

Deliberately **not** vendored:

| Upstream path | Why |
| --- | --- |
| `tagger_ui_server.py`, `tagger_ui/` | the upstream web UI; Lunar has its own |
| `requirements.txt` | Lunar's own dependencies cover what is used |
| `tagger_proto.safetensors`, `tagger_vocab*.json` | weights and tag tables; fetched at runtime into `models/taggers/taggerine/` |

## Local patches

**None.** The file is byte-identical to the revision above.

## Import note

The script does `import requests` at module scope, for its URL input.
`requests` is not one of Lunar's dependencies and the URL input is never
called, so `lunar/tagger/taggerine.py` imports the script with a stand-in
`requests` module in place for the duration of the import when the real one is
absent, and removes the stand-in again straight afterwards.
