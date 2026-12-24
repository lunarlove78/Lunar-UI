# Vendored Hydra model code (JTP-3 Hydra and Hydra 3.5)

`hydra/` is the model package from
[RedRocket/Hydra](https://huggingface.co/RedRocket/Hydra) (formerly
RedRocket/JTP-3), copied verbatim so
that `lunar/tagger/jtp3.py` can build the network and load the weights without
`trust_remote_code=True`.

| | |
| --- | --- |
| Upstream | https://huggingface.co/RedRocket/Hydra (was RedRocket/JTP-3) |
| Revision | `cfa9b0a1ffcf2b8df8553be7673210fd60fba23b` (first vendored) |
| Checked | 2026-11-17 against RedRocket/Hydra `main` (the Hydra 3.5 release, updated 2026-08-23): all 10 files byte-identical, so nothing was copied |
| Licence | Apache-2.0 (`LICENSE`) |
| Vendored | 10 files, all under `hydra/` |

## Hydra 3.5

The same code loads both checkpoints. `hydra.model.load_model` picks the
architecture from the safetensors metadata: `rr_hydra` is JTP-3 Hydra, whose
tag table and validation counts sit beside it in `data/jtp-3-hydra-tags.csv`
and `data/jtp-3-hydra-val.csv`; `rr_hydra2` is Hydra 3.5, which carries its
labels, implications and validation counts inside the safetensors. Both can
therefore be calibrated. `data/jtp-3.5-hydra-tags.csv` is not needed to run
3.5 and is not fetched.

## File set

Everything in the upstream `hydra/` package: `__init__.py`,
`classification.py`, `cufork.py`, `glu.py`, `head.py`, `image.py`, `label.py`,
`model.py`, `pool.py`, `siglip2.py`.

Deliberately **not** vendored:

| Upstream path | Why |
| --- | --- |
| `inference.py` | a CLI wrapper; Lunar drives `hydra.model.load_model` directly |
| `utils/loader.py`, `utils/workqueue.py` | a multiprocessing dataloader that spawns its own worker processes -- Lunar already runs inside one GPU worker |
| `gui.pyw`, `service.py`, `check_tags.py`, `extract_tags.py`, `*.bat` | tooling for the upstream standalone app |
| `models/*.safetensors`, `data/*` | weights and tag tables; fetched at runtime into `models/taggers/furry/`, one checkpoint's files at a time |

## Local patches

**None.** Every file is byte-identical to the revision above.

## Runtime dependency this pulls in

`hydra/image.py` does all of its image decoding through
[**pyvips**](https://pypi.org/project/pyvips/) (`from pyvips import Image,
Source as VipsSource, cache_set_max`), which is a binding over the native
libvips library. pyvips is **not** in Lunar's dependencies and installing it
was out of scope for this change, so the furry backend raises a clear error
telling the user what to install instead of failing deep inside the model
code.
