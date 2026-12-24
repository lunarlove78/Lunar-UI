"""Merge LoRAs into an SDXL v-prediction checkpoint.

Run as a subprocess by the "SDXL v-pred merge" tool, with the venv python.

The merging itself is sd-scripts' ``networks/sdxl_merge_lora.py``. Used on
its own, that script loses two things a v-pred checkpoint depends on:

* the ``v_pred`` and ``ztsnr`` marker keys that ComfyUI and Forge read to
  switch to v-prediction and zero terminal SNR (the checkpoint is rebuilt
  from the loaded modules, so any key outside them is dropped), and
* the modelspec metadata, which it always writes as ``epsilon``.

This wrapper runs the same merge with both fixed, then reopens the header
of the written file to confirm the markers are there.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SD_SCRIPTS = ROOT / "sd-scripts"

MARKER_KEYS = ("v_pred", "ztsnr")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sd_model", required=True, help="v-pred SDXL checkpoint")
    p.add_argument("--save_to", required=True, help="output .safetensors")
    p.add_argument("--models", nargs="+", required=True, help="LoRA files")
    p.add_argument("--ratios", nargs="+", type=float, required=True,
                   help="one strength per LoRA")
    p.add_argument("--precision", default="float",
                   choices=["fp16", "bf16", "float"])
    p.add_argument("--save_precision", default="fp16",
                   choices=["fp16", "bf16", "float"])
    args = p.parse_args(argv)
    if len(args.ratios) != len(args.models):
        p.error("give one ratio per LoRA")
    if not args.save_to.lower().endswith(".safetensors"):
        p.error("--save_to must be a .safetensors file")
    return args


def header_keys(path: Path) -> set[str]:
    with path.open("rb") as fh:
        (length,) = struct.unpack("<Q", fh.read(8))
        return set(json.loads(fh.read(length).decode("utf-8")))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    for p in (SD_SCRIPTS / "networks", SD_SCRIPTS):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    import torch
    from library import sai_model_spec, sdxl_model_util
    import sdxl_merge_lora

    # 1. modelspec: the merge passes v_parameterization=False positionally.
    build_metadata = sai_model_spec.build_metadata

    def build_vpred_metadata(state_dict, v2, _v_param, *rest, **kw):
        return build_metadata(state_dict, v2, True, *rest, **kw)

    sai_model_spec.build_metadata = build_vpred_metadata

    # 2. marker keys: added to the state dict right before it is written.
    save_file = sdxl_model_util.save_file

    def save_with_markers(state_dict, filename, metadata=None):
        for key in MARKER_KEYS:
            state_dict[key] = torch.tensor([])
        return save_file(state_dict, filename, metadata)

    sdxl_model_util.save_file = save_with_markers

    base = Path(args.sd_model)
    if base.suffix.lower() == ".safetensors":
        found = [k for k in MARKER_KEYS if k in header_keys(base)]
        print("base markers: " + (", ".join(found) if found else "none"), flush=True)

    merge_args = sdxl_merge_lora.setup_parser().parse_args([
        "--sd_model", args.sd_model,
        "--save_to", args.save_to,
        "--models", *args.models,
        "--ratios", *[str(r) for r in args.ratios],
        "--precision", args.precision,
        "--save_precision", args.save_precision,
    ])
    sdxl_merge_lora.merge(merge_args)

    written = header_keys(Path(args.save_to))
    missing = [k for k in MARKER_KEYS if k not in written]
    if missing:
        print("error: markers missing from the output: " + ", ".join(missing),
              file=sys.stderr, flush=True)
        return 1
    print(f"done: {args.save_to} (v_pred + ztsnr markers written)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
