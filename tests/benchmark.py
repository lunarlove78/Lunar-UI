"""Short SDXL throughput benchmark.

    python tests/benchmark.py [--steps 20] [--runs 3]

Measures it/s for 1024x1024, batch 1, Euler, fp16, SDPA, against the random
weight checkpoint in ``tmp/test_models``. Random weights do not change the
arithmetic -- the UNet does the same work either way -- so the numbers are
comparable to a real model on the same card.

Three axes, because these are the three settings Phase 2 could not decide
without measuring:

* ``cudaMallocAsync`` vs torch's native caching allocator,
* ``channels_last`` on vs off,
* (reported) peak VRAM, so the default cap advice is grounded.

The allocator is chosen before torch loads, so that axis re-execs this script
in a subprocess with a different ``PYTORCH_CUDA_ALLOC_CONF``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODELS_DIR = ROOT / "tmp" / "test_models"


def _one_pass(checkpoint: str, steps: int, channels_last: bool, runs: int) -> dict:
    """Time `runs` generations and report the best it/s (least noisy)."""
    import torch

    from lunar.core.settings import get_settings
    from lunar.engine import models, pipeline, vram

    settings = get_settings()
    settings.update(
        {"performance.channels_last": channels_last, "ui.live_preview": "none"},
        persist=False,
    )

    models.unload_all()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    models.load_checkpoint(checkpoint, force=True)

    timings: list[float] = []
    for index in range(runs + 1):  # first run is warmup
        started = time.perf_counter()
        result = pipeline.generate(
            pipeline.Txt2ImgRequest(
                prompt="benchmark",
                steps=steps,
                width=1024,
                height=1024,
                sampler="euler",
                scheduler="normal",
                cfg_scale=7.0,
                seed=1234,
                save=False,
                job_id=f"bench-{index}",
            )
        )
        elapsed = time.perf_counter() - started
        if result["status"] != "completed":
            raise SystemExit(f"benchmark run failed: {result}")
        if index:
            timings.append(elapsed)

    peak = torch.cuda.max_memory_reserved()
    best = min(timings)
    return {
        "channels_last": channels_last,
        "steps": steps,
        "runs": runs,
        "best_seconds": round(best, 3),
        "mean_seconds": round(sum(timings) / len(timings), 3),
        "it_s": round(steps / best, 2),
        "peak_reserved_gb": round(peak / vram.GB, 2),
    }


def run_here(steps: int, runs: int) -> dict:
    from lunar.core.env import setup_env

    setup_env()
    from lunar.engine import comfy_boot, models, perf

    comfy_boot.boot()
    perf.apply()

    checkpoints = sorted(p.name for p in MODELS_DIR.glob("*eps*.safetensors"))
    if not checkpoints:
        raise SystemExit(
            f"no test checkpoint in {MODELS_DIR}; run tests/make_test_models.py"
        )

    from lunar.core.settings import get_settings

    get_settings().update(
        {
            "paths.checkpoints": MODELS_DIR.relative_to(ROOT).as_posix(),
            "paths.lora": MODELS_DIR.relative_to(ROOT).as_posix(),
        },
        persist=False,
    )
    models.refresh_all()

    out = {
        "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "(native)"),
        "boot": comfy_boot.boot_info(),
        "passes": [],
    }
    for channels_last in (False, True):
        out["passes"].append(
            _one_pass(checkpoints[0], steps, channels_last, runs)
        )
    models.unload_all()
    return out


def run_child(alloc_conf: str | None, steps: int, runs: int) -> dict:
    """Re-exec with a different allocator, which must be set before torch."""
    env = dict(os.environ)
    if alloc_conf:
        env["PYTORCH_CUDA_ALLOC_CONF"] = alloc_conf
    else:
        env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
        env["LUNAR_ALLOC_NATIVE"] = "1"
    env["PYTHONPATH"] = str(ROOT)

    result = subprocess.run(
        [sys.executable, str(Path(__file__)), "--child", "--steps", str(steps),
         "--runs", str(runs)],
        env=env,
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    if result.returncode != 0:
        print(result.stdout[-3000:])
        print(result.stderr[-3000:], file=sys.stderr)
        raise SystemExit(f"benchmark child failed ({result.returncode})")

    marker = "@@RESULT@@"
    for line in result.stdout.splitlines():
        if line.startswith(marker):
            return json.loads(line[len(marker):])
    print(result.stdout[-3000:])
    raise SystemExit("benchmark child produced no result")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.child:
        if os.environ.get("LUNAR_ALLOC_NATIVE"):
            # setup_env() would put the platform default back; forbid it here.
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = ""
        print("@@RESULT@@" + json.dumps(run_here(args.steps, args.runs)))
        return 0

    report = {}
    for label, alloc in (
        ("cudaMallocAsync", "backend:cudaMallocAsync"),
        ("native", None),
    ):
        print(f"[bench] {label} ...", flush=True)
        report[label] = run_child(alloc, args.steps, args.runs)

    print("\n=== SDXL 1024x1024, batch 1, Euler, "
          f"{args.steps} steps, fp16, SDPA ===")
    print(f"{'allocator':<18}{'channels_last':<16}{'it/s':>8}"
          f"{'s/image':>10}{'peak GB':>10}")
    for label, data in report.items():
        for pass_ in data["passes"]:
            print(f"{label:<18}{str(pass_['channels_last']):<16}"
                  f"{pass_['it_s']:>8.2f}{pass_['best_seconds']:>10.2f}"
                  f"{pass_['peak_reserved_gb']:>10.2f}")

    out_file = ROOT / "tmp" / "benchmark.json"
    out_file.write_text(json.dumps(report, indent=1), "utf-8")
    print(f"\n[bench] written to {out_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
