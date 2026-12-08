#!/usr/bin/env python3
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Convert a trainer full state (accelerate + DeepSpeed ZeRO-1) to DeepSpeed's universal checkpoint.

The per-rank ZeRO-1 optimizer shards only reload on the same GPU count. DeepSpeed's ``ds_to_universal``
rewrites them as one file per parameter (fp32 master, exp_avg, exp_avg_sq), which any data-parallel
size can re-partition; the trainer loads such a directory when ``checkpoint.resume_universal=true``.
Everything else of the state (trainer_state.json, per-rank RNG states, scheduler) is copied unchanged.

Before anything is written as complete, every converted fp32 master is checked against the saved bf16
module: ``bf16(fp32) == module`` must hold exactly, as it does for the live ZeRO-1 optimizer.

    python scripts/training/convert_zero_universal.py --src <state/step_051400> --dst <dir> --per-gpu-batch 4
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import torch

MODEL_DIR = "pytorch_model"


def convert(src: Path, dst: Path, *, per_gpu_batch: int, workers: int) -> dict:
    payload = json.loads((src / "trainer_state.json").read_text())
    world = int(payload["world_size"])
    # bf16 model + fp32 grad accumulation at ZeRO stage 1 runs DeepSpeed's BF16_Optimizer, whose shards carry a
    # "bf16_" prefix (ds_to_universal accepts plain, fp16_ and bf16_ names alike)
    shards = sorted((src / MODEL_DIR).glob("*zero_pp_rank_*_mp_rank_00_optim_states.pt"))
    if len(shards) != world or not (src / MODEL_DIR / "mp_rank_00_model_states.pt").is_file():
        raise SystemExit(f"{src} holds {len(shards)} ZeRO shards for world size {world}, or no model states")
    if dst.exists() and any(dst.iterdir()):
        raise SystemExit(f"{dst} is not empty")

    import deepspeed
    from deepspeed.checkpoint import ds_to_universal

    dst.mkdir(parents=True, exist_ok=True)
    ds_to_universal.main(argparse.Namespace(
        input_folder=str(src / MODEL_DIR), output_folder=str(dst / MODEL_DIR),
        num_extract_workers=workers, num_merge_workers=max(1, workers // 4),
        keep_temp_folder=False, strict=True, inject_missing_state=True))
    for item in sorted(src.iterdir()):
        if item.name not in (MODEL_DIR, "_COMPLETE") and item.is_file():
            shutil.copy2(item, dst / item.name)

    checked = check_masters(dst / MODEL_DIR)
    info = {
        "source": str(src), "from_world_size": world, "from_per_gpu_batch": int(per_gpu_batch),
        "global_step": int(payload["global_step"]), "deepspeed": deepspeed.__version__,
        "checked_parameters": checked, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (dst / "universal_conversion.json").write_text(json.dumps(info, indent=1) + "\n")
    names = sorted(str(p.relative_to(dst)) for p in dst.rglob("*") if p.is_file())
    (dst / "_COMPLETE").write_text(json.dumps({
        "step_tag": src.name, "files": len(names), "names": names, "world_size": world, "universal": True}))
    return info


def check_masters(model_dir: Path) -> int:
    """bf16(fp32 master) must equal every saved module weight; returns the number of checked parameters."""
    states = torch.load(model_dir / "mp_rank_00_model_states.pt", map_location="cpu", weights_only=False)
    module = states["module"]
    shapes = {name: shape for group in states["param_shapes"] for name, shape in group.items()}
    bad = []
    for name, shape in shapes.items():
        path = model_dir / "zero" / name / "fp32.pt"
        if not path.is_file():
            bad.append(f"{name}: no fp32.pt")
            continue
        fp32 = torch.load(path, map_location="cpu", weights_only=False)["param"]
        if tuple(fp32.shape) != tuple(shape):
            bad.append(f"{name}: shape {tuple(fp32.shape)} != {tuple(shape)}")
        elif not torch.equal(fp32.to(module[name].dtype), module[name]):
            bad.append(f"{name}: master does not round to the saved weight")
        for state in ("exp_avg", "exp_avg_sq"):
            if not (model_dir / "zero" / name / f"{state}.pt").is_file():
                bad.append(f"{name}: no {state}.pt")
    if bad or not shapes:
        raise SystemExit(f"universal check failed for {len(bad)} of {len(shapes)} parameters: {bad[:5]}")
    return len(shapes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, required=True, help="trainer full-state directory (state/step_XXXXXX)")
    parser.add_argument("--dst", type=Path, required=True, help="empty output directory")
    parser.add_argument("--per-gpu-batch", type=int, required=True, help="per-GPU batch the state was trained at")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    info = convert(args.src, args.dst, per_gpu_batch=args.per_gpu_batch, workers=args.workers)
    print("UNIVERSAL_CONVERSION_OK", json.dumps(info))


if __name__ == "__main__":
    sys.exit(main())
