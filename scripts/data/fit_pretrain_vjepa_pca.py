#!/usr/bin/env python3
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Fit the V-JEPA 2.1 PCA32 interface on pretraining windows (streamed, no raw cache).

Same recipe as the AgiBot streamed fit (scripts/data/precompute_single_space_state_cache.py,
pca_stream): the frozen teacher encodes each window's policy canvas, rows are rounded to the
raw-cache dtype, the per-token covariance and the pooled robotwin-grid moments are streamed
in FP64, and fit_streamed_pca_artifact writes the artifact with its closed-form pooled-grid
z-score calibration. Windows: ``--windows`` drawn uniformly over the training windows of the
index (held-out episodes are not in it), seeded. Launch with torchrun; ranks merge over Gloo.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="encoder.pt path (must not exist)")
    parser.add_argument("--profile", default="agibot_vjepa21")
    parser.add_argument("--windows", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=20261026)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-retries", type=int, default=8,
                        help="unreadable windows (e.g. a truncated camera stream) are replaced as in training")
    args = parser.parse_args(argv)
    from torch.utils.data import DataLoader, Subset

    from vr4wam.datasets.pretrain.dataset import PretrainDataset, _fallback_index
    from vr4wam.models.wan22.state_projection import FrozenPCAProjection
    from vr4wam.research.representation.camera_state_layout import pool_robotwin_rows
    from vr4wam.research.representation.full_cache_pca import StreamedPCAMoments, fit_streamed_pca_artifact
    from vr4wam.research.representation.single_space import (
        build_profile_teacher, canvas_tokens_to_view_rows, encode_profile_targets,
    )
    from vr4wam.research.representation.single_space_state_cache import RAW_DTYPE
    from vr4wam.research.single_space_profiles import get_single_space_profile, profile_contract

    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if distributed:
        dist.init_process_group("nccl", timeout=timedelta(hours=2))
    rank, world = (dist.get_rank(), dist.get_world_size()) if distributed else (0, 1)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    if rank == 0 and args.output.exists():
        raise FileExistsError(args.output)
    profile = get_single_space_profile(args.profile)
    if profile.policy_camera_layout != "robotwin" or int(profile.num_views) != 3:
        raise ValueError("Pretraining windows use the three-view robotwin canvas")
    dataset = PretrainDataset(args.index_dir, stats_path=None, text_cache_dir=None, split="train")
    selected = np.sort(np.random.default_rng(args.seed).choice(len(dataset), size=args.windows, replace=False))

    class VideoOnly(torch.utils.data.Dataset):
        """Canvas video of a window; the numerics path is not needed for the teacher."""

        def __len__(self):
            return len(dataset)

        def __getitem__(self, idx):
            for attempt in range(args.max_retries + 1):
                j = int(idx) if attempt == 0 else _fallback_index(int(idx), attempt, len(dataset))
                try:
                    dir_id, episode, ep_start, start, _ = dataset.locate(j)
                    fps = int(round(dataset.dirs[dir_id]["fps"]))
                    return {"video": dataset._video(dir_id, episode, ep_start, start, fps), "index": j,
                            "requested": int(idx)}
                except Exception as exc:  # noqa: BLE001
                    print(f"window {j} unreadable ({type(exc).__name__}: {str(exc)[:160]})", flush=True)
            raise RuntimeError(f"window {idx} and {args.max_retries} fallbacks failed")

    local = selected[rank::world].tolist()
    loader = DataLoader(Subset(VideoOnly(), local), batch_size=1, num_workers=args.workers, pin_memory=True)
    teacher = build_profile_teacher(profile, device=device)
    teacher.load()
    rows_per_window = 3 * profile.num_views
    moments = StreamedPCAMoments(profile.input_dim, separate_calibration=True)
    substituted = []
    for n, sample in enumerate(loader, 1):
        if int(sample["index"]) != int(sample["requested"]):
            substituted.append((int(sample["requested"]), int(sample["index"])))
        sample["video"] = sample["video"].to(device, non_blocking=True)
        tokens = encode_profile_targets(profile, sample, teacher=teacher, vae=None, device=device)
        rows = canvas_tokens_to_view_rows(tokens, profile=profile, num_slots=3)
        if int(rows.shape[0]) != rows_per_window:
            raise ValueError(f"expected {rows_per_window} rows per window, got {int(rows.shape[0])}")
        rows = rows.detach().to(dtype=RAW_DTYPE).to(dtype=torch.float32)
        calibration = pool_robotwin_rows(rows, row_indices=torch.arange(rows_per_window),
                                         source_grid=profile.native_grid, target_grid=profile.policy_grid)
        moments.add(rows.reshape(-1, profile.input_dim), calibration)
        if n % 200 == 0:
            print(f"rank {rank}: {n}/{len(local)} windows", flush=True)
    group = dist.new_group(backend="gloo", timeout=timedelta(hours=2)) if distributed else None
    if distributed:
        gathered = [None] * world
        dist.all_gather_object(gathered, substituted, group=group)
        substituted = sorted(pair for part in gathered for pair in part)
    tokens_per_row = int(profile.native_grid[0]) * int(profile.native_grid[1])
    receipt = {"format": "streamed_raw_rows_v1", "storage_dtype": str(RAW_DTYPE), "train_windows": len(selected),
               "rows": len(selected) * rows_per_window, "tokens": len(selected) * rows_per_window * tokens_per_row,
               "world_size": world, "index_files": dataset.meta["files"], "seed": args.seed,
               "substituted_windows": len(substituted), "substitutions": substituted[:100]}
    artifact = fit_streamed_pca_artifact(moments, output_dim=32, expected_tokens=receipt["tokens"],
                                         source={"raw_cache_dir": None, "stream_receipt": receipt},
                                         distributed=distributed, group=group)
    if rank == 0:
        artifact["metadata"] = {
            "profile": profile.name, "profile_contract": profile_contract(profile), "projection_kind": "pca",
            "stage1_objective": "pretraining_windows_centered_pca",
            "normalization": "pooled_training_grid_per_channel_zscore",
            "spatial_resample": "adaptive_avg_native_views_to_robotwin",
            "window_sampling": "uniform over pretraining windows",
            "index_dir": str(args.index_dir), "index_files": dataset.meta["files"],
            "windows": len(selected), "seed": args.seed,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(artifact, args.output)
        projection = FrozenPCAProjection.from_artifact(args.output)
        if (projection.input_dim, projection.output_dim) != (profile.input_dim, 32):
            raise RuntimeError("PCA artifact failed its dimension round-trip")
        summary = {"output": str(args.output),
                   "retained_variance": float(artifact["explained_variance_ratio"].sum()), **receipt}
        args.output.with_suffix(".json").write_text(json.dumps(summary, indent=1))
        print(json.dumps(summary, indent=1))
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
