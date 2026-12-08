#!/usr/bin/env python3
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Fit one matched PCA adapter from a finalized single-space raw cache."""

from __future__ import annotations

import argparse
import json
import os
import uuid
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from vr4wam.models.wan22.state_projection import (
    FrozenPCAProjection,
)
from vr4wam.research.representation.camera_state_layout import pool_robotwin_rows
from vr4wam.research.representation.full_cache_pca import (
    fit_full_cache_pca_artifact,
)
from vr4wam.research.representation.single_space_state_cache import (
    COMPLETE_FILENAME,
    META_FILENAME,
    RawFeatureDataset,
    validate_raw_feature_cache,
)
from vr4wam.research.single_space_profiles import (
    check_recorded_profile,
    get_single_space_profile,
    profile_contract,
    validate_single_space_latent_dim,
    validate_single_space_pca_profile,
)

PROTOCOL = "single_space_visual_pca_stage1_v3"


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp.{uuid.uuid4().hex}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp.{uuid.uuid4().hex}")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--batch-tokens", type=int, default=8192)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--distributed", action="store_true")
    args = parser.parse_args(argv)
    owns_group = args.distributed and not dist.is_initialized()
    if args.distributed:
        if args.device.startswith("cuda"):
            args.device = f"cuda:{int(os.environ['LOCAL_RANK'])}"
            torch.cuda.set_device(args.device)
        torch.set_num_threads(4)
        if owns_group:
            dist.init_process_group("gloo", timeout=timedelta(hours=8))
    try:
        _fit(args)
    finally:
        if owns_group:
            dist.destroy_process_group()


def _fit(args) -> None:
    rank = dist.get_rank() if args.distributed else 0
    world_size = dist.get_world_size() if args.distributed else 1

    profile_name = validate_single_space_pca_profile(args.profile)
    profile = get_single_space_profile(profile_name)
    latent_dim = validate_single_space_latent_dim(args.latent_dim)
    if latent_dim != 32:
        raise ValueError("The single-space PCA interface is fixed at 32 dimensions.")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    encoder_path = output_dir / "encoder.pt"
    complete_path = output_dir / COMPLETE_FILENAME
    raw_meta = json.loads((args.cache_dir / META_FILENAME).read_text(encoding="utf-8"))
    check_recorded_profile(raw_meta.get("profile"), profile, what="Raw feature cache")
    validate_raw_feature_cache(args.cache_dir)
    dataset = RawFeatureDataset(
        args.cache_dir,
        split="train",
        expected_profile=profile.name,
        max_open_shards=2,
    )
    first = dataset[0]
    if first.ndim != 2 or int(first.shape[1]) != profile.input_dim:
        raise ValueError(
            f"Raw-cache token shape {tuple(first.shape)} does not match "
            f"{profile.name} input width {profile.input_dim}."
        )
    fit_token_count = len(dataset) * int(first.shape[0])
    settings = {
        "protocol": PROTOCOL,
        "profile": profile_contract(profile),
        "architecture": {
            "input_dim": profile.input_dim,
            "latent_dim": latent_dim,
        },
        "raw_cache": str(args.cache_dir.resolve()),
        "fit_scope": "all_training_cache_tokens",
        "fit_token_count": fit_token_count,
        "batch_tokens": int(args.batch_tokens),
        "algorithm": "full_cache_covariance_eigh",
        "moment_accumulation_dtype": "float64",
        "output_zscore": True,
    }
    if complete_path.is_file():
        complete = json.loads(complete_path.read_text(encoding="utf-8"))
        if complete.get("settings") != settings or not encoder_path.is_file():
            raise ValueError(
                f"{output_dir} holds a PCA fit with other settings; use another --output-dir."
            )
        print(f"SINGLE_SPACE_PCA_ALREADY_COMPLETE path={encoder_path}")
        return

    metadata = {
        "profile": profile.name,
        "profile_contract": profile_contract(profile),
        "projection_kind": "pca",
        "stage1_objective": "full_training_cache_centered_pca",
        "normalization": "full_training_cache_per_channel_zscore",
        "spatial_resample": "adaptive_avg_per_view_after_pca",
    }
    calibration_transform = None
    if profile.policy_camera_layout == "robotwin":
        def calibration_transform(rows, row_start):
            return pool_robotwin_rows(
                rows,
                row_indices=torch.arange(row_start, row_start + rows.shape[0]),
                source_grid=profile.native_grid, target_grid=profile.policy_grid,
            )
        metadata["normalization"] = "pooled_training_grid_per_channel_zscore"
        metadata["spatial_resample"] = "adaptive_avg_native_views_to_robotwin"
    artifact = fit_full_cache_pca_artifact(
        dataset=dataset,
        output_dim=latent_dim,
        source={
            "raw_cache_dir": str(args.cache_dir.resolve()),
            "fit_scope": "all_training_cache_tokens",
            "fit_token_count": fit_token_count,
        },
        device=torch.device(args.device),
        batch_tokens=int(args.batch_tokens),
        output_zscore=True,
        calibration_transform=calibration_transform,
        progress=lambda phase, processed, total: print(
            "SINGLE_SPACE_PCA_PROGRESS "
            f"phase={phase} rank={rank} world_size={world_size} "
            f"processed={processed} total={total}",
            flush=True,
        ),
        distributed=args.distributed,
    )
    if rank != 0:
        return
    artifact["metadata"] = metadata
    _atomic_torch_save(encoder_path, artifact)
    projection = FrozenPCAProjection.from_artifact(encoder_path)
    if (projection.input_dim, projection.output_dim) != (
        profile.input_dim,
        latent_dim,
    ):
        raise RuntimeError("PCA artifact failed its dimension round-trip.")
    complete = {
        "protocol": PROTOCOL,
        "profile": profile.name,
        "settings": settings,
        "encoder": encoder_path.name,
        "fit_token_count": int(artifact["fit_token_count"]),
        "retained_variance": float(artifact["explained_variance_ratio"].sum()),
    }
    _atomic_json(complete_path, complete)
    print(
        "SINGLE_SPACE_PCA_COMPLETE "
        f"profile={profile.name} dim={latent_dim} tokens={fit_token_count} "
        f"retained_variance={complete['retained_variance']:.6f}"
    )


if __name__ == "__main__":
    main()
