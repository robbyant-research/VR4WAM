# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Train-only, post-pool channel scaling for uncompressed LIBERO states."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from vr4wam.research.single_space_profiles import (
    check_recorded_profile,
    get_single_space_profile,
    profile_contract,
)

PROFILES = ("dinov3_4l", "siglip_4l", "vggt_temporal", "vjepa21")
KIND = "libero_raw_post_pool_channel_zscore_v1"
POLICY_GRID = (7, 7)


def pooled_moments(rows, *, source_grid, target_grid, batch_rows=24):
    """Accumulate FP64 moments after independently pooling every camera/slot row."""
    if (
        not isinstance(rows, torch.Tensor)
        and getattr(rows, "split", "train") != "train"
    ):
        raise ValueError("Raw normalization may only fit training features")
    if len(rows) == 0 or batch_rows <= 0:
        raise ValueError("Nonempty training features and a positive batch are required")
    count, mean, m2 = 0, None, None
    for start in range(0, len(rows), batch_rows):
        batch = torch.stack(
            [rows[i] for i in range(start, min(start + batch_rows, len(rows)))]
        )
        if batch.ndim != 3 or batch.shape[1] != source_grid[0] * source_grid[1]:
            raise ValueError("Each raw feature row must be one native camera/slot grid")
        views = batch.float().transpose(1, 2).reshape(-1, batch.shape[-1], *source_grid)
        values = F.adaptive_avg_pool2d(views, target_grid).permute(0, 2, 3, 1)
        values = values.reshape(-1, batch.shape[-1]).double()
        if not torch.isfinite(values).all():
            raise ValueError("Raw normalization cannot fit nonfinite features")
        n = len(values)
        batch_mean = values.mean(0)
        batch_m2 = (values - batch_mean).square().sum(0)
        if count == 0:
            mean, m2 = batch_mean, batch_m2
        else:
            delta = batch_mean - mean
            m2 = m2 + batch_m2 + delta.square() * (count * n / (count + n))
            mean = mean + delta * (n / (count + n))
        count += n
    return mean.float(), (m2 / count).sqrt().clamp_min(1e-6).float(), count


def fit_normalization(cache_dir, *, profile_name, batch_rows=24):
    from .single_space_state_cache import RawFeatureDataset

    if profile_name not in PROFILES:
        raise ValueError(f"Unsupported LIBERO normalization profile: {profile_name}")
    profile = get_single_space_profile(profile_name)
    root = Path(cache_dir)
    meta = json.loads((root / "meta.json").read_text())
    check_recorded_profile(meta.get("profile"), profile, what="Raw feature cache")
    if meta.get("datasets", {}).get("train", {}).get("is_training_set") is not True:
        raise ValueError("Normalization requires an explicitly training-only cache")
    rows = RawFeatureDataset(root, split="train", expected_profile=profile_name)
    mean, std, count = pooled_moments(
        rows,
        source_grid=profile.native_grid,
        target_grid=POLICY_GRID,
        batch_rows=batch_rows,
    )
    if mean.numel() != profile.input_dim:
        raise ValueError("Raw normalization channels do not match the teacher")
    return {
        "kind": KIND,
        "profile": profile_contract(profile),
        "fit_scope": "train_only_post_pool",
        "policy_grid": list(POLICY_GRID),
        "fit_row_count": len(rows),
        "fit_token_count": count,
        "mean": mean,
        "std": std,
    }


class LiberoRawStateNormalization(nn.Module):
    """Frozen feature statistics, kept in FP32 even when the teacher uses BF16."""

    def __init__(self, artifact, *, profile_name):
        super().__init__()
        if profile_name not in PROFILES:
            raise ValueError(
                f"Unsupported LIBERO normalization profile: {profile_name}"
            )
        profile = get_single_space_profile(profile_name)
        check_recorded_profile(
            artifact.get("profile"), profile, what="LIBERO raw normalization artifact"
        )
        if (
            artifact.get("kind") != KIND
            or artifact.get("fit_scope") != "train_only_post_pool"
            or artifact.get("policy_grid") != list(POLICY_GRID)
            or int(artifact.get("fit_row_count", 0)) <= 0
            or artifact.get("fit_token_count")
            != artifact["fit_row_count"] * POLICY_GRID[0] * POLICY_GRID[1]
        ):
            raise ValueError("Invalid LIBERO raw normalization contract")
        for key in ("mean", "std"):
            value = torch.as_tensor(artifact[key], dtype=torch.float32).detach()
            if value.shape != (profile.input_dim,) or not torch.isfinite(value).all():
                raise ValueError(f"Invalid raw normalization {key}")
            if key == "std" and not torch.all(value > 0):
                raise ValueError("Raw normalization std must be positive")
            self.register_buffer(key, value.clone())
        self.profile = profile

    @classmethod
    def from_artifact(cls, path, *, profile_name):
        artifact = torch.load(path, map_location="cpu", weights_only=True)
        return cls(artifact, profile_name=profile_name)

    def _apply(self, fn, recurse=True):
        originals = {key: self._buffers[key] for key in ("mean", "std")}
        result = super()._apply(fn, recurse=recurse)
        for key, value in originals.items():
            self._buffers[key] = value.to(
                device=self._buffers[key].device, dtype=torch.float32
            )
        return result

    def forward(self, tokens, *, grid_size):
        _, h, w = map(int, grid_size)
        if (h, w) != (
            POLICY_GRID[0],
            POLICY_GRID[1] * self.profile.num_views,
        ):
            raise ValueError(
                "Raw normalization must follow the registered per-camera policy pooling"
            )
        if tokens.ndim != 3 or tokens.shape[-1] != self.profile.input_dim:
            raise ValueError("Raw normalization expects pooled [B,N,C] tokens")
        return (tokens.float() - self.mean) / self.std
