# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Train-only normalization for uncompressed three-camera (AgiBot / RoboTwin / RoboCasa) vision states."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import torch
from torch import nn

from vr4wam.research.single_space_profiles import (
    check_recorded_profile,
    get_single_space_profile,
    profile_contract,
)

from .camera_state_layout import pool_native_robotwin_canvas, pool_robotwin_rows
from .full_cache_pca import _merge_variance_moments, iter_full_cache_token_batches

PROFILE = "agibot_dinov3_4l"
KIND = "agibot_raw_dino_post_pool_zscore_v1"
STATE_DIM = 4096
_RAW_KINDS = {
    PROFILE: KIND,
    "agibot_vjepa21": "agibot_raw_vjepa21_post_pool_zscore_v1",
    "agibot_siglip_4l": "agibot_raw_siglip_4l_post_pool_zscore_v1",
    "agibot_vggt_temporal": "agibot_raw_vggt_temporal_post_pool_zscore_v1",
}
PROFILES = tuple(_RAW_KINDS)


def pooled_token_count(profile, row_count):
    """Tokens after camera pooling: each group of one row per camera fills one policy canvas."""
    return int(row_count) // profile.num_views * profile.policy_grid[0] * profile.policy_grid[1]


def _raw_profile(profile_name):
    profile = get_single_space_profile(profile_name)
    if profile.name not in _RAW_KINDS:
        raise ValueError(f"Unsupported AgiBot raw state profile {profile.name!r}")
    return profile


@torch.no_grad()
def pooled_raw_moments(dataset, *, profile_name=PROFILE, batch_rows=9, progress=None):
    """Stream native rows using the same post-pool weights as the codec arms."""
    profile = _raw_profile(profile_name)
    native_tokens = profile.native_grid[0] * profile.native_grid[1]
    state_dim = profile.input_dim
    if int(batch_rows) <= 0:
        raise ValueError("batch_rows must be positive")
    if (
        not isinstance(dataset, torch.Tensor)
        and getattr(dataset, "split", "train") != "train"
    ):
        raise ValueError("Raw state normalization must fit train only")
    if len(dataset) <= 0 or tuple(dataset[0].shape) != (native_tokens, state_dim):
        raise ValueError(
            f"Raw normalization rows must have shape [{native_tokens},{state_dim}]"
        )
    count, mean, m2 = 0, None, None
    for batch, processed, total in iter_full_cache_token_batches(
        dataset, batch_tokens=int(batch_rows) * native_tokens
    ):
        if batch.shape[1] != state_dim or not torch.isfinite(batch).all():
            raise ValueError(
                f"Raw {profile.name} statistics require finite {state_dim}D tokens"
            )
        rows = batch.float().reshape(-1, native_tokens, state_dim)
        start = (processed - batch.shape[0]) // native_tokens
        pooled = pool_robotwin_rows(
            rows,
            row_indices=torch.arange(start, start + len(rows)),
            source_grid=profile.native_grid,
            target_grid=profile.policy_grid,
        )
        batch_mean = pooled.mean(0)
        count, mean, m2 = _merge_variance_moments(
            count=count,
            mean=mean,
            m2=m2,
            batch_count=len(pooled),
            batch_mean=batch_mean.double(),
            batch_m2=(pooled - batch_mean).square().sum(0).double(),
        )
        if progress is not None:
            progress(processed // native_tokens, total // native_tokens)
    return mean.float(), (m2 / count).sqrt().clamp_min(1e-6).float(), count


def fit_raw_state_normalization(
    cache_dir,
    *,
    profile_name=PROFILE,
    batch_rows=9,
    progress=None,
):
    """Return a normalization artifact fitted on the train split of a raw feature cache.

    Only train feature rows enter the moments (the paper fits them on the 50k AgiBot
    training windows of the codec split). The caller saves the returned artifact.
    """
    from .single_space_state_cache import (
        META_FILENAME,
        RawFeatureDataset,
        validate_raw_feature_cache,
    )

    root = Path(cache_dir)
    profile = _raw_profile(profile_name)
    native_tokens = profile.native_grid[0] * profile.native_grid[1]
    profile_kwargs = {} if profile.name == PROFILE else {"profile_name": profile.name}
    meta = json.loads((root / META_FILENAME).read_text())
    check_recorded_profile(meta.get("profile"), profile, what="Raw feature cache")
    if meta.get("datasets", {}).get("train", {}).get("is_training_set") is not True:
        raise ValueError(
            "Raw normalization requires an explicitly training-only cache split"
        )
    validate_raw_feature_cache(root)
    dataset = RawFeatureDataset(root, split="train", expected_profile=profile.name)
    if (
        len(dataset) == 0
        or len(dataset) % profile.num_views
        or tuple(dataset[0].shape) != (native_tokens, profile.input_dim)
    ):
        raise ValueError(
            f"Raw normalization needs whole windows of [{native_tokens},{profile.input_dim}] "
            f"rows, one per camera ({profile.num_views} cameras)"
        )
    mean, std, count = pooled_raw_moments(
        dataset, batch_rows=batch_rows, progress=progress, **profile_kwargs
    )
    if count != pooled_token_count(profile, len(dataset)):
        raise ValueError(
            "Raw normalization did not cover the full pooled training grid"
        )
    return {
        "kind": _RAW_KINDS[profile.name],
        "profile": profile_contract(profile),
        "fit_scope": "train_only_post_pool",
        "fit_row_count": len(dataset),
        "fit_token_count": count,
        "mean": mean,
        "std": std,
    }


class AgiBotRawStateNormalization(nn.Module):
    """A profile-bound frozen z-score after camera pooling, with no projection."""

    def __init__(self, artifact: dict, *, profile_name=None, expected_profile=None):
        super().__init__()
        if profile_name is None:
            profile_name = PROFILE if expected_profile is None else expected_profile
        profile = _raw_profile(profile_name)
        if (
            expected_profile is not None
            and profile.name != _raw_profile(expected_profile).name
        ):
            raise ValueError("Raw normalization received conflicting expected profiles")
        self.profile_name = profile.name
        expected = {
            "kind": _RAW_KINDS[profile.name],
            "fit_scope": "train_only_post_pool",
        }
        rows = artifact.get("fit_row_count") if isinstance(artifact, dict) else None
        if (
            not isinstance(artifact, dict)
            or any(artifact.get(k) != v for k, v in expected.items())
            or not isinstance(rows, int)
            or rows <= 0
            or artifact.get("fit_token_count") != pooled_token_count(profile, rows)
        ):
            raise ValueError(
                f"Incompatible raw {profile.name} train-only post-pool normalization artifact"
            )
        check_recorded_profile(
            artifact.get("profile"), profile, what="Raw normalization artifact"
        )
        for name in ("mean", "std"):
            value = artifact.get(name)
            if not isinstance(value, torch.Tensor) or tuple(value.shape) != (
                profile.input_dim,
            ):
                raise ValueError(
                    f"Raw normalization {name} must have shape [{profile.input_dim}]"
                )
            if not torch.isfinite(value).all() or (
                name == "std" and not torch.all(value > 0)
            ):
                raise ValueError(
                    f"Raw normalization {name} must be finite with positive std"
                )
            self.register_buffer(name, value.detach().float().clone().reshape(1, 1, -1))
        self.metadata = copy.deepcopy(
            {k: v for k, v in artifact.items() if k not in {"mean", "std"}}
        )
        self.eval().requires_grad_(False)

    @classmethod
    def from_artifact(cls, path, *, profile_name=None, expected_profile=None):
        return cls(
            torch.load(path, map_location="cpu", weights_only=True),
            profile_name=profile_name,
            expected_profile=expected_profile,
        )

    def _apply(self, fn, recurse=True):
        # Preserve original FP32 values, not BF16-rounded values cast back to FP32.
        originals = {name: self._buffers[name] for name in ("mean", "std")}
        result = super()._apply(fn, recurse=recurse)
        for name, value in originals.items():
            self._buffers[name] = value.to(
                device=self._buffers[name].device, dtype=torch.float32
            )
        return result

    def forward(self, tokens, *, target_grid):
        profile = get_single_space_profile(self.profile_name)
        if tuple(target_grid[1:]) != profile.policy_grid or int(target_grid[0]) not in (
            1,
            3,
        ):
            raise ValueError(
                "Raw AgiBot requires one current or three strict slots on a 12x10 grid"
            )
        if tokens.shape[-1] != profile.input_dim:
            raise ValueError(
                f"Raw {profile.name} must retain all {profile.input_dim} channels"
            )
        pooled = pool_native_robotwin_canvas(
            tokens.float(),
            source_grid=profile.native_canvas_grid(int(target_grid[0])),
            target_grid=tuple(target_grid),
        )
        return (pooled - self.mean) / self.std
