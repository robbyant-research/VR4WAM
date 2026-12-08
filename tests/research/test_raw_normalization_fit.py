# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""The raw interface's normalization: fit from a raw feature cache, save, and load where the model reads it."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from vr4wam.research.injection.teachers.single_space_repa import SingleSpaceRepaTeacher
from vr4wam.research.representation import agibot_raw_state
from vr4wam.research.representation import single_space_state_cache as cache
from vr4wam.research.representation.camera_state_layout import pool_robotwin_rows
from vr4wam.research.single_space_profiles import get_single_space_profile, profile_contract

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "data" / "fit_raw_normalization.py"


def _script():
    spec = importlib.util.spec_from_file_location("fit_raw_normalization", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_cache(root, profile_name, *, train_windows=2):
    """A finished raw cache whose validation rows have other statistics than its training rows."""
    profile = get_single_space_profile(profile_name)
    description = cache.raw_cache_description(
        profile=profile,
        train_windows=train_windows,
        validation_windows=1,
        dataset_seed=42,
        val_fraction=0.5,
        dataset_contracts={"train": {"is_training_set": True}, "validation": {"is_training_set": False}},
    )
    tokens = profile.native_grid[0] * profile.native_grid[1]
    generator = torch.Generator().manual_seed(0)
    rows = {}
    for split, windows, scale, shift in (("train", train_windows, 2.0, 1.0), ("validation", 1, 9.0, 50.0)):
        writer = cache.RawFeatureCacheWriter(root, description=description, split=split, rank=0, rows_per_shard=4)
        values = torch.randn(windows, description["rows_per_window"], tokens, profile.input_dim, generator=generator)
        values = values * scale + shift
        for window in values:
            writer.add(window)
        writer.close(action_shard=None)
        rows[split] = values.reshape(-1, tokens, profile.input_dim).to(cache.RAW_DTYPE).float()
    cache.finalize_raw_feature_cache(root, description=description, world_size=1)
    return profile, rows


def test_libero_fit_pools_each_camera_and_loads_in_the_feature_reader(tmp_path):
    """LIBERO: training rows only, each camera pooled to 7x7; the reader the raw interface builds loads the file."""
    profile, rows = _write_cache(tmp_path, "dinov3_4l")
    _script().main(["--profile", "dinov3_4l", "--cache-dir", str(tmp_path)])
    path = tmp_path / "normalization.pt"
    artifact = torch.load(path, map_location="cpu", weights_only=True)

    views = rows["train"].transpose(1, 2).reshape(-1, profile.input_dim, *profile.native_grid)
    pooled = F.adaptive_avg_pool2d(views, (7, 7)).permute(0, 2, 3, 1).reshape(-1, profile.input_dim).double()
    assert artifact["fit_row_count"] == len(rows["train"])
    assert artifact["fit_token_count"] == len(rows["train"]) * 49
    torch.testing.assert_close(artifact["mean"], pooled.mean(0).float())
    torch.testing.assert_close(artifact["std"], pooled.std(0, unbiased=False).float())

    reader = SingleSpaceRepaTeacher(
        profile_name="dinov3_4l",
        projection_mode="raw",
        out_dim=profile.input_dim,
        model_id="checkpoints/dinov3_vitl16_pretrain_lvd1689m.pth",
        raw_normalization_artifact=str(path),
    )
    tokens = torch.randn(2, 49 * profile.num_views, profile.input_dim)
    torch.testing.assert_close(
        reader.raw_normalizer(tokens, grid_size=(1, 7, 7 * profile.num_views)),
        (tokens - artifact["mean"]) / artifact["std"],
    )


def test_three_camera_fit_takes_any_number_of_windows_and_loads_in_the_model_normalizer(tmp_path):
    """AgiBot / RoboTwin / RoboCasa: the three cameras are pooled into one canvas per slot before the statistics."""
    profile, rows = _write_cache(tmp_path, "agibot_dinov3_4l", train_windows=2)
    output = tmp_path / "out" / "normalization.pt"
    _script().main(["--profile", "agibot_dinov3_4l", "--cache-dir", str(tmp_path), "--output", str(output)])
    artifact = torch.load(output, map_location="cpu", weights_only=True)

    pooled = pool_robotwin_rows(
        rows["train"],
        row_indices=torch.arange(len(rows["train"])),
        source_grid=profile.native_grid,
        target_grid=profile.policy_grid,
    ).double()
    assert artifact["fit_row_count"] == len(rows["train"]) == 18
    assert artifact["fit_token_count"] == len(pooled) == 2 * 3 * 120
    torch.testing.assert_close(artifact["mean"], pooled.mean(0).float())
    torch.testing.assert_close(artifact["std"], pooled.std(0, unbiased=False).float())

    normalizer = agibot_raw_state.AgiBotRawStateNormalization.from_artifact(output, profile_name="agibot_dinov3_4l")
    torch.testing.assert_close(normalizer.mean.flatten(), artifact["mean"], rtol=0, atol=0)


def test_three_camera_artifact_needs_consistent_counts(tmp_path):
    """Any positive row count loads; a token count that does not match the pooling is refused."""
    profile = get_single_space_profile("agibot_vjepa21")
    artifact = {
        "kind": "agibot_raw_vjepa21_post_pool_zscore_v1",
        "profile": profile_contract(profile),
        "fit_scope": "train_only_post_pool",
        "fit_row_count": 18,
        "fit_token_count": 720,
        "mean": torch.zeros(profile.input_dim),
        "std": torch.ones(profile.input_dim),
    }
    agibot_raw_state.AgiBotRawStateNormalization(artifact, profile_name="agibot_vjepa21")
    with pytest.raises(ValueError, match="Incompatible"):
        agibot_raw_state.AgiBotRawStateNormalization({**artifact, "fit_token_count": 721}, profile_name="agibot_vjepa21")


def test_fit_refuses_profiles_without_a_raw_interface(tmp_path):
    """Wan VAE and other profiles have no raw interface."""
    with pytest.raises(ValueError, match="No raw interface"):
        _script().fit(tmp_path, "wan_vae")
