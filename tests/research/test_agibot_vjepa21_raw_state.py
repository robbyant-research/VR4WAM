# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""CPU gates for profile-bound 1408D raw normalization and DINO compatibility."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vr4wam.research.representation import agibot_raw_state as raw
from vr4wam.research.representation import single_space_state_cache as cache
from vr4wam.research.representation.camera_state_layout import (
    pool_native_robotwin_canvas,
    pool_robotwin_rows,
)
from vr4wam.research.single_space_profiles import (
    get_single_space_profile,
    profile_contract,
)

PROFILE = "agibot_vjepa21"
KIND = "agibot_raw_vjepa21_post_pool_zscore_v1"


def _artifact(profile_name=PROFILE):
    profile = get_single_space_profile(profile_name)
    return {
        "kind": KIND if profile_name == PROFILE else raw.KIND,
        "profile": profile_contract(profile),
        "fit_scope": "train_only_post_pool",
        "fit_row_count": 450000,
        "fit_token_count": 18000000,
        "mean": torch.linspace(-0.123456, 0.765432, profile.input_dim),
        "std": torch.linspace(0.654321, 1.234567, profile.input_dim),
    }


@pytest.mark.parametrize("batch_rows", [1, 4, 9])
def test_vjepa_raw_moments_are_channelwise_post_pool_and_batch_boundary_safe(
    batch_rows,
):
    """576 native pixels reduce to 80/20/20 policy tokens without losing channels."""
    spatial = torch.arange(576).float()[None, :, None] / 576
    channels = torch.linspace(0.5, 2.0, 1408)[None, None, :]
    rows = (torch.arange(9).float()[:, None, None] + spatial) * channels
    progress = Mock()
    mean, std, count = raw.pooled_raw_moments(
        rows, profile_name=PROFILE, batch_rows=batch_rows, progress=progress
    )
    pooled = pool_robotwin_rows(
        rows, row_indices=torch.arange(9), source_grid=(24, 24), target_grid=(12, 10)
    )
    assert mean.shape == std.shape == (1408,) and count == 360
    torch.testing.assert_close(mean, pooled.mean(0))
    torch.testing.assert_close(std, pooled.std(0, unbiased=False))
    assert mean[0] != mean[-1] and std[0] != std[-1]
    assert progress.call_args.args == (9, 9)


def test_raw_dino_defaults_retain_artifact_and_bit_exact_numerics():
    """Omitting the new keyword retains the existing DINO kind and calculations."""
    assert (raw.PROFILE, raw.KIND, raw.STATE_DIM) == (
        "agibot_dinov3_4l",
        "agibot_raw_dino_post_pool_zscore_v1",
        4096,
    )
    rows = torch.arange(9.0)[:, None, None].expand(9, 196, 4096)
    default = raw.pooled_raw_moments(rows, batch_rows=4)
    explicit = raw.pooled_raw_moments(rows, profile_name=raw.PROFILE, batch_rows=4)
    assert default[2] == explicit[2] == 360
    for actual, expected in zip(default[:2], explicit[:2]):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    artifact = _artifact(raw.PROFILE)
    default_norm = raw.AgiBotRawStateNormalization(artifact)
    explicit_norm = raw.AgiBotRawStateNormalization(artifact, profile_name=raw.PROFILE)
    assert default_norm.profile_name == explicit_norm.profile_name == raw.PROFILE
    assert default_norm.metadata == explicit_norm.metadata
    torch.testing.assert_close(default_norm.mean, explicit_norm.mean, rtol=0, atol=0)


def test_vjepa_raw_moments_reject_wrong_grid_profile_nonfinite_and_validation():
    """Explicit identity does not relax row shapes, train split or finiteness."""
    with pytest.raises(ValueError, match="train only"):
        raw.pooled_raw_moments(
            SimpleNamespace(split="validation"), profile_name=PROFILE
        )
    with pytest.raises(ValueError, match="shape"):
        raw.pooled_raw_moments(torch.zeros(1, 196, 1408), profile_name=PROFILE)
    with pytest.raises(ValueError, match="shape"):
        raw.pooled_raw_moments(torch.zeros(1, 576, 1408))
    with pytest.raises(ValueError, match="finite"):
        raw.pooled_raw_moments(
            torch.full((1, 576, 1408), float("nan")), profile_name=PROFILE
        )
    with pytest.raises(ValueError, match="Unsupported"):
        raw.pooled_raw_moments(torch.zeros(1, 576, 1408), profile_name="vjepa21")
    with pytest.raises(ValueError, match="batch_rows"):
        raw.pooled_raw_moments(
            torch.zeros(1, 576, 1408), profile_name=PROFILE, batch_rows=0
        )


@pytest.mark.parametrize(
    "artifact_name,expected_name", [(PROFILE, raw.PROFILE), (raw.PROFILE, PROFILE)]
)
def test_wrong_teacher_artifact_cannot_load(
    artifact_name, expected_name
):
    """The caller's expected profile is independent of the artifact declaration."""
    with pytest.raises(ValueError, match="Incompatible"):
        raw.AgiBotRawStateNormalization(
            _artifact(artifact_name), profile_name=expected_name
        )
    with pytest.raises(ValueError, match="Incompatible"):
        raw.AgiBotRawStateNormalization(_artifact(PROFILE))


def test_raw_expected_profile_alias_matches_explicit_name_and_rejects_conflicts(
    tmp_path,
):
    """Model factories can name the expected profile without trusting artifact metadata."""
    artifact = _artifact()
    path = tmp_path / "norm.pt"
    torch.save(artifact, path)
    by_name = raw.AgiBotRawStateNormalization(artifact, profile_name=PROFILE)
    by_expected = raw.AgiBotRawStateNormalization.from_artifact(
        path, expected_profile=PROFILE
    )
    assert by_name.profile_name == by_expected.profile_name == PROFILE
    assert by_name.metadata == by_expected.metadata
    with pytest.raises(ValueError, match="conflicting"):
        raw.AgiBotRawStateNormalization(
            artifact, profile_name=PROFILE, expected_profile=raw.PROFILE
        )
    with pytest.raises(ValueError, match="conflicting"):
        raw.AgiBotRawStateNormalization.from_artifact(
            path,
            profile_name=raw.PROFILE,
            expected_profile=PROFILE,
        )


@pytest.mark.parametrize(
    "mutation",
    [
        {"kind": raw.KIND},
        {"fit_scope": "validation"},
        {"fit_row_count": 18000},
        {"fit_token_count": 450000 * 576},
        {"mean": torch.zeros(4096)},
        {"std": torch.zeros(1408)},
        {"mean": torch.full((1408,), float("nan"))},
        {"profile": profile_contract(get_single_space_profile("agibot_dinov3_4l"))},
        {"profile": None},
    ],
)
def test_vjepa_raw_artifact_remains_fail_closed(mutation):
    """Consistent train counts, post-pool scope, dimensions and the recorded profile are checked."""
    with pytest.raises(ValueError):
        raw.AgiBotRawStateNormalization(
            {**_artifact(), **mutation}, profile_name=PROFILE
        )


def test_vjepa_raw_forward_roundtrip_is_fp32_and_frozen(tmp_path):
    """No projection or early normalization is added, and dtype moves preserve stats."""
    artifact = _artifact()
    path = tmp_path / "norm.pt"
    torch.save(artifact, path)
    norm = raw.AgiBotRawStateNormalization.from_artifact(
        path, profile_name=PROFILE
    ).to(dtype=torch.bfloat16)
    assert not list(norm.parameters()) and norm.profile_name == PROFILE
    assert norm.mean.dtype == norm.std.dtype == torch.float32
    torch.testing.assert_close(norm.mean.flatten(), artifact["mean"], rtol=0, atol=0)
    torch.testing.assert_close(norm.std.flatten(), artifact["std"], rtol=0, atol=0)
    canvas = torch.arange(3 * 24 * 72).float()[None, :, None].expand(-1, -1, 1408)
    expected = pool_native_robotwin_canvas(
        canvas, source_grid=(3, 24, 72), target_grid=(3, 12, 10)
    )
    expected = (expected - artifact["mean"]) / artifact["std"]
    torch.testing.assert_close(
        norm(canvas, target_grid=(3, 12, 10)), expected, rtol=0, atol=0
    )
    torch.testing.assert_close(
        norm(canvas[:, : 24 * 72], target_grid=(1, 12, 10)),
        expected[:, :120],
        rtol=0,
        atol=0,
    )
    with pytest.raises(ValueError, match="channels"):
        norm(canvas[..., :32], target_grid=(3, 12, 10))
    with pytest.raises(ValueError, match="slots"):
        norm(canvas, target_grid=(3, 24, 72))


@pytest.fixture
def frozen_cache(tmp_path):
    meta = {
        "profile": profile_contract(get_single_space_profile(PROFILE)),
        "datasets": {"train": {"is_training_set": True}},
        "train_windows": 50000,
        "validation_windows": 2000,
    }
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    return tmp_path, meta


def test_vjepa_fitter_propagates_explicit_profile_and_train_counts(
    frozen_cache, monkeypatch
):
    """Profile changes dimensions only; the counts are those of the cached training rows."""
    root, meta = frozen_cache
    dataset = Mock()
    dataset.__len__ = Mock(return_value=450000)
    dataset.__getitem__ = Mock(return_value=torch.zeros(576, 1408))
    factory = Mock(return_value=dataset)
    validate = Mock(return_value={"verified": True})
    moments = Mock(return_value=(torch.zeros(1408), torch.ones(1408), 18000000))
    monkeypatch.setattr(cache, "RawFeatureDataset", factory)
    monkeypatch.setattr(cache, "validate_raw_feature_cache", validate)
    monkeypatch.setattr(raw, "pooled_raw_moments", moments)
    result = raw.fit_raw_state_normalization(root, profile_name=PROFILE)
    assert result["kind"] == KIND and result["profile"] == meta["profile"]
    assert result["fit_row_count"] == 9 * 50000
    assert result["fit_token_count"] == 3 * 120 * 50000
    validate.assert_called_once_with(root)
    factory.assert_called_once_with(root, split="train", expected_profile=PROFILE)
    moments.assert_called_once_with(
        dataset, batch_rows=9, progress=None, profile_name=PROFILE
    )
    raw.AgiBotRawStateNormalization(result, profile_name=PROFILE)


@pytest.mark.parametrize("mutation", ["profile", "split"])
def test_vjepa_fitter_rejects_changed_data_before_feature_io(
    frozen_cache, monkeypatch, mutation
):
    """An explicit profile cannot bypass the profile and training-split checks."""
    root, meta = frozen_cache
    if mutation == "profile":
        meta["profile"] = profile_contract(get_single_space_profile(raw.PROFILE))
    else:
        meta["datasets"]["train"]["is_training_set"] = False
    (root / "meta.json").write_text(json.dumps(meta))
    factory = Mock(side_effect=AssertionError("feature IO reached"))
    monkeypatch.setattr(cache, "RawFeatureDataset", factory)
    with pytest.raises(ValueError):
        raw.fit_raw_state_normalization(root, profile_name=PROFILE)
    factory.assert_not_called()
