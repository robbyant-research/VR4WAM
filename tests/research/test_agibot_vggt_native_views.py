# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Native Omega output assembly and independent camera/block orchestration."""

import pytest
import torch

from vr4wam.research.injection.teachers.vggt import VGGTOmegaTeacher
from vr4wam.research.injection.teachers.vggt_native_views import (
    VGGTOmegaNativeViewsTeacher,
)
from vr4wam.research.representation.agibot_raw_state import pooled_raw_moments
from vr4wam.research.representation.camera_state_layout import pool_robotwin_rows
from vr4wam.research.representation.single_space import (
    encode_profile_current,
    encode_profile_targets,
)
from vr4wam.research.single_space_profiles import get_single_space_profile

PROFILE = get_single_space_profile("agibot_vggt_temporal")


def test_omega_native_profile_preserves_existing_teacher_readout():
    """The legacy two-camera teacher and its pretrained loader remain unchanged."""
    legacy = get_single_space_profile("vggt_temporal")
    assert PROFILE.teacher_config == {
        **legacy.teacher_config,
        "num_cameras": 3,
        "camera_layout": "robotwin",
    }
    assert PROFILE.native_canvas_grid(3) == (3, 32, 96)
    assert PROFILE.policy_grid == (12, 10) and PROFILE.input_dim == 2048
    assert VGGTOmegaNativeViewsTeacher.load is VGGTOmegaTeacher.load
    assert (
        VGGTOmegaNativeViewsTeacher._encode_independent_temporal
        is VGGTOmegaTeacher._encode_independent_temporal
    )


def test_omega_real_temporal_orchestration_preserves_camera_and_block_order(
    monkeypatch,
):
    """Use a deterministic aggregator stub; retain real RGB split/block scheduling."""
    teacher = VGGTOmegaNativeViewsTeacher(**PROFILE.teacher_config)
    monkeypatch.setattr(teacher, "load", lambda: None)
    monkeypatch.setattr(
        teacher, "_preprocess_frame", lambda x: x.mean((2, 3), keepdim=True)
    )
    calls = []

    def grids(images, layers):
        calls.append(images.clone())
        value = images.mean((2, 3, 4))
        ramp = torch.arange(1024).reshape(1, 1, 1, 32, 32) / 1024
        grid = value[:, :, None, None, None].expand(-1, -1, 2048, 32, 32) + ramp
        return {layer: grid for layer in layers}

    monkeypatch.setattr(teacher, "_aggregator_layer_grids", grids)
    video = torch.empty(1, 3, 9, 12, 10)
    for t in range(9):
        video[:, :, t, :8] = t / 20
        video[:, :, t, 8:, :5] = t / 20 + 0.2
        video[:, :, t, 8:, 5:] = t / 20 - 0.2
    target = encode_profile_targets(
        PROFILE, {"video": video}, teacher=teacher, device="cpu"
    )
    assert target.shape == (1, 9216, 2048)
    assert all(call.shape[:2] == (3, 4) for call in calls)
    current = encode_profile_current(
        PROFILE, video[:, :, 0], teacher=teacher, device="cpu"
    )
    torch.testing.assert_close(current, target[:, :3072], rtol=0, atol=0)
    actual = target.reshape(1, 3, 32, 3, 32, 2048)
    for slot, time_mean in enumerate((0, 2.5 / 20, 6.5 / 20)):
        for camera, offset in enumerate((0, 0.2, -0.2)):
            torch.testing.assert_close(
                actual[0, slot, :, camera, :, 0],
                torch.arange(1024).reshape(32, 32) / 1024 + time_mean + offset,
            )
    changed = video.clone()
    changed[:, :, 5:, 8:, 5:] += 0.1
    altered = encode_profile_targets(
        PROFILE, {"video": changed}, teacher=teacher, device="cpu"
    ).reshape_as(actual)
    torch.testing.assert_close(altered[:, :2], actual[:, :2], rtol=0, atol=0)
    torch.testing.assert_close(
        altered[:, 2, :, :2], actual[:, 2, :, :2], rtol=0, atol=0
    )
    assert not torch.equal(altered[:, 2, :, 2], actual[:, 2, :, 2])


@pytest.mark.parametrize(
    "changes",
    [
        {"num_cameras": 2},
        {"temporal_mode": "whole_window"},
        {"feature_layers": [23]},
        {"current_repeat_views": 1},
        {"input_size": 256},
        {"camera_layout": "horizontal"},
    ],
)
def test_omega_native_teacher_rejects_contract_changes(changes):
    with pytest.raises(ValueError):
        VGGTOmegaNativeViewsTeacher(
            **{**PROFILE.teacher_config, **changes}
        ).native_canvas_grid_size(3)


@pytest.mark.parametrize("name", ["agibot_siglip_4l", "agibot_vggt_temporal"])
def test_new_raw_profiles_calibrate_all_channels_after_camera_pooling(name):
    """Changing the teacher does not change weighting across 80/20/20 camera tokens."""
    profile = get_single_space_profile(name)
    pixels = profile.native_grid[0] * profile.native_grid[1]
    rows = (
        torch.arange(9.0).reshape(9, 1, 1).expand(9, pixels, profile.input_dim).clone()
    )
    mean, std, count = pooled_raw_moments(rows, profile_name=name, batch_rows=4)
    expected = pool_robotwin_rows(
        rows,
        row_indices=torch.arange(9),
        source_grid=profile.native_grid,
        target_grid=profile.policy_grid,
    )
    assert count == 360 and mean.shape == std.shape == (profile.input_dim,)
    torch.testing.assert_close(mean, expected.mean(0))
    torch.testing.assert_close(std, expected.std(0, unbiased=False))
