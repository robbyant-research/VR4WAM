# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""CPU gates for the additive AGIbot V-JEPA 2.1 native-grid teacher."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from vr4wam.research.injection.registry import get_teacher
from vr4wam.research.injection.teachers import VJEPA21NativeViewsTeacher
from vr4wam.research.injection.teachers.vjepa21 import VJEPA21Teacher
from vr4wam.research.representation.single_space import (
    encode_profile_current,
    encode_profile_targets,
)
from vr4wam.research.single_space_profiles import (
    AGIBOT_SINGLE_SPACE_PROFILES,
    SINGLE_SPACE_PROFILES,
    get_single_space_profile,
    profile_contract,
    validate_profile_teacher_config,
    validate_single_space_chunk_idm_treatment,
)

PROFILE = get_single_space_profile("agibot_vjepa21")


class _BlockBackbone(nn.Module):
    """Return a spatial ramp plus the whole-block mean to expose leakage."""

    def __init__(self):
        super().__init__()
        self.clips = []

    def forward(self, clip):
        self.clips.append(clip.detach().clone())
        assert clip.shape[1:] == (3, 4, 384, 384)
        value = clip.float().mean((1, 2, 3, 4))
        grid = torch.arange(24 * 24, device=clip.device).float() / 1024
        return (
            (value[:, None, None, None] + grid[None, None, :, None])
            .expand(-1, 2, -1, PROFILE.input_dim)
            .reshape(len(clip), 2 * 24 * 24, PROFILE.input_dim)
        )


def _teacher():
    teacher = VJEPA21NativeViewsTeacher(**PROFILE.teacher_config)
    teacher.backbone = _BlockBackbone()
    return teacher


def _video():
    video = torch.empty(1, 3, 9, 12, 10)
    for frame in range(9):
        video[:, :, frame, :8] = frame / 16
        video[:, :, frame, 8:, :5] = frame / 16 + 0.25
        video[:, :, frame, 8:, 5:] = frame / 16 - 0.25
    return video.requires_grad_()


def test_profile_is_additive_and_pins_native_and_policy_layouts():
    """The new three-camera profile does not mutate either legacy vision space."""
    assert PROFILE.name in AGIBOT_SINGLE_SPACE_PROFILES
    assert PROFILE.name not in SINGLE_SPACE_PROFILES
    assert PROFILE.input_dim == 1408 and PROFILE.native_grid == (24, 24)
    assert PROFILE.native_canvas_grid(3) == (3, 24, 72)
    assert PROFILE.policy_grid == (12, 10)
    assert PROFILE.policy_camera_layout == "robotwin"
    assert profile_contract(PROFILE)["normalization_grid"] == "post_pool"
    assert get_teacher(PROFILE.teacher_name) is VJEPA21NativeViewsTeacher
    assert VJEPA21NativeViewsTeacher.load is VJEPA21Teacher.load
    assert VJEPA21NativeViewsTeacher._encoder_volume is VJEPA21Teacher._encoder_volume
    assert get_single_space_profile("vjepa21").native_canvas_grid(3) == (3, 24, 48)
    dino = get_single_space_profile("agibot_dinov3_4l")
    assert dino.input_dim == 4096 and dino.native_canvas_grid(3) == (3, 14, 42)
    assert dino.teacher_config["intermediate_layers"] == [5, 11, 17, 23]
    assert dino.teacher_config["compute_dtype"] == "float32"
    assert "temporal_target_mode" not in dino.teacher_config
    validate_profile_teacher_config(
        PROFILE,
        teacher_name=PROFILE.teacher_name,
        teacher_config=PROFILE.teacher_config,
    )
    with pytest.raises(ValueError, match="teacher name"):
        validate_profile_teacher_config(
            PROFILE, teacher_name="vjepa21", teacher_config=PROFILE.teacher_config
        )
    with pytest.raises(ValueError, match="differ"):
        validate_profile_teacher_config(
            PROFILE,
            teacher_name=PROFILE.teacher_name,
            teacher_config={**PROFILE.teacher_config, "current_repeat_frames": 2},
        )
    # The weights may live anywhere; only the encoder settings must match the profile.
    validate_profile_teacher_config(
        PROFILE,
        teacher_name=PROFILE.teacher_name,
        teacher_config={**PROFILE.teacher_config, "model_id": "/elsewhere/vjepa21.pt"},
    )
    assert (
        validate_single_space_chunk_idm_treatment(
            profile_name=PROFILE.name, latent_dim=32, weight=0.0
        )
        == 0.0
    )
    with pytest.raises(ValueError, match="Chunk-IDM"):
        validate_single_space_chunk_idm_treatment(
            profile_name=PROFILE.name, latent_dim=32, weight=1.0
        )


def test_native_teacher_keeps_blocks_cameras_and_spatial_tokens_independent():
    """Real preprocessing/block orchestration never mosaics or pools native features."""
    teacher, video = _teacher(), _video()
    targets = encode_profile_targets(
        PROFILE, {"video": video}, teacher=teacher, device="cpu"
    )
    assert targets.shape == (1, 3 * 24 * 72, 1408)
    assert not targets.requires_grad
    assert len(teacher.backbone.clips) == 12
    assert teacher.target_rgb_groups(3) == [[0], [1, 2, 3, 4], [5, 6, 7, 8]]
    current = encode_profile_current(
        PROFILE, video[:, :, 0], teacher=teacher, device="cpu"
    )
    torch.testing.assert_close(current, targets[:, : 24 * 72], rtol=0, atol=0)
    grid = targets.reshape(1, 3, 24, 3, 24, 1408)
    for slot in range(3):
        for camera in range(3):
            clip = teacher.backbone.clips[camera * 3 + slot]
            ramp = torch.arange(576).reshape(24, 24).float() / 1024
            expected = clip.float().mean() + ramp
            torch.testing.assert_close(grid[0, slot, :, camera, :, 0], expected)
    for camera in range(3):
        clip = teacher.backbone.clips[camera * 3]
        torch.testing.assert_close(clip[:, :, :1].expand_as(clip), clip, rtol=0, atol=0)

    changed = video.detach().clone()
    changed[:, :, 5:, 8:, 5:] += 0.5
    altered = encode_profile_targets(
        PROFILE, {"video": changed}, teacher=teacher, device="cpu"
    ).reshape_as(grid)
    torch.testing.assert_close(altered[:, :2], grid[:, :2], rtol=0, atol=0)
    torch.testing.assert_close(altered[:, 2, :, :2], grid[:, 2, :, :2], rtol=0, atol=0)
    assert not torch.equal(altered[:, 2, :, 2], grid[:, 2, :, 2])


@pytest.mark.parametrize(
    "override",
    [
        {"multicam": "whole"},
        {"num_cameras": 2},
        {"camera_layout": "horizontal"},
        {"resize_mode": "letterbox"},
        {"temporal_target_mode": "whole_window"},
        {"current_repeat_frames": 2},
        {"swap_future_blocks": True},
        {"input_size": 256},
        {"patch_size": 8},
        {"patch_t": 4},
    ],
)
def test_native_teacher_rejects_contract_drift_before_loading(override, monkeypatch):
    """Wrong camera, temporal or native-grid treatments fail without weight IO."""
    monkeypatch.setattr(
        VJEPA21NativeViewsTeacher, "load", lambda self: pytest.fail("weight IO reached")
    )
    with pytest.raises(ValueError):
        teacher = VJEPA21NativeViewsTeacher(**{**PROFILE.teacher_config, **override})
        teacher.encode({"video": _video()}, {"grid_size": (3, 24, 72)})


@pytest.mark.parametrize("grid", [(3, 12, 10), (3, 24, 48), (2, 24, 72), (0, 24, 72)])
def test_native_teacher_refuses_non_native_output_grid(grid):
    """The teacher cannot silently resize into the policy canvas."""
    teacher = _teacher()
    with pytest.raises(ValueError):
        teacher.encode({"video": _video()}, {"grid_size": grid})
    assert teacher.backbone.clips == []


@pytest.mark.parametrize(
    "shape", [(1408, 2, 24, 24), (1408, 3, 12, 24), (32, 3, 24, 24)]
)
def test_native_assembly_rejects_wrong_backbone_grids(shape):
    """Malformed temporal, spatial or channel outputs cannot be interpolated away."""
    teacher = _teacher()
    bad = torch.zeros(1, *shape)
    with pytest.raises(ValueError, match="native block grids"):
        teacher._volume_to_tokens([bad] * 3, 3, 24, 72)
