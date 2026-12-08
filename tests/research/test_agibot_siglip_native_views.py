# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Tensor checks for SigLIP extraction and native-before-pooling compression."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from vr4wam.research.injection.registry import get_teacher
from vr4wam.research.injection.teachers import SiglipNativeViewsTeacher
from vr4wam.research.injection.teachers.siglip import SiglipTeacher
from vr4wam.research.representation.camera_state_layout import pool_native_robotwin_canvas
from vr4wam.research.representation.semantic_vae import FrozenSemanticVAEEncoder
from vr4wam.research.representation.single_space import (
    canvas_tokens_to_view_rows,
    encode_profile_current,
    encode_profile_targets,
)
from vr4wam.research.single_space_profiles import get_single_space_profile

PROFILE = get_single_space_profile("agibot_siglip_4l")


def _sdpa_flags():
    return {
        "math": torch.backends.cuda.math_sdp_enabled(),
        "flash": torch.backends.cuda.flash_sdp_enabled(),
        "efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
        "cudnn": torch.backends.cuda.cudnn_sdp_enabled(),
    }


def _teacher():
    return SiglipNativeViewsTeacher(**PROFILE.teacher_config)


def _video():
    video = torch.empty(1, 3, 9, 12, 10)
    for frame in range(9):
        video[:, :, frame, :8] = frame / 16
        video[:, :, frame, 8:, :5] = frame / 16 + 0.25
        video[:, :, frame, 8:, 5:] = frame / 16 - 0.25
    return video.requires_grad_()


def test_siglip_native_teacher_reuses_libero_preprocessing_and_postnorm():
    """The additive teacher cannot replace SigLIP normalization with DINO statistics."""
    teacher = _teacher()
    assert get_teacher(PROFILE.teacher_name) is SiglipNativeViewsTeacher
    assert SiglipNativeViewsTeacher.load is SiglipTeacher.load
    assert teacher._effective_dtype() == torch.float32
    assert teacher.native_canvas_grid_size(3) == (3, 16, 48)
    torch.testing.assert_close(teacher.image_mean.flatten(), torch.full((3,), 0.5))
    torch.testing.assert_close(teacher.image_std.flatten(), torch.full((3,), 0.5))
    frame = torch.full((1, 3, 8, 10), 0.25)
    processed = teacher._preprocess_frame(frame)
    assert processed.shape == (1, 3, 256, 256)
    torch.testing.assert_close(processed, torch.full_like(processed, 0.25))


@pytest.fixture(params=["highest", "high", "medium"])
def caller_matmul_precision(request):
    """Exercise each caller precision mode without leaking it to other tests."""
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(request.param)
    try:
        yield request.param
    finally:
        torch.set_float32_matmul_precision(previous)


@pytest.mark.parametrize("raises", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_siglip_native_precision_is_scoped_and_preserves_dtype(
    monkeypatch, raises, dtype, caller_matmul_precision
):
    """Teacher uses math SDPA; dtype and caller flags survive return and failure."""
    cudnn = torch.backends.cudnn
    flag_names = ("enabled", "benchmark", "benchmark_limit", "deterministic", "allow_tf32")
    before = {name: getattr(cudnn, name) for name in flag_names}
    matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    sdpa_before = _sdpa_flags()
    teacher = _teacher().to(dtype=dtype)
    frame = torch.zeros(1, 3, 8, 10, dtype=dtype)
    calls = []

    def extract(self, actual):
        calls.append(actual)
        assert self is teacher and actual is frame
        assert self._effective_dtype() == dtype and actual.dtype == dtype
        assert not cudnn.allow_tf32
        assert {name: getattr(cudnn, name) for name in flag_names[:-1]} == {
            name: before[name] for name in flag_names[:-1]
        }
        assert not torch.backends.cuda.matmul.allow_tf32
        assert torch.get_float32_matmul_precision() == "highest"
        assert _sdpa_flags() == {
            "math": True, "flash": False, "efficient": False, "cudnn": False,
        }
        if raises:
            raise RuntimeError("backbone failed")
        return actual

    monkeypatch.setattr(SiglipTeacher, "_backbone_patch_grid", extract)
    if raises:
        with pytest.raises(RuntimeError, match="backbone failed"):
            teacher._backbone_patch_grid(frame)
    else:
        assert teacher._backbone_patch_grid(frame) is frame
    assert len(calls) == 1
    assert {name: getattr(cudnn, name) for name in flag_names} == before
    assert torch.backends.cuda.matmul.allow_tf32 == matmul_tf32
    assert torch.get_float32_matmul_precision() == caller_matmul_precision
    assert _sdpa_flags() == sdpa_before


@pytest.mark.parametrize("raises", [False, True])
def test_siglip_restores_nondefault_sdpa_backends(monkeypatch, raises):
    """Do not leave math enabled or enable other caller-disabled backends on exit."""
    teacher = _teacher()
    frame = torch.zeros(1, 3, 8, 10)

    def extract(self, actual):
        assert _sdpa_flags() == {
            "math": True, "flash": False, "efficient": False, "cudnn": False,
        }
        if raises:
            raise RuntimeError("backbone failed")
        return actual

    monkeypatch.setattr(SiglipTeacher, "_backbone_patch_grid", extract)
    original = _sdpa_flags()
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        before = _sdpa_flags()
        assert not before["math"]
        if raises:
            with pytest.raises(RuntimeError, match="backbone failed"):
                teacher._backbone_patch_grid(frame)
        else:
            assert teacher._backbone_patch_grid(frame) is frame
        assert _sdpa_flags() == before
    assert _sdpa_flags() == original


class _ReadoutBackbone(nn.Module):
    """Record which block outputs are passed through the backbone's post norm."""

    def __init__(self):
        super().__init__()
        self.selected = []

    def forward(self, *, pixel_values, output_hidden_states):
        assert output_hidden_states and pixel_values.shape[1:] == (3, 256, 256)
        return SimpleNamespace(hidden_states=tuple(
            pixel_values.new_full((len(pixel_values), 256, 1024), float(i))
            for i in range(25)
        ))

    def post_layernorm(self, tokens):
        self.selected.append(int(tokens[0, 0, 0]))
        return tokens + 100


def test_siglip_readout_is_four_postnorm_blocks_concatenated_in_order():
    """Block indices exclude the embedding output and preserve all 4096 channels."""
    teacher = _teacher()
    teacher.backbone = _ReadoutBackbone()
    grid = teacher._backbone_patch_grid(torch.zeros(1, 3, 8, 10))
    assert grid.shape == (1, 4096, 16, 16)
    assert teacher.backbone.selected == [6, 12, 18, 24]
    for channel_block, value in enumerate((106, 112, 118, 124)):
        assert torch.all(grid[:, channel_block * 1024 : (channel_block + 1) * 1024] == value)


def test_siglip_targets_keep_cameras_blocks_and_current_state_separate(monkeypatch):
    """Per-frame extraction precedes block means; future images cannot affect slot zero."""
    teacher, video = _teacher(), _video()
    teacher.backbone = nn.Identity()

    def patch_grids(self, frames):
        assert not torch.backends.cudnn.allow_tf32
        assert not torch.backends.cuda.matmul.allow_tf32
        values = frames.mean((1, 2, 3))
        ramp = torch.arange(256).float().reshape(1, 1, 16, 16) / 1024
        return (values[:, None, None, None] + ramp).expand(-1, 4096, -1, -1)

    monkeypatch.setattr(SiglipTeacher, "_backbone_patch_grid", patch_grids)
    targets = encode_profile_targets(PROFILE, {"video": video}, teacher=teacher, device="cpu")
    assert targets.shape == (1, 3 * 16 * 48, 4096) and not targets.requires_grad
    current = encode_profile_current(PROFILE, video[:, :, 0], teacher=teacher, device="cpu")
    torch.testing.assert_close(current, targets[:, :16 * 48], rtol=0, atol=0)
    grid = targets.reshape(1, 3, 16, 3, 16, 4096)
    ramp = torch.arange(256).float().reshape(16, 16) / 1024
    for slot, value in enumerate((0.0, 2.5 / 16, 6.5 / 16)):
        for camera, offset in enumerate((0.0, 0.25, -0.25)):
            torch.testing.assert_close(grid[0, slot, :, camera, :, 0], ramp + value + offset)
    for slot, indices in enumerate((range(1, 5), range(5, 9)), start=1):
        independent = torch.stack([
            encode_profile_current(PROFILE, video[:, :, i], teacher=teacher, device="cpu")
            for i in indices
        ]).mean(0)
        torch.testing.assert_close(
            targets[:, slot * 768 : (slot + 1) * 768], independent, rtol=2e-4, atol=2e-4
        )
    rows = canvas_tokens_to_view_rows(targets, profile=PROFILE, num_slots=3)
    assert rows.shape == (9, 256, 4096)
    altered_video = video.detach().clone()
    altered_video[:, :, 5:, 8:, 5:] += 0.25
    altered = encode_profile_targets(
        PROFILE, {"video": altered_video}, teacher=teacher, device="cpu"
    ).reshape_as(grid)
    torch.testing.assert_close(altered[:, :2], grid[:, :2], rtol=0, atol=0)
    torch.testing.assert_close(altered[:, 2, :, :2], grid[:, 2, :, :2], rtol=0, atol=0)
    assert not torch.equal(altered[:, 2, :, 2], grid[:, 2, :, 2])


@pytest.mark.parametrize("override", [
    {"multicam": "whole"}, {"num_cameras": 2}, {"camera_layout": "horizontal"},
    {"resize_mode": "letterbox"}, {"frame_target_mode": "block_last"},
    {"input_size": 224}, {"patch_size": 8}, {"out_dim": 1024},
    {"intermediate_layers": [23]}, {"trainable": True},
])
def test_siglip_rejects_scientific_contract_drift_before_loading(override, monkeypatch):
    """Only the approved frozen native three-camera four-layer contract is admitted."""
    monkeypatch.setattr(SiglipNativeViewsTeacher, "load", lambda self: pytest.fail("weight IO reached"))
    with pytest.raises(ValueError):
        teacher = SiglipNativeViewsTeacher(**{**PROFILE.teacher_config, **override})
        teacher.encode({"video": _video()}, {"grid_size": (3, 16, 48)})


@pytest.mark.parametrize("grid", [(3, 12, 10), (3, 16, 32), (2, 16, 48), (0, 16, 48)])
def test_siglip_rejects_resized_grid_before_loading(grid, monkeypatch):
    """The teacher cannot pool or retile features before the codec."""
    monkeypatch.setattr(SiglipNativeViewsTeacher, "load", lambda self: pytest.fail("weight IO reached"))
    with pytest.raises(ValueError):
        _teacher().encode({"video": _video()}, {"grid_size": grid})


def test_siglip_svae_compresses_native_views_before_pooling_and_normalizing():
    """The existing frozen encoder handles 4096D views with post-pool z-score."""
    torch.manual_seed(42)
    encoder = FrozenSemanticVAEEncoder(
        input_dim=4096, latent_dim=32, model_dim=32, num_layers=1,
        num_heads=4, intermediate_size=64, num_views=3, view_layout="horizontal",
        resample_mode="adaptive_avg", output_view_layout="robotwin",
        normalize_after_resample=True,
    ).eval()
    encoder.set_latent_stats(mean=torch.arange(32).float() / 32, std=torch.full((32,), 2.0))
    native = torch.randn(1, 16 * 48, 4096)
    encoded = encoder.encode(native, grid_size=(1, 16, 48))
    assert encoded.shape == (1, 16 * 48, 32)
    torch.testing.assert_close(encoded, encoder.raw_posterior_mean(native, grid_size=(1, 16, 48)))
    expected = pool_native_robotwin_canvas(
        encoded, source_grid=(1, 16, 48), target_grid=(1, 12, 10)
    )
    expected = (expected - encoder.latent_mean) / encoder.latent_std
    pooled = encoder.resample_tokens(encoded, source_grid=(1, 16, 48), target_grid=(1, 12, 10))
    assert pooled.shape == (1, 120, 32)
    torch.testing.assert_close(pooled, expected)
