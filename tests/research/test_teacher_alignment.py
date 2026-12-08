# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""CPU-only unit tests for the :class:`DINOv2Teacher` *geometry* helpers.

Only the pure-geometry pipeline is tested — frame-index selection
(``idx(t)=0 if t==0 else 1+4*(t-1)``), per-frame interpolation to the latent
``(h, w)``, and the ``(f h w)`` flatten ordering. The DINOv2 backbone is replaced
by a deterministic *mock* ``frame_to_grid`` callable, so no DINOv2 weights are
downloaded and no network / GPU is touched. ``DINOv2Teacher.__init__`` does NOT
load the backbone (loading is lazy), so constructing the teacher is safe offline.

The mock backbone tags each frame's patch grid with the *frame's RGB content* so
the test can recover which RGB indices were selected and assert both the
selection and the ``(f h w)`` ordering end-to-end.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vr4wam.models.wan22.feature_vae import FeatureVAE
from vr4wam.research.injection.teachers.dinov2 import DINOv2Teacher
from vr4wam.research.injection.teachers.dinov3 import DINOv3Teacher
from vr4wam.research.injection.teachers.siglip import SiglipTeacher
from vr4wam.utils.logging_config import get_logger

logger = get_logger(__name__)


class _TinyTrainableDINO(torch.nn.Module):
    def __init__(self, out_dim: int) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(out_dim))

    def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
        pooled = F.avg_pool2d(pixel_values.mean(dim=1, keepdim=True), 2, 2)
        patches = pooled.flatten(2).transpose(1, 2) * self.scale.view(1, 1, -1)
        cls = torch.zeros(
            pixel_values.shape[0],
            1,
            self.scale.numel(),
            device=pixel_values.device,
            dtype=patches.dtype,
        )
        return SimpleNamespace(last_hidden_state=torch.cat([cls, patches], dim=1))


def test_trainable_dinov2_encode_preserves_backbone_gradients() -> None:
    teacher = DINOv2Teacher(
        out_dim=4,
        input_size=4,
        patch_size=2,
        input_range="zero_one",
        trainable=True,
    )
    teacher.backbone = _TinyTrainableDINO(out_dim=4)
    sample = {"video": torch.rand(2, 3, 1, 4, 4)}
    meta = {"grid_size": (1, 2, 2), "batch_size": 2}

    trainable = teacher.encode_trainable(sample, meta)
    frozen = teacher.encode(sample, meta)
    trainable.sum().backward()

    assert trainable.requires_grad
    assert not frozen.requires_grad
    assert teacher.backbone.scale.grad is not None
    assert torch.count_nonzero(teacher.backbone.scale.grad)


def test_trainable_dinov2_rejects_cache_and_frozen_checkpointing() -> None:
    with pytest.raises(ValueError, match="cache_mode='off'"):
        DINOv2Teacher(
            trainable=True,
            cache_mode="read",
            cache_dir="/tmp/not-used",
        )
    with pytest.raises(ValueError, match="only valid for a trainable"):
        DINOv2Teacher(gradient_checkpointing=True)


def test_dinov2_native_canvas_tiles_equal_camera_patch_grids() -> None:
    horizontal = DINOv2Teacher(
        out_dim=4,
        input_size=8,
        patch_size=2,
        multicam="per_camera",
        num_cameras=2,
        camera_layout="horizontal",
    )
    vertical = DINOv2Teacher(
        out_dim=4,
        input_size=8,
        patch_size=2,
        multicam="per_camera",
        num_cameras=3,
        camera_layout="vertical",
    )

    assert horizontal.native_canvas_grid_size(3) == (3, 4, 8)
    assert vertical.native_canvas_grid_size(3) == (3, 12, 4)

    robotwin = DINOv2Teacher(
        out_dim=4,
        input_size=8,
        patch_size=2,
        multicam="per_camera",
        num_cameras=3,
        camera_layout="robotwin",
    )
    with pytest.raises(NotImplementedError, match="RoboTwin"):
        robotwin.native_canvas_grid_size(3)


def test_dinov2_native_canvas_preserves_camera_order_for_feature_vae() -> None:
    teacher = DINOv2Teacher(
        out_dim=1,
        input_size=224,
        patch_size=14,
        multicam="per_camera",
        num_cameras=2,
        camera_layout="horizontal",
    )
    left = torch.ones(1, 3, 1, 8, 8)
    right = torch.full((1, 3, 1, 8, 8), 2.0)
    video = torch.cat([left, right], dim=-1)
    native_grid = teacher.native_canvas_grid_size(1)

    def tagged_patch_grids(frames: torch.Tensor) -> torch.Tensor:
        tags = frames.float().mean(dim=(1, 2, 3))
        return tags[:, None, None, None].expand(-1, 1, 16, 16).contiguous()

    tokens = teacher._encode_with_backbone(
        video,
        {"grid_size": native_grid, "batch_size": 1},
        tagged_patch_grids,
    )
    canvas = tokens.reshape(1, 1, 16, 32, 1)
    torch.testing.assert_close(canvas[:, :, :, :16], torch.ones(1, 1, 16, 16, 1))
    torch.testing.assert_close(
        canvas[:, :, :, 16:], torch.full((1, 1, 16, 16, 1), 2.0)
    )

    codec = FeatureVAE(
        input_dim=1,
        latent_dim=1,
        hidden_dim=4,
        depth=1,
        kernel_size=3,
        num_views=2,
        view_layout="horizontal",
    )
    view_maps, batch_size = codec._tokens_to_view_maps(
        tokens, grid_size=native_grid, channels=1
    )
    assert batch_size == 1
    torch.testing.assert_close(view_maps[0], torch.ones(1, 16, 16))
    torch.testing.assert_close(view_maps[1], torch.full((1, 16, 16), 2.0))


def test_dinov2_intermediate_layers_match_meta_block_indexing() -> None:
    class Backbone(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layernorm = torch.nn.Identity()

        def forward(self, *, pixel_values, output_hidden_states=False):
            assert output_hidden_states is True
            batch_size = int(pixel_values.shape[0])
            token_count = 1 + 1 + 4
            hidden_states = tuple(
                torch.full((batch_size, token_count, 6), float(index))
                for index in range(4)
            )
            return SimpleNamespace(hidden_states=hidden_states)

    teacher = DINOv2Teacher(
        out_dim=12,
        input_size=28,
        patch_size=14,
        num_register_tokens=1,
        intermediate_layers=[0, 2],
        device="cpu",
        dtype=torch.float32,
    )
    teacher.backbone = Backbone()

    grid = teacher._backbone_patch_grid(torch.zeros(2, 3, 28, 28))

    assert tuple(grid.shape) == (2, 12, 2, 2)
    torch.testing.assert_close(grid[:, :6], torch.ones(2, 6, 2, 2))
    torch.testing.assert_close(grid[:, 6:], torch.full((2, 6, 2, 2), 3.0))
    assert teacher.preprocess_signature_fields()["intermediate_layers"] == [0, 2]


def test_dinov3_intermediate_layers_use_postnorm_patch_tokens() -> None:
    calls = {}

    class Backbone:
        def get_intermediate_layers(self, processed, **kwargs):
            calls.update(kwargs)
            return tuple(
                torch.full(
                    (processed.shape[0], 4, 2),
                    float(layer + 1),
                    dtype=processed.dtype,
                )
                for layer in kwargs["n"]
            )

    teacher = DINOv3Teacher(
        model_id="mock/dinov3",
        out_dim=6,
        input_size=32,
        patch_size=16,
        compute_dtype="float32",
        input_range="zero_one",
        intermediate_layers=[0, 1, 3],
        device="cpu",
    )
    teacher.backbone = Backbone()

    grid = teacher._backbone_patch_grid(torch.zeros(2, 3, 32, 32))

    assert tuple(grid.shape) == (2, 6, 2, 2)
    torch.testing.assert_close(grid[:, :2], torch.ones(2, 2, 2, 2))
    torch.testing.assert_close(grid[:, 2:4], torch.full((2, 2, 2, 2), 2.0))
    torch.testing.assert_close(grid[:, 4:], torch.full((2, 2, 2, 2), 4.0))
    assert calls == {
        "n": (0, 1, 3),
        "reshape": False,
        "return_class_token": False,
        "return_extra_tokens": False,
        "norm": True,
    }


def test_siglip_intermediate_layers_apply_post_layernorm_per_block() -> None:
    class Backbone(torch.nn.Module):
        @staticmethod
        def post_layernorm(hidden):
            return hidden + 0.5

        def forward(self, *, pixel_values, output_hidden_states=False):
            assert output_hidden_states is True
            hidden_states = tuple(
                torch.full(
                    (pixel_values.shape[0], 4, 2),
                    float(index),
                    dtype=pixel_values.dtype,
                )
                for index in range(5)
            )
            return SimpleNamespace(hidden_states=hidden_states)

    teacher = SiglipTeacher(
        model_id="mock/siglip",
        out_dim=4,
        input_size=32,
        patch_size=16,
        input_range="zero_one",
        intermediate_layers=[0, 2],
        device="cpu",
        dtype=torch.float32,
    )
    teacher.backbone = Backbone()

    grid = teacher._backbone_patch_grid(torch.zeros(2, 3, 32, 32))

    assert tuple(grid.shape) == (2, 4, 2, 2)
    torch.testing.assert_close(grid[:, :2], torch.full((2, 2, 2, 2), 1.5))
    torch.testing.assert_close(grid[:, 2:], torch.full((2, 2, 2, 2), 3.5))


def test_default_preprocess_preserves_historical_stretch_path_exactly() -> None:
    """The new option must leave the historical square resize bit-identical."""
    teacher = DINOv2Teacher(
        out_dim=4,
        input_size=8,
        patch_size=2,
        input_range="zero_one",
    )
    torch.manual_seed(7)
    frame = torch.rand(2, 3, 4, 8)

    got = teacher._preprocess_frame(frame)
    resized = F.interpolate(
        frame.float(), size=(8, 8), mode="bilinear", align_corners=False
    )
    expected = (resized - teacher.image_mean) / teacher.image_std

    assert teacher.resize_mode == "stretch"
    assert torch.equal(got, expected)


def test_letterbox_preprocess_preserves_aspect_and_zero_fills_after_normalization() -> (
    None
):
    """A 2:1 crop remains 2:1 and its mean-filled border normalizes to zero."""
    teacher = DINOv2Teacher(
        out_dim=4,
        input_size=8,
        patch_size=2,
        input_range="zero_one",
        resize_mode="letterbox",
    )
    frame = torch.ones(1, 3, 4, 8)

    pixel = teacher._resize_frame_for_backbone(frame)
    normalized = teacher._preprocess_frame(frame)

    assert tuple(pixel.shape) == (1, 3, 8, 8)
    assert torch.equal(pixel[..., 2:6, :], frame)
    assert torch.equal(
        pixel[..., :2, :],
        teacher.letterbox_value.expand(1, -1, 2, 8),
    )
    assert torch.equal(
        pixel[..., 6:, :],
        teacher.letterbox_value.expand(1, -1, 2, 8),
    )
    assert torch.count_nonzero(normalized[..., :2, :]) == 0
    assert torch.count_nonzero(normalized[..., 6:, :]) == 0


def test_native_balanced_preserves_aspect_without_padding_at_fixed_token_budget() -> (
    None
):
    """A 5:4 crop becomes DINOv3's 13x16 rectangular patch grid."""
    teacher = DINOv3Teacher(
        model_id="mock/dinov3",
        out_dim=4,
        input_size=224,
        patch_size=16,
        input_range="zero_one",
        resize_mode="native_balanced",
    )
    frame = torch.ones(1, 3, 256, 320)

    pixel = teacher._resize_frame_for_backbone(frame)

    assert teacher._backbone_input_shape(256, 320) == (208, 256)
    assert tuple(pixel.shape) == (1, 3, 208, 256)
    assert torch.equal(pixel, torch.ones_like(pixel))
    assert teacher._processed_patch_grid_shape(pixel) == (13, 16)


def test_native_balanced_rejects_unsupported_teacher_and_extreme_aspect_ratio() -> None:
    with pytest.raises(ValueError, match="validated only for DINOv3 and VGGT-Omega"):
        DINOv2Teacher(
            out_dim=4,
            input_size=224,
            patch_size=16,
            resize_mode="native_balanced",
        )

    teacher = DINOv3Teacher(
        model_id="mock/dinov3",
        out_dim=4,
        input_size=224,
        patch_size=16,
        resize_mode="native_balanced",
    )
    with pytest.raises(ValueError, match="extreme crop shape"):
        teacher._backbone_input_shape(1, 100_000)


def test_dinov3_native_balanced_reshapes_the_actual_rectangular_patch_grid() -> None:
    """DINOv3 must not reinterpret a 13x16 output as its legacy 14x14 grid."""
    teacher = DINOv3Teacher(
        model_id="mock/dinov3",
        out_dim=4,
        input_size=224,
        patch_size=16,
        compute_dtype="float32",
        input_range="zero_one",
        resize_mode="native_balanced",
    )

    class RectangularBackbone:
        def forward_features(self, processed: torch.Tensor) -> dict[str, torch.Tensor]:
            ph = int(processed.shape[-2]) // teacher.patch_size
            pw = int(processed.shape[-1]) // teacher.patch_size
            patch = torch.arange(
                processed.shape[0] * ph * pw * teacher.out_dim,
                dtype=processed.dtype,
            ).reshape(processed.shape[0], ph * pw, teacher.out_dim)
            return {"x_norm_patchtokens": patch}

    teacher.backbone = RectangularBackbone()
    grid = teacher._backbone_patch_grid(torch.rand(2, 3, 256, 320))

    assert tuple(grid.shape) == (2, 4, 13, 16)


def test_preprocess_rejects_unknown_resize_mode() -> None:
    try:
        DINOv2Teacher(
            out_dim=4,
            input_size=8,
            patch_size=2,
            resize_mode="center_crop",
        )
    except ValueError as exc:
        assert "resize_mode" in str(exc)
    else:  # pragma: no cover - defensive
        raise AssertionError("expected an unknown resize_mode to be rejected")


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_preprocess_rejects_nonfinite_letterbox_value(value: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        DINOv2Teacher(
            out_dim=4,
            input_size=8,
            patch_size=2,
            resize_mode="letterbox",
            letterbox_value=(value, 0.4, 0.5),
        )


def test_select_rgb_frame_indices_matches_vae_temporal_mapping() -> None:
    """``select_rgb_frame_indices(9)`` == [0,1,5,9,13,17,21,25,29] (1+4k mapping)."""
    # Arrange / Act.
    idx = DINOv2Teacher.select_rgb_frame_indices(9)

    # Assert: latent frame 0 -> RGB 0; t>=1 -> 1 + 4*(t-1).
    assert idx == [0, 1, 5, 9, 13, 17, 21, 25, 29]
    assert idx == [0 if t == 0 else 1 + 4 * (t - 1) for t in range(9)]


def test_select_rgb_frame_indices_rejects_nonpositive() -> None:
    """``select_rgb_frame_indices`` raises on a non-positive latent frame count."""
    # Arrange / Act / Assert.
    for bad in (0, -1):
        try:
            DINOv2Teacher.select_rgb_frame_indices(bad)
        except ValueError:
            pass
        else:  # pragma: no cover - defensive
            raise AssertionError(f"expected ValueError for num_latent_frames={bad}")


def test_dino_frame_target_groups_cover_block_last_and_block_mean() -> None:
    block_last = DINOv2Teacher(
        out_dim=4,
        input_size=8,
        patch_size=2,
        frame_target_mode="block_last",
    )
    block_mean = DINOv2Teacher(
        out_dim=4,
        input_size=8,
        patch_size=2,
        frame_target_mode="block_mean",
    )

    assert block_last._frame_target_groups(3) == [[0], [4], [8]]
    assert block_mean._frame_target_groups(3) == [
        [0],
        [1, 2, 3, 4],
        [5, 6, 7, 8],
    ]


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("block_last", (0.0, 4.0, 8.0)),
        ("block_mean", (0.0, 2.5, 6.5)),
    ],
)
def test_dino_grouped_targets_preserve_latent_order(mode, expected) -> None:
    teacher = DINOv2Teacher(
        out_dim=2,
        input_size=8,
        patch_size=2,
        frame_target_mode=mode,
    )
    video = torch.stack(
        [torch.full((1, 3, 4, 4), float(index)) for index in range(9)],
        dim=2,
    )

    def tagged_grid(frames: torch.Tensor) -> torch.Tensor:
        values = frames.flatten(1).mean(dim=1)
        return values[:, None, None, None].expand(-1, 2, 2, 2)

    tokens = teacher._encode_with_backbone(
        video, {"grid_size": (3, 1, 1)}, tagged_grid
    )
    assert torch.equal(tokens[0, :, 0], torch.tensor(expected))


def test_nondefault_dino_frame_targets_accept_full_frame_cache() -> None:
    teacher = DINOv2Teacher(
        out_dim=4,
        input_size=8,
        patch_size=2,
        frame_target_mode="block_mean",
        cache_mode="read",
        cache_dir="/tmp/full-frame-cache",
    )
    assert teacher.cache_mode == "read"
    assert teacher.frame_target_mode == "block_mean"

    with pytest.raises(ValueError, match="video_key='video'"):
        DINOv2Teacher(
            out_dim=4,
            input_size=8,
            patch_size=2,
            frame_target_mode="block_last",
            video_key="video_full",
        )


def test_dino_video_source_contract_fails_closed() -> None:
    with pytest.raises(ValueError, match="explicit raw-index mapping"):
        DINOv2Teacher(
            out_dim=4,
            input_size=8,
            patch_size=2,
            video_key="video_full",
        )

    with pytest.raises(ValueError, match="supports only video_key='video'"):
        DINOv2Teacher(
            out_dim=4,
            input_size=8,
            patch_size=2,
            video_key="teacher_video_native",
            cache_mode="read",
            cache_dir="/tmp/legacy-video-cache",
        )

    teacher = DINOv2Teacher(
        out_dim=4,
        input_size=8,
        patch_size=2,
        video_key="teacher_video_native",
    )
    assert teacher.video_key == "teacher_video_native"


def test_grids_to_tokens_interpolates_and_flattens_in_fhw_order() -> None:
    """``_grids_to_tokens`` resamples to (h, w) and flattens over (f h w)."""
    # Arrange: f=3 per-frame grids, each [B=2, d=4, ph=3, pw=3]; target (h, w)=(2, 2).
    teacher = DINOv2Teacher(out_dim=4, input_size=48, patch_size=16)  # no .load()
    b, d, ph, pw, h, w = 2, 4, 3, 3, 2, 2
    f = 3
    # Tag each frame's grid with a distinct constant value so we can read back order.
    grids = [torch.full((b, d, ph, pw), float(t + 1)) for t in range(f)]

    # Act.
    z = teacher._grids_to_tokens(grids, h, w)

    # Assert: shape [B, f*h*w, d] in (f h w) order — the first h*w tokens come from
    # frame 0 (value 1), the next h*w from frame 1 (value 2), etc.
    assert tuple(z.shape) == (b, f * h * w, d)
    per_frame = h * w
    for t in range(f):
        block = z[:, t * per_frame : (t + 1) * per_frame, :]
        assert torch.allclose(block, torch.full_like(block, float(t + 1)))


def test_encode_with_backbone_selects_indices_and_orders_fhw() -> None:
    """End-to-end geometry: mock backbone -> [B, f*h*w, out_dim], correct RGB idx + order.

    The mock ``frame_to_grid`` reads the (constant) RGB value of the frame it is
    handed and emits a patch grid filled with that value. Because each RGB index
    ``i`` is painted with value ``i``, the per-token values in the output directly
    reveal which RGB frames were selected and in what order.
    """
    # Arrange: T=33 RGB frames, frame i painted with the constant value i.
    out_dim, ph, pw = 4, 3, 3
    f, h, w = 9, 2, 2
    b, t_rgb, hh, ww = 1, 33, 8, 8
    teacher = DINOv2Teacher(out_dim=out_dim, input_size=48, patch_size=16)
    video = torch.stack(
        [torch.full((b, 3, hh, ww), float(i)) for i in range(t_rgb)], dim=2
    )  # [B, 3, T, H, W]; channel/spatial-constant, value == frame index
    video_meta = {"grid_size": (f, h, w), "tokens_per_frame": h * w, "batch_size": b}

    calls = {"n": 0}

    def mock_frame_to_grid(frames: torch.Tensor) -> torch.Tensor:
        # frames: the STACKED [N, 3, H, W] batch (N = f*B), each row spatially
        # constant == its RGB index. Emit a grid tagged with that value so the
        # selected index + (f h w) order is recoverable downstream.
        calls["n"] += 1
        value = frames.reshape(frames.shape[0], -1).float().mean(dim=1)  # [N]
        grid = torch.ones(frames.shape[0], out_dim, ph, pw)
        return grid * value.view(-1, 1, 1, 1)

    # Act.
    z = teacher._encode_with_backbone(video, video_meta, mock_frame_to_grid)

    # Assert: the backbone ran ONCE (all f frames batched), not f times.
    assert calls["n"] == 1
    # Assert: shape and (f h w) ordering with the exact 1+4k RGB indices.
    assert tuple(z.shape) == (b, f * h * w, out_dim)
    expected_idx = [0, 1, 5, 9, 13, 17, 21, 25, 29]
    per_frame = h * w
    recovered = []
    for t in range(f):
        block = z[:, t * per_frame : (t + 1) * per_frame, :]
        # Every entry of this frame's block equals the selected RGB index value.
        val = block.flatten()[0].item()
        assert torch.allclose(block, torch.full_like(block, val))
        recovered.append(round(val))
    assert recovered == expected_idx


def test_select_rgb_frames_raises_when_video_too_short() -> None:
    """Selecting f latent frames from too-few RGB frames raises a clear error."""
    # Arrange: f=9 needs RGB index 29 -> T must be >= 30; give only T=10.
    teacher = DINOv2Teacher(out_dim=4, input_size=48, patch_size=16)
    video = torch.randn(1, 3, 10, 8, 8)

    # Act / Assert.
    try:
        teacher._select_rgb_frames(video, num_latent_frames=9)
    except ValueError:
        pass
    else:  # pragma: no cover - defensive
        raise AssertionError("expected ValueError when sample['video'] is too short")


def test_assemble_cameras_horizontal_tiles_to_latent_grid() -> None:
    """``_assemble_cameras``: each camera's grid lands on its half of the latent grid."""
    # Arrange: 2 pre-computed camera grids (cam0=1.0, cam1=2.0).
    teacher = DINOv2Teacher(
        out_dim=4,
        input_size=48,
        patch_size=16,
        multicam="per_camera",
        num_cameras=2,
        camera_layout="horizontal",
    )
    b, d, h, w = 2, 4, 6, 8  # latent grid; w divisible by num_cameras
    cam0 = torch.full((b, d, 4, 4), 1.0)
    cam1 = torch.full((b, d, 4, 4), 2.0)

    # Act.
    grid = teacher._assemble_cameras([cam0, cam1], h, w)

    # Assert: [B,d,h,w]; left w/2 cols carry cam0 (1.0), right w/2 carry cam1 (2.0).
    assert tuple(grid.shape) == (b, d, h, w)
    assert torch.allclose(
        grid[..., : w // 2], torch.full_like(grid[..., : w // 2], 1.0)
    )
    assert torch.allclose(
        grid[..., w // 2 :], torch.full_like(grid[..., w // 2 :], 2.0)
    )


def test_encode_with_backbone_per_camera_batches_all_frames_and_cameras() -> None:
    """per_camera end-to-end: ONE batched backbone call for all f*num_cameras inputs,
    and each camera's features land on its half of every frame's latent block."""
    # Arrange: 2-cam horizontal concat; frame i has cam0(left)=i, cam1(right)=i+100.
    out_dim, d = 4, 4
    f, h, w = 9, 4, 8
    b, t_rgb, hh, ww = 1, 33, 8, 16  # width 16 = 2 cameras * 8
    teacher = DINOv2Teacher(
        out_dim=out_dim,
        input_size=48,
        patch_size=16,
        multicam="per_camera",
        num_cameras=2,
        camera_layout="horizontal",
    )
    video = torch.zeros(b, 3, t_rgb, hh, ww)
    for i in range(t_rgb):
        video[:, :, i, :, : ww // 2] = float(i)  # cam0
        video[:, :, i, :, ww // 2 :] = float(i + 100)  # cam1
    video_meta = {"grid_size": (f, h, w)}

    calls = {"n": 0}

    def mock(
        frames: torch.Tensor,
    ) -> torch.Tensor:  # [N,3,Hc,Wc] -> [N,d,ph,pw], row-mean tag
        calls["n"] += 1
        val = frames.reshape(frames.shape[0], -1).float().mean(dim=1)
        return torch.ones(frames.shape[0], d, 3, 3) * val.view(-1, 1, 1, 1)

    # Act.
    z = teacher._encode_with_backbone(video, video_meta, mock)

    # Assert: ONE backbone call for all f*num_cameras = 18 inputs (not 18 calls).
    assert calls["n"] == 1
    assert tuple(z.shape) == (b, f * h * w, out_dim)
    # Frame 0 = RGB idx 0: cam0 (left cols) tagged 0, cam1 (right cols) tagged 100.
    per_frame = h * w
    frame0 = z[:, :per_frame, :].reshape(b, h, w, out_dim)
    assert torch.allclose(
        frame0[:, :, : w // 2, :], torch.zeros_like(frame0[:, :, : w // 2, :])
    )
    assert torch.allclose(
        frame0[:, :, w // 2 :, :], torch.full_like(frame0[:, :, w // 2 :, :], 100.0)
    )


def test_explicit_camera_source_preserves_order_and_bypasses_mosaic_split() -> None:
    """Raw uint8 cameras are consumed directly in frame-major, camera-minor order."""
    teacher = DINOv2Teacher(
        out_dim=4,
        input_size=48,
        patch_size=16,
        multicam="per_camera",
        num_cameras=3,
        camera_layout="robotwin",
        video_key="teacher_video_native",
    )
    video = torch.empty(1, 3, 3, 3, 8, 10, dtype=torch.uint8)
    values = ((0, 40, 80), (10, 50, 90), (20, 60, 100))
    for time, per_camera in enumerate(values):
        for camera, value in enumerate(per_camera):
            video[:, camera, :, time].fill_(value)
    before = video.clone()
    calls = []

    def mock(frames: torch.Tensor) -> torch.Tensor:
        calls.append(frames.detach().clone())
        tag = frames.flatten(1).mean(dim=1)
        return torch.ones(frames.shape[0], 4, 3, 3) * tag.view(-1, 1, 1, 1)

    z = teacher._encode_with_backbone(
        video,
        {"grid_size": (3, 6, 8)},
        mock,
    )

    assert len(calls) == 1
    assert tuple(calls[0].shape) == (9, 3, 8, 10)
    expected = torch.tensor(values, dtype=torch.float32).mul(2.0 / 255.0).sub(1.0)
    assert torch.allclose(calls[0].flatten(1).mean(dim=1), expected.flatten())
    assert tuple(z.shape) == (1, 3 * 6 * 8, 4)
    assert torch.equal(video, before)
    assert teacher.preprocess_signature_fields() == {
        "video_key": "teacher_video_native",
        "video_source_contract": "explicit_camera_latent_rgb_uint8_v1",
    }


def test_explicit_camera_source_fails_closed_on_dtype_shape_and_missing_key() -> None:
    teacher = DINOv2Teacher(
        out_dim=4,
        input_size=48,
        patch_size=16,
        multicam="per_camera",
        num_cameras=3,
        camera_layout="robotwin",
        video_key="teacher_video_native",
    )
    with pytest.raises(TypeError, match="uint8"):
        teacher._explicit_camera_video(torch.zeros(1, 3, 3, 3, 8, 10), 3)
    with pytest.raises(ValueError, match="camera/channel mismatch"):
        teacher._explicit_camera_video(
            torch.zeros(1, 2, 3, 3, 8, 10, dtype=torch.uint8),
            3,
        )
    with pytest.raises(KeyError, match="teacher_video_native"):
        teacher._encode({"video": torch.zeros(1)}, {"grid_size": (3, 6, 8)})


def test_robotwin_split_and_assembly_preserve_three_camera_regions() -> None:
    """RoboTwin top/left-wrist/right-wrist crops map back to the same token regions."""
    # Arrange: top occupies 2/3 height; the two wrist cameras split the bottom third.
    teacher = DINOv2Teacher(
        out_dim=4,
        input_size=48,
        patch_size=16,
        multicam="per_camera",
        num_cameras=3,
        camera_layout="robotwin",
    )
    frame = torch.empty(2, 3, 12, 10)
    frame[..., :8, :] = 1.0
    frame[..., 8:, :5] = 2.0
    frame[..., 8:, 5:] = 3.0

    # Act: split the pixels, then assemble mock feature grids onto a 24x20 token grid.
    crops = teacher._split_cameras(frame)
    grids = [torch.full((2, 4, 3, 3), float(i)) for i in (1, 2, 3)]
    assembled = teacher._assemble_cameras(grids, h=24, w=20)

    # Assert: crop order and feature placement match RobotVideoDataset's camera order.
    assert [tuple(crop.shape[-2:]) for crop in crops] == [(8, 10), (4, 5), (4, 5)]
    assert all(torch.all(crop == value) for crop, value in zip(crops, (1.0, 2.0, 3.0)))
    assert tuple(assembled.shape) == (2, 4, 24, 20)
    assert torch.allclose(
        assembled[..., :16, :], torch.ones_like(assembled[..., :16, :])
    )
    assert torch.allclose(
        assembled[..., 16:, :10], torch.full_like(assembled[..., 16:, :10], 2.0)
    )
    assert torch.allclose(
        assembled[..., 16:, 10:], torch.full_like(assembled[..., 16:, 10:], 3.0)
    )


def test_robotwin_layout_rejects_wrong_camera_count_or_grid_shape() -> None:
    """RoboTwin layout fails closed for a non-three-camera config or incompatible grid."""
    # Arrange / Act / Assert: construction requires exactly three cameras.
    try:
        DINOv2Teacher(
            out_dim=4,
            input_size=48,
            patch_size=16,
            multicam="per_camera",
            num_cameras=2,
            camera_layout="robotwin",
        )
    except ValueError as exc:
        assert "num_cameras=3" in str(exc)
    else:  # pragma: no cover - defensive
        raise AssertionError("expected robotwin layout to reject num_cameras != 3")

    teacher = DINOv2Teacher(
        out_dim=4,
        input_size=48,
        patch_size=16,
        multicam="per_camera",
        num_cameras=3,
        camera_layout="robotwin",
    )
    grids = [torch.ones(1, 4, 3, 3) for _ in range(3)]
    try:
        teacher._assemble_cameras(grids, h=23, w=20)
    except ValueError as exc:
        assert "latent grid" in str(exc)
    else:  # pragma: no cover - defensive
        raise AssertionError("expected robotwin layout to reject an incompatible grid")


def test_per_camera_requires_multiple_cameras() -> None:
    """``per_camera`` with ``num_cameras < 2`` is rejected at construction."""
    try:
        DINOv2Teacher(
            out_dim=4,
            input_size=48,
            patch_size=16,
            multicam="per_camera",
            num_cameras=1,
        )
    except ValueError:
        pass
    else:  # pragma: no cover - defensive
        raise AssertionError("expected ValueError for per_camera with num_cameras < 2")
