# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""CPU-only unit tests for the VGGT-Omega teacher's feature extraction.

The VGGT path overrides DINOv2's single-frame backbone contract with a multi-view
*aggregator* pass (:meth:`VGGTOmegaTeacher._aggregator_grids` /
:meth:`_frame_patch_grid`); ``test_teacher_alignment.py`` only exercises the inherited
DINOv2 geometry with a mock backbone, so the override gets its own tests here.

These tests drive the override with a *mock* aggregator (no ``vggt_omega`` package,
no weights, no GPU) so the omega-specific logic is pinned:

* the deepest **non-None cached** layer is selected (omega caches only a few
  layers — ``cached_layer_indices`` — the rest are ``None``);
* the ``patch_token_start`` prefix (camera + register tokens) is dropped;
* the REPA target is **LayerNorm-normalized over the feature dim** — the fix for
  the bug where the raw PRE-norm residual stream was aligned to. Omega caches
  pre-norm tokens and every omega head LayerNorms them (as do the HF DINOv2 /
  SigLIP teachers via ``last_hidden_state``); the teacher must match.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from vr4wam.research.injection.teachers.vggt import VGGTOmegaTeacher


def _make_teacher(embed_dim: int = 3, input_size: int = 8, patch_size: int = 2, **kw):
    """A ``VGGTOmegaTeacher`` with the backbone stubbed out (no ``load()``, CPU, fp32).

    ``compute_dtype='float32'`` keeps the math exact for ``allclose``; the
    constructor never imports ``vggt_omega`` (that is lazy, inside ``load()``).
    """
    return VGGTOmegaTeacher(
        out_dim=2 * embed_dim,
        embed_dim=embed_dim,
        input_size=input_size,
        patch_size=patch_size,
        compute_dtype="float32",
        **kw,
    )


@pytest.mark.parametrize("chunk_size", [-1, True, 1.5, "1"])
def test_temporal_camera_chunk_size_requires_non_negative_integer(chunk_size):
    with pytest.raises((TypeError, ValueError), match="temporal_camera_chunk_size"):
        _make_teacher(temporal_camera_chunk_size=chunk_size)


class _MockAggregator:
    """Stub of ``backbone.aggregator(images) -> (cached_list, patch_start)``.

    Mirrors VGGT-Omega: returns a length-``depth`` list that is non-None ONLY at
    ``cached`` indices; each non-None entry is
    ``[B, S, patch_start + num_patches, 2*embed_dim]`` and is stored on the mock so
    a test can build the exact expected feature. Distinct per-layer random content
    (with a large scale + DC offset) makes both the layer choice and a missing
    LayerNorm detectable.
    """

    def __init__(self, two_c, patch_start, num_patches, depth=4, cached=(0, 2)):
        self.two_c = two_c
        self.patch_start = patch_start
        self.num_patches = num_patches
        self.depth = depth
        self.cached = set(cached)
        self.deepest = max(self.cached)
        self.tensors: dict[int, torch.Tensor] = {}
        self.call_count = 0
        self.last_images_shape = None

    def aggregator(self, images):
        self.call_count += 1
        self.last_images_shape = tuple(images.shape)
        b, s = images.shape[0], images.shape[1]
        n_tok = self.patch_start + self.num_patches
        out = []
        for i in range(self.depth):
            if i not in self.cached:
                out.append(None)
                continue
            torch.manual_seed(1000 + i)  # deterministic + distinct per cached layer
            t = torch.randn(b, s, n_tok, self.two_c) * (10.0 + i) + 5.0 * i
            self.tensors[i] = t
            out.append(t)
        return out, self.patch_start


def test_aggregator_grids_selects_deepest_cached_drops_prefix_and_layernorms():
    """Deepest non-None layer, prefix dropped, feature-dim LayerNorm, (ph,pw) order."""
    embed_dim, patch_start, ph = 3, 5, 4  # input 8 / patch 2 = 4 -> 16 patches
    two_c, num_patches = 2 * embed_dim, ph * ph
    teacher = _make_teacher(
        embed_dim=embed_dim,
        feature_layers=(2,),
        available_feature_layers=(0, 2),
    )
    mock = _MockAggregator(two_c, patch_start, num_patches, depth=4, cached=(0, 2))
    teacher.backbone = mock  # bypass load(): the package/weights are never touched

    b, s = 2, 2
    grids = teacher._aggregator_grids(torch.zeros(b, s, 3, 8, 8))

    # Shape: [B, S, 2*embed_dim, ph, pw].
    assert grids.shape == (b, s, two_c, ph, ph)

    # Exact value: LayerNorm(deepest_cached[:, :, patch_start:]) in (ph pw) order.
    # If selection used the decoy layer 0, or skipped the LayerNorm, this fails.
    deep = mock.tensors[mock.deepest]
    expected = F.layer_norm(deep[:, :, patch_start:, :].float(), (two_c,))
    got = rearrange(grids, "b s d ph pw -> b s (ph pw) d")
    assert torch.allclose(got, expected, atol=1e-5)

    # Normalization property (the regression guard): per-token mean ~ 0, var ~ 1.
    assert got.mean(dim=-1).abs().max() < 1e-4
    assert (got.var(dim=-1, unbiased=False) - 1.0).abs().max() < 1e-2


def test_feature_stream_both_is_exact_noop():
    teacher = _make_teacher(feature_stream="both")
    features = torch.randn(2, 6, 3, 4)

    selected = teacher._select_feature_stream(features, dim=1)

    assert selected is features


@pytest.mark.parametrize("feature_stream", ["frame", "global"])
def test_feature_stream_selects_one_half_at_fixed_width(feature_stream):
    embed_dim = 3
    teacher = _make_teacher(embed_dim=embed_dim, feature_stream=feature_stream)
    raw = torch.tensor(
        [[[[1.0]], [[2.0]], [[4.0]], [[10.0]], [[14.0]], [[22.0]]]]
    )

    selected = teacher._select_feature_stream(raw, dim=1)

    assert selected.shape == raw.shape
    assert selected.dtype is torch.float16
    active = raw[:, :embed_dim] if feature_stream == "frame" else raw[:, embed_dim:]
    active = F.layer_norm(active.movedim(1, -1), (embed_dim,)).movedim(-1, 1)
    if feature_stream == "frame":
        assert torch.allclose(selected[:, :embed_dim].float(), active, atol=1e-3)
        assert torch.count_nonzero(selected[:, embed_dim:]) == 0
    else:
        assert torch.count_nonzero(selected[:, :embed_dim]) == 0
        assert torch.allclose(selected[:, embed_dim:].float(), active, atol=1e-3)


def test_feature_stream_rejects_unknown_value():
    with pytest.raises(ValueError, match="feature_stream"):
        _make_teacher(feature_stream="local")


@pytest.mark.parametrize("feature_stream", ["frame", "global"])
def test_feature_stream_direction_does_not_depend_on_discarded_half(feature_stream):
    embed_dim = 4
    teacher = _make_teacher(embed_dim=embed_dim, feature_stream=feature_stream)
    kept = torch.tensor([1.0, 2.0, 4.0, 8.0])
    discarded_a = torch.tensor([-3.0, 5.0, 9.0, 20.0])
    discarded_b = torch.tensor([100.0, -50.0, 7.0, 2.0])
    if feature_stream == "frame":
        raw_a = torch.cat([kept, discarded_a])
        raw_b = torch.cat([kept, discarded_b])
    else:
        raw_a = torch.cat([discarded_a, kept])
        raw_b = torch.cat([discarded_b, kept])
    post_joint_ln_a = F.layer_norm(raw_a, (2 * embed_dim,)).view(1, -1)
    post_joint_ln_b = F.layer_norm(raw_b, (2 * embed_dim,)).view(1, -1)

    selected_a = teacher._select_feature_stream(post_joint_ln_a, dim=1)
    selected_b = teacher._select_feature_stream(post_joint_ln_b, dim=1)

    assert torch.allclose(
        F.normalize(selected_a, dim=1),
        F.normalize(selected_b, dim=1),
        atol=1e-3,
    )


def test_configure_aggregator_cached_layers_enables_arbitrary_depths():
    teacher = _make_teacher(
        feature_layers=(10,),
        available_feature_layers=(8, 10, 12, 14),
    )

    class Aggregator:
        depth = 24
        cached_layer_indices = {4, 11, 17, 23}

    aggregator = Aggregator()
    teacher._configure_aggregator_cached_layers(aggregator)

    assert aggregator.cached_layer_indices == {8, 10, 12, 14}


class _CountingAggregator(nn.Module):
    """Deterministic Omega-shaped loop used to pin early-exit semantics."""

    def __init__(self, embed_dim: int, num_patches: int, depth: int = 4):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_patches = num_patches
        self.depth = depth
        self.cached_layer_indices = {1, 3}
        self.executed: list[int] = []

    def forward(self, images):
        b, s = images.shape[:2]
        tokens = torch.arange(
            self.num_patches * self.embed_dim, dtype=images.dtype
        ).reshape(1, 1, self.num_patches, self.embed_dim)
        tokens = tokens.expand(b, s, -1, -1).clone()
        outputs = []
        for block_idx in range(self.depth):
            self.executed.append(block_idx)
            frame_tokens = tokens + float(block_idx + 1)
            tokens = frame_tokens * float(block_idx + 2)
            if block_idx in self.cached_layer_indices:
                outputs.append(torch.cat([frame_tokens, tokens], dim=-1))
            else:
                outputs.append(None)
        return outputs, 0


def test_aggregator_early_exit_is_exact_and_restores_full_depth():
    embed_dim, ph = 3, 4
    teacher = _make_teacher(
        embed_dim=embed_dim,
        feature_layers=(1,),
        available_feature_layers=(1, 3),
        early_exit_after_last_feature=False,
    )
    aggregator = _CountingAggregator(embed_dim, ph * ph)
    teacher.backbone = nn.Module()
    teacher.backbone.aggregator = aggregator
    images = torch.zeros(2, 2, 3, 8, 8)

    full = teacher._aggregator_grids(images)
    assert aggregator.executed == [0, 1, 2, 3]

    aggregator.executed.clear()
    teacher.early_exit_after_last_feature = True
    early = teacher._aggregator_grids(images)

    assert aggregator.executed == [0, 1]
    assert aggregator.depth == 4
    assert torch.equal(early, full)


def test_per_frame_sparse_future_targets_are_exact_and_skip_current_call():
    """Per-frame VGGT skips current compute and restores a full-layout target."""
    teacher = _make_teacher(temporal_mode="per_frame")
    teacher.backbone = object()
    calls: list[float] = []

    def tagged_frame_grid(frame, h, w):
        tag = float(frame.flatten()[0])
        calls.append(tag)
        return torch.full(
            (frame.shape[0], teacher.out_dim, h, w),
            tag,
            dtype=frame.dtype,
        )

    teacher._frame_patch_grid = tagged_frame_grid
    video = torch.stack(
        [torch.full((1, 3, 8, 8), float(index)) for index in range(9)],
        dim=2,
    )
    sample = {"video": video}
    video_meta = {"grid_size": (3, 2, 2), "batch_size": 1}

    full = teacher._encode(sample, video_meta)
    assert calls == [0.0, 1.0, 5.0]

    calls.clear()
    sparse = teacher._encode(
        sample,
        {
            **video_meta,
            "_teacher_latent_frame_indices": (1, 2),
        },
    )

    assert teacher.supports_latent_frame_subset()
    assert calls == [1.0, 5.0]
    assert torch.count_nonzero(sparse[:, :4]) == 0
    assert torch.equal(sparse[:, 4:], full[:, 4:])


def test_per_frame_block_last_uses_last_rgb_frame_of_each_wan_block():
    teacher = _make_teacher(
        temporal_mode="per_frame",
        frame_target_mode="block_last",
    )
    teacher.backbone = object()
    calls: list[float] = []

    def tagged_frame_grid(frame, h, w):
        tag = float(frame.flatten()[0])
        calls.append(tag)
        return torch.full(
            (frame.shape[0], teacher.out_dim, h, w),
            tag,
            dtype=frame.dtype,
        )

    teacher._frame_patch_grid = tagged_frame_grid
    video = torch.stack(
        [torch.full((1, 3, 8, 8), float(index)) for index in range(9)],
        dim=2,
    )
    video_meta = {"grid_size": (3, 2, 2), "batch_size": 1}

    full = teacher._encode({"video": video}, video_meta)
    assert calls == [0.0, 4.0, 8.0]
    assert teacher.target_rgb_groups(3) == [[0], [4], [8]]

    calls.clear()
    sparse = teacher._encode(
        {"video": video},
        {**video_meta, "_teacher_latent_frame_indices": (1, 2)},
    )
    assert calls == [4.0, 8.0]
    assert torch.count_nonzero(sparse[:, :4]) == 0
    assert torch.equal(sparse[:, 4:], full[:, 4:])


def test_vggt_frame_target_override_fails_closed_outside_supported_mode():
    teacher = _make_teacher(
        temporal_mode="per_frame",
        frame_target_mode="block_mean",
    )
    assert teacher.frame_target_mode == "block_mean"
    with pytest.raises(ValueError, match="must be one of"):
        _make_teacher(temporal_mode="per_frame", frame_target_mode="median")
    with pytest.raises(ValueError, match="only defined for.*per_frame"):
        _make_teacher(temporal_mode="whole_window", frame_target_mode="block_last")


def test_per_clip_vggt_rejects_sparse_frame_contract():
    """Temporally joint VGGT must reject a sparse-frame request."""
    teacher = _make_teacher(temporal_mode="per_clip")

    assert not teacher.supports_latent_frame_subset()

    with pytest.raises(ValueError, match="per_clip features are temporally entangled"):
        teacher._encode(
            {"video": torch.zeros(1, 3, 9, 8, 8)},
            {
                "grid_size": (3, 2, 2),
                "batch_size": 1,
                "_teacher_latent_frame_indices": (1, 2),
            },
        )


def test_frame_patch_grid_per_camera_assembles_views_onto_latent_grid():
    """per_camera: split concat -> S views in ONE pass -> tile onto latent slices."""
    embed_dim, patch_start, ph = 3, 5, 4
    two_c, num_patches = 2 * embed_dim, ph * ph
    teacher = _make_teacher(
        embed_dim=embed_dim,
        multicam="per_camera",
        num_cameras=2,
        camera_layout="horizontal",
        feature_layers=(1,),
        available_feature_layers=(0, 1),
    )
    teacher.backbone = _MockAggregator(
        two_c, patch_start, num_patches, depth=2, cached=(0, 1)
    )

    b, h, w = 2, 4, 8  # 2 cams horizontal -> each owns w/2 = 4 latent cols
    frame = torch.rand(b, 3, 8, 16)  # concat of two 8x8 cameras along width
    grid = teacher._frame_patch_grid(frame, h, w)

    assert grid.shape == (b, two_c, h, w)
    assert torch.isfinite(grid).all()


def test_vggt_letterbox_uses_internal_imagenet_normalization_zero_point():
    """VGGT receives ImageNet-mean borders because it normalizes inside Omega."""
    teacher = _make_teacher(
        resize_mode="letterbox",
        input_range="zero_one",
    )
    frame = torch.ones(1, 3, 4, 8)

    proc = teacher._preprocess_frame(frame)

    expected_fill = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    assert torch.allclose(
        teacher.letterbox_value,
        expected_fill,
        atol=0,
        rtol=0,
    )
    assert torch.equal(proc[..., 2:6, :], frame)
    assert torch.allclose(
        proc[..., :2, :],
        expected_fill.expand(1, -1, 2, 8),
        atol=0,
        rtol=0,
    )


def test_vggt_native_balanced_uses_the_official_rectangular_token_budget():
    """A 5:4 view uses 29x36 Omega patches instead of a stretched 32x32 grid."""
    embed_dim, patch_start = 3, 5
    ph, pw = 29, 36
    teacher = _make_teacher(
        embed_dim=embed_dim,
        input_size=512,
        patch_size=16,
        resize_mode="native_balanced",
        input_range="zero_one",
        feature_layers=(1,),
        available_feature_layers=(0, 1),
    )
    mock = _MockAggregator(
        2 * embed_dim,
        patch_start,
        ph * pw,
        depth=2,
        cached=(0, 1),
    )
    teacher.backbone = mock
    proc = teacher._preprocess_frame(torch.rand(1, 3, 256, 320)).unsqueeze(1)

    grids = teacher._aggregator_grids(proc)

    assert tuple(proc.shape) == (1, 1, 3, 464, 576)
    assert mock.last_images_shape == (1, 1, 3, 464, 576)
    assert tuple(grids.shape) == (1, 1, 2 * embed_dim, ph, pw)


def test_frame_layer_bank_robotwin_preserves_top_and_wrist_layout():
    """RoboTwin views occupy the same top/left-wrist/right-wrist token regions as RGB."""
    teacher = _make_teacher(
        multicam="per_camera",
        num_cameras=3,
        camera_layout="robotwin",
        feature_layers=(1,),
        available_feature_layers=(1,),
    )
    teacher.backbone = object()  # bypass lazy package/weight loading

    def constant_view_bank(proc_images, layers):
        b, views = proc_images.shape[:2]
        assert views == 3
        grids = torch.stack(
            [
                torch.full((b, teacher.out_dim, 2, 2), float(view + 1))
                for view in range(views)
            ],
            dim=1,
        )
        return {int(layer): grids for layer in layers}

    teacher._aggregator_layer_grids = constant_view_bank
    grid = teacher._frame_layer_bank(torch.zeros(2, 3, 12, 8), h=6, w=8, layers=(1,))[1]

    assert grid.shape == (2, teacher.out_dim, 6, 8)
    assert torch.equal(grid[:, :, :4], torch.ones_like(grid[:, :, :4]))
    assert torch.equal(grid[:, :, 4:, :4], torch.full_like(grid[:, :, 4:, :4], 2))
    assert torch.equal(grid[:, :, 4:, 4:], torch.full_like(grid[:, :, 4:, 4:], 3))


def test_frame_layer_bank_accepts_explicit_robotwin_camera_views():
    """Native camera tensors enter Omega as three views without a mosaic split."""
    teacher = _make_teacher(
        multicam="per_camera",
        num_cameras=3,
        camera_layout="robotwin",
        feature_layers=(1,),
        available_feature_layers=(1,),
        video_key="teacher_video_native",
    )
    teacher.backbone = object()
    seen = []

    def tagged_view_bank(proc_images, layers):
        seen.append(proc_images.detach().clone())
        b, views = proc_images.shape[:2]
        grids = torch.stack(
            [
                torch.full((b, teacher.out_dim, 2, 2), float(view + 1))
                for view in range(views)
            ],
            dim=1,
        )
        return {int(layer): grids for layer in layers}

    teacher._aggregator_layer_grids = tagged_view_bank
    frame = torch.stack(
        [
            torch.full((2, 3, 8, 10), -1.0),
            torch.full((2, 3, 8, 10), 0.0),
            torch.full((2, 3, 8, 10), 1.0),
        ],
        dim=1,
    )

    grid = teacher._frame_layer_bank(frame, h=6, w=8, layers=(1,))[1]

    assert len(seen) == 1
    assert tuple(seen[0].shape) == (2, 3, 3, 8, 8)
    assert torch.allclose(seen[0][:, 0], torch.zeros_like(seen[0][:, 0]))
    assert torch.allclose(seen[0][:, 1], torch.full_like(seen[0][:, 1], 0.5))
    assert torch.allclose(seen[0][:, 2], torch.ones_like(seen[0][:, 2]))
    assert torch.equal(grid[:, :, :4], torch.ones_like(grid[:, :, :4]))
    assert torch.equal(grid[:, :, 4:, :4], torch.full_like(grid[:, :, 4:, :4], 2))
    assert torch.equal(grid[:, :, 4:, 4:], torch.full_like(grid[:, :, 4:, 4:], 3))


def test_encode_explicit_vggt_source_selects_requested_future_frames():
    """The native payload is already latent-aligned and sparse future compute stays exact."""
    teacher = _make_teacher(
        multicam="per_camera",
        num_cameras=3,
        camera_layout="robotwin",
        feature_layers=(1,),
        available_feature_layers=(1,),
        temporal_mode="per_frame",
        video_key="teacher_video_native",
    )
    teacher.backbone = object()
    calls = []

    def tagged_grid(frame, h, w):
        calls.append(frame.detach().clone())
        tag = frame[:, 0].flatten(1).mean(dim=1)
        return torch.ones(frame.shape[0], teacher.out_dim, h, w) * tag.view(-1, 1, 1, 1)

    teacher._frame_patch_grid = tagged_grid
    video = torch.empty(1, 3, 3, 3, 8, 10, dtype=torch.uint8)
    for time, value in enumerate((0, 127, 255)):
        video[:, :, :, time].fill_(value)

    z = teacher._encode(
        {"teacher_video_native": video},
        {
            "grid_size": (3, 2, 2),
            "_teacher_latent_frame_indices": (1, 2),
        },
    )

    assert len(calls) == 2
    assert torch.allclose(
        calls[0],
        torch.full_like(calls[0], 127.0 * 2.0 / 255.0 - 1.0),
    )
    assert torch.equal(calls[1], torch.ones_like(calls[1]))
    assert torch.count_nonzero(z[:, :4]) == 0
    assert tuple(z.shape) == (1, 12, teacher.out_dim)


def test_native_target_cache_mode_falls_back_online_without_training_index(tmp_path):
    """Validation RGB remains usable when only the train dataset is cache-wrapped."""
    teacher = VGGTOmegaTeacher(
        model_id="unused.pt",
        out_dim=4,
        embed_dim=2,
        input_size=8,
        patch_size=2,
        compute_dtype="bfloat16",
        feature_layers=(1,),
        available_feature_layers=(1,),
        multicam="per_camera",
        num_cameras=3,
        camera_layout="robotwin",
        video_key="teacher_video_native",
        cache_mode="read",
        cache_dir=str(tmp_path),
    )
    teacher.backbone = object()
    calls = []

    def tagged_grid(frame, h, w):
        calls.append(frame.detach().clone())
        return torch.ones(frame.shape[0], teacher.out_dim, h, w, dtype=torch.bfloat16)

    teacher._frame_patch_grid = tagged_grid
    video = torch.zeros(1, 3, 3, 3, 8, 10, dtype=torch.uint8)

    encoded = teacher._encode(
        {"teacher_video_native": video},
        {
            "grid_size": (3, 2, 2),
            "_teacher_latent_frame_indices": (1, 2),
        },
    )

    assert len(calls) == 2
    assert tuple(encoded.shape) == (1, 12, teacher.out_dim)


def test_encode_whole_mode_returns_fhw_tokens():
    """End-to-end _encode (whole): [B,3,T,H,W] -> [B, f*h*w, out_dim], all finite."""
    embed_dim, patch_start, ph = 3, 5, 4
    two_c, num_patches = 2 * embed_dim, ph * ph
    teacher = _make_teacher(
        embed_dim=embed_dim,
        multicam="whole",
        feature_layers=(1,),
        available_feature_layers=(0, 1),
    )
    teacher.backbone = _MockAggregator(
        two_c, patch_start, num_patches, depth=2, cached=(0, 1)
    )

    b, f, h, w = 2, 2, 4, 4
    t = 1 + 4 * (f - 1)  # the released 1+4k RGB supply for f latent frames
    video = torch.rand(b, 3, t, 8, 8)
    z = teacher._encode({"video": video}, {"grid_size": (f, h, w)})

    assert z.shape == (b, f * h * w, two_c)
    assert torch.isfinite(z).all()


def test_encode_per_clip_runs_one_joint_time_camera_aggregator_pass():
    """per_clip makes one joint call and restores exact time/camera/spatial order."""
    embed_dim, ph = 3, 4
    two_c = 2 * embed_dim
    teacher = _make_teacher(
        embed_dim=embed_dim,
        multicam="per_camera",
        num_cameras=2,
        camera_layout="horizontal",
        feature_layers=(1,),
        available_feature_layers=(0, 1),
        temporal_mode="per_clip",
    )
    teacher.backbone = object()  # bypass lazy package/weight loading
    calls = []

    def indexed_view_bank(proc_images, layers):
        b, views = proc_images.shape[:2]
        calls.append(tuple(proc_images.shape))
        spatial = torch.arange(ph * ph, dtype=torch.float32).reshape(1, 1, ph, ph)
        channels = torch.arange(two_c, dtype=torch.float32).reshape(1, two_c, 1, 1)
        grids = torch.stack(
            [
                spatial.expand(b, 1, ph, ph)
                + channels.expand(b, two_c, ph, ph) / 100.0
                + float(view_idx * 100)
                for view_idx in range(views)
            ],
            dim=1,
        )
        return {int(layer): grids for layer in layers}

    teacher._aggregator_layer_grids = indexed_view_bank

    b, f, h, w = 2, 3, 4, 8
    t = 1 + 4 * (f - 1)
    video = torch.rand(b, 3, t, 8, 16)
    z = teacher._encode({"video": video}, {"grid_size": (f, h, w)})

    assert z.shape == (b, f * h * w, two_c)
    assert torch.isfinite(z).all()
    assert calls == [(b, f * 2, 3, 8, 8)]

    expected_frames = []
    for time_idx in range(f):
        left_view = 2 * time_idx
        right_view = left_view + 1
        left = (
            torch.arange(ph * ph, dtype=torch.float32).reshape(ph, ph, 1)
            + torch.arange(two_c, dtype=torch.float32).reshape(1, 1, two_c) / 100.0
            + float(left_view * 100)
        )
        right = (
            torch.arange(ph * ph, dtype=torch.float32).reshape(ph, ph, 1)
            + torch.arange(two_c, dtype=torch.float32).reshape(1, 1, two_c) / 100.0
            + float(right_view * 100)
        )
        expected_frames.append(torch.cat([left, right], dim=1).reshape(h * w, two_c))
    expected = torch.cat(expected_frames, dim=0).unsqueeze(0).expand(b, -1, -1)
    assert torch.equal(z, expected)


def test_per_clip_rejects_per_frame_layer_cache(tmp_path):
    """A temporally joint target must never read the non-equivalent frame cache."""
    with pytest.raises(ValueError, match="online-only"):
        _make_teacher(
            feature_layers=(1,),
            available_feature_layers=(1,),
            temporal_mode="per_clip",
            multicam="per_camera",
            num_cameras=2,
            cache_mode="read",
            cache_dir=str(tmp_path),
        )


def _temporal_mosaic() -> torch.Tensor:
    frames = []
    for index in range(9):
        left = torch.full((1, 3, 8, 8), 2.0 * (index / 16.0) - 1.0)
        right = torch.full(
            (1, 3, 8, 8), 2.0 * (0.5 + index / 16.0) - 1.0
        )
        frames.append(torch.cat([left, right], dim=-1))
    return torch.stack(frames, dim=2)


@pytest.mark.parametrize(
    ("mode", "view_counts"),
    [
        ("whole_window", [9]),
        ("vae_block", [1, 4, 4]),
        ("causal_prefix_block", [1, 5, 9]),
    ],
)
def test_temporal_modes_keep_cameras_independent(mode, view_counts):
    teacher = _make_teacher(
        multicam="per_camera",
        num_cameras=2,
        camera_layout="horizontal",
        feature_layers=(1,),
        available_feature_layers=(1,),
        temporal_mode=mode,
    )
    teacher.backbone = object()
    calls = []

    def tagged_views(proc_images, layers):
        calls.append(tuple(proc_images.shape))
        tags = proc_images.mean(dim=(2, 3, 4))
        grids = tags[:, :, None, None, None].expand(
            -1, -1, teacher.out_dim, 2, 2
        )
        return {int(layer): grids for layer in layers}

    teacher._aggregator_layer_grids = tagged_views
    z = teacher._encode(
        {"video": _temporal_mosaic()},
        {"grid_size": (3, 2, 4)},
    )

    assert tuple(z.shape) == (1, 3 * 2 * 4, teacher.out_dim)
    assert [shape[1] for shape in calls] == view_counts
    assert all(shape[0] == 2 for shape in calls)

    if mode != "whole_window":
        grid = rearrange(z, "b (f h w) d -> b f h w d", f=3, h=2, w=4)
        expected_left = torch.tensor([0.0, 2.5 / 16.0, 6.5 / 16.0])
        expected_right = expected_left + 0.5
        assert torch.allclose(grid[0, :, :, :2, 0].mean(dim=(1, 2)), expected_left)
        assert torch.allclose(
            grid[0, :, :, 2:, 0].mean(dim=(1, 2)), expected_right
        )


@pytest.mark.parametrize(
    ("readout", "expected_left"),
    [
        ("interpolate", [1.0 / 16.0, 4.0 / 16.0, 7.0 / 16.0]),
        ("block_mean", [0.0, 2.5 / 16.0, 6.5 / 16.0]),
        ("block_first", [0.0, 1.0 / 16.0, 5.0 / 16.0]),
    ],
)
def test_whole_window_readout_changes_only_nine_to_three_reduction(
    readout, expected_left
):
    """All readouts reuse one independent nine-view Omega pass per camera."""
    teacher = _make_teacher(
        multicam="per_camera",
        num_cameras=2,
        camera_layout="horizontal",
        feature_layers=(1,),
        available_feature_layers=(1,),
        temporal_mode="whole_window",
        temporal_readout=readout,
    )
    teacher.backbone = object()
    calls = []

    def tagged_views(proc_images, layers):
        calls.append(tuple(proc_images.shape))
        tags = proc_images.mean(dim=(2, 3, 4))
        grids = tags[:, :, None, None, None].expand(
            -1, -1, teacher.out_dim, 2, 2
        )
        return {int(layer): grids for layer in layers}

    teacher._aggregator_layer_grids = tagged_views
    z = teacher._encode(
        {"video": _temporal_mosaic()},
        {"grid_size": (3, 2, 4)},
    )

    grid = rearrange(z, "b (f h w) d -> b f h w d", f=3, h=2, w=4)
    got_left = grid[0, :, :, :2, 0].mean(dim=(1, 2))
    got_right = grid[0, :, :, 2:, 0].mean(dim=(1, 2))
    expected_left_tensor = torch.tensor(expected_left)

    assert calls == [(2, 9, 3, 8, 8)]
    assert torch.allclose(got_left, expected_left_tensor)
    assert torch.allclose(got_right, expected_left_tensor + 0.5)


def test_whole_window_explicit_robotwin_cameras_match_equivalent_mosaic():
    """Native three-camera timelines preserve the established temporal recipe."""
    common = {
        "multicam": "per_camera",
        "num_cameras": 3,
        "camera_layout": "robotwin",
        "feature_layers": (1,),
        "available_feature_layers": (1,),
        "temporal_mode": "whole_window",
        "temporal_readout": "interpolate",
    }
    native_teacher = _make_teacher(
        **common,
        video_key="teacher_video_native",
    )
    mosaic_teacher = _make_teacher(**common)
    native_teacher.backbone = mosaic_teacher.backbone = object()

    def tagged_views(proc_images, layers):
        tags = proc_images.mean(dim=(2, 3, 4))
        grids = tags[:, :, None, None, None].expand(
            -1, -1, native_teacher.out_dim, 2, 2
        )
        return {int(layer): grids for layer in layers}

    native_teacher._aggregator_layer_grids = tagged_views
    mosaic_teacher._aggregator_layer_grids = tagged_views
    native = torch.empty(1, 3, 3, 9, 8, 8, dtype=torch.uint8)
    mosaic_frames = []
    for time in range(9):
        values = [255 if (time + camera) % 2 else 0 for camera in range(3)]
        for camera, value in enumerate(values):
            native[:, camera, :, time].fill_(value)
        top = torch.full((1, 3, 8, 16), 1.0 if values[0] else -1.0)
        bottom_left = torch.full((1, 3, 4, 8), 1.0 if values[1] else -1.0)
        bottom_right = torch.full((1, 3, 4, 8), 1.0 if values[2] else -1.0)
        mosaic_frames.append(
            torch.cat([top, torch.cat([bottom_left, bottom_right], dim=-1)], dim=-2)
        )
    mosaic = torch.stack(mosaic_frames, dim=2)
    meta = {"grid_size": (3, 3, 6)}

    native_z = native_teacher._encode({"teacher_video_native": native}, meta)
    mosaic_z = mosaic_teacher._encode({"video": mosaic}, meta)

    assert tuple(native_z.shape) == (1, 3 * 3 * 6, native_teacher.out_dim)
    assert torch.equal(native_z, mosaic_z)


def test_whole_window_camera_chunking_is_exact_and_preserves_call_order():
    """Sequential cameras preserve the independent batched-camera function."""
    common = {
        "multicam": "per_camera",
        "num_cameras": 3,
        "camera_layout": "robotwin",
        "feature_layers": (1,),
        "available_feature_layers": (1,),
        "temporal_mode": "whole_window",
        "temporal_readout": "interpolate",
        "video_key": "teacher_video_native",
    }
    batched = _make_teacher(**common)
    sequential = _make_teacher(**common, temporal_camera_chunk_size=1)
    batched.backbone = sequential.backbone = object()
    batched_calls = []
    sequential_calls = []

    def deterministic_views(proc_images, layers, calls):
        calls.append(tuple(proc_images.shape))
        tags = proc_images.mean(dim=(2, 3, 4))
        grids = tags[:, :, None, None, None].expand(
            -1, -1, batched.out_dim, 2, 2
        )
        return {int(layer): grids for layer in layers}

    batched._aggregator_layer_grids = lambda images, layers: deterministic_views(
        images, layers, batched_calls
    )
    sequential._aggregator_layer_grids = lambda images, layers: deterministic_views(
        images, layers, sequential_calls
    )
    generator = torch.Generator().manual_seed(42)
    native = torch.randint(
        0,
        256,
        (2, 3, 3, 9, 8, 8),
        dtype=torch.uint8,
        generator=generator,
    )
    meta = {"grid_size": (3, 3, 6)}

    batched_z = batched._encode({"teacher_video_native": native}, meta)
    sequential_z = sequential._encode({"teacher_video_native": native}, meta)

    assert batched_calls == [(6, 9, 3, 8, 8)]
    assert sequential_calls == [(2, 9, 3, 8, 8)] * 3
    assert torch.equal(sequential_z, batched_z)


def test_whole_window_ignores_frames_beyond_wan_target_window():
    """Teacher inputs and dependency masks must cover the same RGB window."""
    teacher = _make_teacher(
        multicam="per_camera",
        num_cameras=2,
        camera_layout="horizontal",
        feature_layers=(1,),
        available_feature_layers=(1,),
        temporal_mode="whole_window",
    )
    teacher.backbone = object()
    calls = []

    def tagged_views(proc_images, layers):
        calls.append(tuple(proc_images.shape))
        grids = proc_images.mean(dim=(2, 3, 4))[:, :, None, None, None].expand(
            -1, -1, teacher.out_dim, 2, 2
        )
        return {int(layer): grids for layer in layers}

    teacher._aggregator_layer_grids = tagged_views
    extra = torch.ones((1, 3, 1, 8, 16))
    video = torch.cat([_temporal_mosaic(), extra], dim=2)
    teacher._encode({"video": video}, {"grid_size": (3, 2, 4)})

    assert calls == [(2, 9, 3, 8, 8)]


def test_non_default_temporal_readout_requires_whole_window_mode():
    """A readout override must not be silently ignored by another temporal mode."""
    with pytest.raises(ValueError, match="only defined for"):
        _make_teacher(temporal_mode="per_frame", temporal_readout="block_mean")


def test_unknown_temporal_readout_fails_closed():
    """Misspelled readout names fail before an expensive teacher launch."""
    with pytest.raises(ValueError, match="temporal_readout must be one of"):
        _make_teacher(temporal_mode="whole_window", temporal_readout="median")


def test_temporal_block_modes_require_online_independent_cameras(tmp_path):
    with pytest.raises(ValueError, match="per_camera"):
        _make_teacher(temporal_mode="vae_block", multicam="whole")
    with pytest.raises(ValueError, match="online-only"):
        _make_teacher(
            temporal_mode="vae_block",
            multicam="per_camera",
            num_cameras=2,
            cache_mode="read",
            cache_dir=str(tmp_path),
        )
    with pytest.raises(ValueError, match="video_key='video'"):
        _make_teacher(
            temporal_mode="vae_block",
            multicam="per_camera",
            num_cameras=2,
            video_key="video_full",
        )


def test_temporal_target_padding_dependencies_match_attention_context():
    whole = _make_teacher(
        temporal_mode="whole_window", multicam="per_camera", num_cameras=2
    )
    block = _make_teacher(
        temporal_mode="vae_block", multicam="per_camera", num_cameras=2
    )
    causal = _make_teacher(
        temporal_mode="causal_prefix_block",
        multicam="per_camera",
        num_cameras=2,
    )

    assert whole.target_rgb_groups(3) == [list(range(9))] * 3
    assert block.target_rgb_groups(3) == [
        [0],
        [1, 2, 3, 4],
        [5, 6, 7, 8],
    ]
    assert causal.target_rgb_groups(3) == [
        [0],
        [0, 1, 2, 3, 4],
        list(range(9)),
    ]
