# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""CPU contracts for the VGGT ordered-multiview layer-bank cache."""

from __future__ import annotations

import json
import os
import tempfile

import pytest
import torch
import torch.nn.functional as F

from vr4wam.research.injection.teachers.vggt import VGGTOmegaTeacher
from vr4wam.research.injection.teachers.vggt_layer_cache import (
    VGGTOmegaLayerCache,
    VGGTOmegaLayerCacheWriter,
    finalize_vggt_layer_cache,
    frame_group_sha256,
    vggt_layer_cache_signature,
)


class _ContentAggregator:
    def __init__(self, base_dim: int, input_size: int, patch_size: int, layers=(0, 1, 2, 3)):
        self.base_dim = base_dim
        self.ph = self.pw = input_size // patch_size
        self.layers = tuple(layers)
        self.calls = 0

    def aggregator(self, images: torch.Tensor):
        self.calls += 1
        b, s = int(images.shape[0]), int(images.shape[1])
        flat = images.float().reshape(b * s, 3, images.shape[-2], images.shape[-1])
        pooled = F.adaptive_avg_pool2d(flat, (self.ph, self.pw))
        pooled = pooled.reshape(b, s, 3, self.ph * self.pw).permute(0, 1, 3, 2)
        reps = (self.base_dim + 2) // 3
        base = pooled.repeat(1, 1, 1, reps)[..., : self.base_dim]
        prefix = torch.zeros(b, s, 1, self.base_dim, device=images.device)
        out = []
        channels = torch.arange(self.base_dim, device=images.device).view(1, 1, 1, -1)
        for layer in self.layers:
            patch = base + channels * (0.01 * (layer + 1))
            out.append(torch.cat([prefix, patch], dim=2).to(images.dtype))
        return out, 1


def _teacher(
    *,
    feature_layers=(3,),
    cache_mode="off",
    cache_dir=None,
    model_id="mock/vggt",
    **kwargs,
):
    embed_dim = 3
    teacher = VGGTOmegaTeacher(
        model_id=model_id,
        out_dim=2 * embed_dim * len(feature_layers),
        embed_dim=embed_dim,
        input_size=8,
        patch_size=2,
        feature_layers=feature_layers,
        available_feature_layers=(0, 1, 2, 3),
        cache_grid_size=(4, 8),
        cache_model_fingerprint="mock-vggt-v1",
        compute_dtype="bfloat16",
        multicam="per_camera",
        num_cameras=2,
        camera_layout="horizontal",
        cache_mode=cache_mode,
        cache_dir=cache_dir,
        **kwargs,
    )
    return teacher


def _video(batch=1, frames=5):
    video = torch.zeros(batch, 3, frames, 8, 16)
    for b in range(batch):
        for t in range(frames):
            video[b, :, t, :, :8] = (b + 1) * 0.1 + t * 0.01
            video[b, :, t, :, 8:] = (b + 1) * 0.2 + t * 0.02
    return video


def _write_selected_frames(teacher, video, video_meta, cache_dir):
    writer = VGGTOmegaLayerCacheWriter(
        cache_dir,
        vggt_layer_cache_signature(teacher),
        rank=0,
        world_size=1,
        flush_rows=2,
    )
    f, _, _ = video_meta["grid_size"]
    h, w = teacher.cache_grid_size
    frames = teacher._select_rgb_frames(video, f)
    for t in range(f):
        frame = frames[:, :, t]
        bank = teacher._frame_layer_bank(
            frame, h, w, teacher.available_feature_layers
        )
        for b in range(int(frame.shape[0])):
            writer.add(
                frame_group_sha256(frame[b]),
                {layer: bank[layer][b] for layer in teacher.available_feature_layers},
            )
    writer.close()
    return finalize_vggt_layer_cache(cache_dir)


def test_frame_group_hash_preserves_camera_order_and_canonicalizes_dtype():
    frame = _video(frames=1)[0, :, 0]
    swapped = torch.cat([frame[..., 8:], frame[..., :8]], dim=-1)
    assert frame_group_sha256(frame) == frame_group_sha256(frame.double().unsqueeze(0))
    assert frame_group_sha256(frame) != frame_group_sha256(swapped)


def test_layer_cache_signature_is_shared_across_feature_stream_readouts():
    both = _teacher(feature_stream="both")
    frame = _teacher(feature_stream="frame")
    global_ = _teacher(feature_stream="global")

    assert vggt_layer_cache_signature(frame) == vggt_layer_cache_signature(both)
    assert vggt_layer_cache_signature(global_) == vggt_layer_cache_signature(both)


def test_layer_bank_writer_reader_round_trip_and_finalize():
    teacher = _teacher()
    signature = vggt_layer_cache_signature(teacher)
    h, w = teacher.cache_grid_size
    original = {
        layer: torch.randn(teacher.base_feature_dim, h, w).half()
        for layer in teacher.available_feature_layers
    }
    key = "a" * 32
    with tempfile.TemporaryDirectory() as directory:
        writer = VGGTOmegaLayerCacheWriter(directory, signature, flush_rows=1)
        assert writer.add(key, original)
        assert not writer.add(key, original)
        writer.close()
        complete = finalize_vggt_layer_cache(directory)
        assert complete["keys_unique"] == 1
        cache = VGGTOmegaLayerCache(directory, expected_signature=signature)
        got = cache.get(key, (0, 3))
        assert got is not None
        assert set(got) == {0, 3}
        assert torch.equal(got[0], original[0])
        assert torch.equal(got[3], original[3])


def test_partial_cache_is_rejected_until_finalized():
    teacher = _teacher()
    signature = vggt_layer_cache_signature(teacher)
    h, w = teacher.cache_grid_size
    grids = {
        layer: torch.zeros(teacher.base_feature_dim, h, w)
        for layer in teacher.available_feature_layers
    }
    with tempfile.TemporaryDirectory() as directory:
        writer = VGGTOmegaLayerCacheWriter(directory, signature)
        writer.add("b" * 32, grids)
        writer.close()
        try:
            VGGTOmegaLayerCache(directory, expected_signature=signature)
        except FileNotFoundError as exc:
            assert "COMPLETE.json" in str(exc)
        else:
            raise AssertionError("partial cache must be rejected")


def test_signature_mismatch_is_rejected():
    teacher = _teacher(model_id="mock/A")
    signature = vggt_layer_cache_signature(teacher)
    h, w = teacher.cache_grid_size
    grids = {
        layer: torch.zeros(teacher.base_feature_dim, h, w)
        for layer in teacher.available_feature_layers
    }
    with tempfile.TemporaryDirectory() as directory:
        writer = VGGTOmegaLayerCacheWriter(directory, signature)
        writer.add("c" * 32, grids)
        writer.close()
        finalize_vggt_layer_cache(directory)
        other = _teacher(model_id="mock/B")
        try:
            VGGTOmegaLayerCache(
                directory, expected_signature=vggt_layer_cache_signature(other)
            )
        except ValueError as exc:
            assert "signature mismatch" in str(exc).lower()
        else:
            raise AssertionError("model mismatch must be rejected")


def test_letterbox_signature_is_distinct_and_stretch_signature_stays_legacy():
    stretch = _teacher()
    letterbox = _teacher(resize_mode="letterbox")

    stretch_signature = vggt_layer_cache_signature(stretch)
    letterbox_signature = vggt_layer_cache_signature(letterbox)

    assert "preprocess" not in stretch_signature
    assert stretch_signature["model_fingerprint"] == "mock-vggt-v1"
    assert letterbox_signature["model_fingerprint"].startswith(
        "mock-vggt-v1|preprocess="
    )
    assert letterbox_signature["preprocess"] == {
        "resize_mode": "letterbox",
        "letterbox_value": [0.485, 0.456, 0.406],
    }

    h, w = stretch.cache_grid_size
    grids = {
        layer: torch.zeros(stretch.base_feature_dim, h, w)
        for layer in stretch.available_feature_layers
    }
    with tempfile.TemporaryDirectory() as directory:
        writer = VGGTOmegaLayerCacheWriter(directory, stretch_signature)
        writer.add("d" * 32, grids)
        writer.close()
        finalize_vggt_layer_cache(directory)
        with pytest.raises(ValueError, match="preprocess"):
            VGGTOmegaLayerCache(
                directory,
                expected_signature=letterbox_signature,
            )


def test_native_balanced_signature_is_distinct_from_square_preprocessing():
    teacher = _teacher(resize_mode="native_balanced")

    signature = vggt_layer_cache_signature(teacher)

    assert signature["preprocess"] == {
        "resize_mode": "native_balanced",
        "shape_rule": "balanced_token_budget_v1",
        "interpolation": "bilinear",
        "max_token_budget_rel_error": 0.125,
    }
    assert "native_balanced" in signature["model_fingerprint"]


def test_cache_read_equals_online_for_multilayer_concat_batch2():
    feature_layers = (0, 2, 3)
    online = _teacher(feature_layers=feature_layers)
    mock = _ContentAggregator(online.base_feature_dim, online.input_size, online.patch_size)
    online.backbone = mock
    video = _video(batch=2, frames=5)
    video_meta = {"grid_size": (2, 4, 8), "batch_size": 2}
    z_online = online.encode({"video": video}, video_meta)

    with tempfile.TemporaryDirectory() as directory:
        _write_selected_frames(online, video, video_meta, directory)
        calls_before = mock.calls
        cached = _teacher(
            feature_layers=feature_layers,
            cache_mode="read",
            cache_dir=directory,
        )
        z_cached = cached.encode({"video": video}, video_meta)

    assert tuple(z_cached.shape) == (2, 2 * 4 * 8, 18)
    assert torch.equal(z_cached, z_online)
    assert mock.calls == calls_before
    assert cached.backbone is None


@pytest.mark.parametrize("feature_stream", ["frame", "global"])
def test_stream_readout_cache_equals_online_for_multilayer(feature_stream):
    feature_layers = (0, 2, 3)
    online = _teacher(
        feature_layers=feature_layers,
        feature_stream=feature_stream,
    )
    mock = _ContentAggregator(
        online.base_feature_dim,
        online.input_size,
        online.patch_size,
    )
    online.backbone = mock
    video = _video(batch=2, frames=5)
    video_meta = {"grid_size": (2, 4, 8), "batch_size": 2}
    z_online = online.encode({"video": video}, video_meta)

    with tempfile.TemporaryDirectory() as directory:
        _write_selected_frames(online, video, video_meta, directory)
        cached = _teacher(
            feature_layers=feature_layers,
            feature_stream=feature_stream,
            cache_mode="read",
            cache_dir=directory,
        )
        z_cached = cached.encode({"video": video}, video_meta)

    assert tuple(z_cached.shape) == (2, 2 * 4 * 8, 18)
    assert torch.equal(z_cached, z_online)
    assert cached.backbone is None


def test_cache_read_sparse_future_restores_full_layout():
    """Sparse cache reads omit current lookup while preserving future tokens exactly."""
    feature_layers = (0, 2, 3)
    online = _teacher(feature_layers=feature_layers)
    mock = _ContentAggregator(
        online.base_feature_dim,
        online.input_size,
        online.patch_size,
    )
    online.backbone = mock
    video = _video(batch=2, frames=5)
    video_meta = {"grid_size": (2, 4, 8), "batch_size": 2}

    with tempfile.TemporaryDirectory() as directory:
        _write_selected_frames(online, video, video_meta, directory)
        cached = _teacher(
            feature_layers=feature_layers,
            cache_mode="read",
            cache_dir=directory,
        )
        full = cached.encode({"video": video}, video_meta)
        sparse = cached.encode(
            {"video": video},
            {
                **video_meta,
                "_teacher_latent_frame_indices": (1,),
            },
        )

    tokens_per_frame = 4 * 8
    assert torch.count_nonzero(sparse[:, :tokens_per_frame]) == 0
    assert torch.equal(sparse[:, tokens_per_frame:], full[:, tokens_per_frame:])
    assert cached.backbone is None


def test_cache_read_rejects_runtime_grid_mismatch():
    feature_layers = (0, 3)
    online = _teacher(feature_layers=feature_layers)
    mock = _ContentAggregator(online.base_feature_dim, online.input_size, online.patch_size)
    online.backbone = mock
    video = _video(batch=1, frames=5)
    runtime_meta = {"grid_size": (2, 2, 4), "batch_size": 1}
    with tempfile.TemporaryDirectory() as directory:
        _write_selected_frames(online, video, runtime_meta, directory)
        cached = _teacher(
            feature_layers=feature_layers,
            cache_mode="read",
            cache_dir=directory,
        )
        with pytest.raises(ValueError, match="DiT token grid"):
            cached.encode({"video": video}, runtime_meta)


def test_repeated_last_layer_matches_concat_width_without_new_cache_layer():
    teacher = _teacher(feature_layers=(3, 3, 3, 3))
    mock = _ContentAggregator(teacher.base_feature_dim, teacher.input_size, teacher.patch_size)
    teacher.backbone = mock
    proc = torch.rand(1, 2, 3, 8, 8)
    merged = teacher._aggregator_grids(proc)
    assert merged.shape[2] == 4 * teacher.base_feature_dim
    chunks = merged.chunk(4, dim=2)
    assert all(torch.equal(chunks[0], chunk) for chunk in chunks[1:])


def test_cache_read_preserves_repeated_layer_width_and_order():
    feature_layers = (3, 3, 3, 3)
    online = _teacher(feature_layers=feature_layers)
    mock = _ContentAggregator(online.base_feature_dim, online.input_size, online.patch_size)
    online.backbone = mock
    video = _video(batch=1, frames=5)
    video_meta = {"grid_size": (2, 4, 8), "batch_size": 1}
    z_online = online.encode({"video": video}, video_meta)

    with tempfile.TemporaryDirectory() as directory:
        _write_selected_frames(online, video, video_meta, directory)
        cached = _teacher(
            feature_layers=feature_layers,
            cache_mode="read",
            cache_dir=directory,
        )
        z_cached = cached.encode({"video": video}, video_meta)

    assert torch.equal(z_cached, z_online)
    chunks = z_cached.chunk(4, dim=2)
    assert all(torch.equal(chunks[0], chunk) for chunk in chunks[1:])
    assert cached.backbone is None


def test_complete_metadata_detects_missing_layer_shard():
    teacher = _teacher()
    signature = vggt_layer_cache_signature(teacher)
    h, w = teacher.cache_grid_size
    grids = {
        layer: torch.zeros(teacher.base_feature_dim, h, w)
        for layer in teacher.available_feature_layers
    }
    with tempfile.TemporaryDirectory() as directory:
        writer = VGGTOmegaLayerCacheWriter(directory, signature, flush_rows=1)
        writer.add("d" * 32, grids)
        writer.close()
        keys = json.loads(open(f"{directory}/keys_r0_000000.json").read())["keys"]
        assert keys == ["d" * 32]
        os_path = f"{directory}/layer_01/shard_r0_000000.pt"
        os.remove(os_path)
        try:
            finalize_vggt_layer_cache(directory)
        except FileNotFoundError as exc:
            assert "layer_01" in str(exc)
        else:
            raise AssertionError("missing layer shard must fail finalization")
