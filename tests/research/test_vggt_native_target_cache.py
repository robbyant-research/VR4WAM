# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

import vr4wam.research.injection.teachers.vggt_native_target_cache as cache_module
from vr4wam.research.injection.teachers.vggt import VGGTOmegaTeacher
from vr4wam.research.injection.teachers.vggt_native_target_cache import (
    PREFETCHED_TARGET_KEY,
    SCHEMA,
    STORAGE_DTYPE,
    NativeVGGTTargetCache,
    NativeVGGTTargetCacheBuilder,
    build_episode_target_mapping,
    encode_native_vggt_targets,
    mapping_signature,
    maybe_attach_native_vggt_target_cache,
)
from vr4wam.utils.video_latent_cache import (
    CACHE_INDEX_KEY,
    CACHE_LATENTS_KEY,
    VideoLatentNativeTargetCacheOnlyDataset,
)


def _build_cache(tmp_path):
    mapping = build_episode_target_mapping(
        [0, 5],
        [5, 12],
        target_offsets=[2, 4],
    )
    signature = {
        "schema": SCHEMA,
        "mapping": mapping_signature(mapping),
        "selected_latent_frames": [1, 2],
        "target_shape": [2, 1, 1],
        "storage_dtype": str(STORAGE_DTYPE),
    }
    builder = NativeVGGTTargetCacheBuilder(
        tmp_path,
        signature,
        mapping,
        shard_size=3,
    )
    values = (
        torch.arange(
            int(mapping["source_indices"].numel()) * 2,
            dtype=torch.float32,
        )
        .reshape(-1, 2, 1, 1)
        .to(STORAGE_DTYPE)
    )
    for shard_id in range(builder.num_shards):
        start, stop = builder.shard_bounds(shard_id)
        builder.write_shard(shard_id, values[start:stop])
    builder.finalize()
    return NativeVGGTTargetCache(tmp_path, expected_signature=signature), values


def test_native_encoder_preserves_real_fp32_target_contract():
    class Teacher:
        num_cameras = 3
        out_dim = 2

        @staticmethod
        def _explicit_camera_video(native, _num_frames):
            return native.float().div(255)

        @staticmethod
        def _frame_patch_grid(pixels, h, w):
            return torch.ones(
                pixels.shape[0], 2, h, w, dtype=torch.float32, device=pixels.device
            )

    result = encode_native_vggt_targets(
        Teacher(),
        torch.zeros(2, 3, 3, 8, 10, dtype=torch.uint8),
        target_h=1,
        target_w=1,
        batch_size=1,
    )

    assert result.dtype is torch.float32
    assert result.shape == (2, 2, 1, 1)


def test_episode_mapping_deduplicates_physical_targets():
    mapping = build_episode_target_mapping(
        [0, 5],
        [5, 12],
        target_offsets=[2, 4],
    )

    assert mapping["source_indices"].tolist() == [2, 3, 4, 7, 8, 9, 10, 11]
    assert mapping["window_rows"].tolist() == [
        [0, 2],
        [1, -1],
        [2, -1],
        [-1, -1],
        [-1, -1],
        [3, 5],
        [4, 6],
        [5, 7],
        [6, -1],
        [7, -1],
        [-1, -1],
        [-1, -1],
    ]


@pytest.mark.parametrize(
    ("starts", "stops", "offsets"),
    [
        ([1], [3], [1]),
        ([0, 4], [3, 6], [1]),
        ([0], [3], [2, 2]),
        ([0], [3], [0, 2]),
    ],
)
def test_episode_mapping_rejects_ambiguous_contract(starts, stops, offsets):
    with pytest.raises((ValueError, RuntimeError)):
        build_episode_target_mapping(starts, stops, target_offsets=offsets)


def test_native_target_cache_roundtrip_and_padding(tmp_path):
    cache, values = _build_cache(tmp_path)

    window0 = cache.get_window(0)
    assert window0.dtype is STORAGE_DTYPE
    assert torch.equal(window0[0], values[0])
    assert torch.equal(window0[1], values[2])

    window1 = cache.get_window(1)
    assert torch.equal(window1[0], values[1])
    assert torch.count_nonzero(window1[1]) == 0

    batch = cache.get_batch([5, 11], device="cpu")
    assert batch.shape == (2, 2, 2, 1, 1)
    assert torch.equal(batch[0, 0], values[3])
    assert torch.equal(batch[0, 1], values[5])
    assert torch.count_nonzero(batch[1]) == 0


def test_native_target_cache_fails_closed_on_signature(tmp_path):
    cache, _ = _build_cache(tmp_path)
    wrong = dict(cache.signature)
    wrong["storage_dtype"] = "torch.float16"
    with pytest.raises(ValueError, match="signature mismatch"):
        NativeVGGTTargetCache(tmp_path, expected_signature=wrong)


def test_vggt_native_cache_restores_sparse_latent_tokens(tmp_path):
    cache, _ = _build_cache(tmp_path)
    teacher = VGGTOmegaTeacher(
        model_id="unused.pt",
        out_dim=2,
        embed_dim=1,
        input_size=16,
        patch_size=16,
        feature_layers=(0,),
        available_feature_layers=(0,),
        cache_grid_size=(1, 1),
        compute_dtype="bfloat16",
        multicam="per_camera",
        num_cameras=3,
        camera_layout="robotwin",
        video_key="teacher_video_native",
        cache_mode="read",
        cache_dir=str(tmp_path),
        device="cpu",
    )
    teacher._grid_cache = cache
    targets = torch.stack([cache.get_window(0), cache.get_window(5)])
    encoded = teacher.encode(
        {PREFETCHED_TARGET_KEY: targets},
        {
            "grid_size": (3, 1, 1),
            "batch_size": 2,
            "_teacher_latent_frame_indices": (1, 2),
        },
    )

    assert encoded.shape == (2, 3, 2)
    assert torch.count_nonzero(encoded[:, 0]) == 0
    assert torch.equal(encoded[:, 1:].reshape(2, 2, 2, 1, 1), targets)
    assert teacher.backbone is None


class _IndexedDataset(torch.utils.data.Dataset):
    def __init__(self, length: int) -> None:
        self.length = length
        self.index_enabled = False

    def __len__(self):
        return self.length

    def enable_video_latent_cache_index(self):
        self.index_enabled = True

    def __getitem__(self, index):
        assert self.index_enabled
        return {CACHE_INDEX_KEY: index}


def test_attach_prefetches_by_actual_dataset_index(tmp_path, monkeypatch):
    cache, _ = _build_cache(tmp_path)
    teacher = SimpleNamespace(
        cache_mode="read",
        cache_dir=str(tmp_path),
        video_key="teacher_video_native",
        prefetched_target_key=PREFETCHED_TARGET_KEY,
        _ensure_grid_cache=lambda: cache,
    )
    branch = SimpleNamespace(
        teacher=teacher,
        coupling=SimpleNamespace(is_input_coupling=False, is_expert_coupling=False),
    )
    model = SimpleNamespace(injection=branch)
    dataset = _IndexedDataset(len(cache))
    dataset.native_teacher_frame_indices = [0, 2, 4]

    fake_source = SimpleNamespace(
        episode_starts=cache.mapping["episode_starts"],
        episode_stops=cache.mapping["episode_stops"],
    )
    monkeypatch.setattr(
        cache_module,
        "NativeVGGTPhysicalFrameSource",
        lambda _dataset: fake_source,
    )
    monkeypatch.setattr(
        cache_module,
        "native_vggt_target_cache_signature",
        lambda *_args, **_kwargs: cache.signature,
    )
    monkeypatch.setattr(
        cache_module,
        "native_vggt_teacher_signature",
        lambda _teacher: {},
    )
    import vr4wam.utils.video_latent_cache as video_cache_module

    monkeypatch.setattr(
        video_cache_module,
        "build_dataset_index_contract",
        lambda *_args, **_kwargs: {},
    )

    wrapped = maybe_attach_native_vggt_target_cache(
        model,
        dataset,
        cfg=OmegaConf.create({"data": {"train": {}}}),
    )
    sample = wrapped[5]
    assert dataset.index_enabled
    assert torch.equal(sample[PREFETCHED_TARGET_KEY], cache.get_window(5))


def test_native_target_cache_only_wrapper_emits_no_rgb():
    class Dataset:
        def __len__(self):
            return 2

        def get_native_target_cache_only(self, index):
            return {
                CACHE_INDEX_KEY: index,
                "teacher_video_native_is_pad": torch.tensor(
                    [False, True, True], dtype=torch.bool
                ),
            }

    class Cache:
        def __len__(self):
            return 2

        def get_row(self, index):
            return torch.full((2, 1, 1, 1), index, dtype=torch.bfloat16)

    wrapped = VideoLatentNativeTargetCacheOnlyDataset(Dataset(), Cache())
    sample = wrapped[1]

    assert "video" not in sample
    assert "teacher_video_native" not in sample
    assert sample[CACHE_INDEX_KEY] == 1
    assert sample[CACHE_LATENTS_KEY].dtype is torch.bfloat16
    assert sample["teacher_video_native_is_pad"].tolist() == [False, True, True]
