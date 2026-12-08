# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""CPU-only tests for the opt-in native per-camera teacher payload."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import default_collate

from vr4wam.datasets.lerobot.base_lerobot_dataset import BaseLerobotDataset
from vr4wam.datasets.lerobot.lerobot.datasets import video_utils
from vr4wam.datasets.lerobot.robot_video_dataset import RobotVideoDataset
from vr4wam.trainer import Wan22Trainer
from vr4wam.utils.video_latent_cache import (
    CACHE_INDEX_KEY,
    CACHE_LATENTS_KEY,
    VideoLatentNativeTeacherOnlyDataset,
)


def _bare_base_dataset() -> BaseLerobotDataset:
    dataset = BaseLerobotDataset.__new__(BaseLerobotDataset)
    dataset.obs_size = 33
    dataset.image_meta = [{"key": "main"}, {"key": "left"}, {"key": "right"}]
    dataset._native_teacher_image_indices = None
    dataset._native_teacher_payload = None
    return dataset


def test_native_teacher_source_is_inert_until_enabled() -> None:
    dataset = _bare_base_dataset()
    images = {
        key: torch.zeros(33, 3, 8, 10, dtype=torch.uint8)
        for key in ("main", "left", "right")
    }

    assert dataset._native_teacher_images(images) is None


def test_native_teacher_source_selects_raw_cameras_and_future_anchors() -> None:
    dataset = _bare_base_dataset()
    dataset.enable_native_teacher_images([0, 4, 20])
    images = {}
    for camera, key in enumerate(("main", "left", "right")):
        frame = torch.arange(33, dtype=torch.uint8).view(33, 1, 1, 1)
        images[key] = frame.expand(-1, 3, 8, 10) + camera * 40

    native = dataset._native_teacher_images(images)

    assert native is not None
    assert tuple(native.shape) == (3, 3, 3, 8, 10)
    assert native.dtype == torch.uint8
    assert native[:, :, 0, 0, 0].tolist() == [
        [0, 4, 20],
        [40, 44, 60],
        [80, 84, 100],
    ]


def test_selective_decode_is_pixel_exact_to_full_timestamp_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames = [
        {
            "pts": float(index) * 0.02,
            "data": torch.full((3, 4, 5), index * 31, dtype=torch.uint8),
        }
        for index in range(4)
    ]

    class Container:
        def close(self) -> None:
            return None

    class Reader:
        def __init__(self, *_args, **_kwargs) -> None:
            self.container = Container()

        def seek(self, *_args, **_kwargs) -> None:
            return None

        def __iter__(self):
            return iter(frames)

    monkeypatch.setattr(video_utils.torchvision, "set_video_backend", lambda _: None)
    monkeypatch.setattr(video_utils.torchvision.io, "VideoReader", Reader)
    timestamps = [0.0, 0.02, 0.04, 0.06]

    full = video_utils.decode_video_frames_torchvision(
        "/unused.mp4", timestamps, 0.01, backend="pyav"
    )
    selected = video_utils.decode_video_frames_torchvision(
        "/unused.mp4",
        timestamps,
        0.01,
        backend="pyav",
        output_indices=[0, 2, 3],
    )

    assert torch.equal(selected, full[[0, 2, 3]])


def test_base_selective_teacher_mode_uses_preselected_frames() -> None:
    dataset = _bare_base_dataset()

    class MultiDataset:
        selected = None

        def set_video_query_output_indices(self, indices) -> None:
            self.selected = tuple(indices)

    dataset.multi_dataset = MultiDataset()
    dataset.enable_native_teacher_only_images([0, 4, 20])
    images = {
        key: torch.full((3, 3, 8, 10), camera, dtype=torch.uint8)
        for camera, key in enumerate(("main", "left", "right"))
    }

    native = dataset._native_teacher_images(images)

    assert dataset.multi_dataset.selected == (0, 4, 20)
    assert native is not None
    assert tuple(native.shape) == (3, 3, 3, 8, 10)
    assert native[:, 0, 0, 0, 0].tolist() == [0, 1, 2]


def test_native_teacher_frame_index_contract_matches_wan_latents() -> None:
    assert RobotVideoDataset._teacher_latent_rgb_positions(9) == [0, 1, 5]
    assert RobotVideoDataset._resolve_native_teacher_frame_indices(
        list(range(0, 33, 4)), None
    ) == [0, 4, 20]
    assert RobotVideoDataset._resolve_native_teacher_frame_indices(
        list(range(0, 33, 4)), [0, 16, 32]
    ) == [0, 16, 32]
    assert RobotVideoDataset._resolve_native_teacher_frame_indices(
        list(range(0, 65, 8)), [0, 32, 64]
    ) == [0, 32, 64]
    assert RobotVideoDataset._resolve_native_teacher_frame_indices(
        list(range(0, 65, 8)), list(range(0, 65, 8))
    ) == list(range(0, 65, 8))
    with pytest.raises(RuntimeError, match="derive"):
        RobotVideoDataset._teacher_latent_rgb_positions(6)
    with pytest.raises(ValueError, match="exactly one anchor"):
        RobotVideoDataset._resolve_native_teacher_frame_indices(
            list(range(0, 33, 4)), [0, 16]
        )
    with pytest.raises(ValueError, match="strictly increasing"):
        RobotVideoDataset._resolve_native_teacher_frame_indices(
            list(range(0, 33, 4)), [0, 32, 16]
        )
    with pytest.raises(ValueError, match="unavailable"):
        RobotVideoDataset._resolve_native_teacher_frame_indices(
            list(range(0, 33, 4)), [0, 16, 31]
        )
    with pytest.raises(ValueError, match="full policy timeline"):
        RobotVideoDataset._resolve_native_teacher_frame_indices(
            list(range(0, 65, 8)), [0, 8, 16, 24]
        )


def test_native_teacher_payload_preserves_uint8_and_camera_time_order() -> None:
    native = torch.arange(3 * 3 * 3 * 4 * 5, dtype=torch.uint8).reshape(3, 3, 3, 4, 5)

    formatted = RobotVideoDataset._format_native_teacher_video(native)

    assert tuple(formatted.shape) == (3, 3, 3, 4, 5)
    assert formatted.dtype == torch.uint8
    for camera in range(3):
        for time in range(3):
            assert torch.equal(formatted[camera, :, time], native[camera, time])


def test_native_teacher_payload_rejects_lossy_float_input() -> None:
    with pytest.raises(TypeError, match="uint8"):
        RobotVideoDataset._format_native_teacher_video(torch.zeros(3, 3, 3, 4, 5))


def test_native_teacher_side_channel_tracks_the_returned_sample() -> None:
    dataset = _bare_base_dataset()
    dataset.enable_native_teacher_images([0, 4, 20])
    images = {
        key: torch.full((33, 3, 8, 10), camera, dtype=torch.uint8)
        for camera, key in enumerate(("main", "left", "right"))
    }
    sample = {"idx": 17, "images": images}

    returned = dataset._get_additional_data(sample, {})
    sample_idx, native = dataset.pop_native_teacher_images()

    assert returned is sample
    assert sample_idx == 17
    assert tuple(native.shape) == (3, 3, 3, 8, 10)
    assert native[:, 0, 0, 0, 0].tolist() == [0, 1, 2]
    with pytest.raises(RuntimeError, match="no raw-camera payload"):
        dataset.pop_native_teacher_images()


def test_native_teacher_side_channel_is_inert_for_image_free_sample() -> None:
    dataset = _bare_base_dataset()
    dataset.enable_native_teacher_images([0, 4, 20])
    dataset._native_teacher_payload = (
        16,
        torch.zeros(3, 3, 3, 8, 10, dtype=torch.uint8),
    )
    sample = {"idx": 17, "images": {}}

    returned = dataset._get_additional_data(sample, {})

    assert returned is sample
    with pytest.raises(RuntimeError, match="no raw-camera payload"):
        dataset.pop_native_teacher_images()


def test_outer_dataset_attaches_native_source_without_changing_policy_video() -> None:
    native = torch.arange(3 * 3 * 3 * 4 * 5, dtype=torch.uint8).reshape(
        3, 3, 3, 4, 5
    )
    policy_video = torch.randn(3, 9, 12, 10)
    dataset = RobotVideoDataset.__new__(RobotVideoDataset)
    dataset.emit_native_teacher_video = True
    dataset.native_teacher_video_positions = [0, 4, 8]
    dataset.lerobot_dataset = SimpleNamespace(
        pop_native_teacher_images=lambda: (23, native)
    )
    dataset._get = lambda _idx: {
        "video": policy_video,
        "image_is_pad": torch.tensor(
            [False, False, False, False, True, False, False, False, True]
        ),
        CACHE_INDEX_KEY: 23,
    }

    first = dataset._attach_native_teacher(dataset._get(23))
    second = dataset._attach_native_teacher(dataset._get(23))
    batch = default_collate([first, second])

    assert first["video"] is policy_video
    assert tuple(first["teacher_video_native"].shape) == (3, 3, 3, 4, 5)
    assert first["teacher_video_native"].dtype == torch.uint8
    assert first["teacher_video_native_is_pad"].tolist() == [False, True, True]
    assert tuple(batch["teacher_video_native"].shape) == (2, 3, 3, 3, 4, 5)
    assert tuple(batch["teacher_video_native_is_pad"].shape) == (2, 3)


def test_outer_dataset_attaches_full_native_policy_timeline() -> None:
    native = torch.zeros(3, 9, 3, 4, 5, dtype=torch.uint8)
    dataset = RobotVideoDataset.__new__(RobotVideoDataset)
    dataset.emit_native_teacher_video = True
    dataset.native_teacher_video_positions = list(range(9))
    dataset.lerobot_dataset = SimpleNamespace(
        pop_native_teacher_images=lambda: (23, native)
    )
    data = {
        "image_is_pad": torch.tensor(
            [False, False, False, False, False, False, True, True, True]
        ),
        CACHE_INDEX_KEY: 23,
    }

    sample = dataset._attach_native_teacher(data)

    assert tuple(sample["teacher_video_native"].shape) == (3, 3, 9, 4, 5)
    assert sample["teacher_video_native"].dtype == torch.uint8
    assert sample["teacher_video_native_is_pad"].tolist() == [
        False,
        False,
        False,
        False,
        False,
        False,
        True,
        True,
        True,
    ]


def test_outer_dataset_rejects_teacher_cache_index_drift() -> None:
    dataset = RobotVideoDataset.__new__(RobotVideoDataset)
    dataset.emit_native_teacher_video = True
    dataset.native_teacher_video_positions = [0, 1, 5]
    dataset.lerobot_dataset = SimpleNamespace(
        pop_native_teacher_images=lambda: (
            24,
            torch.zeros(3, 3, 3, 4, 5, dtype=torch.uint8),
        )
    )
    dataset._get = lambda _idx: {
        "video": torch.zeros(3, 9, 12, 10),
        "image_is_pad": torch.zeros(9, dtype=torch.bool),
        CACHE_INDEX_KEY: 23,
    }

    with pytest.raises(RuntimeError, match="different dataset samples"):
        dataset._attach_native_teacher(dataset._get(23))


def test_native_teacher_only_cache_wrapper_omits_policy_rgb() -> None:
    native = torch.zeros(3, 3, 3, 4, 5, dtype=torch.uint8)

    class Dataset:
        def __len__(self) -> int:
            return 2

        def get_native_teacher_only(self, index: int):
            return {
                CACHE_INDEX_KEY: index,
                "teacher_video_native": native + index,
                "teacher_video_native_is_pad": torch.zeros(3, dtype=torch.bool),
                "action": torch.tensor([index]),
            }

    class Cache:
        def __len__(self) -> int:
            return 2

        def get_row(self, index: int):
            return torch.tensor([index], dtype=torch.bfloat16)

    wrapped = VideoLatentNativeTeacherOnlyDataset(Dataset(), Cache())
    sample = wrapped[1]

    assert "video" not in sample
    assert sample["teacher_video_native"].dtype == torch.uint8
    assert sample["teacher_video_native"][0, 0, 0, 0, 0].item() == 1
    assert sample[CACHE_LATENTS_KEY].item() == 1


def test_native_contract_failure_is_not_converted_to_a_random_sample() -> None:
    """Native contract errors propagate with the default non-strict source."""
    dataset = RobotVideoDataset.__new__(RobotVideoDataset)
    dataset.lerobot_dataset = SimpleNamespace(strict_loading=False)
    dataset._get = lambda _idx: {"video": torch.zeros(3, 9, 12, 10)}

    def fail_closed(_data):
        raise RuntimeError("native contract drift")

    dataset._attach_native_teacher = fail_closed

    with pytest.raises(RuntimeError, match="native contract drift"):
        dataset[23]


def test_trainer_validation_preserves_native_teacher_source() -> None:
    native = torch.zeros(3, 3, 3, 16, 20, dtype=torch.uint8)

    sample = Wan22Trainer._to_batched_eval_sample(
        {
            "video": torch.zeros(3, 9, 12, 10),
            "prompt": "test",
            "teacher_video_native": native,
            "teacher_video_native_is_pad": torch.tensor([False, True, False]),
        }
    )

    assert tuple(sample["teacher_video_native"].shape) == (1, 3, 3, 3, 16, 20)
    assert sample["teacher_video_native"].dtype == torch.uint8
    assert tuple(sample["teacher_video_native_is_pad"].shape) == (1, 3)
    assert sample["teacher_video_native_is_pad"].tolist() == [
        [False, True, False]
    ]


@pytest.mark.parametrize("strict_loading", [False, True])
def test_native_source_preserves_the_production_vae_cache_source_contract(
    monkeypatch: pytest.MonkeyPatch, strict_loading: bool
) -> None:
    """Check actual cache inputs and native opt-in invariance, not source text."""
    base = _bare_base_dataset()
    base.strict_loading = strict_loading
    base.past_window_frames = 0
    base.episode_subset_protocol = None
    base.state_meta = [
        {"key": "default", "lerobot_key": "observation.state", "raw_shape": 2}
    ]
    base.action_meta = [{"key": "default", "lerobot_key": "action", "raw_shape": 2}]
    pixels = {}
    raw = {
        "task": "pick the object",
        "action": torch.arange(64).reshape(32, 2).float(),
        "observation.state": torch.arange(66).reshape(33, 2).float(),
        "action_is_pad": torch.arange(32) >= 28,
        "observation.state_is_pad": torch.arange(33) >= 29,
    }
    for camera, meta in enumerate(base.image_meta):
        key = meta["key"]
        meta["lerobot_key"] = f"observation.images.{key}"
        pixels[key] = (
            torch.arange(33, dtype=torch.uint8).view(33, 1, 1, 1)
            + camera * 40
        ).expand(-1, 3, 2, 3)
        raw[meta["lerobot_key"]] = pixels[key].float() / 255
        raw[f"{meta['lerobot_key']}_is_pad"] = torch.arange(33) >= 20

    class Source:
        num_frames = 64

        def set_during_training(self, flag):
            self.during_training = flag

        def __getitem__(self, idx):
            assert idx == 23
            return dict(raw)

    def preprocess(sample):
        return {
            "idx": sample["idx"],
            "pixel_values": torch.stack(list(sample["images"].values())),
            "action": sample["action"]["default"],
            "proprio": sample["state"]["default"],
            "instruction": sample["task"],
            "action_is_pad": sample["action_is_pad"],
            "proprio_is_pad": sample["state_is_pad"],
            "image_is_pad": sample["image_is_pad"],
        }

    base.multi_dataset = Source()
    base.processor = SimpleNamespace(preprocess=preprocess)
    monkeypatch.setattr(
        "vr4wam.datasets.lerobot.robot_video_dataset.BaseLerobotDataset",
        lambda **_kwargs: base,
    )
    outputs = []
    for enabled in (False, True):
        outer = RobotVideoDataset(
            dataset_dirs=["/fixture"],
            shape_meta=OmegaConf.create({
                "images": base.image_meta,
                "state": base.state_meta,
                "action": base.action_meta,
            }),
            num_frames=33,
            action_video_freq_ratio=4,
            video_size=[2, 9],
            emit_native_teacher_video=enabled,
            strict_loading=strict_loading,
        )
        outer.enable_video_latent_cache_index()
        monkeypatch.setattr(
            outer, "_get_cached_text_context",
            lambda _: (torch.ones(2, 3), torch.ones(2, dtype=torch.bool)),
        )
        outputs.append(outer[23])

    ordinary, native = outputs
    expected_video = torch.cat(list(pixels.values()), dim=-1)[::4].float() / 255
    expected_video = ((expected_video - 0.5) / 0.5).permute(1, 0, 2, 3)
    assert torch.equal(ordinary["video"], expected_video)
    assert torch.equal(ordinary["action"], raw["action"])
    assert torch.equal(ordinary["proprio"], raw["observation.state"][:-1])
    assert torch.equal(ordinary["action_is_pad"], raw["action_is_pad"])
    assert torch.equal(ordinary["proprio_is_pad"], raw["observation.state_is_pad"])
    assert torch.equal(
        ordinary["image_is_pad"], raw["observation.images.main_is_pad"][::4]
    )
    assert ordinary[CACHE_INDEX_KEY] == 23
    assert set(native) - set(ordinary) == {
        "teacher_video_native", "teacher_video_native_is_pad"
    }
    for key, expected in ordinary.items():
        if isinstance(expected, torch.Tensor):
            assert torch.equal(native[key], expected), key
        else:
            assert native[key] == expected, key
    expected_native = torch.stack(list(pixels.values()))[:, [0, 4, 20]]
    assert torch.equal(
        native["teacher_video_native"], expected_native.permute(0, 2, 1, 3, 4)
    )
    assert native["teacher_video_native"].dtype == torch.uint8
    assert native["teacher_video_native_is_pad"].tolist() == [False, False, True]
