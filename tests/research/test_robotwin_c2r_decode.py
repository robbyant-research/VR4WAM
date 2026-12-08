# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Offline checks for opt-in, same-sample C2R video recovery."""

import inspect
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from vr4wam.datasets.lerobot import base_lerobot_dataset as base_module
from vr4wam.datasets.lerobot.base_lerobot_dataset import BaseLerobotDataset
from vr4wam.datasets.lerobot.lerobot.datasets import video_utils
from vr4wam.datasets.lerobot.robot_video_dataset import RobotVideoDataset


VIDEO_PATH = Path("/fixture/c2r/head/episode_000003.mp4")
FRAMES = [
    {
        "pts": index / 4,
        "data": torch.arange(18, dtype=torch.uint8).reshape(3, 2, 3) + index * 32,
    }
    for index in range(5)
]
BASE_METHODS = ["__getitem__", "get_without_images", "get_with_native_teacher_images"]
OUTER_METHODS = [
    ("__getitem__", "_get"),
    ("get_without_video", "_get_without_video_once"),
    ("get_native_teacher_only", "_get_native_teacher_only_once"),
]


def _invalid_data():
    return av.error.InvalidDataError(1094995529, "Invalid AV1 data after seek")


class _Reader:
    def __init__(
        self, path, stream, *, frames=FRAMES, seek_error=None, decode_error=None
    ):
        self.path = path
        self.stream = stream
        self.frames = frames
        self.seek_error = seek_error
        self.decode_error = decode_error
        self.seek_calls = []
        self.loaded_ts = []
        self.position = 0
        self.close_calls = 0
        self.container = SimpleNamespace(close=self.close)

    def close(self):
        self.close_calls += 1

    def seek(self, timestamp, *, keyframes_only):
        self.seek_calls.append((timestamp, keyframes_only))
        if self.seek_error is not None:
            raise self.seek_error
        self.position = max(
            (i for i, frame in enumerate(self.frames) if frame["pts"] <= timestamp),
            default=0,
        )

    def __iter__(self):
        for index, frame in enumerate(self.frames[self.position :]):
            if index == 1 and self.decode_error is not None:
                raise self.decode_error
            self.loaded_ts.append(frame["pts"])
            yield frame


def _install_readers(monkeypatch, *plans):
    readers = []
    backends = []

    def factory(path, stream):
        assert len(readers) < len(plans), "Unexpected reader reopen"
        if readers:
            assert readers[-1].close_calls == 1, "Previous reader was not closed"
        reader = _Reader(path, stream, **plans[len(readers)])
        readers.append(reader)
        return reader

    monkeypatch.setattr(video_utils.torchvision, "set_video_backend", backends.append)
    monkeypatch.setattr(video_utils.torchvision.io, "VideoReader", factory)
    return readers, backends


@pytest.mark.parametrize("backend", ["pyav", "pyav_safe"])
def test_successful_seek_preserves_legacy_pixels_without_reopening(monkeypatch, backend):
    """A successful seek keeps nearest-frame selection, ordering and duplicates."""
    readers, backends = _install_readers(monkeypatch, {})
    timestamps = [0.51, 0.25, 0.5, 0.74]

    actual = video_utils.decode_video_frames(VIDEO_PATH, timestamps, 0.02, backend)

    expected = torch.stack([FRAMES[i]["data"] for i in [2, 1, 2, 3]]).float() / 255
    assert torch.equal(actual, expected)
    assert backends == ["pyav"]
    assert len(readers) == 1
    assert readers[0].seek_calls == [(0.25, True)]
    assert readers[0].loaded_ts == [0.25, 0.5, 0.75]
    assert readers[0].close_calls == 1


@pytest.mark.parametrize("failure", ["seek", "decode"])
@pytest.mark.parametrize("output_indices", [None, [3, 0, 2]])
def test_invalid_data_reopens_same_video_and_preserves_pixels(
    monkeypatch, failure, output_indices
):
    """Recovery discards partial pixels and starts a fresh reader without seeking."""
    bad_frames = [
        dict(frame, data=torch.full_like(frame["data"], 255)) for frame in FRAMES
    ]
    plan = {f"{failure}_error": _invalid_data(), "frames": bad_frames}
    readers, backends = _install_readers(monkeypatch, plan, {})
    timestamps = [0.5, 0.25, 0.5, 0.75]

    actual = video_utils.decode_video_frames(
        VIDEO_PATH, timestamps, 0.0001, "pyav_safe", output_indices=output_indices
    )

    expected = torch.stack([FRAMES[i]["data"] for i in [2, 1, 2, 3]]).float() / 255
    if output_indices is not None:
        expected = expected[output_indices]
    assert torch.equal(actual, expected)
    assert backends == ["pyav"]
    assert [reader.path for reader in readers] == [str(VIDEO_PATH)] * 2
    assert [reader.stream for reader in readers] == ["video", "video"]
    assert readers[0].seek_calls == [(0.25, True)]
    assert readers[1].seek_calls == []
    assert readers[1].loaded_ts == [0.0, 0.25, 0.5, 0.75]
    assert [reader.close_calls for reader in readers] == [1, 1]


@pytest.mark.parametrize(
    "first_ts,nearest_index",
    [(8.8125, 35), (8.875, 35), (8.9375, 36), (9.0, 36)],
)
@pytest.mark.parametrize("output_indices", [None, [1, 0, 2]])
def test_safe_retry_prunes_prefix_but_keeps_nearest_preceding_frame(
    monkeypatch, first_ts, nearest_index, output_indices
):
    """Pruning keeps nearest/tied prefix pixels without retaining the full prefix."""
    frames = [
        {"pts": index / 4, "data": torch.full((3, 2, 3), index, dtype=torch.uint8)}
        for index in range(41)
    ]
    readers, _ = _install_readers(
        monkeypatch,
        {"frames": frames, "seek_error": _invalid_data()},
        {"frames": frames},
    )
    timestamps = [9.25, first_ts, first_ts, 9.0]
    original_cdist = torch.cdist
    matched_timestamps = []

    def capture_cdist(query, loaded, **kwargs):
        matched_timestamps.append((query[:, 0].tolist(), loaded[:, 0].tolist()))
        return original_cdist(query, loaded, **kwargs)

    monkeypatch.setattr(video_utils.torch, "cdist", capture_cdist)
    actual = video_utils.decode_video_frames(
        VIDEO_PATH, timestamps, 0.13, "pyav_safe", output_indices=output_indices
    )

    expected = torch.stack(
        [frames[i]["data"] for i in [37, nearest_index, nearest_index, 36]]
    ).float() / 255
    if output_indices is not None:
        expected = expected[output_indices]
    assert torch.equal(actual, expected)
    assert matched_timestamps == [(timestamps, [8.75, 9.0, 9.25])]
    assert readers[0].seek_calls == [(first_ts, True)]
    assert readers[1].seek_calls == []
    assert readers[1].loaded_ts == [index / 4 for index in range(38)]
    assert [reader.path for reader in readers] == [str(VIDEO_PATH)] * 2
    assert [reader.close_calls for reader in readers] == [1, 1]


@pytest.mark.parametrize("recover", [False, True])
def test_safe_decode_enforces_tolerance_for_every_timestamp(monkeypatch, recover):
    """An unselected query at the strict tolerance boundary still fails closed."""
    plans = [{"seek_error": _invalid_data()}, {}] if recover else [{}]
    readers, _ = _install_readers(monkeypatch, *plans)

    with pytest.raises(RuntimeError, match="tolerance") as caught:
        video_utils.decode_video_frames(
            VIDEO_PATH, [0.25, 0.375, 0.5], 0.125, "pyav_safe", output_indices=[0, 2]
        )

    assert isinstance(caught.value.__cause__, AssertionError)
    assert str(VIDEO_PATH) in str(caught.value)
    assert len(readers) == len(plans)
    assert all(reader.close_calls == 1 for reader in readers)


@pytest.mark.parametrize("backend", ["pyav", "pyav_safe"])
@pytest.mark.parametrize("failure", ["seek", "decode"])
@pytest.mark.parametrize("error_type", [av.error.InvalidDataError, OSError, ValueError])
def test_reader_failures_are_bounded_and_always_close(
    monkeypatch, backend, failure, error_type
):
    """Only safe-mode InvalidDataError retries, and a failed retry propagates."""
    error = (
        _invalid_data()
        if error_type is av.error.InvalidDataError
        else error_type("broken video")
    )
    recover = backend == "pyav_safe" and error_type is av.error.InvalidDataError
    plans = [{f"{failure}_error": error}]
    if recover:
        plans.append({"decode_error": error})
    readers, _ = _install_readers(monkeypatch, *plans)

    with pytest.raises(RuntimeError if backend == "pyav_safe" else error_type) as caught:
        video_utils.decode_video_frames(VIDEO_PATH, [0.25, 0.75], 0.01, backend)

    if backend == "pyav_safe":
        assert str(VIDEO_PATH) in str(caught.value)
        assert caught.value.__cause__ is error
    else:
        assert caught.value is error
    assert len(readers) == len(plans)
    assert all(reader.close_calls == 1 for reader in readers)


def test_reader_open_failure_does_not_trigger_seek_recovery(monkeypatch):
    """Opening a broken file is not treated as an AV1 seek failure."""
    calls = []
    error = _invalid_data()

    def fail(path, stream):
        calls.append((path, stream))
        raise error

    monkeypatch.setattr(video_utils.torchvision, "set_video_backend", lambda _: None)
    monkeypatch.setattr(video_utils.torchvision.io, "VideoReader", fail)
    with pytest.raises(RuntimeError, match=str(VIDEO_PATH)) as caught:
        video_utils.decode_video_frames(VIDEO_PATH, [0.25], 0.01, "pyav_safe")
    assert caught.value.__cause__ is error
    assert calls == [(str(VIDEO_PATH), "video")]


def _raw_sample(index):
    return {
        "task": "fixture task",
        "action": torch.full((4, 1), float(index)),
        "observation.state": torch.full((5, 1), float(index + 1)),
        "observation.images.head": torch.stack(
            [frame["data"] for frame in FRAMES]
        ).float() / 255,
        "action_is_pad": torch.zeros(4, dtype=torch.bool),
        "observation.state_is_pad": torch.zeros(5, dtype=torch.bool),
        "observation.images.head_is_pad": torch.zeros(5, dtype=torch.bool),
    }


@pytest.fixture
def dataset_factory(monkeypatch):
    """Use real dataset constructors without disk metadata or remote access."""

    def metadata(*, repo_id, root):
        return SimpleNamespace(repo_id=repo_id, fps=4, total_episodes=1)

    class MultiDataset:
        num_frames = 8

        def __init__(self, **kwargs):
            self.options = kwargs
            self.calls = []
            self.load = _raw_sample
            self._datasets = [
                SimpleNamespace(
                    episode_data_index={
                        "from": torch.tensor([0]), "to": torch.tensor([8])
                    }
                )
            ]

        def set_during_training(self, flag):
            self.during_training = flag

        def __getitem__(self, index):
            self.calls.append(index)
            return self.load(index)

    monkeypatch.setattr(base_module, "LeRobotDatasetMetadata", metadata)
    monkeypatch.setattr(base_module, "MultiLeRobotDataset", MultiDataset)

    def factory(**options):
        return RobotVideoDataset(
            dataset_dirs=["/fixture/c2r"],
            shape_meta=OmegaConf.create(
                {
                    "images": [
                        {"key": "head", "raw_shape": [3, 2, 3], "shape": [3, 2, 3]}
                    ],
                    "state": [{"key": "default", "raw_shape": 1, "shape": 1}],
                    "action": [{"key": "default", "raw_shape": 1, "shape": 1}],
                }
            ),
            num_frames=5,
            video_size=[2, 3],
            val_set_proportion=0,
            **options,
        )

    return factory


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"strict_loading": True},
        {"video_backend": "pyav_safe"},
        {"strict_loading": True, "video_backend": "pyav_safe"},
    ],
)
def test_constructor_options_are_opt_in_and_forwarded(dataset_factory, options):
    """Both constructors retain legacy defaults and independently forward opt-ins."""
    outer = dataset_factory(**options)
    base = outer.lerobot_dataset
    for cls in (BaseLerobotDataset, RobotVideoDataset):
        signature = inspect.signature(cls)
        assert signature.parameters["video_backend"].default == "pyav"
        assert signature.parameters["strict_loading"].default is False
    assert base.strict_loading is options.get("strict_loading", False)
    assert base.video_backend == options.get("video_backend", "pyav")
    assert base.multi_dataset.options["video_backend"] == base.video_backend


@pytest.mark.parametrize("method", BASE_METHODS)
@pytest.mark.parametrize("strict", [False, True])
def test_inner_loading_only_resamples_in_legacy_mode(
    monkeypatch, dataset_factory, method, strict
):
    """All inner paths preserve strict sample identity and legacy replacement."""
    outer = dataset_factory(**({"strict_loading": True} if strict else {}))
    base = outer.lerobot_dataset
    base.return_images = False
    base._native_teacher_images_are_selected = True
    source = base.multi_dataset
    error = OSError(f"unreadable {VIDEO_PATH}")
    random_calls = []

    def load(index):
        if index == 3:
            raise error
        return _raw_sample(index)

    def random_index(size):
        assert not strict, "Strict loading must not resample"
        random_calls.append(size)
        return 6

    source.load = load
    monkeypatch.setattr(np.random, "randint", random_index)
    if strict:
        with pytest.raises(RuntimeError, match="index 3") as caught:
            getattr(base, method)(3)
        assert str(VIDEO_PATH) in str(caught.value)
        assert caught.value.__cause__ is error
        assert source.calls == [3]
        assert random_calls == []
    else:
        sample = getattr(base, method)(3)
        assert sample["idx"] == 6
        assert source.calls == [3, 6]
        assert random_calls == [8]


@pytest.mark.parametrize("method,loader", OUTER_METHODS)
@pytest.mark.parametrize("strict", [False, True])
def test_outer_loading_only_resamples_in_legacy_mode(
    monkeypatch, dataset_factory, method, loader, strict
):
    """Outer preprocessing failures cannot replace a strict sample either."""
    outer = dataset_factory(**({"strict_loading": True} if strict else {}))
    calls = []
    random_calls = []
    error = OSError(f"unreadable {VIDEO_PATH}")

    def load(index):
        calls.append(index)
        if index == 3:
            raise error
        return {"idx": index}

    def random_index(size):
        assert not strict, "Strict loading must not resample"
        random_calls.append(size)
        return 6

    monkeypatch.setattr(outer, loader, load)
    monkeypatch.setattr(np.random, "randint", random_index)
    if strict:
        with pytest.raises(OSError) as caught:
            getattr(outer, method)(3)
        assert caught.value is error
        assert calls == [3]
        assert random_calls == []
    else:
        assert getattr(outer, method)(3) == {"idx": 6}
        assert calls == [3, 6]
        assert random_calls == [8]


def _prepare_outer(outer):
    def preprocess(sample):
        return {
            "idx": sample["idx"],
            "pixel_values": sample["images"]["head"].float() / 255,
            "action": sample["action"]["default"],
            "proprio": sample["state"]["default"],
            "instruction": sample["task"],
            "action_is_pad": sample["action_is_pad"],
            "proprio_is_pad": sample["state_is_pad"],
            "image_is_pad": sample["image_is_pad"],
        }

    outer.lerobot_dataset.processor = SimpleNamespace(preprocess=preprocess)
    outer.resize_transform = lambda video: video
    outer.crop_transform = lambda video: video
    outer.normalize_transform = lambda video: video
    outer._get_cached_text_context = lambda _: (
        torch.ones(2, 3), torch.ones(2, dtype=torch.bool)
    )


@pytest.mark.parametrize("recovery_fails", [False, True])
def test_strict_full_loading_keeps_video_action_and_index_correspondence(
    monkeypatch, dataset_factory, recovery_fails
):
    """Same-file recovery crosses both dataset layers without changing the sample."""
    outer = dataset_factory(strict_loading=True, video_backend="pyav_safe")
    _prepare_outer(outer)
    source = outer.lerobot_dataset.multi_dataset
    error = _invalid_data()
    readers, _ = _install_readers(
        monkeypatch,
        {"seek_error": error},
        {"decode_error": error} if recovery_fails else {},
    )
    timestamps = [0.25, 0.5, 0.5, 0.75, 1.0]

    def load(index):
        sample = _raw_sample(index)
        sample["observation.images.head"] = video_utils.decode_video_frames(
            VIDEO_PATH, timestamps, 0.0001, source.options["video_backend"]
        )
        return sample

    source.load = load
    monkeypatch.setattr(
        np.random, "randint", lambda *_: pytest.fail("Unexpected resampling")
    )
    if recovery_fails:
        with pytest.raises(RuntimeError, match="index 3") as caught:
            outer[3]
        assert str(VIDEO_PATH) in str(caught.value)
        assert caught.value.__cause__.__cause__ is error
    else:
        data = outer[3]
        expected = torch.stack(
            [FRAMES[i]["data"] for i in [1, 2, 2, 3, 4]]
        ).float() / 255
        assert torch.equal(data["video"], expected.permute(1, 0, 2, 3))
        assert torch.equal(data["action"], torch.full((4, 1), 3.0))
        assert torch.equal(data["proprio"], torch.full((4, 1), 4.0))
    assert source.calls == [3]
    assert [reader.path for reader in readers] == [str(VIDEO_PATH)] * 2
    assert [reader.close_calls for reader in readers] == [1, 1]


@pytest.mark.parametrize("strict", [False, True])
def test_padding_preference_cannot_replace_a_strict_sample(
    monkeypatch, dataset_factory, strict
):
    """Strict identity also takes precedence over optional padding resampling."""
    outer = dataset_factory(strict_loading=strict, skip_padding_as_possible=True)
    _prepare_outer(outer)
    source = outer.lerobot_dataset.multi_dataset
    random_calls = []

    def load(index):
        sample = _raw_sample(index)
        sample["observation.images.head_is_pad"][:] = index == 3
        return sample

    def random_index(size):
        assert not strict, "Strict padding must not resample"
        random_calls.append(size)
        return 6

    source.load = load
    monkeypatch.setattr(np.random, "randint", random_index)
    data = outer[3]
    assert source.calls == ([3] if strict else [3, 6])
    assert random_calls == ([] if strict else [8])
    assert data["action"][0, 0].item() == (3 if strict else 6)
    assert bool(data["image_is_pad"].all()) is strict


@pytest.mark.parametrize("strict", [False, True])
def test_native_contract_failures_never_resample(monkeypatch, dataset_factory, strict):
    """Native-teacher contract errors still propagate outside all random fallbacks."""
    outer = dataset_factory(strict_loading=strict)
    error = RuntimeError("native contract drift")

    def fail(_data):
        raise error

    monkeypatch.setattr(outer, "_get", lambda idx: {"idx": idx})
    monkeypatch.setattr(outer, "_attach_native_teacher", fail)
    monkeypatch.setattr(
        np.random, "randint", lambda *_: pytest.fail("Unexpected resampling")
    )
    with pytest.raises(RuntimeError, match="native contract drift") as caught:
        outer[3]
    assert caught.value is error
