# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""CPU checks for the fixed AGIbot future-state source and WAM data bridge."""

import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from vr4wam.datasets.lerobot.agibot_dataset import (
    ACTION_LAYOUT,
    FIELD_SHAPES,
    AgiBotWindowDataset,
    encode_episode,
)


def arrays(frames=36, offset=0):
    result = {}
    for key, shape in FIELD_SHAPES.items():
        value = np.arange(frames, dtype=np.float32).reshape((frames,) + (1,) * len(shape))
        result[key] = np.broadcast_to(value + offset, (frames, *shape)).copy()
    result["observation.states.end.orientation"][:] = [0, 0, 0, 1]
    result["actions.effector.position"] /= 100
    result["observation.states.effector.position"] += 35
    return result


SHAPE_META = {
    "images": [{"key": "head", "raw_shape": [3, 16, 16], "shape": [3, 16, 16]}],
    "action": [{"key": "default", "raw_shape": 26, "shape": 26}],
    "state": [{"key": "default", "raw_shape": 20, "shape": 20}],
}


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "data"
    task = root / "task_1"
    (task / "meta").mkdir(parents=True)
    (task / "data/chunk-000").mkdir(parents=True)
    info = {
        "fps": 30, "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {"observation.images.head": {"dtype": "video"}},
    }
    (task / "meta/info.json").write_text(json.dumps(info))
    records = []
    for index, offset in ((0, 0), (1, 1000)):
        columns = {key: value.tolist() for key, value in arrays(offset=offset).items()}
        columns.update(episode_index=[index] * 36, frame_index=list(range(36)),
                       timestamp=(np.arange(36) / 30).tolist())
        pq.write_table(pa.table(columns), task / info["data_path"].format(episode_chunk=0, episode_index=index))
        records.append({"episode_index": index, "length": 36, "tasks": ["Pick up the cup."]})
    manifest = {
        "tasks": [{"dataset": "task_1", "train": records[:1], "validation": records[1:]}],
        "totals": {side: {"episodes": 1, "frames": 36, "unpadded_window_starts": 4}
                   for side in ("train", "validation")},
    }
    manifest_path = tmp_path / "split.json"
    manifest_path.write_text(json.dumps(manifest))
    return dict(data_root=root, manifest_path=manifest_path, shape_meta=deepcopy(SHAPE_META))


def test_targets_use_future_state_but_current_commands():
    """EEF fields are not read from the copied action columns."""
    values = arrays()
    values["actions.end.position"] = np.full((36, 2, 3), -999)
    action, proprio = encode_episode(values)
    assert action.shape == (35, 26)
    assert proprio.shape == (36, 20)
    torch.testing.assert_close(action[:, :3], torch.tensor(values["observation.states.end.position"][1:, 0]))
    torch.testing.assert_close(action[:, 10:13], torch.tensor(values["observation.states.end.position"][1:, 1]))
    torch.testing.assert_close(action[:, 9], torch.tensor(values["actions.effector.position"][:-1, 0]))
    torch.testing.assert_close(action[:, 19], torch.tensor(values["actions.effector.position"][:-1, 1]))
    torch.testing.assert_close(action[:, 20:22], torch.tensor(values["actions.robot.velocity"][:-1]))
    torch.testing.assert_close(action[:, 22:24], torch.tensor(values["observation.states.waist.position"][1:]))
    torch.testing.assert_close(action[:, 24:26], torch.tensor(values["observation.states.head.position"][1:]))
    torch.testing.assert_close(proprio[:, 14:16], torch.tensor(values["observation.states.effector.position"]))


def test_quaternion_convention_sign_and_scale():
    """xyzw identity and a 90-degree Z rotation follow the repo's row convention."""
    values = arrays()
    action, _ = encode_episode(values)
    torch.testing.assert_close(action[0, 3:9], torch.tensor([1., 0., 0., 0., 1., 0.]))
    values["observation.states.end.orientation"][:] = [0, 0, np.sqrt(0.5), np.sqrt(0.5)]
    positive, _ = encode_episode(values)
    values["observation.states.end.orientation"] *= -2
    negative, _ = encode_episode(values)
    torch.testing.assert_close(positive, negative)
    torch.testing.assert_close(positive[0, 3:9], torch.tensor([0., -1., 0., 1., 0., 0.]), atol=1e-6, rtol=0)


@pytest.mark.parametrize("problem", ["nan", "zero_quaternion", "shape"])
def test_invalid_required_targets_fail(problem):
    """Malformed state targets fail instead of silently using another episode."""
    values = arrays()
    if problem == "nan":
        values["observation.states.end.position"][0, 0, 0] = np.nan
    elif problem == "zero_quaternion":
        values["observation.states.end.orientation"][0] = 0
    else:
        values["actions.robot.velocity"] = np.zeros((36, 3))
    with pytest.raises(ValueError):
        encode_episode(values)


def test_fixed_split_last_window_and_no_future_proprio(source):
    """All four valid starts are retained; neither padding nor future proprio leaks."""
    dataset = AgiBotWindowDataset(**source, split="train")
    assert len(dataset) == 4
    assert dataset.locate(3) == (0, 3)
    sample = dataset.raw_window(3)
    assert sample["action"]["default"].shape == (32, 26)
    assert sample["action"]["default"][0, 0].item() == 4
    assert sample["action"]["default"][-1, 0].item() == 35
    assert sample["action"]["default"][-1, 20].item() == 34
    assert torch.all(sample["state"]["default"][:, 0] == 3)
    assert sample["observation.states.end.position"].shape == (2, 3)
    assert torch.all(sample["observation.states.end.position"] == 3)
    torch.testing.assert_close(sample["observation.states.end.orientation"],
                               torch.tensor([[0., 0., 0., 1.], [0., 0., 0., 1.]]))
    for name in ("action_is_pad", "state_is_pad", "image_is_pad"):
        assert not sample[name].any()
    with pytest.raises(IndexError):
        dataset.raw_window(4)
    with pytest.raises(IndexError):
        dataset.raw_window(-1)
    val = AgiBotWindowDataset(**source, split="validation")
    assert val.raw_window(0)["action"]["default"][0, 0].item() == 1001


def test_overlap_rejected(source):
    """A validation episode cannot also appear in training."""
    path = source["manifest_path"]
    manifest = json.loads(path.read_text())
    manifest["tasks"][0]["validation"] = manifest["tasks"][0]["train"]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Repeated"):
        AgiBotWindowDataset(**source, split="train")


def test_stats_only_use_train_and_validate_provenance(source):
    """The large validation offset must not influence normalization."""
    train = AgiBotWindowDataset(**source, split="train")
    val = AgiBotWindowDataset(**source, split="validation")
    processor = SimpleNamespace(action_state_transforms=None, use_stepwise_action_norm=False,
                                norm_default_mode="min/max")
    stats = train.get_dataset_stats(processor)
    train.validate_dataset_stats(stats)
    val.validate_dataset_stats(stats)
    assert stats["action"]["default"]["global_max"][0].item() == 35
    assert stats["action"]["default"]["global_mean"][0].item() == 18
    assert stats["state"]["default"]["global_max"][0].item() == 3
    with pytest.raises(ValueError, match="train only"):
        val.get_dataset_stats(processor)
    bad = deepcopy(stats)
    bad["agibot_train_episodes"] = [["task_1", 1]]
    with pytest.raises(ValueError, match="training protocol"):
        val.validate_dataset_stats(bad)


def test_existing_stats_serialization_roundtrip(source, tmp_path):
    """Use the same dataset_stats.json serializer as released VR4WAM."""
    from vr4wam.datasets.lerobot.utils.normalizer import (
        load_dataset_stats_from_json,
        save_dataset_stats_to_json,
    )

    train = AgiBotWindowDataset(**source, split="train")
    stats = train.get_dataset_stats(SimpleNamespace(action_state_transforms=None,
        use_stepwise_action_norm=False, norm_default_mode="min/max"))
    path = tmp_path / "stats.json"
    save_dataset_stats_to_json(stats, path)
    train.validate_dataset_stats(load_dataset_stats_from_json(path))


def test_outer_dataset_does_not_replace_io_failures():
    """AGIbot preserves the requested held-out window even when IO fails."""
    from vr4wam.datasets.lerobot.robot_video_dataset import RobotVideoDataset

    outer = RobotVideoDataset.__new__(RobotVideoDataset)
    outer.lerobot_dataset = SimpleNamespace(strict_loading=True)
    calls = []
    def fail(index):
        calls.append(index)
        raise OSError("unavailable source")
    outer._get = fail
    with pytest.raises(OSError, match="unavailable source"):
        outer[3]
    assert calls == [3]


def test_action_layout_covers_exactly_26_dimensions():
    """Metric groups cover each output dimension once."""
    assert [i for begin, end in ACTION_LAYOUT.values() for i in range(begin, end)] == list(range(26))


def test_robot_video_dataset_bridge(source, tmp_path, monkeypatch):
    """The existing processor yields the expected video/action/context payload."""
    import hashlib

    from omegaconf import OmegaConf

    from vr4wam.datasets.lerobot.lerobot.datasets import video_utils
    from vr4wam.datasets.lerobot.processors.vr4wam_processor import VR4WAMProcessor
    from vr4wam.datasets.lerobot.robot_video_dataset import (
        DEFAULT_PROMPT,
        RobotVideoDataset,
    )
    from vr4wam.datasets.lerobot.transforms.action_state_merger import ConcatLeftAlign
    from vr4wam.datasets.lerobot.transforms.image import ToTensor
    from vr4wam.datasets.lerobot.utils.normalizer import save_dataset_stats_to_json

    raw = AgiBotWindowDataset(**source, split="train")
    processor = VR4WAMProcessor(
        shape_meta=OmegaConf.create(SHAPE_META), num_obs_steps=33, num_output_cameras=1,
        action_output_dim=26, proprio_output_dim=20, action_state_transforms=None,
        use_stepwise_action_norm=False, norm_default_mode="min/max", norm_exception_mode=None,
        action_state_merger=ConcatLeftAlign(), train_transforms=[ToTensor()], val_transforms=[ToTensor()],
    )
    stats = raw.get_dataset_stats(processor)
    stats_path = tmp_path / "input_stats.json"
    save_dataset_stats_to_json(stats, stats_path)
    from vr4wam.utils import misc
    monkeypatch.setattr(misc, "get_work_dir", lambda: str(tmp_path))
    prompt = DEFAULT_PROMPT.format(task="Pick up the cup.")
    cache_name = hashlib.sha256(prompt.encode()).hexdigest() + ".t5_len128.wan22ti2v5b.pt"
    torch.save({"context": torch.ones(128, 4096), "mask": torch.ones(128, dtype=torch.bool)}, tmp_path / cache_name)
    decode_calls = []
    def decode(path, timestamps, tolerance_s, backend):
        decode_calls.append((str(path), timestamps))
        return torch.full((len(timestamps), 3, 16, 16), 128 / 255)
    monkeypatch.setattr(video_utils, "decode_video_frames", decode)
    dataset = RobotVideoDataset(
        dataset_dirs=raw.dataset_dirs, shape_meta=OmegaConf.create(SHAPE_META),
        num_frames=33, action_video_freq_ratio=4, video_size=[16, 16],
        processor=processor, is_training_set=True, pretrained_norm_stats=str(stats_path),
        text_embedding_cache_dir=str(tmp_path), base_dataset=raw,
    )
    sample = dataset[3]
    assert sample["video"].shape == (3, 9, 16, 16)
    assert sample["action"].shape == (32, 26)
    assert sample["proprio"].shape == (32, 20)
    assert sample["context"].shape == (128, 4096)
    assert not any(key.startswith("observation.states.end.") for key in sample)
    assert torch.all(sample["proprio"] == sample["proprio"][:1])
    assert len(decode_calls[0][1]) == 33
    assert decode_calls[0][1][0] == pytest.approx(3 / 30)
    assert decode_calls[0][1][-1] == pytest.approx(35 / 30)
    raw_actions = processor.normalizer.normalizers["action"]["default"].backward(sample["action"])
    torch.testing.assert_close(raw_actions, raw.raw_window(3)["action"]["default"], atol=1e-5, rtol=1e-5)


def test_default_source_constructor_is_unchanged(monkeypatch):
    """Without base_dataset the released BaseLerobotDataset path is still used."""
    from omegaconf import OmegaConf

    from vr4wam.datasets.lerobot import robot_video_dataset as module

    calls = []
    original = SimpleNamespace(episode_subset_protocol=None, _set_return_images=lambda value: None)
    def factory(**kwargs):
        calls.append(kwargs)
        return original
    monkeypatch.setattr(module, "BaseLerobotDataset", factory)
    wrapper = module.RobotVideoDataset(
        dataset_dirs=["legacy"], shape_meta=OmegaConf.create(SHAPE_META), num_frames=33,
    )
    assert wrapper.lerobot_dataset is original
    assert calls[0]["obs_size"] == 33
    assert calls[0]["action_size"] == 32
    assert calls[0]["dataset_dirs"] == ["legacy"]
    assert calls[0]["global_sample_stride"] == 1


def test_image_free_loading_preserves_requested_window():
    """Cached-latent metadata loading must not replace a failed val sample."""
    from vr4wam.datasets.lerobot.robot_video_dataset import RobotVideoDataset

    wrapper = RobotVideoDataset.__new__(RobotVideoDataset)
    wrapper.lerobot_dataset = SimpleNamespace(strict_loading=True)
    calls = []
    def fail(index):
        calls.append(index)
        raise OSError("unavailable numeric source")
    wrapper._get_without_video_once = fail
    with pytest.raises(OSError, match="unavailable numeric source"):
        wrapper.get_without_video(2)
    assert calls == [2]


def test_numeric_preparation_cli(source, tmp_path):
    """The runnable preparation command checks both splits and exports train stats."""
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).resolve().parents[2] / "scripts/data/prepare_agibot_dataset.py"
    report_path = tmp_path / "report.json"
    stats_path = tmp_path / "stats.json"
    subprocess.run([
        sys.executable, str(script), "--data-root", str(source["data_root"]),
        "--manifest", str(source["manifest_path"]), "--output", str(report_path),
        "--check-episodes", "1", "--stats-output", str(stats_path),
    ], check=True, capture_output=True, text=True)
    report = json.loads(report_path.read_text())
    assert report["splits"]["train"]["windows"] == 4
    assert report["splits"]["validation"]["windows"] == 4
    assert len(report["splits"]["validation"]["checked"]) == 3
    stats = json.loads(stats_path.read_text())
    assert stats["action"]["default"]["global_max"][0] == 35


def test_stats_publication_never_overwrites_existing_output(tmp_path):
    """A racing writer must keep the first complete artifact intact."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "scripts/data/prepare_agibot_dataset.py"
    spec = importlib.util.spec_from_file_location("agibot_prepare", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    output = tmp_path / "stats.json"
    module.write_stats_once({"value": torch.tensor([1.])}, output)
    before = output.read_bytes()
    with pytest.raises(FileExistsError):
        module.write_stats_once({"value": torch.tensor([2.])}, output)
    assert output.read_bytes() == before
    assert not list(tmp_path.glob(".agibot-stats-*"))


@pytest.mark.parametrize("workers", [2, 8])
def test_parallel_numeric_stats_match_serial_without_validation_leakage(source, tmp_path, workers):
    import subprocess
    import sys
    from pathlib import Path

    manifest = json.loads(source["manifest_path"].read_text())
    for index, frames, offset in ((2, 47, 100), (3, 41, 200)):
        columns = {key: value.tolist() for key, value in arrays(frames=frames, offset=offset).items()}
        columns.update(episode_index=[index] * frames, frame_index=list(range(frames)),
                       timestamp=(np.arange(frames) / 30).tolist())
        pq.write_table(pa.table(columns), source["data_root"] / f"task_1/data/chunk-000/episode_{index:06d}.parquet")
        manifest["tasks"][0]["train"].append({"episode_index": index, "length": frames, "tasks": ["Pick up the cup."]})
    manifest["totals"]["train"] = {"episodes": 3, "frames": 124, "unpadded_window_starts": 28}
    source["manifest_path"].write_text(json.dumps(manifest))
    dataset = AgiBotWindowDataset(**source, split="train")
    processor = SimpleNamespace(action_state_transforms=None, use_stepwise_action_norm=False,
                                norm_default_mode="min/max")
    expected = dataset.get_dataset_stats(processor)
    script = Path(__file__).resolve().parents[2] / "scripts/data/prepare_agibot_dataset.py"
    output = tmp_path / "parallel-stats.json"
    subprocess.run([
        sys.executable, str(script), "--data-root", str(source["data_root"]),
        "--manifest", str(source["manifest_path"]), "--output", str(tmp_path / "parallel-report.json"),
        "--stats-output", str(output), "--stats-workers", str(workers), "--check-episodes", "1",
    ], check=True, capture_output=True, text=True)
    actual = json.loads(output.read_text())
    for category in ("action", "state"):
        for name, value in expected[category]["default"].items():
            tolerance = 0 if name in ("global_min", "global_max") else 1e-6
            torch.testing.assert_close(torch.tensor(actual[category]["default"][name]), value,
                                       atol=tolerance, rtol=tolerance)
    for key in expected.keys() - {"action", "state"}:
        assert actual[key] == expected[key]
    assert actual["action"]["default"]["global_max"][0] == 240


def test_parallel_stats_worker_failure_does_not_publish(source, tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    manifest = json.loads(source["manifest_path"].read_text())
    manifest["tasks"][0]["train"].append({"episode_index": 2, "length": 36, "tasks": ["Pick up the cup."]})
    manifest["totals"]["train"] = {"episodes": 2, "frames": 72, "unpadded_window_starts": 8}
    source["manifest_path"].write_text(json.dumps(manifest))
    script = Path(__file__).resolve().parents[2] / "scripts/data/prepare_agibot_dataset.py"
    stats = tmp_path / "failed-stats.json"
    result = subprocess.run([
        sys.executable, str(script), "--data-root", str(source["data_root"]),
        "--manifest", str(source["manifest_path"]), "--output", str(tmp_path / "failed-report.json"),
        "--stats-output", str(stats), "--stats-workers", "2", "--check-episodes", "1",
    ], capture_output=True, text=True, check=False)
    assert result.returncode != 0 and "episode_000002.parquet" in result.stderr
    assert not stats.exists()


def test_source_payload_check_includes_both_wrist_cameras(source):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "scripts/data/prepare_agibot_dataset.py"
    spec = importlib.util.spec_from_file_location("agibot_file_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    dataset = AgiBotWindowDataset(**source, split="train")
    with pytest.raises(FileNotFoundError, match="head"):
        module.check_source_files(dataset)
    for camera in ("head", "hand_left", "hand_right"):
        video = source["data_root"] / f"task_1/videos/chunk-000/observation.images.{camera}/episode_000000.mp4"
        video.parent.mkdir(parents=True, exist_ok=True)
        video.write_bytes(b"payload")
    assert module.check_source_files(dataset) == 4
    video.write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="hand_right"):
        module.check_source_files(dataset)
