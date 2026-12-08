# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""ARX5 fine-tuning: the data converter, the relative-joint actions, the transfer from a pretrained model, the
benchmark config and the metrics of the offline replay."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.nn as nn
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate
from omegaconf import OmegaConf

from vr4wam.datasets.lerobot.arx5_joint14 import (
    ARX5_ARM_JOINT_INDICES,
    ARX5_GRIPPER_INDICES,
    ARX5_JOINT14_PROTOCOL,
    EXPORT_RECORD,
    audit_export,
    build_arx5_joint14_dataset,
)
from vr4wam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from vr4wam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from vr4wam.models.wan22.vr4wam import VR4WAM
from vr4wam.research.pretrain import ACTION_INTERFACE as PRETRAIN_INTERFACE
from vr4wam.research.robotwin_c2r import (
    ACTION_INTERFACES,
    JOINT_ACTION_INTERFACE,
    RELATIVE_JOINT_ACTION_INTERFACE,
)

ROOT = Path(__file__).resolve().parents[2]
TASK = "Pick up the towel on the left, fold it twice into a square, and place it on the right."


def _load_script(name: str, relative_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PREP = _load_script("prepare_arx5_joint14_under_test", "scripts/data/prepare_arx5_joint14.py")
EVAL = _load_script("arx5_offline_eval_under_test", "scripts/benchmark/arx5_offline_eval.py")


def _write_video(path: Path, num_frames: int, offset: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=30)
        stream.width, stream.height, stream.pix_fmt = 224, 224, "yuv420p"
        for index in range(num_frames):
            image = np.full((224, 224, 3), (offset + index * 3) % 256, dtype=np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _make_source(root: Path, lengths=(40, 50, 55, 60), *, with_next_state: bool = True, videos: bool = True) -> Path:
    """A small ARX5 LeRobot v2.1 export: 14 joint values, three cameras, and a text column the loader cannot read."""
    (root / "meta").mkdir(parents=True)
    (root / "meta/tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": TASK}) + "\n")
    rng = np.random.default_rng(7)
    vec14 = pa.list_(pa.float32(), 14)
    episodes, stats, offset = [], [], 0
    for episode, length in enumerate(lengths):
        state = rng.uniform(-1.0, 1.0, size=(length, 14)).astype(np.float32)
        state[:, [6, 13]] = rng.uniform(0.0, 0.08, size=(length, 2)).astype(np.float32)
        next_state = np.concatenate([state[1:], state[-1:]], axis=0)
        frame_index = np.arange(length, dtype=np.int64)
        columns = {
            "observation.state": pa.array(state.tolist(), type=vec14),
            "action": pa.array(next_state.tolist(), type=vec14),
            "note": pa.array(["ok"] * length, type=pa.string()),
            "timestamp": pa.array((frame_index / 30.0).astype(np.float32), type=pa.float32()),
            "frame_index": pa.array(frame_index, type=pa.int64()),
            "episode_index": pa.array(np.full(length, episode, dtype=np.int64)),
            "index": pa.array(np.arange(offset, offset + length, dtype=np.int64)),
            "task_index": pa.array(np.zeros(length, dtype=np.int64)),
        }
        if with_next_state:
            columns["next.observation.state"] = pa.array(next_state.tolist(), type=vec14)
        offset += length
        parquet = root / f"data/chunk-000/episode_{episode:06d}.parquet"
        parquet.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(columns), parquet)
        for camera_index, camera in enumerate(("head", "left", "right")):
            video = root / f"videos/chunk-000/observation.images.{camera}/episode_{episode:06d}.mp4"
            if videos:
                _write_video(video, length, offset=episode * 40 + camera_index * 13)
            else:
                video.parent.mkdir(parents=True, exist_ok=True)
                video.write_bytes(b"placeholder")
        episodes.append({"episode_index": episode, "tasks": [TASK], "length": length})
        image_stats = {"min": [[[0.0]]] * 3, "max": [[[1.0]]] * 3, "mean": [[[0.5]]] * 3, "std": [[[0.2]]] * 3,
                       "count": [length]}
        stats.append({"episode_index": episode, "stats": {
            "observation.state": PREP._vector_stats(state), "action": PREP._vector_stats(next_state),
            **{f"observation.images.{camera}": image_stats for camera in ("head", "left", "right")}}})
    video_feature = {"dtype": "video", "shape": [3, 224, 224], "names": ["channels", "height", "width"],
                     "info": {"video.height": 224, "video.width": 224, "video.codec": "mpeg4",
                              "video.pix_fmt": "yuv420p", "video.is_depth_map": False, "video.fps": 30,
                              "video.channels": 3, "has_audio": False}}
    vector = {"dtype": "float32", "shape": [14], "names": None}
    scalar = {"dtype": "int64", "shape": [1], "names": None}
    info = {
        "codebase_version": "v2.1", "robot_type": "arx5", "total_episodes": len(lengths), "total_frames": offset,
        "total_tasks": 1, "total_videos": 3 * len(lengths), "total_chunks": 1, "chunks_size": 1000, "fps": 30,
        "splits": {"train": f"0:{len(lengths)}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "observation.state": vector, "action": vector, "next.observation.state": vector,
            "note": {"dtype": "string", "shape": [1], "names": None},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": scalar, "episode_index": scalar, "index": scalar, "task_index": scalar,
            **{f"observation.images.{camera}": video_feature for camera in ("head", "left", "right")},
        },
    }
    (root / "meta/info.json").write_text(json.dumps(info, indent=2) + "\n")
    (root / "meta/episodes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in episodes))
    (root / "meta/episodes_stats.jsonl").write_text("".join(json.dumps(row) + "\n" for row in stats))
    return root


def _rewrite_episode(source: Path, episode: int, change) -> None:
    path = source / f"data/chunk-000/episode_{episode:06d}.parquet"
    table = pq.read_table(path)
    columns = {name: table.column(name).to_pylist() for name in table.column_names}
    change(columns)
    pq.write_table(pa.table({name: pa.array(values, type=table.schema.field(name).type)
                             for name, values in columns.items()}), path)


def _compose(*overrides):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        return compose(config_name="train", overrides=["benchmark=arx5_finetune", "finetune_checkpoint=x.pt",
                                                       *overrides])


def test_converter_keeps_every_episode_and_only_the_columns_the_loader_reads(tmp_path):
    source = _make_source(tmp_path / "source", videos=False)
    output = tmp_path / "prepared"

    record = PREP.convert(source, output)

    assert record["protocol"] == ARX5_JOINT14_PROTOCOL
    assert (record["total_source_episodes"], record["kept_episodes"], record["dropped_episodes"]) == (4, 4, 0)
    assert record["episodes"] == "all" and record["total_frames"] == 205
    assert record["episodes_compared_with_next_state"] == 4 and record["max_action_next_state_gap"] == 0.0
    assert record["arm_joint_indices"] == list(ARX5_ARM_JOINT_INDICES)
    assert record["gripper_indices"] == list(ARX5_GRIPPER_INDICES)
    info = json.loads((output / "meta/info.json").read_text())
    assert (info["total_episodes"], info["total_frames"], info["total_videos"]) == (4, 205, 12)
    assert sorted(info["features"]) == sorted([
        "observation.state", "action", "timestamp", "frame_index", "episode_index", "index", "task_index",
        "observation.images.head", "observation.images.left", "observation.images.right"])
    table = pq.read_table(output / "data/chunk-000/episode_000003.parquet")
    assert table.column_names == ["observation.state", "action", "timestamp", "frame_index", "episode_index",
                                  "index", "task_index"]
    assert table.column("index").to_pylist() == list(range(145, 205))
    link = output / "videos/chunk-000/observation.images.left/episode_000003.mp4"
    assert link.is_symlink() and link.resolve() == (source / link.relative_to(output)).resolve()
    audited = audit_export(output)
    assert audited["cameras"] == ["head", "left", "right"] and "source_episode_map" not in audited
    assert (output / "meta" / EXPORT_RECORD).is_file()


def test_converter_keeps_the_listed_episodes_in_source_order(tmp_path, monkeypatch, capsys):
    source = _make_source(tmp_path / "source", videos=False, with_next_state=False)
    listed = tmp_path / "episodes.json"
    listed.write_text("[3, 1]")
    output = tmp_path / "prepared"
    monkeypatch.setattr(sys, "argv", ["prepare_arx5_joint14.py", "--source", str(source), "--output", str(output),
                                      "--episodes", str(listed)])

    assert PREP.main() == 0

    assert "kept_episodes 2 dropped_episodes 2 total_frames 110" in capsys.readouterr().out
    record = json.loads((output / "meta" / EXPORT_RECORD).read_text())
    assert record["episodes"] == "listed with --episodes" and record["episodes_compared_with_next_state"] == 0
    assert record["source_episode_map"] == {"0": {"source_episode_index": 1, "length": 50},
                                            "1": {"source_episode_index": 3, "length": 60}}
    assert record["dropped_source_episodes"] == [{"source_episode_index": 0, "length": 40},
                                                 {"source_episode_index": 2, "length": 55}]
    second = pq.read_table(output / "data/chunk-000/episode_000001.parquet")
    assert second.column("episode_index").to_pylist() == [1] * 60
    assert second.column("index").to_pylist() == list(range(50, 110))
    original = pq.read_table(source / "data/chunk-000/episode_000003.parquet")
    assert second.column("action").to_pylist() == original.column("action").to_pylist()
    assert (output / "videos/chunk-000/observation.images.head/episode_000001.mp4").resolve() == (
        source / "videos/chunk-000/observation.images.head/episode_000003.mp4").resolve()
    rows = [json.loads(line) for line in (output / "meta/episodes.jsonl").read_text().splitlines()]
    assert [row["episode_index"] for row in rows] == [0, 1] and [row["length"] for row in rows] == [50, 60]


def test_converter_refuses_data_that_breaks_its_rules(tmp_path):
    def source(name, **kwargs):
        return _make_source(tmp_path / name, videos=False, **kwargs)

    def shifted_action(columns):
        columns["action"][5] = [value + 0.01 for value in columns["action"][5]]

    def broken_frames(columns):
        columns["frame_index"][7] = 99

    bad = source("action")
    _rewrite_episode(bad, 2, shifted_action)
    with pytest.raises(ValueError, match="action != next.observation.state"):
        PREP.convert(bad, tmp_path / "out_action")

    bad = source("frames")
    _rewrite_episode(bad, 1, broken_frames)
    with pytest.raises(ValueError, match="frame_index is not contiguous"):
        PREP.convert(bad, tmp_path / "out_frames")

    with pytest.raises(ValueError, match=r"only 20 frames \(< 33\)"):
        PREP.convert(source("short", lengths=(40, 20)), tmp_path / "out_short")

    bad = source("robot")
    info = json.loads((bad / "meta/info.json").read_text())
    (bad / "meta/info.json").write_text(json.dumps({**info, "robot_type": "franka"}))
    with pytest.raises(ValueError, match="Expected robot_type='arx5'"):
        PREP.convert(bad, tmp_path / "out_robot")

    bad = source("video")
    (bad / "videos/chunk-000/observation.images.right/episode_000002.mp4").unlink()
    with pytest.raises(FileNotFoundError, match="Missing video for source episode 2"):
        PREP.convert(bad, tmp_path / "out_video")

    good = source("good")
    with pytest.raises(ValueError, match="does not have"):
        PREP.convert(good, tmp_path / "out_unknown", episodes=[1, 9])
    with pytest.raises(ValueError, match="distinct episode indices"):
        PREP.convert(good, tmp_path / "out_twice", episodes=[1, 1])
    PREP.convert(good, tmp_path / "out_good")
    with pytest.raises(FileExistsError):
        PREP.convert(good, tmp_path / "out_good")
    with pytest.raises(ValueError, match="not a prepared ARX5 joint export"):
        audit_export(good)


def test_benchmark_config_is_the_relative_joint_recipe():
    """24k steps on 488 episodes; 14 joint values in a 26-D action; arm joints relative, grippers absolute;
    per-step z-score statistics; no color jitter."""
    for overrides in (("space=wan_vae",), ("space=vjepa21",),
                      ("space=vjepa21", "space2=wan_vae", "coupling=feature_forcing")):
        cfg = _compose(*overrides)
        assert (cfg.max_steps, cfg.save_every, cfg.batch_size) == (24000, 4000, 4)
        assert cfg.model._target_ == "vr4wam.research.robotwin_c2r.create_robotwin26_vr4wam"
        assert cfg.model.action_interface == "relative_joint"
        assert (cfg.model.proprio_dim, cfg.model.action_dit_config.action_dim) == (14, 26)
        train = cfg.data.train
        assert train._target_ == "vr4wam.datasets.lerobot.arx5_joint14.build_arx5_joint14_dataset"
        assert train.episodes_per_task == 488 and train.pretrained_norm_stats is None
        assert train.concat_multi_camera == "robotwin" and list(train.video_size) == [384, 320]
        assert [image.key for image in train.shape_meta.images] == ["head", "left", "right"]
        assert train.get("color_jitter") is None
        processor = train.processor
        assert (processor.action_output_dim, processor.proprio_output_dim) == (26, 14)
        assert processor.use_stepwise_action_norm is True and processor.norm_default_mode == "z-score"
        (transform,) = processor.action_state_transforms
        assert tuple(transform.relative_indices) == ARX5_ARM_JOINT_INDICES
    assert ACTION_INTERFACES["relative_joint"] == RELATIVE_JOINT_ACTION_INTERFACE
    assert RELATIVE_JOINT_ACTION_INTERFACE["name"] == EVAL.ACTION_INTERFACE
    assert (RELATIVE_JOINT_ACTION_INTERFACE["active_dim"], RELATIVE_JOINT_ACTION_INTERFACE["proprio_dim"]) == (14, 14)


def test_dataset_sample_statistics_and_decoded_actions(tmp_path, monkeypatch):
    """The prepared export through the config's dataset and processor: one training sample, the statistics file,
    and normalized relative actions decoded back to the recorded joint targets by the replay's decode path."""
    prepared = tmp_path / "prepared"
    PREP.convert(_make_source(tmp_path / "source"), prepared)
    work_dir = tmp_path / "run"
    work_dir.mkdir()
    monkeypatch.setattr("vr4wam.utils.misc.get_work_dir", lambda: str(work_dir))
    text_cache = tmp_path / "text"
    text_cache.mkdir()
    prompt = DEFAULT_PROMPT.format(task=TASK)
    torch.save({"context": torch.zeros(128, 4096, dtype=torch.bfloat16), "mask": torch.ones(128, dtype=torch.bool)},
               text_cache / f"{hashlib.sha256(prompt.encode('utf-8')).hexdigest()}.t5_len128.wan22ti2v5b.pt")
    cfg = _compose("space=wan_vae", f"arx5.dataset_dirs=[{prepared}]", "arx5.train_episodes=3",
                   f"arx5.text_cache={text_cache}")
    data_cfg = OmegaConf.create(OmegaConf.to_container(cfg.data.train, resolve=True))

    dataset = instantiate(data_cfg)

    assert dataset.arx5_export["kept_episodes"] == 4
    assert json.loads((work_dir / "arx5_export.json").read_text())["protocol"] == ARX5_JOINT14_PROTOCOL
    sample = dataset[0]
    assert tuple(sample["video"].shape) == (3, 9, 384, 320)
    assert tuple(sample["action"].shape) == (32, 26) and tuple(sample["proprio"].shape) == (32, 14)
    assert not bool(sample["action_dim_is_pad"][:14].any()) and bool(sample["action_dim_is_pad"][14:].all())
    assert sample["prompt"] == prompt

    processor = instantiate(data_cfg.processor).eval()
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(work_dir / "dataset_stats.json")))
    state, action, frame_index, videos = EVAL.read_episode(prepared, 0)
    assert sorted(videos) == ["head", "left", "right"] and frame_index.tolist() == list(range(40))
    start = 5
    processed = processor.preprocess_without_images({
        "action": {"default": torch.as_tensor(action[start:start + 32], dtype=torch.float32)},
        "state": {"default": torch.as_tensor(state[start:start + 33], dtype=torch.float32)},
        "action_is_pad": torch.zeros(32, dtype=torch.bool), "state_is_pad": torch.zeros(33, dtype=torch.bool),
        "image_is_pad": torch.zeros(33, dtype=torch.bool), "images": {}, "instruction": TASK, "idx": start,
    })
    assert tuple(processed["action"].shape) == (32, 26) and tuple(processed["proprio"].shape) == (33, 14)
    transform = EVAL.relative_joint_transform(RELATIVE_JOINT_ACTION_INTERFACE, processor.action_state_transforms)
    policy = SimpleNamespace(processor=processor, transform=transform)
    decoded = EVAL.Arx5Policy.decode_action(policy, processed["action"], state[start])
    errors = EVAL.chunk_errors(decoded, action[start:start + 32])
    assert errors["joint_mae_deg"].max() < 1e-4 and errors["gripper_mae_mm"].max() < 1e-4

    with pytest.raises(ValueError, match="exactly one prepared ARX5 joint export"):
        build_arx5_joint14_dataset([str(prepared), str(prepared)])


def test_actions_are_relative_on_the_arm_joints_only():
    (transform,) = instantiate(_compose("space=wan_vae").data.train.processor.action_state_transforms)
    state, action = torch.randn(33, 14), torch.randn(32, 14)

    relative = transform.forward({"state": {"default": state.clone()}, "action": {"default": action.clone()}})

    arms, grippers = list(ARX5_ARM_JOINT_INDICES), list(ARX5_GRIPPER_INDICES)
    assert torch.equal(relative["state"]["default"], state)
    assert torch.equal(relative["action"]["default"][:, grippers], action[:, grippers])
    assert torch.allclose(relative["action"]["default"][:, arms], action[:, arms] - state[:1, arms], atol=1e-6)
    assert torch.allclose(transform.decode(relative["action"]["default"], state[0]), action, atol=1e-6)


def test_replay_metrics_are_degrees_and_millimetres_and_merge_across_shards():
    target = np.zeros((32, 14))
    predicted = target.copy()
    predicted[:, list(ARX5_ARM_JOINT_INDICES)] += np.radians(2.0)
    predicted[:, 6] += 0.003  # left gripper: 3 mm
    errors = EVAL.chunk_errors(predicted, target)
    assert np.allclose(errors["joint_mae_deg"], 2.0) and np.allclose(errors["joint_max_deg"], 2.0)
    assert np.allclose(errors["gripper_mae_mm"][:, 0], 3.0) and np.allclose(errors["gripper_mae_mm"][:, 1], 0.0)

    rng = np.random.default_rng(123)
    windows = []
    for window in range(6):
        recorded = rng.uniform(-1.0, 1.0, size=(32, 14))
        sampled = recorded + rng.normal(0.0, 0.02, size=(32, 14))
        hold = np.repeat(recorded[:1], 32, axis=0)
        windows.append({
            "episode": window % 2, "start": window * 15, "window": window,
            "model": {key: value.tolist() for key, value in EVAL.chunk_errors(sampled, recorded).items()},
            "hold_still": {key: value.tolist() for key, value in EVAL.chunk_errors(hold, recorded).items()},
        })
    merged = EVAL.merge_windows(windows)
    odd_then_even = [w for w in windows if w["window"] % 2] + [w for w in windows if not w["window"] % 2]
    assert merged == EVAL.merge_windows(odd_then_even)
    assert sorted(merged["per_episode"]) == ["0", "1"] and merged["per_episode"]["0"]["windows"] == 3
    assert set(merged["model"]["joint_mae_deg"]) == {"mean_chunk", "step_1", "step_8", "step_16", "step_32",
                                                     "left_mean_chunk", "right_mean_chunk"}
    assert merged["model"]["joint_mae_deg"]["mean_chunk"] < merged["hold_still"]["joint_mae_deg"]["mean_chunk"]


def test_replay_needs_the_relative_joint_model_and_processor():
    (transform,) = instantiate(_compose("space=wan_vae").data.train.processor.action_state_transforms)
    assert EVAL.relative_joint_transform(RELATIVE_JOINT_ACTION_INTERFACE, [transform]) is transform
    with pytest.raises(ValueError, match="Expected a model with the action interface 'arx5_reljoint14_26d_v1'"):
        EVAL.relative_joint_transform(JOINT_ACTION_INTERFACE, [transform])
    with pytest.raises(ValueError, match="Expected the relative-joint processor"):
        EVAL.relative_joint_transform(RELATIVE_JOINT_ACTION_INTERFACE, [])


class _Expert(nn.Module):
    def __init__(self, action_dim: int | None, hidden_dim: int = 16):
        super().__init__()
        self.block = nn.Linear(hidden_dim, hidden_dim)
        if action_dim is not None:
            self.action_dim = action_dim
            self.action_encoder = nn.Linear(action_dim, hidden_dim)
            self.head = nn.Linear(hidden_dim, action_dim)


class _Model(nn.Module):
    """A small model that runs the real ``VR4WAM.load_checkpoint``."""

    def __init__(self, proprio_dim: int, action_interface: dict, seed: int):
        super().__init__()
        torch.manual_seed(seed)
        self.mot = nn.Module()
        self.mot.mixtures = nn.ModuleDict({"video": _Expert(None), "action": _Expert(26)})
        self.action_expert = self.mot.mixtures["action"]
        self.proprio_encoder = nn.Linear(proprio_dim, 16)
        self.injection = self.multiview = self.proprio_interface = None
        self.model_variant = "predictive_prefill"
        self.action_interface = dict(action_interface)

    load_checkpoint = VR4WAM.load_checkpoint

    def payload(self) -> dict:
        return {"mot": self.mot.state_dict(), "proprio_encoder": self.proprio_encoder.state_dict(),
                "model_variant": self.model_variant, "action_interface": self.action_interface}


def test_pretrained_model_transfers_whole_except_the_proprio_projection(tmp_path):
    """Pretraining has 26 action dimensions and a 20-D proprio input. The ARX5 policy keeps the 26 dimensions, so
    every weight is loaded; only the 14-D proprio projection starts fresh. A fine-tuned checkpoint reloads exactly,
    and never into or from a model with absolute joint actions."""
    pretrained = _Model(20, PRETRAIN_INTERFACE, seed=0)
    torch.save(pretrained.payload(), tmp_path / "pretrained.pt")
    policy = _Model(14, RELATIVE_JOINT_ACTION_INTERFACE, seed=1)
    fresh_proprio = {key: value.clone() for key, value in policy.proprio_encoder.state_dict().items()}

    policy.load_checkpoint(str(tmp_path / "pretrained.pt"), optimizer=None, reset_proprio=True)

    for key, value in pretrained.mot.state_dict().items():
        assert torch.equal(policy.mot.state_dict()[key], value), f"{key} was not loaded"
    for key, value in fresh_proprio.items():
        assert torch.equal(policy.proprio_encoder.state_dict()[key], value)
    with pytest.raises(ValueError, match="interface mismatch"):  # evaluation and resume never reset anything
        _Model(14, RELATIVE_JOINT_ACTION_INTERFACE, seed=2).load_checkpoint(str(tmp_path / "pretrained.pt"))

    torch.save(policy.payload(), tmp_path / "arx5.pt")
    reloaded = _Model(14, RELATIVE_JOINT_ACTION_INTERFACE, seed=3)
    reloaded.load_checkpoint(str(tmp_path / "arx5.pt"))
    for key, value in policy.proprio_encoder.state_dict().items():
        assert torch.equal(reloaded.proprio_encoder.state_dict()[key], value)
    absolute = _Model(14, JOINT_ACTION_INTERFACE, seed=4)
    with pytest.raises(ValueError, match="interface mismatch"):
        absolute.load_checkpoint(str(tmp_path / "arx5.pt"))
    torch.save(absolute.payload(), tmp_path / "absolute.pt")
    with pytest.raises(ValueError, match="interface mismatch"):
        reloaded.load_checkpoint(str(tmp_path / "absolute.pt"))
