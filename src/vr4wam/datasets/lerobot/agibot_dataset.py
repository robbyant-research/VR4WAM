# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Fixed-episode AgiBot windows with achieved-state action supervision."""

from __future__ import annotations

import hashlib
import json
from bisect import bisect_right
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from .transforms.rotation import PoseRotationTransform
from . import openwam80

ACTION_DIM = 26
PROPRIO_DIM = 20
ACTION_LAYOUT = {
    "left_xyz": (0, 3),
    "left_rotation6d": (3, 9),
    "left_gripper_command": (9, 10),
    "right_xyz": (10, 13),
    "right_rotation6d": (13, 19),
    "right_gripper_command": (19, 20),
    "base_command": (20, 22),
    "waist_state": (22, 24),
    "head_state": (24, 26),
}
FIELD_SHAPES = {
    "observation.states.end.position": (2, 3),
    "observation.states.end.orientation": (2, 4),
    "observation.states.joint.position": (14,),
    "observation.states.effector.position": (2,),
    "observation.states.waist.position": (2,),
    "observation.states.head.position": (2,),
    "actions.effector.position": (2,),
    "actions.robot.velocity": (2,),
}


def encode_episode(arrays: dict, *, proprio_interface=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Return N-1 transition targets and N current-state proprio vectors."""
    values = {key: torch.as_tensor(arrays[key], dtype=torch.float32) for key in FIELD_SHAPES}
    frames = len(values["observation.states.end.position"])
    if frames < 2:
        raise ValueError("AgiBot needs at least two frames for future-state targets")
    for key, shape in FIELD_SHAPES.items():
        value = values[key]
        if tuple(value.shape) != (frames, *shape) or not torch.isfinite(value).all():
            raise ValueError(f"Invalid {key}: expected {(frames, *shape)}, got {tuple(value.shape)}")
    position = values["observation.states.end.position"]
    quaternion = values["observation.states.end.orientation"]
    if (torch.linalg.vector_norm(quaternion, dim=-1) < 1e-6).any():
        raise ValueError("Zero-norm EEF quaternion")
    # Reuse the repo's xyzw -> matrix -> row-major rotation-6D convention.
    pose = PoseRotationTransform("quaternion_to_rotation_6d", {})._forward(
        torch.cat((position, quaternion), dim=-1)
    )
    gripper = values["actions.effector.position"]
    waist = values["observation.states.waist.position"]
    head = values["observation.states.head.position"]
    action = torch.cat(
        (
            pose[1:, 0], gripper[:-1, 0:1],
            pose[1:, 1], gripper[:-1, 1:2],
            values["actions.robot.velocity"][:-1], waist[1:], head[1:],
        ), dim=-1,
    )
    if proprio_interface == openwam80.INTERFACE:
        if openwam80.STATE_BASE_KEY in arrays:
            state_base = torch.as_tensor(arrays[openwam80.STATE_BASE_KEY], dtype=torch.float32)
            if state_base.shape != (frames, 2) or not torch.isfinite(state_base).all():
                raise ValueError("Invalid measured base velocity")
            values[openwam80.STATE_BASE_KEY] = state_base
        return openwam80.encode(values)
    if proprio_interface is None:
        proprio = torch.cat(
            (values["observation.states.joint.position"],
             values["observation.states.effector.position"], waist, head), dim=-1,
        )
    else:
        raise ValueError(f"Unknown proprio interface: {proprio_interface}")
    return action, proprio


class AgiBotWindowDataset(torch.utils.data.Dataset):
    """Raw source for RobotVideoDataset; no source edits or random IO retries."""

    strict_loading = True
    episode_subset_protocol = None

    def __init__(
        self, data_root, manifest_path, split, shape_meta, obs_size=33,
        action_size=32, episode_cache_size=2, video_backend=None, proprio_interface=None,
    ):
        from omegaconf import OmegaConf

        if split not in ("train", "validation"):
            raise ValueError("split must be train or validation")
        if obs_size != 33 or action_size != 32:
            raise ValueError("The AgiBot setup uses 33 frames / 32 actions")
        if episode_cache_size < 1:
            raise ValueError("episode_cache_size must be positive")
        if proprio_interface not in (None, openwam80.INTERFACE):
            raise ValueError(f"Unknown proprio interface: {proprio_interface}")
        self.proprio_interface = proprio_interface
        self.action_dim = openwam80.DIM if proprio_interface else ACTION_DIM
        self.proprio_dim = openwam80.DIM if proprio_interface else PROPRIO_DIM
        self.action_layout = openwam80.LAYOUT if proprio_interface else ACTION_LAYOUT
        self.root = Path(data_root)
        self.manifest_path = Path(manifest_path)
        self.manifest = json.loads(self.manifest_path.read_text())
        self.split = split
        self.is_training_set = split == "train"
        self.obs_size, self.action_size = obs_size, action_size
        self.shape_meta = (OmegaConf.to_container(shape_meta, resolve=True)
                           if OmegaConf.is_config(shape_meta) else shape_meta)
        for category, dimension in (("action", self.action_dim), ("state", self.proprio_dim)):
            meta = self.shape_meta[category]
            if len(meta) != 1 or meta[0]["key"] != "default":
                raise ValueError(f"AgiBot {category} must use one default field")
            if meta[0]["raw_shape"] != dimension or meta[0]["shape"] != dimension:
                raise ValueError(f"AgiBot {category} dimension must be {dimension}")
        self.processor = None
        self.return_images = True
        self.video_backend = video_backend
        self.episode_cache_size = episode_cache_size
        self._cache = OrderedDict()
        self.records = []
        self.ends = []
        self.train_episode_ids = []
        seen = set()
        task_names = set()
        for task in self.manifest["tasks"]:
            name = task["dataset"]
            if Path(name).name != name or name in (".", "..") or name in task_names:
                raise ValueError(f"Invalid or repeated task directory: {name}")
            task_names.add(name)
            for side in ("train", "validation"):
                for episode in task[side]:
                    key = name, int(episode["episode_index"])
                    if key in seen or key[1] < 0:
                        raise ValueError(f"Repeated or invalid frozen episode: {key}")
                    seen.add(key)
                    if side == "train":
                        self.train_episode_ids.append(list(key))
                    if side != split:
                        continue
                    frames = int(episode["length"])
                    if frames < obs_size or len(episode["tasks"]) != 1:
                        raise ValueError(f"Invalid episode length or ambiguous task: {key}")
                    self.records.append({"dataset": name, **episode})
                    self.ends.append((self.ends[-1] if self.ends else 0) + frames - obs_size + 1)
        if not self.records:
            raise ValueError("No episodes in requested split")
        expected = self.manifest["totals"][split]
        if (len(self.records) != expected["episodes"]
                or sum(r["length"] for r in self.records) != expected["frames"]
                or self.ends[-1] != expected["unpadded_window_starts"]):
            raise ValueError("Frozen manifest totals do not match episode records")
        self.dataset_dirs = [str(self.root / name) for name in sorted(task_names)]
        self._infos = {}
        self._base_flags = {}

    def __len__(self):
        return self.ends[-1]

    def cache_index_contract(self) -> dict:
        """Bind integer rows to the ordered, split-specific episode/window map."""
        mapping = {
            "split": self.split,
            "obs_size": self.obs_size,
            "action_size": self.action_size,
            "records": self.records,
            "window_ends": self.ends,
        }
        encoded = json.dumps(
            mapping, sort_keys=True, separators=(",", ":"),
            ensure_ascii=True, allow_nan=False,
        ).encode("utf-8")
        return {
            "format": "agibot-ordered-window-index-v1",
            "sha256": hashlib.sha256(encoded).hexdigest(),
            "num_episodes": len(self.records),
            "num_windows": len(self),
        }

    def locate(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        episode = bisect_right(self.ends, index)
        return episode, index - (self.ends[episode - 1] if episode else 0)

    def _info(self, task):
        if task not in self._infos:
            info = json.loads((self.root / task / "meta/info.json").read_text())
            if float(info["fps"]) != 30:
                raise ValueError(f"Expected 30 FPS for AgiBot: {task}")
            self._infos[task] = info
        return self._infos[task]

    def _episode(self, index):
        import pyarrow.parquet as pq

        if index in self._cache:
            self._cache.move_to_end(index)
            return self._cache[index]
        record = self.records[index]
        info = self._info(record["dataset"])
        episode_id = record["episode_index"]
        path_args = {"episode_index": episode_id, "episode_chunk": episode_id // info["chunks_size"]}
        path = self.root / record["dataset"] / info["data_path"].format(**path_args)
        fields = dict(FIELD_SHAPES)
        if self.proprio_interface and openwam80.STATE_BASE_KEY in info["features"]:
            fields[openwam80.STATE_BASE_KEY] = (2,)
        table = pq.read_table(path, columns=[*fields, "episode_index", "frame_index", "timestamp"])
        rows = table.to_pydict()
        frames = record["length"]
        if (table.num_rows != frames
                or not np.all(np.asarray(rows["episode_index"]) == episode_id)
                or not np.array_equal(rows["frame_index"], np.arange(frames))):
            raise ValueError(f"Episode identity/length/index mismatch: {path}")
        timestamp = np.asarray(rows["timestamp"], dtype=np.float64)
        if not np.isfinite(timestamp).all() or not (np.diff(timestamp) > 0).all():
            raise ValueError(f"Invalid episode timestamps: {path}")
        arrays = {key: np.asarray(rows[key], dtype=np.float32) for key in fields}
        action, proprio = encode_episode(arrays, proprio_interface=self.proprio_interface)
        result = {"action": action, "proprio": proprio, "timestamp": timestamp,
                  "path_args": path_args, "info": info,
                  "current_eef": {key: torch.from_numpy(arrays[key]) for key in (
                      "observation.states.end.position", "observation.states.end.orientation",
                  )}}
        self._cache[index] = result
        if len(self._cache) > self.episode_cache_size:
            self._cache.popitem(last=False)
        return result

    def raw_window(self, index, *, images=False):
        episode_index, start = self.locate(index)
        record = self.records[episode_index]
        episode = self._episode(episode_index)
        sample = {
            "idx": index, "task": record["tasks"][0],
            "action": {"default": episode["action"][start:start + self.action_size].clone()},
            # Only the current proprio is available to the policy, even if a
            # later model variant accidentally consumes more than its first row.
            "state": {"default": episode["proprio"][start:start + 1].expand(self.obs_size, -1).clone()},
            "action_is_pad": torch.zeros(self.action_size, dtype=torch.bool),
            "state_is_pad": torch.zeros(self.obs_size, dtype=torch.bool),
            "image_is_pad": torch.zeros(self.obs_size, dtype=torch.bool),
            "images": {},
        }
        # Evaluation-only current-state reference; the processor selects the
        # policy inputs separately and never forwards these raw fields.
        sample.update({key: value[start].clone() for key, value in episode["current_eef"].items()})
        if self.proprio_interface:
            task = record["dataset"]
            if task not in self._base_flags:
                flags = [False, False]
                # LeRobot v2 provides per-episode summaries, not v3's stats.json.
                # Only detect bucket actuator availability here, never fit val normalization.
                with (self.root / task / "meta/episodes_stats.jsonl").open() as handle:
                    for line in handle:
                        stats = json.loads(line)["stats"]
                        for index, key in enumerate(("actions.robot.velocity", openwam80.STATE_BASE_KEY)):
                            block = stats.get(key, {})
                            bounds = [*block.get("min", []), *block.get("max", [])]
                            flags[index] |= bool(bounds) and bool(np.abs(bounds).max() > 1e-6)
                self._base_flags[task] = flags
            for category, moving in zip(("action", "state"), self._base_flags[task]):
                mask = torch.ones(openwam80.DIM, dtype=torch.bool)
                mask[list(openwam80.ARM_SLOTS)] = False
                if moving and (category == "action" or openwam80.STATE_BASE_KEY in episode["info"]["features"]):
                    mask[[68, 70]] = False
                sample[f"{category}_dim_is_pad"] = mask
        if images:
            from .lerobot.datasets.video_utils import decode_video_frames

            times = episode["timestamp"][start:start + self.obs_size].tolist()
            for meta in self.shape_meta["images"]:
                key = meta["key"]
                video_key = f"observation.images.{key}"
                if episode["info"]["features"][video_key]["dtype"] != "video":
                    raise ValueError(f"Not a video camera: {video_key}")
                relative = episode["info"]["video_path"].format(
                    **episode["path_args"], video_key=video_key,
                )
                video = decode_video_frames(
                    self.root / record["dataset"] / relative, times,
                    tolerance_s=1 / 60, backend=self.video_backend,
                )
                sample["images"][key] = (video * 255).to(torch.uint8)
        return sample

    def __getitem__(self, index):
        sample = self.raw_window(index, images=self.return_images)
        if self.processor is None:
            return sample
        method = (self.processor.preprocess if self.return_images
                  else self.processor.preprocess_without_images)
        return method(sample)

    def get_without_images(self, index):
        sample = self.raw_window(index)
        return self.processor.preprocess_without_images(sample) if self.processor else sample

    def _set_return_images(self, flag):
        self.return_images = bool(flag)

    def set_processor(self, processor):
        if processor.action_state_transforms:
            raise ValueError("AgiBot actions are already encoded; do not apply another pose transform")
        if self.proprio_interface and not isinstance(processor.action_state_merger, openwam80.MaskedIdentityMerger):
            raise ValueError("OpenWAM80 requires its dimension-mask-preserving merger")
        self.processor = processor
        processor.train() if self.is_training_set else processor.eval()
        return self

    def get_dataset_stats(self, preprocessor):
        if not self.is_training_set:
            raise ValueError("AgiBot normalization must be fitted on train only")
        if preprocessor.action_state_transforms:
            raise ValueError("AgiBot actions are already encoded; do not apply another pose transform")
        if preprocessor.use_stepwise_action_norm or preprocessor.norm_default_mode not in ("min/max", "z-score"):
            raise ValueError("AgiBot training supports global min/max or z-score normalization")
        accumulators = {"action": _Moments(), "state": _Moments()}
        for index, record in enumerate(self.records):
            episode = self._episode(index)
            # Each distinct valid transition contributes once, not once per
            # overlapping window. State stats use only possible input rows.
            accumulators["action"].add(episode["action"])
            accumulators["state"].add(episode["proprio"][:record["length"] - self.obs_size + 1])
            if (index + 1) % 1000 == 0:
                print(f"AGIBOT_STATS {index + 1}/{len(self.records)} episodes", flush=True)
        return self.stats_from_moments(accumulators)

    def stats_from_moments(self, accumulators):
        if not self.is_training_set:
            raise ValueError("AgiBot normalization must be fitted on train only")
        stats = {
            "num_episodes": len(self.records),
            "agibot_supervision": "achieved_eef_waist_head_next_state_gripper_base_command",
            "agibot_normalization_split": "train",
            "agibot_train_episodes": self.train_episode_ids,
            "agibot_action_horizon": self.action_size,
            "agibot_action_layout": {key: list(value) for key, value in ACTION_LAYOUT.items()},
            **{key: {"default": value.stats()} for key, value in accumulators.items()},
        }
        return openwam80.pin_normalization(stats) if self.proprio_interface else stats

    def validate_dataset_stats(self, stats):
        if stats.get("agibot_proprio_interface") != self.proprio_interface:
            raise ValueError("AgiBot stats proprio interface mismatch")
        expected = {
            "agibot_supervision": ("openwam80_next_eef_current_gripper_base_commands" if self.proprio_interface
                                   else "achieved_eef_waist_head_next_state_gripper_base_command"),
            "agibot_normalization_split": "train",
            "agibot_action_horizon": self.action_size,
            "agibot_train_episodes": self.train_episode_ids,
        }
        if self.proprio_interface:
            expected.update(
                agibot_rotation="first_two_matrix_columns; identity_normalized",
                agibot_action_layout={key: list(value) for key, value in openwam80.LAYOUT.items()},
            )
        for key, value in expected.items():
            if stats.get(key) != value:
                raise ValueError(f"AgiBot stats do not match the fixed training protocol: {key}")
        for category, dimension in (("action", self.action_dim), ("state", self.proprio_dim)):
            for name in ("min", "max", "mean", "std"):
                value = torch.as_tensor(stats[category]["default"][f"global_{name}"])
                if value.shape != (dimension,) or not torch.isfinite(value).all():
                    raise ValueError(f"Invalid AgiBot {category} {name} statistics")
                if self.proprio_interface:
                    identity = {"min": -1, "max": 1, "mean": 0, "std": 1}[name]
                    if not (value[list(openwam80.ROTATION_SLOTS)] == identity).all():
                        raise ValueError(f"OpenWAM80 {category} rotation normalization must be identity")


class _Moments:
    def __init__(self):
        self.count = 0

    def add(self, values):
        values = values.to(torch.float64)
        count = len(values)
        mean = values.mean(0)
        m2 = (values - mean).square().sum(0)
        if self.count == 0:
            self.mean, self.m2 = mean, m2
            self.minimum, self.maximum = values.amin(0), values.amax(0)
        else:
            delta = mean - self.mean
            total = self.count + count
            self.m2 += m2 + delta.square() * (self.count * count / total)
            self.mean += delta * (count / total)
            self.minimum = torch.minimum(self.minimum, values.amin(0))
            self.maximum = torch.maximum(self.maximum, values.amax(0))
        self.count += count

    def stats(self):
        return {f"global_{key}": value.float() for key, value in {
            "min": self.minimum, "max": self.maximum,
            "mean": self.mean, "std": (self.m2 / self.count).sqrt(),
        }.items()}

    def merge(self, other):
        if other.count == 0:
            return
        if self.count == 0:
            self.count = other.count
            for name in ("mean", "m2", "minimum", "maximum"):
                setattr(self, name, getattr(other, name).clone())
            return
        total = self.count + other.count
        delta = other.mean - self.mean
        self.m2 += other.m2 + delta.square() * (self.count * other.count / total)
        self.mean += delta * (other.count / total)
        self.minimum = torch.minimum(self.minimum, other.minimum)
        self.maximum = torch.maximum(self.maximum, other.maximum)
        self.count = total
