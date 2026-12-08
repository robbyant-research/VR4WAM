# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""RoboCasa-GR1 demonstrations with 29-D joint states and actions as VR4WAM training data.

``scripts/data/convert_robocasa_gr1_to_lerobot.py`` merges the 24 task archives of ``OpenWAM/RoboCasa_GR1``
(24,000 trajectories, 20 fps, one 256x256 ego view) into one LeRobot v2.0 dataset and keeps the 29 joints that
the ``GR1ArmsAndWaistFourierHands`` robot controls:

    0..6   left arm (7)    joint angles (rad)
    7..12  left hand (6)   state: finger joint angles; action: commands in [-3, 3]
    13..19 right arm (7)   joint angles (rad)
    20..25 right hand (6)  state: finger joint angles; action: commands in [-3, 3]
    26..28 waist (3)       joint angles (rad)

Hand actions are commands and hand states are angles, so ``RelativeJoint29KeepHandsTransform`` subtracts the
chunk-start state on the 17 arm and waist joints only and leaves the 12 hand dimensions absolute.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Mapping, Sequence

import numpy as np
import torch

from vr4wam.datasets.lerobot.transforms.relative_joint import RelativeJointKeepGripperTransform
from vr4wam.research.robocasa_gr1_finetune import (
    ROBOCASA_GR1_ACTION_DIM,
    ROBOCASA_GR1_HAND_INDICES,
    ROBOCASA_GR1_PROPRIO_DIM,
    ROBOCASA_GR1_RELATIVE_INDICES,
)

ROBOCASA_GR1_PROTOCOL = "robocasa_gr1_joint29_v1"
EXPORT_RECORD = "vr4wam_robocasa_gr1_joint29.json"

# Slices of the packed 29-D vector, and the simulator's observation and action keys in the same order.
JOINT29_SLICES = {
    "left_arm": slice(0, 7),
    "left_hand": slice(7, 13),
    "right_arm": slice(13, 20),
    "right_hand": slice(20, 26),
    "waist": slice(26, 29),
}
ENV_STATE_KEYS = (
    ("left_arm", "state.left_arm", 7),
    ("left_hand", "state.left_hand", 6),
    ("right_arm", "state.right_arm", 7),
    ("right_hand", "state.right_hand", 6),
    ("waist", "state.waist", 3),
)
ENV_ACTION_KEYS = (
    ("left_arm", "action.left_arm", 7),
    ("left_hand", "action.left_hand", 6),
    ("right_arm", "action.right_arm", 7),
    ("right_hand", "action.right_hand", 6),
    ("waist", "action.waist", 3),
)


def env_obs_to_state29(obs: Mapping[str, object]) -> np.ndarray:
    """Pack the joint states of a simulator observation into the 29-D float32 state."""
    parts = []
    for part_name, obs_key, expected_dim in ENV_STATE_KEYS:
        if obs_key not in obs:
            raise KeyError(f"RoboCasa-GR1 observation has no {obs_key!r} (keys={sorted(obs.keys())})")
        vec = np.asarray(obs[obs_key], dtype=np.float32).reshape(-1)
        if vec.shape != (expected_dim,):
            raise ValueError(f"{obs_key} ({part_name}) expected shape ({expected_dim},), got {vec.shape}")
        if not np.all(np.isfinite(vec)):
            raise ValueError(f"{obs_key} contains non-finite values")
        parts.append(vec)
    out = np.concatenate(parts, axis=0)
    assert out.shape == (ROBOCASA_GR1_PROPRIO_DIM,)
    return out


def action29_to_env_dict(action29: np.ndarray | torch.Tensor) -> Dict[str, np.ndarray]:
    """Unpack one absolute 29-D joint action into the simulator's action dictionary."""
    if isinstance(action29, torch.Tensor):
        vec = action29.detach().cpu().numpy().astype(np.float32, copy=False).reshape(-1)
    else:
        vec = np.asarray(action29, dtype=np.float32).reshape(-1)
    if vec.shape != (ROBOCASA_GR1_ACTION_DIM,):
        raise ValueError(f"Expected a 29-D GR1 action, got shape {vec.shape}")
    if not np.all(np.isfinite(vec)):
        raise ValueError("GR1 action contains non-finite values")
    return {
        env_key: vec[JOINT29_SLICES[part_name]].astype(np.float32, copy=True)
        for part_name, env_key, _ in ENV_ACTION_KEYS
    }


class RelativeJoint29KeepHandsTransform(RelativeJointKeepGripperTransform):
    """Subtract the chunk-start state on the GR1 arms (14) and waist (3); keep the hands (12) absolute."""

    def __init__(
        self,
        keys: Sequence[str] = ("default",),
        relative_indices: Sequence[int] = ROBOCASA_GR1_RELATIVE_INDICES,
    ):
        super().__init__(relative_indices=relative_indices, keys=keys)
        hand_overlap = set(self.relative_indices).intersection(ROBOCASA_GR1_HAND_INDICES)
        if hand_overlap:
            raise ValueError(f"Hand dimensions {sorted(hand_overlap)} must stay absolute "
                             "(their actions are commands, their states joint angles).")


def audit_export(dataset_dir) -> dict:
    """The conversion record of one export; refuses data that the converter did not write."""
    path = Path(str(dataset_dir)) / "meta" / EXPORT_RECORD
    if not path.is_file():
        raise ValueError(f"{dataset_dir} is not a converted RoboCasa-GR1 export (no {path.name})")
    record = json.loads(path.read_text())
    if record.get("protocol") != ROBOCASA_GR1_PROTOCOL:
        raise ValueError(f"Unknown RoboCasa-GR1 export protocol {record.get('protocol')!r}")
    if int(record.get("total_episodes", 0)) <= 0 or int(record.get("total_frames", 0)) <= 0:
        raise ValueError(f"RoboCasa-GR1 export {dataset_dir} has no episodes or frames")
    if int(record.get("action_dim", 0)) != ROBOCASA_GR1_ACTION_DIM:
        raise ValueError(f"Expected action_dim={ROBOCASA_GR1_ACTION_DIM}, got {record.get('action_dim')!r}")
    return record


def build_robocasa_gr1_joint29_dataset(dataset_dirs, **kwargs):
    dataset_dirs = list(dataset_dirs or [])
    if len(dataset_dirs) != 1:
        raise ValueError("Train on exactly one converted RoboCasa-GR1 export")
    record = audit_export(dataset_dirs[0])
    from .robot_video_dataset import RobotVideoDataset

    dataset = RobotVideoDataset(dataset_dirs=dataset_dirs, **kwargs)
    dataset.robocasa_gr1_export = record
    from accelerate import PartialState

    from vr4wam.utils import misc

    if PartialState().is_main_process:
        work_dir = Path(misc.get_work_dir())
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "robocasa_gr1_export.json").write_text(json.dumps(record, indent=2) + "\n")
    return dataset
