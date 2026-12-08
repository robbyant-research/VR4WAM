# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Dual-arm ARX5 demonstrations with 14-D joint states and actions as VR4WAM training data.

``scripts/data/prepare_arx5_joint14.py`` checks a LeRobot v2.1 export, keeps the requested episodes and writes
the record ``meta/vr4wam_arx5_joint14.json``. The 14 values of ``observation.state`` and ``action`` are

    0..5   left arm joints (rad)     6   left gripper (m)
    7..12  right arm joints (rad)    13  right gripper (m)

and the action of a frame is the joint state of the next frame. The data config subtracts the chunk-start state
on the 12 arm joints (``RelativeJointKeepGripperTransform``) and keeps the two grippers absolute. The 14 values
fill the first 14 of the model's 26 action dimensions; the other 12 are masked.
"""

from __future__ import annotations

import json
from pathlib import Path

ARX5_JOINT14_PROTOCOL = "arx5_joint14_pos_next_pose_v1"
EXPORT_RECORD = "vr4wam_arx5_joint14.json"
ARX5_ARM_JOINT_INDICES = (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12)
ARX5_GRIPPER_INDICES = (6, 13)


def audit_export(dataset_dir) -> dict:
    """The conversion record of one export; refuses data that the converter has not prepared."""
    path = Path(str(dataset_dir)) / "meta" / EXPORT_RECORD
    if not path.is_file():
        raise ValueError(f"{dataset_dir} is not a prepared ARX5 joint export (no {path.name})")
    record = json.loads(path.read_text())
    if record.get("protocol") != ARX5_JOINT14_PROTOCOL:
        raise ValueError(f"Unknown ARX5 export protocol {record.get('protocol')!r}")
    if int(record.get("kept_episodes", 0)) <= 0:
        raise ValueError(f"The ARX5 export {dataset_dir} has no episodes")
    return {key: value for key, value in record.items() if key != "source_episode_map"}


def build_arx5_joint14_dataset(dataset_dirs, **kwargs):
    dataset_dirs = list(dataset_dirs or [])
    if len(dataset_dirs) != 1:
        raise ValueError("Train on exactly one prepared ARX5 joint export")
    record = audit_export(dataset_dirs[0])
    from .robot_video_dataset import RobotVideoDataset

    dataset = RobotVideoDataset(dataset_dirs=dataset_dirs, **kwargs)
    # 26 action dimensions with 14 active ones: dimensions 14..25 are padded and masked in the loss.
    dataset.enable_action_dimension_padding_mask()
    dataset.arx5_export = record
    from accelerate import PartialState

    from vr4wam.utils import misc

    if PartialState().is_main_process:
        (Path(misc.get_work_dir()) / "arx5_export.json").write_text(json.dumps(record, indent=2) + "\n")
    return dataset
