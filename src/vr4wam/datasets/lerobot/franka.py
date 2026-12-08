# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Franka FR3 bimanual EEF16 exports as VR4WAM training data.

``scripts/data/prepare_franka_eef16.py`` writes ``observation.state`` / ``action`` [16] (per arm xyz +
xyzw quaternion + gripper, hand-TCP frame; the action is the next frame's pose) and the record
``meta/vr4wam_eef16.json``. The data config pairs it with ``EEF16ToRelativeCanonical`` on identity
canonical frames, the pretraining action convention.
"""

from __future__ import annotations

import json
from pathlib import Path

EEF16_PROTOCOL = "franka_fr3_eef16_hand_tcp_xyzw_next_pose_v1"
GELLO_EEF16_PROTOCOL = "franka_fr3_eef16_tcp_xyzw_gello_command_v1"
EEF16_PROTOCOLS = (EEF16_PROTOCOL, GELLO_EEF16_PROTOCOL)


def audit_export(dataset_dir, quaternion_order):
    """The conversion record of one export; refuses unconverted or mismatched data."""
    path = Path(str(dataset_dir)) / "meta" / "vr4wam_eef16.json"
    if not path.is_file():
        raise ValueError(f"{dataset_dir} is not a converted Franka EEF16 export (no {path.name})")
    record = json.loads(path.read_text())
    if record.get("protocol") not in EEF16_PROTOCOLS:
        raise ValueError(f"Unknown Franka export protocol {record.get('protocol')!r}")
    if record.get("quaternion_order") != quaternion_order:
        raise ValueError("The EEF transform and the export must agree on the quaternion order")
    return {key: value for key, value in record.items() if key != "per_episode"}


def build_franka_eef_dataset(dataset_dirs, quaternion_order, **kwargs):
    dataset_dirs = list(dataset_dirs or [])
    if len(dataset_dirs) != 1:
        raise ValueError("Train on exactly one converted Franka export")
    record = audit_export(dataset_dirs[0], quaternion_order)
    from .robot_video_dataset import RobotVideoDataset

    dataset = RobotVideoDataset(dataset_dirs=dataset_dirs, **kwargs)
    # 26D actions with 20 active dims, as for the RoboTwin EEF policies.
    dataset.enable_action_dimension_padding_mask()
    dataset.franka_export = record
    from accelerate import PartialState

    from vr4wam.utils import misc

    if PartialState().is_main_process:
        (Path(misc.get_work_dir()) / "franka_export.json").write_text(json.dumps(record, indent=2) + "\n")
    return dataset
