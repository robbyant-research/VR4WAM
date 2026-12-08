# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Policies with 26 action dimensions on the three-view canvas: RoboTwin (benchmark=robotwin / robotwin_finetune)
and the real-robot fine-tunes (franka_finetune, arx5_finetune)."""

from __future__ import annotations

import copy

ACTION_INTERFACE = {
    "name": "robotwin_absolute_eef_26d_v1",
    "action_dim": 26,
    "active_dim": 20,
    "rotation": "absolute_rotation_6d_rows",
    "gripper": "native_open_fraction",
    "proprio_dim": 20,
    "proprio": "absolute_eef20",
    "camera_layout": "robotwin_three_views",
}
RELATIVE_ACTION_INTERFACE = {
    "name": "robotwin_relative_canonical_eef_26d_v1",
    "action_dim": 26,
    "active_dim": 20,
    "rotation": "relative_rotation_6d_rows",
    "translation": "relative_in_start_ee_frame",
    "gripper": "native_open_fraction",
    "proprio_dim": 20,
    "proprio": "absolute_canonical_eef20",
    "camera_layout": "robotwin_three_views",
}
JOINT_ACTION_INTERFACE = {
    "name": "robotwin_joint14_26d_v1",
    "action_dim": 26,
    "active_dim": 14,
    "action": "joint14_left6_gripper_right6_gripper",
    "proprio_dim": 14,
    "proprio": "joint14",
    "camera_layout": "robotwin_three_views",
}
# A dual-arm robot with 14 joint values in the same layout: the 12 arm joints relative to the joint state at
# the start of the chunk, the two grippers absolute. Its own interface, so that checkpoints trained with
# absolute and with relative joints are never loaded into each other.
RELATIVE_JOINT_ACTION_INTERFACE = {
    "name": "arx5_reljoint14_26d_v1",
    "action_dim": 26,
    "active_dim": 14,
    "action": "reljoint12_absgripper2_left6_gripper_right6_gripper",
    "proprio_dim": 14,
    "proprio": "joint14",
    "camera_layout": "robotwin_three_views",
}
ACTION_INTERFACES = {"absolute": ACTION_INTERFACE, "relative_canonical": RELATIVE_ACTION_INTERFACE,
                     "joint": JOINT_ACTION_INTERFACE, "relative_joint": RELATIVE_JOINT_ACTION_INTERFACE}


def _validate_model(kwargs, proprio_dim=20):
    if kwargs.get("variant") not in {"predictive_prefill", "future_state", "composition", "small_world_composition"}:
        raise ValueError("C2R supports native WAN, single-space or composition policies")
    if kwargs["action_dit_config"]["action_dim"] != 26 or kwargs["proprio_dim"] != proprio_dim:
        raise ValueError(f"RoboTwin 26-D policies require action26 and proprio{proprio_dim} for this interface")


def create_robotwin26_vr4wam(action_interface="absolute", **kwargs):
    from vr4wam.runtime import create_vr4wam

    if action_interface not in ACTION_INTERFACES:
        raise ValueError(f"Unknown RoboTwin action interface {action_interface!r}")
    _validate_model(kwargs, proprio_dim=ACTION_INTERFACES[action_interface]["proprio_dim"])
    model = create_vr4wam(**kwargs)
    model.action_interface = copy.deepcopy(ACTION_INTERFACES[action_interface])
    return model


def create_robotwin26_random_backbones(**kwargs):
    from vr4wam.research.video_initialization import create_vr4wam_random_backbones

    _validate_model(kwargs)
    if kwargs.get("skip_dit_load_from_pretrain", False):
        kwargs.pop("random_video_seed", None)
        kwargs.pop("random_action_seed", None)
        return create_robotwin26_vr4wam(**kwargs)
    model = create_vr4wam_random_backbones(**kwargs)
    model.action_interface = copy.deepcopy(ACTION_INTERFACE)
    return model
