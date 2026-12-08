# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""RoboDojo observations and EE actions for FastWAM EEF policies.

One mapping shared by the XPolicyLab policy wrapper (``benchmarks/robodojo/xpolicylab_vr4wam/model.py``) and the
offline replay (``scripts/benchmark/robodojo_offline_eval.py``), so the offline check exercises the deploy path the
simulator uses.

RoboDojo (``action_type=ee``, XPolicyLab e17e8b09 and 5d0be149) observes per arm the env-relative world pose of
``link6`` as ``[x, y, z, qw, qx, qy, qz]`` (``obs["state"]["{left,right}_ee_pose"]``) and the open-fraction
gripper in [0, 1] (``{left,right}_ee_joint_state``), and takes EE actions in the same layout. The training export
(``scripts/data/prepare_robodojo_eef16.py``) stores exactly these values (``action`` = the next frame's pose), so the
deploy policy receives them unchanged as the RoboTwin-style ``endpose`` block that ``observation_eef16`` reads, and
its decoded absolute EEF16 targets (wxyz, grippers clamped to [0, 1]) are the simulator's EE action rows.

Images go to the deploy policy at their native size: its ``train_equivalent`` builder resizes them as the training
transforms did (bilinear with antialias to 240x320, then the head 256x320 over two 128x160 wrist views).
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

# deploy-policy camera key -> RoboDojo vision key
CAMERAS = (("head_camera", "cam_head"), ("left_camera", "cam_left_wrist"), ("right_camera", "cam_right_wrist"))
ARMS = ("left", "right")
# Isaac occasionally reports a closed gripper as about -3e-17 (OpenWAM's adapter tolerates the same).
GRIPPER_ATOL = 1e-4


def native_rgb(image: Any, name: str) -> np.ndarray:
    """An HxWx3 uint8 RGB frame, unresized."""
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"{name}: expected an HxWx3 RGB image, got shape {array.shape}")
    if array.dtype != np.uint8:
        if np.issubdtype(array.dtype, np.floating) and array.size and float(np.nanmax(array)) <= 1.0:
            array = array * 255.0
        array = np.clip(np.rint(array), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(array)


def _pose(value: Any, name: str) -> np.ndarray:
    pose = np.asarray(value, dtype=np.float64).reshape(-1)
    if pose.shape != (7,) or not np.all(np.isfinite(pose)):
        raise ValueError(f"{name}: expected a finite [x, y, z, qw, qx, qy, qz] pose, got {pose}")
    norm = float(np.linalg.norm(pose[3:]))
    if norm < 1e-8:
        raise ValueError(f"{name}: zero quaternion")
    pose[3:] /= norm
    return pose


def _gripper(value: Any, name: str) -> float:
    grip = np.asarray(value, dtype=np.float64).reshape(-1)
    if grip.shape != (1,) or not np.all(np.isfinite(grip)):
        raise ValueError(f"{name}: expected one finite gripper value, got {grip}")
    if grip[0] < -GRIPPER_ATOL or grip[0] > 1.0 + GRIPPER_ATOL:
        raise ValueError(f"{name}: gripper {grip[0]} outside [0, 1]")
    return float(np.clip(grip[0], 0.0, 1.0))


def robodojo_eef16(state: Mapping[str, Any]) -> np.ndarray:
    """``obs["state"]`` (ee mode) -> [16] = per arm xyz, wxyz quaternion, gripper (the training export layout)."""
    missing = [f"{arm}_{key}" for arm in ARMS for key in ("ee_pose", "ee_joint_state") if f"{arm}_{key}" not in state]
    if missing:
        raise KeyError(f"RoboDojo ee state lacks {missing}; run the env with action_type=ee")
    parts = []
    for arm in ARMS:
        parts.append(_pose(state[f"{arm}_ee_pose"], f"{arm}_ee_pose"))
        parts.append([_gripper(state[f"{arm}_ee_joint_state"], f"{arm}_ee_joint_state")])
    return np.concatenate(parts).astype(np.float64)


def deploy_observation(obs: Mapping[str, Any]) -> dict:
    """A RoboDojo observation -> the input of ``WorldActionRobotWinPolicy._infer_action_chunk`` (EEF mode)."""
    vision = obs["vision"]
    eef16 = robodojo_eef16(obs["state"])
    return {
        "observation": {key: {"rgb": native_rgb(vision[camera]["color"], camera)} for key, camera in CAMERAS},
        "endpose": {
            "left_endpose": eef16[0:7].tolist(), "left_gripper": float(eef16[7]),
            "right_endpose": eef16[8:15].tolist(), "right_gripper": float(eef16[15]),
        },
    }


def ee_action_chunk(actions: Any, replan_steps: int) -> np.ndarray:
    """Decoded absolute EEF16 targets [T, 16] (wxyz) -> the first ``replan_steps`` rows for the simulator."""
    chunk = np.asarray(actions, dtype=np.float64)
    if chunk.ndim == 1:
        chunk = chunk[None, :]
    if chunk.ndim != 2 or chunk.shape[-1] != 16:
        raise ValueError(f"Expected EEF16 targets [T, 16], got {chunk.shape}")
    if replan_steps <= 0:
        raise ValueError("replan_steps must be positive")
    chunk = chunk[: int(replan_steps)].copy()
    if not np.all(np.isfinite(chunk)):
        raise ValueError("Non-finite EE targets")
    for offset in (0, 8):
        quaternion = chunk[:, offset + 3 : offset + 7]
        norm = np.linalg.norm(quaternion, axis=-1, keepdims=True)
        if np.any(norm < 1e-8):
            raise ValueError("Zero quaternion in the EE targets")
        chunk[:, offset + 3 : offset + 7] = quaternion / norm
        chunk[:, offset + 7] = np.clip(chunk[:, offset + 7], 0.0, 1.0)
    return chunk.astype(np.float32)


def robodojo_obs_from_export(head, left, right, state16) -> dict:
    """An env-shaped observation rebuilt from an export row (the offline replay's input)."""
    state16 = np.asarray(state16, dtype=np.float64).reshape(16)
    return {
        "vision": {"cam_head": {"color": head}, "cam_left_wrist": {"color": left}, "cam_right_wrist": {"color": right}},
        "state": {
            "left_ee_pose": state16[0:7], "left_ee_joint_state": state16[7:8],
            "right_ee_pose": state16[8:15], "right_ee_joint_state": state16[15:16],
        },
    }
