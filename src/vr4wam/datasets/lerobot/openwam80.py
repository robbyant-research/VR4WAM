# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""OpenWAM EEF slot convention on VR4WAM's frozen AgiBot LeRobot v2 split."""

import torch

from .utils.rotation import quaternion_to_matrix

INTERFACE = "openwam80_eef_col6d_aperture_v1"
DIM = 80
ARM_SLOTS = tuple(range(10)) + tuple(range(34, 44))
ACTION_SLOTS = ARM_SLOTS + (68, 70)
ROTATION_SLOTS = tuple(range(3, 9)) + tuple(range(37, 43))
LAYOUT = {
    "left_xyz": (0, 3), "left_rotation6d": (3, 9), "left_gripper_command": (9, 10),
    "right_xyz": (34, 37), "right_rotation6d": (37, 43), "right_gripper_command": (43, 44),
    "base_command": (68, 71),
}
STATE_BASE_KEY = "observation.states.robot.velocity"


def encode(values):
    """Current EEF proprio; next achieved pose plus row-aligned control commands."""
    position = values["observation.states.end.position"]
    xyzw = values["observation.states.end.orientation"]
    matrix = quaternion_to_matrix(xyzw[..., [3, 0, 1, 2]])
    # Upstream uses columns, unlike the row-6D convention used elsewhere in this repo.
    rotation = matrix[..., :, :2].transpose(-1, -2).reshape(*matrix.shape[:-2], 6)
    pose = torch.cat((position, rotation), dim=-1)
    action = position.new_zeros((len(position) - 1, DIM))
    state = position.new_zeros((len(position), DIM))
    for arm, start in ((0, 0), (1, 34)):
        action[:, start:start + 9] = pose[1:, arm]
        state[:, start:start + 9] = pose[:, arm]
        action[:, start + 9] = 1 - values["actions.effector.position"][:-1, arm]
        # Legacy v2 stores millimetres; upstream v3 stores metres.
        state[:, start + 9] = ((125.0 - values["observation.states.effector.position"][:, arm]) / 90.0).clamp(0, 1)
    action[:, [68, 70]] = values["actions.robot.velocity"][:-1]
    if STATE_BASE_KEY in values:
        state[:, [68, 70]] = values[STATE_BASE_KEY]
    return action, state


def pin_normalization(stats):
    """Preserve rotation geometry and keep reserved slots exactly zero."""
    stats["agibot_proprio_interface"] = INTERFACE
    stats["agibot_action_layout"] = {name: list(bounds) for name, bounds in LAYOUT.items()}
    stats["agibot_supervision"] = "openwam80_next_eef_current_gripper_base_commands"
    stats["agibot_rotation"] = "first_two_matrix_columns; identity_normalized"
    for category in ("action", "state"):
        block = stats[category]["default"]
        for key, values in block.items():
            values = torch.as_tensor(values).clone()
            if key.endswith("_min"):
                values[list(ROTATION_SLOTS)] = -1
            elif key.endswith("_max") or key.endswith("_std"):
                values[list(ROTATION_SLOTS)] = 1
            else:
                values[list(ROTATION_SLOTS)] = 0
            block[key] = values
    return stats


class MaskedIdentityMerger:
    """Already scattered 80D values; retain dimension masks through the processor."""

    def set_shape_meta(self, shape_meta):
        for category in ("action", "state"):
            if [item["shape"] for item in shape_meta[category]] != [DIM]:
                raise ValueError("OpenWAM80 merger requires one 80D field per stream")

    def forward(self, batch):
        for category in ("action", "state"):
            if category not in batch:
                continue
            mask = batch[f"{category}_dim_is_pad"].bool()
            value = batch[category]["default"]
            batch[category] = value.masked_fill(mask, 0)
        return batch

    def backward(self, batch):
        for category in ("action", "state"):
            if category in batch:
                batch[category] = {"default": batch[category]}
        return batch
