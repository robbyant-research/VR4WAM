# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""RoboCasa-GR1 policies with 29-D joint actions (benchmark=robocasa_gr1_finetune).

The 24 tabletop tasks of RoboCasa-GR1 (``robocasa/robocasa-gr1-tabletop-tasks``) control a Fourier GR-1 with
dexterous hands through 29 joints,
    [left_arm(7), left_hand(6), right_arm(7), right_hand(6), waist(3)],
and observe one 256x256 ego view. The view fills the top slot of the three-view canvas; the two bottom slots
stay black.

Actions are relative to the joint state at the start of the chunk on the 17 arm and waist joints. The 12 hand
dimensions stay absolute: the data stores hand actions as commands in [-3, 3] and hand states as joint angles,
so their difference has no meaning.

A pretrained model has 26 action dimensions and a 20-D proprio input. Fine-tuning keeps every weight of the
world Transformer, the action expert's blocks and the visual adapters. Only the proprio projection and the
action expert's input and output projections (26 -> 29 dimensions) start fresh
(``validate_transfer_checkpoint`` in ``libero_finetune.py``).
"""

from __future__ import annotations

import copy

ROBOCASA_GR1_ACTION_DIM = 29
ROBOCASA_GR1_PROPRIO_DIM = 29

# Positions in the 29-D joint vector:
#   0..6   left arm (7)    relative
#   7..12  left hand (6)   absolute commands
#   13..19 right arm (7)   relative
#   20..25 right hand (6)  absolute commands
#   26..28 waist (3)       relative
ROBOCASA_GR1_RELATIVE_INDICES = (0, 1, 2, 3, 4, 5, 6, 13, 14, 15, 16, 17, 18, 19, 26, 27, 28)
ROBOCASA_GR1_HAND_INDICES = (7, 8, 9, 10, 11, 12, 20, 21, 22, 23, 24, 25)

# Weight and bias of the action expert's input and output projections: they start fresh when the model is
# fine-tuned from a 26-D pretrained model.
RESET_ACTION_HEAD_KEYS = (
    "mixtures.action.action_encoder.weight",
    "mixtures.action.action_encoder.bias",
    "mixtures.action.head.weight",
    "mixtures.action.head.bias",
)

ACTION_INTERFACE = {
    "name": "robocasa_gr1_reljoint29_v1",
    "action_dim": ROBOCASA_GR1_ACTION_DIM,
    "active_dim": ROBOCASA_GR1_ACTION_DIM,
    "action": "rel_arms14_waist3_abs_hands12_joint29",
    "relative_indices": list(ROBOCASA_GR1_RELATIVE_INDICES),
    "hand_indices": list(ROBOCASA_GR1_HAND_INDICES),
    "proprio_dim": ROBOCASA_GR1_PROPRIO_DIM,
    "proprio": "joint29_larm7_lhand6_rarm7_rhand6_waist3",
    "camera_layout": "robotwin_single_ego_black_bottom",
}
ACTION_INTERFACES = {"relative_joint": ACTION_INTERFACE}


def _validate_model(kwargs, action_interface):
    if action_interface not in ACTION_INTERFACES:
        raise ValueError(f"Unknown RoboCasa-GR1 action_interface {action_interface!r}; "
                         f"expected one of {sorted(ACTION_INTERFACES)}")
    if kwargs.get("variant") not in {"predictive_prefill", "future_state", "composition", "small_world_composition"}:
        raise ValueError("RoboCasa-GR1 requires a supported world-action model variant.")
    if (int(kwargs["action_dit_config"]["action_dim"]) != ROBOCASA_GR1_ACTION_DIM
            or int(kwargs["proprio_dim"]) != ROBOCASA_GR1_PROPRIO_DIM):
        raise ValueError(f"RoboCasa-GR1 requires action_dim={ROBOCASA_GR1_ACTION_DIM} and "
                         f"proprio_dim={ROBOCASA_GR1_PROPRIO_DIM}.")
    return ACTION_INTERFACES[action_interface]


def create_robocasa_gr1_vr4wam(action_interface="relative_joint", **kwargs):
    """Build a 29-D RoboCasa-GR1 policy and tag it with its action interface."""
    from vr4wam.runtime import create_vr4wam

    interface = _validate_model(kwargs, action_interface)
    model = create_vr4wam(**kwargs)
    model.action_interface = copy.deepcopy(interface)
    return model


def create_robocasa_gr1_random_backbones(action_interface="relative_joint", **kwargs):
    """Train with randomly initialized backbones; evaluation builds the plain model and loads the checkpoint."""
    from vr4wam.research.video_initialization import create_vr4wam_random_backbones

    interface = _validate_model(kwargs, action_interface)
    if kwargs.get("skip_dit_load_from_pretrain", False):
        kwargs.pop("random_video_seed", None)
        kwargs.pop("random_action_seed", None)
        return create_robocasa_gr1_vr4wam(action_interface=action_interface, **kwargs)
    model = create_vr4wam_random_backbones(**kwargs)
    model.action_interface = copy.deepcopy(interface)
    return model
