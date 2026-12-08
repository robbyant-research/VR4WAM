# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""AgiBot policy transfer with a native-delta LIBERO action interface."""

from __future__ import annotations

import copy

import torch

ACTION_INTERFACE = {
    "name": "libero_native_delta_26d_v1",
    "action_dim": 26,
    "active_dim": 10,
    "rotation": "axis_angle_to_rotation_6d_rows",
    "gripper": "zero_open_one_closed_before_normalization",
    "proprio_dim": 8,
    "camera_layout": "robotwin_two_views_black_right",
}


def _validate_libero26_model(kwargs):
    if kwargs.get("variant") not in {
        "predictive_prefill",
        "future_state",
        "composition",
        "small_world_composition",
    }:
        raise ValueError("LIBERO26 transfer requires a supported world-action model variant.")
    if (
        int(kwargs["action_dit_config"]["action_dim"]) != 26
        or int(kwargs["proprio_dim"]) != 8
    ):
        raise ValueError("LIBERO26 requires action_dim=26 and proprio_dim=8.")


def create_libero26_vr4wam(**kwargs):
    """Build the source architecture, retaining 26D action heads for transfer."""
    from vr4wam.runtime import create_vr4wam

    _validate_libero26_model(kwargs)
    model = create_vr4wam(**kwargs)
    model.action_interface = copy.deepcopy(ACTION_INTERFACE)
    return model


def create_libero26_random_backbones(**kwargs):
    """Train with random native DiTs; support normal checkpoint-only eval construction."""
    from vr4wam.research.video_initialization import create_vr4wam_random_backbones

    _validate_libero26_model(kwargs)
    if kwargs.get("skip_dit_load_from_pretrain", False):
        # Both simulator configs request placeholders, then strictly load the policy.
        kwargs.pop("random_video_seed", None)
        kwargs.pop("random_action_seed", None)
        return create_libero26_vr4wam(**kwargs)
    model = create_vr4wam_random_backbones(**kwargs)
    model.action_interface = copy.deepcopy(ACTION_INTERFACE)
    return model


def validate_transfer_checkpoint(model, payload, *, reset_proprio=False):
    """The only discarded source weights are the old proprio input projection (and, for a model with another
    number of action dimensions, the weights and biases of the action expert's input and output projections)."""
    expected = getattr(model, "action_interface", None)
    actual = payload.get("action_interface")
    if not reset_proprio:
        if expected != actual:
            raise ValueError(
                "Checkpoint action interface mismatch; use the explicit finetune loader."
            )
        return
    from vr4wam.research.pretrain import ACTION_INTERFACE as PRETRAIN_INTERFACE
    from vr4wam.research.robotwin_c2r import ACTION_INTERFACE as ROBOTWIN_INTERFACE
    from vr4wam.research.robotwin_c2r import (
        JOINT_ACTION_INTERFACE,
        RELATIVE_ACTION_INTERFACE,
        RELATIVE_JOINT_ACTION_INTERFACE,
    )
    from vr4wam.research.robocasa_gr1_finetune import ACTION_INTERFACE as ROBOCASA_GR1_INTERFACE
    from vr4wam.research.robocasa_gr1_finetune import RESET_ACTION_HEAD_KEYS, ROBOCASA_GR1_ACTION_DIM

    agibot = expected in (ACTION_INTERFACE, ROBOTWIN_INTERFACE) and actual is None
    same_head = (RELATIVE_ACTION_INTERFACE, ACTION_INTERFACE, JOINT_ACTION_INTERFACE, RELATIVE_JOINT_ACTION_INTERFACE)
    pretrained = expected in same_head and actual == PRETRAIN_INTERFACE
    # RoboCasa-GR1 has 29 action dimensions: the input and output projections of the action expert start
    # fresh, like the proprio projection. Every other weight is loaded.
    pretrained_29d = expected == ROBOCASA_GR1_INTERFACE and actual == PRETRAIN_INTERFACE
    if not (agibot or pretrained or pretrained_29d):
        raise ValueError(
            "Proprio reset is only for AgiBot -> LIBERO26/RoboTwin26 or pretraining -> "
            "relative RoboTwin26 / LIBERO26 / joint RoboTwin26 / relative-joint ARX5 / RoboCasa-GR1 weight transfer."
        )
    proprio = payload.get("proprio_encoder", {})
    target = model.proprio_encoder
    if target is None or tuple(proprio.get("weight", torch.empty(0)).shape) != (
        target.out_features,
        20,
    ):
        raise ValueError("AgiBot source must contain the 20D proprio projection.")
    if tuple(proprio.get("bias", torch.empty(0)).shape) != (target.out_features,):
        raise ValueError("AgiBot source proprio bias is missing or incompatible.")
    source = payload.get("mot", {})
    destination = model.mot.state_dict()
    action_dim = ROBOCASA_GR1_ACTION_DIM if pretrained_29d else 26
    if pretrained_29d:
        hidden_dim = int(model.action_expert.action_encoder.out_features)
        head_shapes = {
            "mixtures.action.action_encoder.weight": lambda dim: (hidden_dim, dim),
            "mixtures.action.action_encoder.bias": lambda dim: (hidden_dim,),
            "mixtures.action.head.weight": lambda dim: (dim, hidden_dim),
            "mixtures.action.head.bias": lambda dim: (dim,),
        }
        if set(head_shapes) != set(RESET_ACTION_HEAD_KEYS) or not set(RESET_ACTION_HEAD_KEYS) <= set(destination):
            raise ValueError("RoboCasa-GR1 transfer expects the action expert's input and output projections.")
        for key, shape in head_shapes.items():
            tensor = source.get(key)
            if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape(26):
                raise ValueError(f"RoboCasa-GR1 transfer needs the 26D source tensor {key} of shape {shape(26)}.")
            if tuple(destination[key].shape) != shape(action_dim):
                raise ValueError(f"RoboCasa-GR1 transfer needs the {action_dim}D model tensor {key}.")
        # These four tensors keep the model's fresh values. The payload carries them, so the checks and the
        # load below still cover every tensor.
        source = {**source, **{key: destination[key].detach().clone() for key in RESET_ACTION_HEAD_KEYS}}
        payload["mot"] = source
    if set(source) != set(destination) or any(
        not isinstance(source[key], torch.Tensor) or source[key].shape != value.shape
        for key, value in destination.items()
        if key in source
    ):
        raise ValueError(
            "Transfer requires complete matching world/action/adapter weights."
        )
    if model.action_expert.action_dim != action_dim:
        raise ValueError(f"Transfer must retain both {action_dim}D action input/output heads.")
    injection = getattr(model, "injection", None)
    if (injection is None) != ("injection" not in payload):
        raise ValueError("Transfer must preserve the source injection configuration.")
    multiview = getattr(model, "multiview", None)
    expected_mv = multiview.trainable_state_dict() if multiview is not None else {}
    if set(expected_mv) != set(payload.get("multiview", {})):
        raise ValueError("Transfer must preserve all source multi-view parameters.")


def step_padded_action(
    scheduler, prediction, delta, sample, timestep, next_timestep, active_dim
):
    """Unused slots follow x_sigma = sigma * noise, matching zero clean targets."""
    result = scheduler.step(prediction, delta, sample)
    # Read both schedule endpoints directly: bf16 delta + sigma need not sum to
    # zero on the terminal step, leaving a spurious residual in padded slots.
    ratio = next_timestep.float() / timestep.float().clamp_min(scheduler.eps)
    if ratio.ndim:
        ratio = ratio.reshape(-1, *([1] * (sample.ndim - 1)))
    result[..., active_dim:] = sample[..., active_dim:] * ratio.to(sample)
    return result
