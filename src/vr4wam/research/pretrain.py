# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Dual-arm pretraining policies: both DiTs random, relative EEF26 action interface.

Same construction as the RoboTwin C2R scratch factory; only the declared action interface
differs (local relative end-effector targets instead of absolute poses), so checkpoints carry
what their 20 active action dimensions mean.
"""

from __future__ import annotations

import copy

ACTION_INTERFACE = {
    "name": "pretrain_relative_eef_26d_v1",
    "action_dim": 26,
    "active_dim": 20,
    "rotation": "relative_rotation_6d_rows",
    "translation": "relative_in_start_ee_frame",
    "gripper": "open_fraction_2x_minus_1",
    "proprio_dim": 20,
    "proprio": "absolute_canonical_eef20",
    "camera_layout": "robotwin_three_views",
}


COMPOSITIONS = {(("agibot_vjepa21", "wan_vae"), "dino_forcing")}


def _validate_model(kwargs):
    variant = kwargs.get("variant")
    if variant == "composition":
        config = kwargs.get("variant_config") or {}
        spaces = tuple(space["name"] for space in config.get("spaces", []))
        if (spaces, config.get("method")) not in COMPOSITIONS:
            raise ValueError(f"Pretraining has no composition {spaces} {config.get('method')}")
    elif variant not in {"predictive_prefill", "future_state"}:
        raise ValueError("Pretraining supports native WAN, single-space and the V-JEPA 2.1 + Wan VAE Feature Forcing composition")
    if kwargs["action_dit_config"]["action_dim"] != 26 or kwargs["proprio_dim"] != 20:
        raise ValueError("Pretraining requires action26 (20 active) and proprio20")


def compile_mot_regions(model, *, backend="inductor"):
    """torch.compile the two per-layer MoT helpers (pre-attention: modulation, norms, q/k/v, RoPE;
    post-attention: output projection, gates, text cross-attention, FFN) of every expert.

    Runtime patch on this instance only: the baseline files, module tree and state-dict keys are
    unchanged, and the mixed flash attention between them stays eager. With inlined nn.Module
    parameters one graph serves all layers of an expert; the cache limit covers both experts and
    the passes of a training step."""
    import torch

    mot = getattr(model, "mot", None)
    if mot is None:
        raise ValueError("compile_mot_regions needs a VR4WAM model with a MoT")
    torch._dynamo.config.cache_size_limit = max(int(torch._dynamo.config.cache_size_limit), 64)
    mot._build_expert_attention_io = torch.compile(mot._build_expert_attention_io, backend=backend, dynamic=False)
    mot._apply_expert_post_block = torch.compile(type(mot)._apply_expert_post_block, backend=backend, dynamic=False)
    return model


def create_pretrain_random_backbones(**kwargs):
    import os

    import torch

    from vr4wam.research.video_initialization import create_vr4wam_random_backbones

    _validate_model(kwargs)
    model = create_vr4wam_random_backbones(**kwargs)
    model.action_interface = copy.deepcopy(ACTION_INTERFACE)
    if os.environ.get("VR4WAM_DIT_COMPILE", "0") == "1" and torch.cuda.is_available():
        compile_mot_regions(model)
    return model
