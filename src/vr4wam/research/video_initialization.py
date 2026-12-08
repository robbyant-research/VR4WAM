# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Opt-in backbone initialization options; the earlier video-only behavior stays intact."""

from __future__ import annotations

import os

import torch
from omegaconf import DictConfig, OmegaConf

from vr4wam.models.wan22.action_dit import ActionDiT
from vr4wam.models.wan22.wan_video_dit import WanVideoDiT
from vr4wam.utils.logging_config import get_logger

logger = get_logger(__name__)


@torch.no_grad()
def randomize_video_backbone(model, video_dit_config, *, seed: int):
    """Replace only native Wan tensors; preserve adapters, object aliases and RNG."""
    config = (
        OmegaConf.to_container(video_dit_config, resolve=True)
        if isinstance(video_dit_config, DictConfig)
        else dict(video_dit_config)
    )
    # Construct on CPU in an isolated stream. Action/proprio/state projections
    # were already initialized by the unchanged pretrained factory.
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(int(seed))
        fresh = WanVideoDiT(**config)
    source = fresh.state_dict()
    destination = model.video_expert.state_dict()
    for name, value in source.items():
        if name not in destination or destination[name].shape != value.shape:
            raise ValueError(f"Video initialization shape mismatch: {name}")
    for name, value in source.items():
        destination[name].copy_(value)
    model.model_paths["video_dit"] = f"RANDOM_INIT(seed={int(seed)})"
    logger.info(
        "[video-init] random seed=%d tensors=%d; action, VAE, text and state adapters unchanged",
        int(seed),
        len(source),
    )
    return model


def create_vr4wam_random_video(*, video_dit_config, random_video_seed=42, **kwargs):
    """Construct the matched baseline first, then reset only its video backbone."""
    if kwargs.get("skip_dit_load_from_pretrain", False):
        raise ValueError(
            "Video-only random initialization must retain pretrained ActionDiT"
        )
    if kwargs.get("variant", "base") not in ("predictive_prefill", "future_state"):
        raise ValueError(
            "Video-only initialization is scoped to the world-action model and its state-space variant"
        )
    from vr4wam.runtime import create_vr4wam

    model = create_vr4wam(video_dit_config=video_dit_config, **kwargs)
    return randomize_video_backbone(model, video_dit_config, seed=random_video_seed)


@torch.no_grad()
def randomize_action_backbone(model, action_dit_config, *, seed: int):
    """Reset every native ActionDiT tensor, preserving MoT aliases and attached modules."""
    config = (
        OmegaConf.to_container(action_dit_config, resolve=True)
        if isinstance(action_dit_config, DictConfig)
        else dict(action_dit_config)
    )
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(int(seed))
        fresh = ActionDiT(**config)
    source = fresh.state_dict()
    destination = model.action_expert.state_dict()
    for name, value in source.items():
        if name not in destination or destination[name].shape != value.shape:
            raise ValueError(f"Action initialization shape mismatch: {name}")
    for name, value in source.items():
        destination[name].copy_(value)
    model.model_paths["action_dit_backbone"] = f"RANDOM_INIT(seed={int(seed)})"
    logger.info(
        "[action-init] random seed=%d tensors=%d; includes action_encoder and head",
        int(seed),
        len(source),
    )
    return model


def create_vr4wam_random_backbones(
    *,
    video_dit_config,
    action_dit_config,
    random_video_seed=42,
    random_action_seed=42,
    proprio_interface=None,
    **kwargs,
):
    """Reset both DiTs after normal construction; retain pretrained frozen vision spaces.

    With ``skip_dit_load_from_pretrain`` (the simulator configs) this builds the plain model instead: evaluation
    loads every learned tensor from the checkpoint, so nothing is re-initialized (as in the LIBERO26 and RoboTwin26
    factories).
    """
    if kwargs.get("skip_dit_load_from_pretrain", False):
        from vr4wam.runtime import create_vr4wam

        model = create_vr4wam(video_dit_config=video_dit_config, action_dit_config=action_dit_config, **kwargs)
        if proprio_interface is not None:
            model.proprio_interface = proprio_interface
        return model
    if proprio_interface is not None:
        from vr4wam.datasets.lerobot.openwam80 import INTERFACE

        if (proprio_interface != INTERFACE or kwargs.get("proprio_dim") != 80
                or int(action_dit_config["action_dim"]) != 80):
            raise ValueError("OpenWAM80 requires 80D action and proprio inputs")
    # The global skip-pretrain flag also creates checkpoint-only codec placeholders.
    # Keep normal teacher/codec construction, then replace all native DiT tensors.
    # Small World's extra expert lives outside both DiTs and is left untouched.
    variant = kwargs.get("variant")
    if variant in ("composition", "small_world_composition"):
        if kwargs.get("skip_dit_load_from_pretrain", False):
            raise ValueError("Random composition must retain frozen vision/interface loading")
        from vr4wam.runtime import create_vr4wam

        model = create_vr4wam(
            video_dit_config=video_dit_config,
            action_dit_config=action_dit_config,
            **kwargs,
        )
        randomize_video_backbone(model, video_dit_config, seed=random_video_seed)
    else:
        model = create_vr4wam_random_video(
            video_dit_config=video_dit_config,
            action_dit_config=action_dit_config,
            random_video_seed=random_video_seed,
            **kwargs,
        )
    randomize_action_backbone(model, action_dit_config, seed=random_action_seed)
    if proprio_interface is not None:
        model.proprio_interface = proprio_interface
    model.backbone_initialization = {
        "scope": "video_and_action_dit",
        "video": {
            "source": "native_random_constructor",
            "seed": int(random_video_seed),
        },
        "action": {
            "source": "native_random_constructor",
            "seed": int(random_action_seed),
        },
        "frozen_vision_and_interfaces": "unchanged",
    }
    if variant == "small_world_composition":
        seed = os.environ.get("EXPERIMENT_MODEL_INIT_SEED")
        model.backbone_initialization["small_world"] = {
            "source": "fresh SmallWorldExpert constructor",
            "stream": "model_init",
            "seed": None if seed is None else int(seed),
        }
    return model
