# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Small World on both natively random DiTs: initialization ownership and LR ratio."""

from __future__ import annotations

import importlib.util
import sys
from types import SimpleNamespace

import pytest
import torch
from torch.optim.lr_scheduler import ConstantLR, LinearLR, SequentialLR

from vr4wam.models.wan22.action_dit import ActionDiT
from vr4wam.models.wan22.wan_video_dit import WanVideoDiT
from vr4wam.research.representation.small_world_composition import (
    VR4WAMSmallWorldComposition,
)
from vr4wam.research.video_initialization import create_vr4wam_random_backbones
from vr4wam.training_scope import trainable_parameters_for_scope
from tests.research.test_composition_wam import _FrozenSpace
from tests.research.test_small_world_composition import model as small_world_model

# Exactly the tiny experts built by tests.research.test_composition_wam._model.
VIDEO_CONFIG = {
    "hidden_dim": 32,
    "in_dim": 2,
    "out_dim": 2,
    "ffn_dim": 64,
    "text_dim": 16,
    "freq_dim": 32,
    "eps": 1e-6,
    "patch_size": (1, 1, 1),
    "num_heads": 2,
    "attn_head_dim": 8,
    "num_layers": 2,
    "has_image_input": False,
    "seperated_timestep": True,
    "require_vae_embedding": False,
    "require_clip_embedding": False,
    "fuse_vae_embedding_in_latents": True,
    "action_conditioned": False,
    "video_attention_mask_mode": "first_frame_causal",
    "use_gradient_checkpointing": False,
}
ACTION_CONFIG = {
    "hidden_dim": 32,
    "action_dim": 5,
    "ffn_dim": 64,
    "text_dim": 16,
    "freq_dim": 32,
    "eps": 1e-6,
    "num_heads": 2,
    "attn_head_dim": 8,
    "num_layers": 2,
    "use_gradient_checkpointing": False,
}


@pytest.fixture(autouse=True)
def frozen_helpers(monkeypatch):
    monkeypatch.setattr(
        VR4WAMSmallWorldComposition, "_make_frozen_space", staticmethod(_FrozenSpace)
    )


def _build(lr_multiplier=1.0):
    """Stand-in for the normal pretrained factory (fixed model-init seed inside)."""
    policy = small_world_model(width=16, lr_multiplier=lr_multiplier)
    policy.model_paths = {"video_dit": "wan.pt", "action_dit_backbone": "action.pt"}
    return policy


def _state(module):
    return {key: value.clone() for key, value in module.state_dict().items()}


def _fresh(cls, config, seed=42):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return cls(**config).state_dict()


@pytest.mark.parametrize("init_seed", [None, "42"])
def test_both_dits_reset_while_small_world_expert_is_unchanged(monkeypatch, init_seed):
    """Random factory resets both DiTs; the small expert equals the pretrained build."""
    if init_seed is None:
        monkeypatch.delenv("EXPERIMENT_MODEL_INIT_SEED", raising=False)
    else:
        monkeypatch.setenv("EXPERIMENT_MODEL_INIT_SEED", init_seed)
    reference = _build()
    reference_rng = torch.get_rng_state()
    calls = []

    def factory(**kwargs):
        calls.append(kwargs)
        return _build()

    monkeypatch.setitem(
        sys.modules, "vr4wam.runtime", SimpleNamespace(create_vr4wam=factory)
    )
    torch.manual_seed(2718)
    policy = create_vr4wam_random_backbones(
        video_dit_config=VIDEO_CONFIG,
        action_dit_config=ACTION_CONFIG,
        variant="small_world_composition",
        variant_config={"method": "late_fusion"},
    )
    assert calls[0]["variant"] == "small_world_composition"
    assert calls[0]["variant_config"] == {"method": "late_fusion"}
    # Both randomizers run in forked streams: only the normal build consumed RNG.
    assert torch.equal(torch.get_rng_state(), reference_rng)
    assert policy.video_expert is policy.mot.mixtures["video"]
    assert policy.action_expert is policy.mot.mixtures["action"]
    expected_small = reference.small_world_expert.state_dict()
    actual_small = policy.small_world_expert.state_dict()
    assert expected_small.keys() == actual_small.keys()
    for key, value in expected_small.items():
        assert torch.equal(actual_small[key], value), key
    for expert, cls, config, name in (
        (policy.video_expert, WanVideoDiT, VIDEO_CONFIG, "video"),
        (policy.action_expert, ActionDiT, ACTION_CONFIG, "action"),
    ):
        fresh = _fresh(cls, config)
        old = getattr(reference, f"{name}_expert").state_dict()
        for key, value in fresh.items():
            assert torch.equal(expert.state_dict()[key], value), key
        assert any(not torch.equal(old[key], value) for key, value in fresh.items())
    for module in ("proprio_encoder",):
        for key, value in getattr(reference, module).state_dict().items():
            assert torch.equal(getattr(policy, module).state_dict()[key], value)
    assert policy.model_paths == {
        "video_dit": "RANDOM_INIT(seed=42)",
        "action_dit_backbone": "RANDOM_INIT(seed=42)",
    }
    record = policy.backbone_initialization
    assert record["scope"] == "video_and_action_dit"
    assert record["small_world"] == {
        "source": "fresh SmallWorldExpert constructor",
        "stream": "model_init",
        "seed": None if init_seed is None else 42,
    }


def test_plain_composition_metadata_has_no_small_world_entry(monkeypatch):
    from tests.research.test_video_initialization import (
        ACTION_CONFIG as TINY_ACTION,
    )
    from tests.research.test_video_initialization import (
        CONFIG as TINY_VIDEO,
    )
    from tests.research.test_video_initialization import (
        make_two_dit_model,
    )

    monkeypatch.setitem(
        sys.modules,
        "vr4wam.runtime",
        SimpleNamespace(create_vr4wam=lambda **kwargs: make_two_dit_model()),
    )
    policy = create_vr4wam_random_backbones(
        video_dit_config=TINY_VIDEO,
        action_dit_config=TINY_ACTION,
        variant="composition",
    )
    assert "small_world" not in policy.backbone_initialization


def test_unscoped_variants_still_use_video_only_guard(monkeypatch):
    with pytest.raises(ValueError, match="scoped to the world-action model"):
        create_vr4wam_random_backbones(
            video_dit_config=VIDEO_CONFIG,
            action_dit_config=ACTION_CONFIG,
            variant="state_bridge",
        )


def test_skip_pretrain_builds_the_plain_model_for_evaluation(monkeypatch):
    """Simulator configs skip every pretrained load; the scratch factory then builds the plain model to load."""
    import vr4wam.runtime as runtime

    calls = {}

    def fake_create_vr4wam(**kwargs):
        calls.update(kwargs)
        return SimpleNamespace()

    monkeypatch.setattr(runtime, "create_vr4wam", fake_create_vr4wam)
    model = create_vr4wam_random_backbones(
        video_dit_config=VIDEO_CONFIG,
        action_dit_config=ACTION_CONFIG,
        variant="small_world_composition",
        skip_dit_load_from_pretrain=True,
        random_video_seed=7,
    )
    assert calls["skip_dit_load_from_pretrain"] is True
    assert calls["variant"] == "small_world_composition" and "random_video_seed" not in calls
    assert not hasattr(model, "backbone_initialization")


def _replica_scheduler(optimizer, total_steps, warmup_steps):
    """Mirror of `Wan22Trainer._build_scheduler` (trainer.py ~L859-910), constant branch:
    LinearLR warmup then ConstantLR via SequentialLR; warmup = 5% of
    `lr_scheduler_total_steps` (trainer.py ~L274-297). Param groups come from
    `optimizer_parameter_groups` (trainer.py ~L254-267)."""
    remaining = max(total_steps - warmup_steps, 1)
    main = ConstantLR(optimizer, factor=1.0, total_iters=remaining)
    warmup = LinearLR(
        optimizer,
        start_factor=1.0 / warmup_steps,
        end_factor=1.0,
        total_iters=warmup_steps,
    )
    return SequentialLR(optimizer, schedulers=[warmup, main], milestones=[warmup_steps])


def _trainer_scheduler(optimizer, total_steps, warmup_steps):
    from vr4wam.trainer import Wan22Trainer

    trainer = object.__new__(Wan22Trainer)
    trainer.learning_rate = 1e-4
    trainer.optimizer = optimizer
    return trainer._build_scheduler("constant", total_steps, warmup_steps)


@pytest.mark.parametrize("builder", ["replica", "trainer"])
@pytest.mark.parametrize("multiplier", [0.5, 2.0, 4.0, 8.0])
def test_constant_schedule_keeps_small_world_lr_ratio(builder, multiplier):
    """Calibration schedule: total 100k, 5k warmup (trainer: 5%), constant 1e-4."""
    if builder == "trainer" and importlib.util.find_spec("accelerate") is None:
        pytest.skip("vr4wam.trainer imports accelerate, absent from this environment")
    total_steps, base_lr = 100_000, 1e-4
    warmup_steps = int(total_steps * 0.05)
    assert warmup_steps == 5000
    policy = _build(lr_multiplier=multiplier)
    parameters = list(trainable_parameters_for_scope(policy, "dit"))
    groups = policy.optimizer_parameter_groups(parameters, base_lr=base_lr)
    optimizer = torch.optim.AdamW(
        groups, lr=base_lr, weight_decay=0.01, betas=(0.9, 0.95)
    )
    reference = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=base_lr)
    build = _trainer_scheduler if builder == "trainer" else _replica_scheduler
    scheduler = build(optimizer, total_steps, warmup_steps)
    reference_scheduler = _replica_scheduler(reference, total_steps, warmup_steps)
    optimizer.step()  # no gradients: a no-op that marks the optimizer as stepped
    reference.step()
    checkpoints = {0, 1, 2500, 4999, 5000, 5001, 20_000, 39_999}
    seen = set()
    for step in range(40_000):
        if step in checkpoints:
            main, auxiliary = (group["lr"] for group in optimizer.param_groups)
            expected = reference.param_groups[0]["lr"]
            assert main == pytest.approx(expected, rel=1e-12), step
            assert auxiliary / main == pytest.approx(multiplier, rel=1e-12), step
            if step >= warmup_steps:
                assert main == pytest.approx(base_lr, rel=1e-12), step
            else:
                assert main < base_lr
            seen.add(step)
        scheduler.step()
        reference_scheduler.step()
    assert seen == checkpoints


def _flat(node, prefix=""):
    if isinstance(node, dict):
        out = {}
        for key, value in node.items():
            out.update(_flat(value, f"{prefix}{key}."))
        return out
    return {prefix[:-1]: node}


def _differing(left, right):
    from omegaconf import OmegaConf

    a = _flat(OmegaConf.to_container(left, resolve=True))
    b = _flat(OmegaConf.to_container(right, resolve=True))
    keys = (a.keys() | b.keys()) - {"output_dir"}  # ${now:...} differs per compose
    return {key for key in keys if a.get(key, "<absent>") != b.get(key, "<absent>")}


def test_small_world_calibration_task_matches_fusion_except_model_fields():
    """Multi-expert on AgiBot = the matched Wan+DINOv3 Fusion config with only the expert fields swapped in."""
    from pathlib import Path

    from hydra import compose, initialize_config_dir

    root = Path(__file__).resolve().parents[2] / "configs"
    pair = ["benchmark=agibot", "space=wan_vae", "space2=dinov3"]
    with initialize_config_dir(config_dir=str(root), version_base="1.3"):
        cfg = compose(config_name="train", overrides=[*pair, "coupling=multi_expert"])
        fusion = compose(config_name="train", overrides=[*pair, "coupling=fusion"])
        pretrained = compose(config_name="train", overrides=[*pair, "coupling=multi_expert", "init=wan22"])
        scaled = compose(
            config_name="train",
            overrides=[*pair, "coupling=multi_expert", "model.variant_config.small_world_lr_multiplier=4.0"],
        )
    assert _differing(cfg, fusion) == {
        "coupling.name",
        "model.variant",
        "model.variant_config.method",
        "model.variant_config.small_world_hidden_dim",
        "model.variant_config.small_world_ffn_dim",
        "model.variant_config.small_world_lr_multiplier",
    }
    assert _differing(cfg, pretrained) == {
        "init.name",
        "model._target_",
        "model.action_dit_pretrained_path",
        "model.random_video_seed",
        "model.random_action_seed",
    }
    assert _differing(cfg, scaled) == {"model.variant_config.small_world_lr_multiplier"}
    assert scaled.model.variant_config.small_world_lr_multiplier == 4.0
    model = cfg.model
    assert model._target_.endswith("create_vr4wam_random_backbones")
    assert model.variant == "small_world_composition"
    assert model.random_video_seed == model.random_action_seed == 42
    variant = model.variant_config
    assert variant.method == "late_fusion"
    assert [space.name for space in variant.spaces] == ["wan_vae", "agibot_dinov3_4l"]
    assert (variant.small_world_hidden_dim, variant.small_world_ffn_dim) == (1024, 4096)
    assert variant.small_world_lr_multiplier == 2.0
    assert (
        variant.primary_weight
        == variant.auxiliary_weight
        == model.loss.lambda_action
        == 1
    )
    assert (cfg.learning_rate, cfg.lr_scheduler_type) == (1e-4, "constant")
    assert (cfg.lr_scheduler_total_steps, cfg.max_steps) == (100_000, 40_000)
    assert cfg.seed == cfg.model_init_seed == cfg.injection_init_seed == 42
    assert cfg.training_flops.enabled
    assert cfg.agibot_validation.action_loss_mc_samples == 4
    assert cfg.agibot_unseen_validation.action_loss_mc_samples == 4
