# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""CPU tests for historical video-only and complete two-DiT initialization."""

import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from torch import nn

from vr4wam.models.wan22.action_dit import ActionDiT
from vr4wam.models.wan22.wan_video_dit import WanVideoDiT
from vr4wam.research.video_initialization import (
    create_vr4wam_random_backbones,
    create_vr4wam_random_video,
    randomize_action_backbone,
    randomize_video_backbone,
)

CONFIG = {
    "hidden_dim": 32,
    "in_dim": 2,
    "ffn_dim": 64,
    "out_dim": 2,
    "text_dim": 16,
    "freq_dim": 16,
    "eps": 1e-6,
    "patch_size": (1, 2, 2),
    "num_heads": 2,
    "attn_head_dim": 8,
    "num_layers": 2,
    "has_image_input": False,
    "seperated_timestep": True,
}
ACTION_CONFIG = {
    "hidden_dim": 16,
    "action_dim": 7,
    "ffn_dim": 32,
    "text_dim": 16,
    "freq_dim": 16,
    "eps": 1e-6,
    "num_heads": 2,
    "attn_head_dim": 8,
    "num_layers": 2,
}


def make_model():
    video = WanVideoDiT(**CONFIG)
    video.add_module("state_adapter", nn.Linear(4, 32))
    return SimpleNamespace(
        video_expert=video,
        action_expert=nn.Linear(8, 8),
        proprio_encoder=nn.Linear(4, 8),
        vae=nn.Linear(8, 4),
        model_paths={
            "video_dit": "wan.pt",
            "action_dit_backbone": "action.pt",
            "vae": "vae.pt",
        },
        mot=SimpleNamespace(mixtures={"video": video}),
    )


def test_reset_preserves_other_weights_rng_and_aliases():
    """Only the Wan tensors change; CPU RNG and attached modules stay identical."""
    torch.manual_seed(314)
    model = make_model()
    old_video = {k: v.clone() for k, v in model.video_expert.state_dict().items()}
    modules = [
        model.action_expert,
        model.proprio_encoder,
        model.vae,
        model.video_expert.state_adapter,
    ]
    old = [{k: v.clone() for k, v in module.state_dict().items()} for module in modules]
    rng = torch.get_rng_state().clone()
    alias = model.video_expert
    randomize_video_backbone(model, CONFIG, seed=42)
    assert torch.equal(rng, torch.get_rng_state())
    assert model.video_expert is alias is model.mot.mixtures["video"]
    for module, state in zip(modules, old):
        assert all(torch.equal(module.state_dict()[k], v) for k, v in state.items())
    assert not torch.equal(
        old_video["blocks.0.self_attn.q.weight"],
        model.video_expert.state_dict()["blocks.0.self_attn.q.weight"],
    )
    assert model.model_paths["action_dit_backbone"] == "action.pt"
    assert model.model_paths["video_dit"] == "RANDOM_INIT(seed=42)"


def test_reset_equals_fresh_wan_constructor_and_is_repeatable():
    """Randomization uses the existing Wan constructor, not a partial linear reset."""
    model = make_model()
    torch.manual_seed(42)
    expected = WanVideoDiT(**CONFIG).state_dict()
    randomize_video_backbone(model, CONFIG, seed=42)
    assert all(
        torch.equal(model.video_expert.state_dict()[k], v) for k, v in expected.items()
    )
    randomize_video_backbone(model, CONFIG, seed=42)
    assert all(
        torch.equal(model.video_expert.state_dict()[k], v) for k, v in expected.items()
    )


def test_factory_keeps_normal_construction_and_training_rng(monkeypatch):
    """Same model seed gives identical non-video parameters and post-build RNG."""
    runtime = SimpleNamespace(create_vr4wam=lambda **kwargs: make_model())
    monkeypatch.setitem(sys.modules, "vr4wam.runtime", runtime)
    torch.manual_seed(42)
    reference = runtime.create_vr4wam()
    rng = torch.get_rng_state().clone()
    torch.manual_seed(42)
    model = create_vr4wam_random_video(
        video_dit_config=CONFIG, variant="predictive_prefill"
    )
    assert torch.equal(rng, torch.get_rng_state())
    for name in ("action_expert", "proprio_encoder", "vae"):
        assert all(
            torch.equal(v, getattr(model, name).state_dict()[k])
            for k, v in getattr(reference, name).state_dict().items()
        )


def test_rejects_joint_video_action_skip_flag():
    """The historical checkpoint-loading shortcut cannot randomize ActionDiT here."""
    with pytest.raises(ValueError, match="retain pretrained ActionDiT"):
        create_vr4wam_random_video(
            video_dit_config=CONFIG, skip_dit_load_from_pretrain=True
        )


def test_bfloat16_reset_keeps_dtype_and_finite_gradients():
    """The inplace copy preserves production parameter dtype and differentiability."""
    model = make_model()
    model.video_expert.to(dtype=torch.bfloat16)
    randomize_video_backbone(model, CONFIG, seed=42)
    output = model.video_expert(
        x=torch.randn(1, 2, 3, 4, 4, dtype=torch.bfloat16),
        timestep=torch.tensor([1000.0], dtype=torch.bfloat16),
        context=torch.randn(1, 4, 16, dtype=torch.bfloat16),
        fuse_vae_embedding_in_latents=True,
    )
    assert output.dtype == torch.bfloat16 and torch.isfinite(output).all()
    output.float().square().mean().backward()
    grads = [p.grad for p in model.video_expert.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(grad).all() for grad in grads)


def make_two_dit_model():
    model = make_model()
    model.action_expert = ActionDiT(**ACTION_CONFIG)
    model.action_expert.add_module("extra_adapter", nn.Linear(4, 16))
    model.mot.mixtures["action"] = model.action_expert
    model.teacher = nn.Linear(4, 4).requires_grad_(False)
    model.pca = nn.Linear(4, 2).requires_grad_(False)
    return model


@pytest.mark.parametrize("variant", ["future_state", "composition"])
def test_both_random_factory_resets_all_native_tensors_and_preserves_interfaces(
    monkeypatch, variant,
):
    """Both DiTs equal fresh constructors; the normal factory still loads frozen assets."""
    torch.manual_seed(314)
    model = make_two_dit_model()
    video, action = model.video_expert, model.action_expert
    original = {k: v.clone() for k, v in action.state_dict().items()}
    action.blocks[0].self_attn.q.weight.requires_grad_(False)
    modules = [
        model.teacher,
        model.pca,
        model.vae,
        model.proprio_encoder,
        video.state_adapter,
        action.extra_adapter,
    ]
    preserved = [{k: v.clone() for k, v in m.state_dict().items()} for m in modules]
    rng = torch.get_rng_state().clone()
    calls = []

    def factory(**kwargs):
        calls.append(kwargs)
        return model

    monkeypatch.setitem(
        sys.modules, "vr4wam.runtime", SimpleNamespace(create_vr4wam=factory)
    )
    result = create_vr4wam_random_backbones(
        video_dit_config=CONFIG,
        action_dit_config=ACTION_CONFIG,
        variant=variant,
        skip_dit_load_from_pretrain=False,
    )
    assert result is model
    assert calls[0]["action_dit_config"] == ACTION_CONFIG
    assert not calls[0]["skip_dit_load_from_pretrain"]
    assert torch.equal(rng, torch.get_rng_state())
    assert video is model.video_expert is model.mot.mixtures["video"]
    assert action is model.action_expert is model.mot.mixtures["action"]
    assert not action.blocks[0].self_attn.q.weight.requires_grad
    for module, state in zip(modules, preserved):
        assert all(torch.equal(module.state_dict()[k], v) for k, v in state.items())
    for expert, cls, config in (
        (video, WanVideoDiT, CONFIG),
        (action, ActionDiT, ACTION_CONFIG),
    ):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            expected = cls(**config).state_dict()
        assert all(torch.equal(expert.state_dict()[k], v) for k, v in expected.items())
    for key in ("action_encoder.weight", "head.weight", "blocks.0.self_attn.q.weight"):
        assert not torch.equal(original[key], action.state_dict()[key])
    assert model.model_paths["action_dit_backbone"] == "RANDOM_INIT(seed=42)"
    assert model.model_paths["video_dit"] == "RANDOM_INIT(seed=42)"
    assert model.backbone_initialization["scope"] == "video_and_action_dit"


def test_action_seed_is_repeatable_and_does_not_change_video():
    """The two experts use independently isolated streams, not order-dependent seeds."""
    model = make_two_dit_model()
    video = {k: v.clone() for k, v in model.video_expert.state_dict().items()}
    randomize_action_backbone(model, ACTION_CONFIG, seed=42)
    action = {k: v.clone() for k, v in model.action_expert.state_dict().items()}
    randomize_action_backbone(model, ACTION_CONFIG, seed=42)
    assert all(
        torch.equal(model.action_expert.state_dict()[k], v) for k, v in action.items()
    )
    randomize_action_backbone(model, ACTION_CONFIG, seed=43)
    assert not torch.equal(action["head.weight"], model.action_expert.head.weight)
    assert all(
        torch.equal(model.video_expert.state_dict()[k], v) for k, v in video.items()
    )


def test_action_shape_mismatch_leaves_destination_unchanged():
    """Validate the complete native state before copying any tensor."""
    model = make_two_dit_model()
    before = {k: v.clone() for k, v in model.action_expert.state_dict().items()}
    with pytest.raises(ValueError, match="Action initialization shape mismatch"):
        randomize_action_backbone(model, {**ACTION_CONFIG, "action_dim": 8}, seed=42)
    assert all(
        torch.equal(model.action_expert.state_dict()[k], v) for k, v in before.items()
    )


def test_random_action_bfloat16_forward_and_backward():
    """Reset parameters in place without changing dtype or breaking gradients."""
    model = make_two_dit_model()
    model.action_expert.to(dtype=torch.bfloat16)
    randomize_action_backbone(model, ACTION_CONFIG, seed=42)
    output = model.action_expert(
        action_tokens=torch.randn(1, 4, 7, dtype=torch.bfloat16),
        timestep=torch.tensor([1000.0], dtype=torch.bfloat16),
        context=torch.randn(1, 4, 16, dtype=torch.bfloat16),
    )
    assert output.dtype == torch.bfloat16 and torch.isfinite(output).all()
    output.float().square().mean().backward()
    grads = [p.grad for p in model.action_expert.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
