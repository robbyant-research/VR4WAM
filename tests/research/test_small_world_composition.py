# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Independent predictive expert: routing, gradients and deployment contracts."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from vr4wam.research.representation.small_world_composition import (
    VR4WAMSmallWorldComposition,
)
from vr4wam.training_scope import apply_train_mode, trainable_parameters_for_scope
from tests.research.test_composition_wam import (
    _GRID,
    _HW,
    _N,
    _condition,
    _FrozenSpace,
    _sample,
    _specs,
)
from tests.research.test_composition_wam import (
    _model as shared_model,
)


@pytest.fixture(autouse=True)
def frozen_helpers(monkeypatch):
    monkeypatch.setattr(
        VR4WAMSmallWorldComposition, "_make_frozen_space", staticmethod(_FrozenSpace)
    )


def model(*, width=16, checkpoint=False, lr_multiplier=1.0, names=("wan_vae", "dinov3_4l")):
    base = shared_model(configure=False, proprio_dim=4)
    result = VR4WAMSmallWorldComposition(
        video_expert=base.video_expert,
        action_expert=base.action_expert,
        mot=base.mot,
        vae=base.vae,
        text_dim=base.text_dim,
        device="cpu",
        torch_dtype=torch.float32,
        proprio_dim=4,
    )
    result.video_expert.use_gradient_checkpointing = checkpoint
    result._configure_composition(
        method="late_fusion",
        spaces=_specs(names),
        primary_weight=1.0,
        auxiliary_weight=1.0,
        repa_tap_layer=1,
        repa_projector_hidden=20,
    )
    result._configure_small_world(width, width * 4, lr_multiplier)
    return result


@pytest.mark.parametrize("checkpoint", [False, True])
def test_training_gradients_optimizer_and_frozen_ownership(checkpoint):
    policy = model(checkpoint=checkpoint)
    apply_train_mode(policy, "dit")
    loss, metrics = policy.training_loss(_sample(proprio=True))
    assert torch.isfinite(loss) and metrics["loss_auxiliary"] > 0
    loss.backward()
    modules = [
        policy.video_expert.patch_embedding,
        policy.video_expert.head,
        policy.action_expert.head,
        policy.small_world_expert.state_encoder,
        policy.small_world_expert.head,
        policy.small_world_expert.text_embedding,
        policy.small_world_expert.blocks,
        policy.proprio_encoder,
    ]
    for module in modules:
        grads = [p.grad for p in module.parameters() if p.requires_grad]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)
        assert sum(g.abs().sum() for g in grads) > 0
    optimized = {id(p) for p in trainable_parameters_for_scope(policy, "dit")}
    assert all(id(p) in optimized for p in policy.small_world_expert.parameters())
    assert not policy.video_expert.composition_adapters
    assert not any("fixed" in key for key in policy.mot.state_dict())


def action_condition(policy):
    inputs, states, noisy, endpoint, pre, _ = _condition(policy, _sample(proprio=True))
    action_pre = policy.action_expert.pre_dit(
        action_tokens=torch.randn_like(inputs["action"]),
        timestep=endpoint * 0.4,
        context=inputs["context"],
        context_mask=inputs["context_mask"],
    )
    return inputs, states, noisy, endpoint, pre, action_pre


def test_two_worlds_are_isolated_but_action_reads_both():
    policy = model().eval()
    inputs, _, noisy, endpoint, pre, action_pre = action_condition(policy)
    original, _ = policy._action_pass_outputs(pre, action_pre)
    for changed_index, fixed_key in ((0, "auxiliary_world"), (1, "video")):
        changed = dict(noisy)
        changed[changed_index] = noisy[changed_index] + 2
        altered_pre, _ = policy._world_pre(
            changed,
            timestep=endpoint,
            grid_size=_GRID,
            context=inputs["context"],
            context_mask=inputs["context_mask"],
        )
        altered, _ = policy._action_pass_outputs(altered_pre, action_pre)
        torch.testing.assert_close(
            original[fixed_key], altered[fixed_key], atol=0, rtol=0
        )
        assert not torch.equal(original["action"], altered["action"])
    mask = policy._expert_mask(pre, action_pre)
    a = action_pre["tokens"].shape[1]
    assert not mask[:_N, _N:].any()
    assert not mask[_N + a :, : _N + a].any()
    assert mask[_N : _N + a].all()


def test_current_tokens_do_not_read_future_or_action_and_have_zero_time():
    policy = model().eval()
    inputs, _, noisy, endpoint, pre, action_pre = action_condition(policy)
    original, _ = policy._action_pass_outputs(pre, action_pre)
    changed = {i: value.clone() for i, value in noisy.items()}
    changed[0][:, :, 1:] += 3
    changed[1][:, _HW:] += 4
    changed_pre, _ = policy._world_pre(
        changed,
        timestep=endpoint,
        grid_size=_GRID,
        context=inputs["context"],
        context_mask=inputs["context_mask"],
    )
    altered, _ = policy._action_pass_outputs(changed_pre, action_pre)
    for name in ("video", "auxiliary_world"):
        torch.testing.assert_close(
            original[name][:, :_HW], altered[name][:, :_HW], atol=0, rtol=0
        )
    zero_pre, _ = policy._world_pre(
        noisy,
        timestep=torch.zeros_like(endpoint),
        grid_size=_GRID,
        context=inputs["context"],
        context_mask=inputs["context_mask"],
    )
    torch.testing.assert_close(
        pre["auxiliary_world_pre"]["t"][:, :_HW],
        zero_pre["auxiliary_world_pre"]["t"][:, :_HW],
        atol=0,
        rtol=0,
    )


def test_action_loss_backpropagates_into_both_worlds_without_auxiliary_loss():
    policy = model()
    apply_train_mode(policy, "dit")
    _, _, _, _, pre, action_pre = action_condition(policy)
    outputs, _ = policy._action_pass_outputs(pre, action_pre)
    policy.action_expert.post_dit(
        outputs["action"], action_pre
    ).square().mean().backward()
    for expert in (policy.video_expert, policy.small_world_expert):
        assert expert.blocks[0].self_attn.v.weight.grad.abs().sum() > 0
    assert policy.small_world_expert.head.weight.grad is None


def test_joint_forward_and_cached_action_agree():
    policy = model().eval()
    _inputs, _, _, _endpoint, pre, action_pre = action_condition(policy)
    outputs, _ = policy._action_pass_outputs(pre, action_pre)
    cache, mask, length = policy._prefill_action_world(pre, action_pre)
    assert length == 2 * _N
    actual = policy.mot.forward_action_with_video_cache(
        action_tokens=action_pre["tokens"],
        action_freqs=action_pre["freqs"],
        action_t_mod=action_pre["t_mod"],
        action_context_payload={
            "context": action_pre["context"],
            "mask": action_pre["context_mask"],
        },
        video_kv_cache=cache,
        attention_mask=mask,
        video_seq_len=length,
    )
    torch.testing.assert_close(actual, outputs["action"], atol=2e-6, rtol=2e-6)


def test_native_checkpoint_roundtrip_and_architecture_mismatch(tmp_path):
    policy = model().eval()
    sample = _sample(1, proprio=True)
    kwargs = {
        "prompt": None,
        "input_image": sample["video"][0, :, 0],
        "proprio": sample["proprio"][0, 0],
        "context": sample["context"],
        "context_mask": sample["context_mask"],
        "action_horizon": 8,
        "num_video_frames": 9,
        "num_inference_steps": 2,
        "seed": 17,
    }
    expected = policy.infer_action(**kwargs)["action"]
    path = tmp_path / "state.pt"
    policy.save_checkpoint(path, step=3)
    restored = model().eval()
    restored.load_checkpoint(path)
    torch.testing.assert_close(
        expected, restored.infer_action(**kwargs)["action"], atol=0, rtol=0
    )
    assert restored._frozen_spaces[1].current_calls == 1
    assert restored._frozen_spaces[1].target_calls == 0
    different = model(width=8)
    with pytest.raises(ValueError, match="missing or incompatible"):
        different.load_checkpoint(path)
    payload = torch.load(path, weights_only=False)
    assert payload["composition"]["method"] == "late_fusion"


def test_existing_composition_payload_is_unchanged():
    policy = shared_model(configure=False)
    policy._make_frozen_space = _FrozenSpace
    policy._configure_composition(
        method="late_fusion",
        spaces=_specs(("wan_vae", "dinov3_4l")),
        primary_weight=1,
        auxiliary_weight=1,
        repa_tap_layer=1,
        repa_projector_hidden=20,
    )
    assert "small_world" not in policy._extra_checkpoint_payload()["composition"]


@pytest.mark.parametrize("value", [0, -1, True, "3", float("nan"), float("inf")])
def test_invalid_lr_multiplier_is_rejected(value):
    with pytest.raises(ValueError, match="LR multiplier"):
        model(lr_multiplier=value)


def test_default_optimizer_preserves_original_parameter_list():
    policy = model()
    parameters = trainable_parameters_for_scope(policy, "dit")
    assert policy.optimizer_parameter_groups(parameters, base_lr=1e-4) is parameters


@pytest.mark.parametrize("warmup", [0, 5])
def test_lr_split_ownership_and_scheduler_preserve_base_schedule(warmup):
    from vr4wam.trainer import Wan22Trainer

    policy = model(lr_multiplier=3)
    parameters = list(trainable_parameters_for_scope(policy, "dit"))
    groups = policy.optimizer_parameter_groups(parameters, base_lr=1e-4)
    optimized = [id(p) for group in groups for p in group["params"]]
    assert len(optimized) == len(set(optimized)) == len(parameters)
    assert set(optimized) == {id(p) for p in parameters}
    assert {id(p) for p in groups[1]["params"]} == {
        id(p) for p in policy.small_world_expert.parameters() if p.requires_grad
    }
    trainer = object.__new__(Wan22Trainer)
    trainer.learning_rate = 1e-4
    trainer.optimizer = torch.optim.AdamW(groups, lr=1e-4)
    scheduler = trainer._build_scheduler("cosine", 30, warmup)
    reference = object.__new__(Wan22Trainer)
    reference.learning_rate = 1e-4
    reference.optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1e-4)
    reference_scheduler = reference._build_scheduler("cosine", 30, warmup)
    for _ in range(31):
        main, auxiliary = [g["lr"] for g in trainer.optimizer.param_groups]
        assert main == pytest.approx(reference.optimizer.param_groups[0]["lr"], rel=1e-12)
        assert auxiliary == pytest.approx(3 * main, rel=1e-12)
        trainer.optimizer.step()
        reference.optimizer.step()
        scheduler.step()
        reference_scheduler.step()


def test_lr_split_rejects_missing_or_duplicate_parameters():
    policy = model(lr_multiplier=3)
    parameters = list(trainable_parameters_for_scope(policy, "dit"))
    auxiliary = next(policy.small_world_expert.parameters())
    for invalid in (parameters + [parameters[0]], [p for p in parameters if p is not auxiliary]):
        with pytest.raises(ValueError, match="ownership"):
            policy.optimizer_parameter_groups(invalid, base_lr=1e-4)


def test_lr_does_not_change_weight_only_checkpoint_contract(tmp_path):
    policy = model()
    path = tmp_path / "historical.pt"
    policy.save_checkpoint(path, step=1)
    changed = model(lr_multiplier=3)
    changed.load_checkpoint(path)
    assert policy._extra_checkpoint_payload() == changed._extra_checkpoint_payload()


@pytest.mark.parametrize("width", [0, -1, 1.5, True])
def test_invalid_width_fails_before_expert_registration(width):
    with pytest.raises(ValueError, match="widths"):
        model(width=width)


@pytest.mark.parametrize(
    "change", [None, "missing", "interface", "loss", "width", "dataset", "lr"]
)
def test_full_state_resume_checks_small_world_identity(tmp_path, monkeypatch, change):
    from vr4wam.trainer import Wan22Trainer
    from vr4wam.utils import video_latent_cache

    monkeypatch.setattr(
        video_latent_cache,
        "build_dataset_index_contract",
        lambda cfg, dataset: {"split": dataset.split},
    )
    policy = model()
    events = []
    trainer = object.__new__(Wan22Trainer)
    trainer.model = policy
    trainer.cfg = SimpleNamespace(data=SimpleNamespace(train={}))
    trainer.train_dataset = SimpleNamespace(split="train")
    trainer.accelerator = SimpleNamespace(
        num_processes=1,
        unwrap_model=lambda value: value,
        load_state=lambda **kwargs: events.append("load"),
        wait_for_everyone=lambda: None,
    )
    trainer.global_step, trainer.epoch, trainer.batch_in_epoch = 10, 1, 2
    trainer.batch_size = 2
    trainer.train_sampler = SimpleNamespace(
        set_resume_batch_offset=lambda value: events.append(value)
    )
    trainer._save_trainer_state(str(tmp_path))
    path = tmp_path / "trainer_state.json"
    payload = json.loads(path.read_text())
    contract = payload["model_training_identity"]
    assert contract == policy.training_state_identity({}, trainer.train_dataset)
    if change == "missing":
        del payload["model_training_identity"]
    elif change == "interface":
        contract["spaces"][1]["interface"] = "pca"
    elif change == "loss":
        contract["losses"]["auxiliary_weight"] = 2
    elif change == "width":
        contract["small_world"]["hidden_dim"] = 8
    elif change == "dataset":
        contract["dataset"]["split"] = "other"
    elif change == "lr":
        contract["small_world_lr_multiplier"] = 3.0
    path.write_text(json.dumps(payload))
    if change is None:
        trainer.load_training_state(str(tmp_path))
        assert events == ["load", 2]
    else:
        with pytest.raises(ValueError, match="training-state contract mismatch"):
            trainer.load_training_state(str(tmp_path))
        assert events == []


# Panel pairs of the paper: Wan or V-JEPA primary; an encoder space or native Wan as the second space.
_PANEL_PAIRS = [
    ("wan_vae", "vggt_temporal"),
    ("vjepa21", "dinov3_4l"),
    ("vjepa21", "vggt_temporal"),
    ("vjepa21", "wan_vae"),
]


@pytest.mark.parametrize("names", _PANEL_PAIRS)
def test_panel_pairs_train_through_their_own_world_paths(names):
    """VFM primaries train through adapter 0; a native Wan World-B reads patch tokens."""
    policy = model(names=names)
    apply_train_mode(policy, "dit")
    loss, metrics = policy.training_loss(_sample(proprio=True))
    assert torch.isfinite(loss) and metrics["loss_auxiliary"] > 0
    loss.backward()
    wan_world = names[1] == "wan_vae"
    assert policy._small_world_config["state_dim"] == (policy._wan_patch_dim if wan_world else 32)
    modules = [
        policy.action_expert.head,
        policy.small_world_expert.state_encoder,
        policy.small_world_expert.head,
        policy.small_world_expert.blocks,
    ]
    if names[0] == "wan_vae":
        modules += [policy.video_expert.patch_embedding, policy.video_expert.head]
        assert not policy.video_expert.composition_adapters
    else:
        modules.append(policy.video_expert.composition_adapters["0"])
        assert set(policy.video_expert.composition_adapters) == {"0"}
        frozen = [*policy.video_expert.patch_embedding.parameters(), *policy.video_expert.head.parameters()]
        assert not any(p.requires_grad for p in frozen)
    for module in modules:
        grads = [p.grad for p in module.parameters() if p.requires_grad]
        assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)
        assert sum(g.abs().sum() for g in grads) > 0
    optimized = {id(p) for p in trainable_parameters_for_scope(policy, "dit")}
    assert all(id(p) in optimized for p in policy.small_world_expert.parameters())


@pytest.mark.parametrize("names", _PANEL_PAIRS)
def test_panel_pairs_joint_forward_and_cached_action_agree(names):
    """The cached-world action pass matches the joint pass for every panel pair."""
    policy = model(names=names).eval()
    _inputs, _, _, _endpoint, pre, action_pre = action_condition(policy)
    outputs, _ = policy._action_pass_outputs(pre, action_pre)
    cache, mask, length = policy._prefill_action_world(pre, action_pre)
    assert length == 2 * _N
    actual = policy.mot.forward_action_with_video_cache(
        action_tokens=action_pre["tokens"],
        action_freqs=action_pre["freqs"],
        action_t_mod=action_pre["t_mod"],
        action_context_payload={
            "context": action_pre["context"],
            "mask": action_pre["context_mask"],
        },
        video_kv_cache=cache,
        attention_mask=mask,
        video_seq_len=length,
    )
    torch.testing.assert_close(actual, outputs["action"], atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("method", ["fusion", "multi_stream", "repa"])
def test_small_world_still_requires_two_space_late_fusion(method):
    """Only Late Fusion over two spaces gets a World-B expert."""
    base = shared_model(configure=False, proprio_dim=4)
    policy = VR4WAMSmallWorldComposition(
        video_expert=base.video_expert, action_expert=base.action_expert, mot=base.mot, vae=base.vae,
        text_dim=base.text_dim, device="cpu", torch_dtype=torch.float32, proprio_dim=4,
    )
    policy._configure_composition(
        method=method, spaces=_specs(("vjepa21", "dinov3_4l")), primary_weight=1.0, auxiliary_weight=1.0,
        repa_tap_layer=1, repa_projector_hidden=20,
    )
    with pytest.raises(ValueError, match="two-space Late Fusion"):
        policy._configure_small_world(16, 64, 2.0)


def _online_pca(names):
    return [
        {"name": name} if name == "wan_vae" else {
            "name": name, "encoder_artifact": name + ".pt", "target_mode": "online", "projection_kind": "pca",
        }
        for name in names
    ]


def _configure(policy, method, names):
    policy._configure_composition(
        method=method, spaces=_online_pca(names), primary_weight=1.0, auxiliary_weight=1.0,
        repa_tap_layer=1, repa_projector_hidden=20,
    )


@pytest.mark.parametrize("method", ["multi_stream", "late_fusion"])
@pytest.mark.parametrize(
    "names",
    [("agibot_vjepa21", "agibot_siglip_4l"), ("wan_vae", "agibot_siglip_4l"), ("agibot_dinov3_4l", "agibot_siglip_4l")],
)
def test_any_two_spaces_configure_joint_attention_and_multi_expert(method, names):
    """Any pair of spaces configures Joint Attention / Multi-expert; the paper's pairs are not a whitelist."""
    base = shared_model(configure=False, proprio_dim=4)
    policy = VR4WAMSmallWorldComposition(
        video_expert=base.video_expert, action_expert=base.action_expert, mot=base.mot, vae=base.vae,
        text_dim=base.text_dim, device="cpu", torch_dtype=torch.float32, proprio_dim=4,
    )
    _configure(policy, method, names)
    assert policy.space_names == names


@pytest.mark.parametrize("cell", ["fusion_w1", "ja_k24", "me_m2"])
def test_robotwin_c2r_vjepa_wan_tasks_build_and_train_with_their_real_spaces(cell, monkeypatch):
    """The V-JEPA+Wan RoboTwin configs' own spaces/method configure the policy and train one step."""
    from pathlib import Path

    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    from vr4wam.models.wan22.vr4wam_composition import VR4WAMComposition

    monkeypatch.setattr(VR4WAMComposition, "_make_frozen_space", staticmethod(_FrozenSpace))
    root = Path(__file__).resolve().parents[2]
    coupling = {"fusion_w1": "fusion", "ja_k24": "joint_attention", "me_m2": "multi_expert"}[cell]
    with initialize_config_dir(config_dir=str(root / "configs"), version_base="1.3"):
        cfg = compose(config_name="train", overrides=["benchmark=robotwin", "space=vjepa21", "space2=wan_vae", f"coupling={coupling}"])
    variant = OmegaConf.to_container(cfg.model.variant_config, resolve=True)
    spaces = [dict(space) for space in variant["spaces"]]
    assert [space["name"] for space in spaces] == ["agibot_vjepa21", "wan_vae"]
    assert spaces[0]["target_mode"] == "online" and spaces[0]["projection_kind"] == "pca"
    method = variant["method"]
    assert method == {"fusion_w1": "fusion", "ja_k24": "multi_stream", "me_m2": "late_fusion"}[cell]
    if cell == "ja_k24":
        assert variant["joint_attention_last_k"] == 24
    base = shared_model(configure=False, proprio_dim=4)
    kind = VR4WAMSmallWorldComposition if cell == "me_m2" else VR4WAMComposition
    policy = kind(video_expert=base.video_expert, action_expert=base.action_expert, mot=base.mot, vae=base.vae,
                  text_dim=base.text_dim, device="cpu", torch_dtype=torch.float32, proprio_dim=4)
    policy._configure_composition(
        method=method, spaces=spaces, primary_weight=float(variant["primary_weight"]),
        auxiliary_weight=float(variant["auxiliary_weight"]), repa_tap_layer=1, repa_projector_hidden=20,
        # The tiny carrier has two world layers: keep JA's partial depth (last 1 of 2).
        joint_attention_last_k=1 if cell == "ja_k24" else None,
    )
    if cell == "me_m2":
        assert variant["small_world_lr_multiplier"] == 2.0
        policy._configure_small_world(16, 64, 2.0)
    loss, metrics = policy.training_loss(_sample(proprio=True))
    loss.backward()
    assert torch.isfinite(loss) and "loss_space/wan_vae" in metrics


@pytest.mark.parametrize("cell", ["fusion_w1", "ja_k24", "me_m2"])
def test_robotwin_c2r_vjepa_dino_tasks_build_and_train_with_their_real_spaces(cell, monkeypatch):
    """The V-JEPA+DINOv3 RoboTwin configs' own spaces/method configure the policy and train one step."""
    from pathlib import Path

    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    from vr4wam.models.wan22.vr4wam_composition import VR4WAMComposition

    monkeypatch.setattr(VR4WAMComposition, "_make_frozen_space", staticmethod(_FrozenSpace))
    root = Path(__file__).resolve().parents[2]
    coupling = {"fusion_w1": "fusion", "ja_k24": "joint_attention", "me_m2": "multi_expert"}[cell]
    with initialize_config_dir(config_dir=str(root / "configs"), version_base="1.3"):
        cfg = compose(config_name="train", overrides=["benchmark=robotwin", "space=vjepa21", "space2=dinov3", f"coupling={coupling}"])
    variant = OmegaConf.to_container(cfg.model.variant_config, resolve=True)
    spaces = [dict(space) for space in variant["spaces"]]
    assert [space["name"] for space in spaces] == ["agibot_vjepa21", "agibot_dinov3_4l"]
    assert all(space["target_mode"] == "online" and space["projection_kind"] == "pca" for space in spaces)
    method = variant["method"]
    assert method == {"fusion_w1": "fusion", "ja_k24": "multi_stream", "me_m2": "late_fusion"}[cell]
    if cell == "ja_k24":
        assert variant["joint_attention_last_k"] == 24
    base = shared_model(configure=False, proprio_dim=4)
    kind = VR4WAMSmallWorldComposition if cell == "me_m2" else VR4WAMComposition
    policy = kind(video_expert=base.video_expert, action_expert=base.action_expert, mot=base.mot, vae=base.vae,
                  text_dim=base.text_dim, device="cpu", torch_dtype=torch.float32, proprio_dim=4)
    policy._configure_composition(
        method=method, spaces=spaces, primary_weight=float(variant["primary_weight"]),
        auxiliary_weight=float(variant["auxiliary_weight"]), repa_tap_layer=1, repa_projector_hidden=20,
        joint_attention_last_k=1 if cell == "ja_k24" else None,
    )
    if cell == "me_m2":
        assert variant["small_world_lr_multiplier"] == 2.0
        policy._configure_small_world(16, 64, 2.0)
    loss, metrics = policy.training_loss(_sample(proprio=True))
    loss.backward()
    assert torch.isfinite(loss) and "loss_space/agibot_dinov3_4l" in metrics


_ALL_SPACES = (
    "wan_vae", "agibot_dinov3_4l", "agibot_siglip_4l", "agibot_vjepa21", "agibot_vggt_temporal", "agibot_flux2_ae_latent",
)


@pytest.mark.parametrize("method", ["repa", "dino_forcing", "fusion", "multi_stream", "late_fusion"])
@pytest.mark.parametrize(
    "names",
    [(a, b) for a in _ALL_SPACES for b in _ALL_SPACES if a != b],
    ids=lambda names: "+".join(name.replace("agibot_", "") for name in names),
)
def test_every_pair_of_spaces_builds_and_trains_with_every_coupling(method, names):
    """Any ordered pair of the six spaces configures every coupling and takes one finite training step."""
    from vr4wam.models.wan22.vr4wam_composition import VR4WAMComposition

    base = shared_model(configure=False, proprio_dim=4)
    kind = VR4WAMSmallWorldComposition if method == "late_fusion" else VR4WAMComposition
    policy = kind(video_expert=base.video_expert, action_expert=base.action_expert, mot=base.mot, vae=base.vae,
                  text_dim=base.text_dim, device="cpu", torch_dtype=torch.float32, proprio_dim=4)
    policy._make_frozen_space = _FrozenSpace
    _configure(policy, method, names)
    if method == "late_fusion":
        policy._configure_small_world(16, 64, 2.0)
    loss, _ = policy.training_loss(_sample(proprio=True))
    loss.backward()
    assert torch.isfinite(loss) and policy.space_names == names
