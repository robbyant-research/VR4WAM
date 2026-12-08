# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Joint Attention depth: Multi-stream joint world attention only in the last k layers."""

from __future__ import annotations

import copy
import sys
from types import SimpleNamespace

import pytest
import torch

from vr4wam.models.wan22.vr4wam_composition import VR4WAMComposition
from vr4wam.models.wan22.vr4wam_future_state import _run_dense_mot_subset
from vr4wam.models.wan22.vr4wam_predictive_prefill import VR4WAMPredictivePrefill
from vr4wam.research.representation import layered_attention
from tests.research.test_composition_wam import (
    _GRID,
    _HW,
    _N,
    _condition,
    _FrozenSpace,
    _model,
    _sample,
    _specs,
)

_NAMES = ("wan_vae", "dinov3_4l")
_LAYERS = 2


@pytest.fixture(autouse=True)
def frozen_helpers(monkeypatch):
    monkeypatch.setattr(
        VR4WAMComposition, "_make_frozen_space", staticmethod(_FrozenSpace)
    )


def ja_model(k, *, method="multi_stream", names=_NAMES, seed=17, proprio_dim=4):
    """Same construction RNG as `_model(method)`; only the JA depth knob differs."""
    model = _model(configure=False, seed=seed, proprio_dim=proprio_dim)
    model._configure_composition(
        method=method,
        spaces=_specs(names),
        primary_weight=1.3,
        auxiliary_weight=1.5,
        repa_tap_layer=1,
        repa_projector_hidden=20,
        joint_attention_last_k=k,
    )
    return model


def _expected_world_masks(count=2):
    positions = torch.arange(count * _N)
    current = positions % _N < _HW
    joint = (~current[:, None]) | current[None, :]
    space = positions // _N
    return joint & (space[:, None] == space[None, :]), joint


def _with_action(world, actions):
    n = world.shape[0]
    mask = torch.zeros((n + actions, n + actions), dtype=torch.bool)
    mask[:n, :n] = world
    mask[n:] = True
    return mask


def _infer(model, seed=14):
    sample = _sample(batch=1, proprio=True)
    return model.infer_action(
        prompt=None,
        input_image=sample["video"][:, :, 0],
        proprio=sample["proprio"][0, 0],
        action_horizon=8,
        num_video_frames=9,
        context=sample["context"],
        context_mask=sample["context_mask"],
        num_inference_steps=2,
        seed=seed,
    )["action"]


def _train_step(model, seed=901):
    torch.manual_seed(seed)
    loss, metrics = model.training_loss(_sample(proprio=True))
    loss.backward()
    grads = {
        name: parameter.grad.clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }
    return loss.detach(), metrics, grads, torch.get_rng_state()


def _assert_same_training(reference, actual):
    loss_a, metrics_a, grads_a, rng_a = reference
    loss_b, metrics_b, grads_b, rng_b = actual
    assert torch.equal(loss_a, loss_b)
    assert metrics_a == metrics_b
    assert torch.equal(rng_a, rng_b)
    assert grads_a.keys() == grads_b.keys() and grads_a
    for name, grad in grads_a.items():
        assert torch.equal(grad, grads_b[name]), name


def _assert_same_weights(left, right):
    for key, value in left.mot.state_dict().items():
        assert torch.equal(value, right.mot.state_dict()[key]), key


def _count_layered_calls(monkeypatch):
    calls = []
    for name in ("run_dense_layers", "prefill_video_cache_layered"):
        original = getattr(layered_attention, name)

        def wrapped(*args, _original=original, _name=name, **kwargs):
            calls.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(layered_attention, name, wrapped)
    return calls


@pytest.mark.parametrize("k", [None, _LAYERS])
def test_inactive_depth_is_exact_multi_stream(k, monkeypatch):
    """k=None/L produce no table, layered helpers never run, results/payload are identical."""
    reference = _model("multi_stream", _NAMES, proprio_dim=4)
    model = ja_model(k)
    assert model.joint_attention_last_k is None
    _assert_same_weights(reference, model)
    *_, pre, _ = _condition(model, _sample(proprio=True))
    assert "video_layer_attention_masks" not in pre
    calls = _count_layered_calls(monkeypatch)
    _assert_same_training(_train_step(reference), _train_step(model))
    assert torch.equal(_infer(reference), _infer(model))
    assert calls == []
    payload = model._extra_checkpoint_payload()
    assert payload == reference._extra_checkpoint_payload()
    assert "joint_attention_last_k" not in payload["composition"]


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("checkpointing", [False, True])
def test_all_joint_table_matches_existing_paths_bitwise(training, checkpointing):
    """Drift guard: helpers equal the original subset/MoT/prefill loops call for call."""
    model = _model("multi_stream", _NAMES, proprio_dim=4)
    model.mot.mot_checkpoint_mixed_attn = checkpointing
    model.video_expert.use_gradient_checkpointing = checkpointing
    model.action_expert.use_gradient_checkpointing = checkpointing
    model.train(training)
    inputs, *_, pre, _ = _condition(model, _sample(proprio=True))
    action_pre = model.action_expert.pre_dit(
        action_tokens=inputs["action"],
        timestep=torch.tensor([600.0, 800.0]),
        context=inputs["context"],
        context_mask=inputs["context_mask"],
    )
    weights = [
        model.video_expert.blocks[0].self_attn.q.weight,
        model.action_expert.blocks[0].self_attn.k.weight,
    ]

    def compare(expected, actual, names):
        for name in names:
            assert torch.equal(expected[name], actual[name]), name
        if training:
            for name in names:
                grads = [
                    torch.autograd.grad(
                        out[name].square().mean(),
                        weights,
                        retain_graph=True,
                        allow_unused=True,
                    )
                    for out in (expected, actual)
                ]
                assert grads[0][0] is not None, name
                for left, right in zip(*grads, strict=True):
                    assert (left is None and right is None) or torch.equal(left, right)

    world = pre["video_attention_mask"]
    embeds, freqs, contexts, mods = model._payloads(pre)
    common = {
        "expert_names": ("video",),
        "embeds_all": embeds,
        "freqs_all": freqs,
        "context_all": contexts,
        "t_mod_all": mods,
    }
    compare(
        _run_dense_mot_subset(model.mot, attention_mask=world, **common),
        layered_attention.run_dense_layers(
            model.mot, layer_masks=(world,) * _LAYERS, **common
        ),
        ("video",),
    )
    embeds, freqs, contexts, mods = model._payloads(pre, action_pre)
    mask = model._video_action_mask(pre, action_pre, action_reads_future=True)
    expected = model.mot(
        embeds_all=embeds,
        attention_mask=mask,
        freqs_all=freqs,
        context_all=contexts,
        t_mod_all=mods,
    )
    actual = layered_attention.run_dense_layers(
        model.mot,
        expert_names=tuple(model.mot.expert_order),
        embeds_all=embeds,
        freqs_all=freqs,
        context_all=contexts,
        t_mod_all=mods,
        layer_masks=(mask,) * _LAYERS,
    )
    assert set(actual) == set(expected)
    compare(expected, actual, ("video", "action"))
    kwargs = {
        "video_tokens": pre["tokens"],
        "video_freqs": pre["freqs"],
        "video_t_mod": pre["t_mod"],
        "video_context_payload": contexts["video"],
    }
    expected = model.mot.prefill_video_cache(video_attention_mask=world, **kwargs)
    actual = layered_attention.prefill_video_cache_layered(
        model.mot, layer_masks=(world,) * _LAYERS, **kwargs
    )
    for left, right in zip(expected, actual, strict=True):
        assert torch.equal(left["k"], right["k"]) and torch.equal(left["v"], right["v"])


def test_forced_all_joint_table_matches_model_paths_bitwise(monkeypatch):
    """Consumers routed through an all-joint table equal ordinary Multi-stream."""
    reference = _model("multi_stream", _NAMES, proprio_dim=4)
    forced = _model("multi_stream", _NAMES, proprio_dim=4)
    # Bypass k=L normalization only to force the layered consumers.
    forced.joint_attention_last_k = _LAYERS
    *_, pre, _ = _condition(forced, _sample(proprio=True))
    table = pre["video_layer_attention_masks"]
    assert len(table) == _LAYERS
    assert all(mask is pre["video_attention_mask"] for mask in table)
    calls = _count_layered_calls(monkeypatch)
    _assert_same_training(_train_step(reference), _train_step(forced))
    assert calls == ["run_dense_layers", "run_dense_layers"]
    calls.clear()
    assert torch.equal(_infer(reference), _infer(forced))
    assert calls == ["prefill_video_cache_layered"]


def test_zero_joint_layers_equal_late_fusion():
    """k=0 is Late Fusion: same weights, losses, gradients, action pass and sampling."""
    late = _model("late_fusion", _NAMES, proprio_dim=4)
    hybrid = ja_model(0)
    _assert_same_weights(late, hybrid)
    _assert_same_training(_train_step(late), _train_step(hybrid))
    outputs = []
    for model in (late, hybrid):
        model.eval()
        torch.manual_seed(77)
        inputs, *_, pre, _ = _condition(model, _sample(proprio=True))
        action_pre = model.action_expert.pre_dit(
            action_tokens=inputs["action"],
            timestep=torch.tensor([600.0, 800.0]),
            context=inputs["context"],
            context_mask=inputs["context_mask"],
        )
        outputs.append(model._action_pass_outputs(pre, action_pre)[0])
    for name in ("video", "action"):
        assert torch.equal(outputs[0][name], outputs[1][name])
    assert torch.equal(_infer(late), _infer(hybrid))


def _record_attention(monkeypatch, model):
    masks = []
    original = model.mot._mixed_attention

    def spy(*, q_cat, k_cat, v_cat, attention_mask):
        masks.append(attention_mask)
        return original(
            q_cat=q_cat, k_cat=k_cat, v_cat=v_cat, attention_mask=attention_mask
        )

    monkeypatch.setattr(model.mot, "_mixed_attention", spy)
    return masks


def test_hybrid_layers_use_isolated_then_joint_masks(monkeypatch):
    """With k=1 of 2 layers, every consumer uses isolated layer 0 and joint layer 1."""
    model = ja_model(1)
    isolated, joint = _expected_world_masks()
    assert not torch.equal(isolated, joint)
    masks = _record_attention(monkeypatch, model)
    model.training_loss(_sample(proprio=True))[0].backward()
    assert len(masks) == 2 * _LAYERS
    state, action = masks[:_LAYERS], masks[_LAYERS:]
    assert torch.equal(state[0], isolated) and torch.equal(state[1], joint)
    actions = action[0].shape[0] - 2 * _N
    assert torch.equal(action[0], _with_action(isolated, actions))
    assert torch.equal(action[1], _with_action(joint, actions))
    masks.clear()
    _infer(model)
    assert torch.equal(masks[0], isolated) and torch.equal(masks[1], joint)
    decode = masks[_LAYERS:]
    assert decode and all(mask.all() for mask in decode)


@pytest.mark.parametrize("pass_name", ["state", "action"])
def test_hybrid_space_zero_is_isolated_only_before_joint_layers(monkeypatch, pass_name):
    """Perturbing space 1 leaves space 0's layer-0 output exact, then mixes at layer 1."""
    model = ja_model(1).eval()
    inputs, states, noisy, endpoint, _, local = _condition(model, _sample(proprio=True))
    action_pre = model.action_expert.pre_dit(
        action_tokens=inputs["action"],
        timestep=torch.tensor([600.0, 800.0]),
        context=inputs["context"],
        context_mask=inputs["context_mask"],
    )
    original_post = model.mot._apply_post_with_optional_checkpoint
    outputs = []

    def record(**kwargs):
        result = original_post(**kwargs)
        if kwargs["block"] in set(model.video_expert.blocks):
            outputs.append(result)
        return result

    monkeypatch.setattr(model.mot, "_apply_post_with_optional_checkpoint", record)
    per_run = []
    for values in (noisy, {**noisy, 1: noisy[1] + 5 * torch.randn_like(noisy[1])}):
        outputs.clear()
        pre, _ = model._world_pre(
            values,
            timestep=endpoint,
            grid_size=_GRID,
            context=inputs["context"],
            context_mask=inputs["context_mask"],
        )
        if pass_name == "state":
            model._state_pass_losses(
                pre, local, dict(enumerate(states)), endpoint, inputs["image_is_pad"]
            )
            final = None
        else:
            final = model._action_pass_outputs(pre, action_pre)[0]["action"]
        per_run.append((list(outputs), final))
    (base, base_action), (changed, changed_action) = per_run
    assert len(base) == len(changed) == _LAYERS
    assert torch.equal(base[0][:, :_N], changed[0][:, :_N])
    assert not torch.equal(base[0][:, _N:], changed[0][:, _N:])
    assert not torch.equal(base[1][:, :_N], changed[1][:, :_N])
    if pass_name == "action":
        assert not torch.equal(base_action, changed_action)


@pytest.mark.parametrize("k", [0, 1])
@pytest.mark.parametrize("primary", ["wan_vae", "dinov3_4l"])
def test_hybrid_train_joint_matches_inference_prefill(k, primary):
    """The cached action route equals the layered training graph at fixed noise/times."""
    model = ja_model(k, names=(primary, "siglip")).eval()
    inputs, *_, pre, _ = _condition(model, _sample(proprio=True))
    action_t = torch.tensor([600.0, 800.0])
    action_pre = model.action_expert.pre_dit(
        action_tokens=inputs["action"],
        timestep=action_t,
        context=inputs["context"],
        context_mask=inputs["context_mask"],
    )
    outputs, _ = model._action_pass_outputs(pre, action_pre)
    expected = model.action_expert.post_dit(outputs["action"], action_pre)
    cache, mask, length = model._prefill_action_world(pre, action_pre)
    actual = model._predict_action_noise_with_cache(
        inputs["action"],
        action_t,
        inputs["context"],
        inputs["context_mask"],
        cache,
        mask,
        length,
    )
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    plain = copy.deepcopy(model)
    plain.joint_attention_last_k = None
    plain_pre = {
        key: value for key, value in pre.items() if key != "video_layer_attention_masks"
    }
    plain_cache, _, _ = plain._prefill_action_world(plain_pre, action_pre)
    # Layer-0 K/V precede any attention; the isolated layer shows up downstream.
    assert torch.equal(cache[0]["k"], plain_cache[0]["k"])
    assert not torch.equal(cache[-1]["k"], plain_cache[-1]["k"])


def test_active_depth_checkpoint_contract_fails_in_both_directions(tmp_path):
    """Active k is part of the weight contract; k=None/L remain ordinary Multi-stream."""
    hybrid = ja_model(1)
    hybrid_path = tmp_path / "hybrid.pt"
    hybrid.save_checkpoint(hybrid_path, step=3)
    payload = torch.load(hybrid_path, weights_only=False)
    assert payload["composition"]["joint_attention_last_k"] == 1
    restored = ja_model(1, seed=300)
    restored.load_checkpoint(hybrid_path)
    _assert_same_weights(hybrid, restored)
    for other in (None, 0, _LAYERS):
        with pytest.raises(ValueError, match="another coupling"):
            ja_model(other).load_checkpoint(hybrid_path)
    plain_path = tmp_path / "plain.pt"
    ja_model(None).save_checkpoint(plain_path, step=3)
    for other in (0, 1):
        with pytest.raises(ValueError, match="another coupling"):
            ja_model(other).load_checkpoint(plain_path)
    ja_model(_LAYERS).load_checkpoint(plain_path)
    _model("multi_stream", _NAMES, proprio_dim=4).load_checkpoint(plain_path)


@pytest.mark.parametrize("method", ["repa", "fusion", "late_fusion"])
@pytest.mark.parametrize("k", [0, 1, _LAYERS])
def test_depth_is_rejected_for_other_methods(method, k):
    with pytest.raises(ValueError, match="only for multi_stream"):
        ja_model(k, method=method)


@pytest.mark.parametrize("k", [-1, _LAYERS + 1, 1.0, True, "1"])
def test_depth_rejects_out_of_range_or_non_integer_values(k):
    model = _model(configure=False, proprio_dim=4)
    with pytest.raises(ValueError, match="integer in"):
        model._configure_composition(
            method="multi_stream",
            spaces=_specs(_NAMES),
            primary_weight=1.0,
            auxiliary_weight=1.0,
            repa_tap_layer=1,
            repa_projector_hidden=20,
            joint_attention_last_k=k,
        )
    assert model.method is None and model.joint_attention_last_k is None


def test_factory_plumbs_depth_and_rejects_wrong_method_before_loading(monkeypatch):
    """The named factory argument reaches configuration; misuse fails before weights load."""
    called = []

    def pp_factory(cls, **kwargs):
        called.append(kwargs)
        return _model(configure=False)

    monkeypatch.setattr(
        VR4WAMPredictivePrefill, "from_wan22_pretrained", classmethod(pp_factory)
    )
    model = VR4WAMComposition.from_wan22_pretrained(
        method="multi_stream", spaces=_specs(_NAMES), joint_attention_last_k=1
    )
    assert model.joint_attention_last_k == 1
    assert "joint_attention_last_k" not in called[0]
    with pytest.raises(ValueError, match="only for multi_stream"):
        VR4WAMComposition.from_wan22_pretrained(
            method="fusion", spaces=_specs(_NAMES), joint_attention_last_k=1
        )
    assert len(called) == 1


def test_random_backbones_factory_forwards_depth_in_variant_config(monkeypatch):
    """`++model.variant_config.joint_attention_last_k` reaches create_vr4wam unchanged."""
    from vr4wam.research.video_initialization import create_vr4wam_random_backbones
    from tests.research.test_video_initialization import (
        ACTION_CONFIG,
        CONFIG,
        make_two_dit_model,
    )

    calls = []

    def factory(**kwargs):
        calls.append(kwargs)
        return make_two_dit_model()

    monkeypatch.setitem(
        sys.modules, "vr4wam.runtime", SimpleNamespace(create_vr4wam=factory)
    )
    variant_config = {"method": "multi_stream", "joint_attention_last_k": 12}
    create_vr4wam_random_backbones(
        video_dit_config=CONFIG,
        action_dit_config=ACTION_CONFIG,
        variant="composition",
        variant_config=variant_config,
    )
    assert calls[0]["variant"] == "composition"
    assert calls[0]["variant_config"] == variant_config


def test_joint_attention_config_accepts_depth_override():
    """The Hydra override lands in the from-scratch Joint Attention config (default: last 24 layers)."""
    from pathlib import Path

    from hydra import compose, initialize_config_dir

    root = Path(__file__).resolve().parents[2] / "configs"
    with initialize_config_dir(config_dir=str(root), version_base="1.3"):
        cfg = compose(
            config_name="train",
            overrides=[
                "benchmark=agibot", "space=wan_vae", "space2=dinov3", "coupling=joint_attention",
                "model.variant_config.joint_attention_last_k=12",
            ],
        )
        base = compose(
            config_name="train",
            overrides=["benchmark=agibot", "space=wan_vae", "space2=dinov3", "coupling=joint_attention"],
        )
    assert cfg.model._target_.endswith("create_vr4wam_random_backbones")
    assert cfg.model.variant == "composition"
    assert cfg.model.variant_config.method == "multi_stream"
    assert cfg.model.variant_config.joint_attention_last_k == 12
    assert base.model.variant_config.joint_attention_last_k == 24
