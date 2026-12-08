# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Tiny CPU contracts for the two-space composition methods."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from vr4wam.models.wan22.action_dit import ActionDiT
from vr4wam.models.wan22.vr4wam_composition import VR4WAMComposition
from vr4wam.models.wan22.vr4wam_future_state import VR4WAMFutureState
from vr4wam.models.wan22.vr4wam_predictive_prefill import VR4WAMPredictivePrefill
from vr4wam.models.wan22.mot import MoT
from vr4wam.models.wan22.wan_video_dit import WanVideoDiT
from vr4wam.training_scope import apply_train_mode

_GRID = (3, 2, 4)
_HW = 8
_N = 24
_HIDDEN = 32
_TEXT = 16
_ACTION = 5
_METHODS = ("repa", "fusion", "multi_stream", "late_fusion")


class _TinyVAE(nn.Module):
    temporal_downsample_factor = 4
    upsampling_factor = 8

    def __init__(self):
        super().__init__()
        self.model = SimpleNamespace(z_dim=2)
        self.calls = []

    def encode(self, video, **kwargs):
        del kwargs
        listed = isinstance(video, list)
        if listed:
            video = torch.stack(video)
        self.calls.append(int(video.shape[2]))
        frames = video[:, :2, ::4]
        b, c, t, h, w = frames.shape
        latent = F.avg_pool2d(frames.transpose(1, 2).reshape(b * t, c, h, w), 8)
        latent = latent.reshape(b, t, c, h // 8, w // 8).transpose(1, 2)
        return list(latent) if listed else latent

    def decode(self, *args, **kwargs):
        raise AssertionError("Composition must never decode RGB.")


class _FrozenSpace(nn.Module):
    """A module-shaped helper catches accidental registration in the policy."""

    state_dim = 32

    def __init__(self, spec):
        super().__init__()
        self.profile_name = spec["name"]
        self.artifact = spec["encoder_artifact"]
        self.projection_kind = spec.get("projection_kind", "semantic_vae")
        self.register_buffer("fixed", torch.linspace(0.2, 1.2, 32))
        self.current_calls = 0
        self.target_calls = 0

    def _current(self, image, grid):
        pooled = F.adaptive_avg_pool2d(
            image.float().mean(dim=1, keepdim=True), grid[-2:]
        )
        return pooled.flatten(2).transpose(1, 2) + self.fixed.view(1, 1, -1)

    @torch.no_grad()
    def current(self, image, grid_size, *, device, dtype):
        self.current_calls += 1
        assert grid_size == (1, 2, 4)
        return self._current(image, grid_size).to(device=device, dtype=dtype)

    @torch.no_grad()
    def targets(self, sample, video_meta, *, device, dtype):
        self.target_calls += 1
        assert tuple(video_meta["grid_size"]) == _GRID
        tokens = [self._current(sample["video"][:, :, t], _GRID) for t in (0, 4, 8)]
        return torch.cat(tokens, dim=1).to(device=device, dtype=dtype)


@pytest.fixture(autouse=True)
def _fake_frozen_helpers(monkeypatch):
    monkeypatch.setattr(
        VR4WAMComposition, "_make_frozen_space", staticmethod(_FrozenSpace)
    )


def _specs(names):
    return [
        {"name": name}
        if name == "wan_vae"
        else {"name": name, "encoder_artifact": name + ".pt"}
        for name in names
    ]


def _model(
    method="repa",
    names=("wan_vae", "dinov3_4l"),
    *,
    seed=17,
    configure=True,
    proprio_dim=None,
    dtype=torch.float32,
):
    torch.manual_seed(seed)
    video = WanVideoDiT(
        hidden_dim=_HIDDEN,
        in_dim=2,
        out_dim=2,
        ffn_dim=64,
        text_dim=_TEXT,
        freq_dim=32,
        eps=1e-6,
        patch_size=(1, 1, 1),
        num_heads=2,
        attn_head_dim=8,
        num_layers=2,
        has_image_input=False,
        seperated_timestep=True,
        require_vae_embedding=False,
        require_clip_embedding=False,
        fuse_vae_embedding_in_latents=True,
        action_conditioned=False,
        video_attention_mask_mode="first_frame_causal",
        use_gradient_checkpointing=False,
    )
    action = ActionDiT(
        hidden_dim=_HIDDEN,
        action_dim=_ACTION,
        ffn_dim=64,
        text_dim=_TEXT,
        freq_dim=32,
        eps=1e-6,
        num_heads=2,
        attn_head_dim=8,
        num_layers=2,
        use_gradient_checkpointing=False,
    )
    video.to(dtype=dtype)
    action.to(dtype=dtype)
    mot = MoT(
        mixtures={"video": video, "action": action}, mot_checkpoint_mixed_attn=False
    )
    model = VR4WAMComposition(
        video_expert=video,
        action_expert=action,
        mot=mot,
        vae=_TinyVAE(),
        text_dim=_TEXT,
        device="cpu",
        torch_dtype=dtype,
        proprio_dim=proprio_dim,
    )
    if configure:
        model._configure_composition(
            method=method,
            spaces=_specs(names),
            primary_weight=1.3,
            auxiliary_weight=1.5,
            repa_tap_layer=1,
            repa_projector_hidden=20,
        )
    return model


def _sample(batch=2, *, proprio=False):
    rng = torch.Generator().manual_seed(43)
    result = {
        "video": torch.randn(batch, 3, 9, 16, 32, generator=rng),
        "context": torch.randn(batch, 3, _TEXT, generator=rng),
        "context_mask": torch.tensor([[True, True, False]]).expand(batch, -1),
        "action": torch.randn(batch, 8, _ACTION, generator=rng),
        "image_is_pad": torch.zeros(batch, 9, dtype=torch.bool),
        "action_is_pad": torch.zeros(batch, 8, dtype=torch.bool),
    }
    if proprio:
        result["proprio"] = torch.randn(batch, 1, 4, generator=rng)
    return result


@pytest.mark.parametrize("names", [
    ("wan_vae", "dinov3_4l"),
    ("wan_vae", "siglip_4l"),
    ("wan_vae", "vjepa21"),
    ("wan_vae", "vggt_temporal"),
    ("wan_vae", "fourrc_4l_global"),
    ("vjepa21", "dinov3_4l"),
    ("vjepa21", "siglip_4l"),
    ("vjepa21", "vggt_temporal"),
    ("vjepa21", "fourrc_4l_global"),
    ("dinov3_4l", "siglip_4l"),
    ("vjepa21", "wan_vae"),
])
@pytest.mark.parametrize("method", ["repa", "fusion"])
def test_composition_online_vae_keeps_feature_row_indices_through_training(names, method, monkeypatch):
    from vr4wam.utils.video_latent_cache import CACHE_INDEX_KEY

    model = _model(method=method, names=names, proprio_dim=4)
    sample = _sample(proprio=True)
    indices = torch.tensor([1, 0])
    sample[CACHE_INDEX_KEY] = indices
    target_reads = []
    original_targets = _FrozenSpace.targets

    def targets(helper, original_sample, *args, **kwargs):
        assert original_sample[CACHE_INDEX_KEY] is indices
        target_reads.append(helper.profile_name)
        return original_targets(helper, original_sample, *args, **kwargs)

    monkeypatch.setattr(_FrozenSpace, "targets", targets)
    loss, metrics = model.training_loss(sample)
    assert torch.isfinite(loss)
    assert torch.isfinite(torch.as_tensor(metrics["loss_action"]))
    loss.backward()
    assert sample[CACHE_INDEX_KEY] is indices
    assert target_reads == [name for name in names if name != "wan_vae"]
    assert bool(model.vae.calls) == ("wan_vae" in names)


def _condition(model, sample):
    inputs, states = model._training_states(sample, tiled=False)
    noisy = {
        i: model._restore_current(torch.randn_like(states[i]), states[i], _HW)
        for i in model.input_space_indices
    }
    endpoint = model._action_condition_timestep(
        len(sample["video"]), dtype=torch.float32, device=model.device
    )
    pre, local = model._world_pre(
        noisy,
        timestep=endpoint,
        grid_size=_GRID,
        context=inputs["context"],
        context_mask=inputs["context_mask"],
    )
    return inputs, states, noisy, endpoint, pre, local


@pytest.mark.parametrize("method", _METHODS)
@pytest.mark.parametrize("primary", ["wan_vae", "dinov3_4l"])
def test_training_gradients_and_checkpoint_ownership(method, primary):
    """Heads/backbone/action receive gradients; frozen helpers never enter MoT."""
    names = (primary, "siglip", "vggt_temporal")
    model = _model(method, names, proprio_dim=4)
    apply_train_mode(model, "dit")
    loss, metrics = model.training_loss(_sample(proprio=True))
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    assert model.proprio_encoder.weight.grad.abs().sum() > 0
    for expert in (model.video_expert, model.action_expert):
        assert expert.blocks[0].self_attn.q.weight.grad.abs().sum() > 0
    for name, parameter in model.video_expert.named_parameters():
        if name.startswith("composition_"):
            assert parameter.requires_grad
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
    for adapter in model.video_expert.composition_adapters.values():
        assert adapter.state_encoder.weight.detach().abs().sum() > 0
        assert adapter.state_encoder.weight.grad.abs().sum() > 0
    assert all(isinstance(value, (float, int)) for value in metrics.values())
    assert all(
        id(helper) not in {id(module) for module in model.modules()}
        for helper in model._frozen_spaces
        if helper is not None
    )
    assert not any(
        "fixed" in key or "dino_state_adapter" in key for key in model.mot.state_dict()
    )
    expected_heads = len(names) - 1 if method == "repa" else 0
    assert len(model.video_expert.composition_repa_heads) == expected_heads
    if primary != "wan_vae":
        assert model.vae.calls == []
        assert not model.video_expert.patch_embedding.weight.requires_grad


@pytest.mark.parametrize(
    "method,count",
    [("repa", 1), ("fusion", 1), ("multi_stream", 3), ("late_fusion", 3)],
)
def test_packing_masks_positions_and_times(method, count):
    """Only late fusion isolates spaces; all currents exclude future/action."""
    model = _model(method, ("wan_vae", "dinov3_4l", "siglip"))
    inputs, _, _, _, pre, local = _condition(model, _sample())
    assert pre["tokens"].shape == (2, count * _N, _HIDDEN)
    assert pre["t_mod"].shape == (2, count * _N, 6, _HIDDEN)
    assert pre["context_mask"].shape == (2, count * _N, 3)
    current = torch.arange(count * _N) % _N < _HW
    mask = pre["video_attention_mask"]
    assert not mask[current][:, ~current].any()
    expected = (~current[:, None]) | current[None, :]
    if method == "late_fusion":
        space = torch.arange(count * _N) // _N
        expected &= space[:, None] == space[None, :]
    assert torch.equal(mask, expected)
    assert mask.any(dim=-1).all()
    if method == "fusion":
        torch.testing.assert_close(
            pre["tokens"], sum(part["tokens"] for part in local), rtol=0, atol=0
        )
    if method in {"multi_stream", "late_fusion"}:
        for i, part in enumerate(local):
            for key in ("tokens", "t", "t_mod", "context_mask"):
                torch.testing.assert_close(
                    pre[key][:, i * _N : (i + 1) * _N], part[key]
                )
            torch.testing.assert_close(
                pre["freqs"][i * _N : (i + 1) * _N], part["freqs"]
            )
    action_pre = model.action_expert.pre_dit(
        action_tokens=inputs["action"],
        timestep=torch.full((2,), 700.0),
        context=inputs["context"],
        context_mask=inputs["context_mask"],
    )
    joint = model._video_action_mask(pre, action_pre, action_reads_future=True)
    assert not joint[: count * _N, count * _N :].any()
    assert joint[count * _N :].all()


@pytest.mark.parametrize("packed_method", ("multi_stream", "late_fusion"))
def test_fusion_and_packed_stream_initialization_and_noise_draws_match(
    monkeypatch, packed_method
):
    """Changing packing changes neither added weights nor any training noise draw."""
    models = [
        _model(method, ("wan_vae", "dinov3_4l", "siglip"))
        for method in ("fusion", packed_method)
    ]
    for key, tensor in models[0].mot.state_dict().items():
        torch.testing.assert_close(
            tensor, models[1].mot.state_dict()[key], rtol=0, atol=0
        )
    calls = [[], []]
    actions = [[], []]
    final_rng = []
    for index, model in enumerate(models):
        original = model._world_pre
        action_original = model.action_expert.pre_dit

        def capture(states, _original=original, _index=index, **kwargs):
            calls[_index].append(
                ({k: v.clone() for k, v in states.items()}, kwargs["timestep"].clone())
            )
            return _original(states, **kwargs)

        def capture_action(_original=action_original, _index=index, **kwargs):
            actions[_index].append(
                (kwargs["action_tokens"].clone(), kwargs["timestep"].clone())
            )
            return _original(**kwargs)

        monkeypatch.setattr(model, "_world_pre", capture)
        monkeypatch.setattr(model.action_expert, "pre_dit", capture_action)
        torch.manual_seed(601)
        model.training_loss(_sample())
        final_rng.append(torch.get_rng_state())
    torch.testing.assert_close(final_rng[0], final_rng[1])
    for (states_a, time_a), (states_b, time_b) in zip(*calls):
        torch.testing.assert_close(time_a, time_b, rtol=0, atol=0)
        for key in states_a:
            torch.testing.assert_close(states_a[key], states_b[key], rtol=0, atol=0)
    for (action_a, time_a), (action_b, time_b) in zip(*actions):
        torch.testing.assert_close(action_a, action_b, rtol=0, atol=0)
        torch.testing.assert_close(time_a, time_b, rtol=0, atol=0)
    assert not torch.equal(calls[0][0][0][1][:, _HW:], calls[0][0][0][2][:, _HW:])
    assert not torch.equal(calls[0][0][0][1][:, _HW:], calls[0][1][0][1][:, _HW:])


@pytest.mark.parametrize("method", _METHODS)
def test_action_condition_does_not_consume_ground_truth_future(method, monkeypatch):
    """Changing only GT future affects StatePass, never ActionCondPass inputs."""
    model = _model(method, ("wan_vae", "dinov3_4l", "siglip"))
    original = model._world_pre
    captured = []

    def capture(states, **kwargs):
        captured.append({i: state.clone() for i, state in states.items()})
        return original(states, **kwargs)

    monkeypatch.setattr(model, "_world_pre", capture)
    sample = _sample()
    altered = copy.deepcopy(sample)
    altered["video"][:, :, 1:] += 10
    for current in (sample, altered):
        torch.manual_seed(600)
        model.training_loss(current)
    for index in model.input_space_indices:
        assert not torch.equal(captured[0][index], captured[2][index])
        torch.testing.assert_close(
            captured[1][index], captured[3][index], rtol=0, atol=0
        )


@pytest.mark.parametrize("method", _METHODS)
@pytest.mark.parametrize("primary", ["wan_vae", "dinov3_4l"])
def test_train_joint_matches_inference_prefill_with_identical_condition(
    method, primary
):
    """The cached action route equals the training graph at the same noise/times."""
    model = _model(method, (primary, "siglip")).eval()
    inputs, _, _, _, pre, _ = _condition(model, _sample())
    action_t = torch.tensor([600.0, 800.0])
    action_pre = model.action_expert.pre_dit(
        action_tokens=inputs["action"],
        timestep=action_t,
        context=inputs["context"],
        context_mask=inputs["context_mask"],
    )
    embeds, freqs, contexts, mods = model._payloads(pre, action_pre)
    mask = model._video_action_mask(pre, action_pre, action_reads_future=True)
    joint = model.mot(
        embeds_all=embeds,
        attention_mask=mask,
        freqs_all=freqs,
        context_all=contexts,
        t_mod_all=mods,
    )
    expected = model.action_expert.post_dit(joint["action"], action_pre)
    cache = model.mot.prefill_video_cache(
        video_tokens=pre["tokens"],
        video_freqs=pre["freqs"],
        video_t_mod=pre["t_mod"],
        video_context_payload=contexts["video"],
        video_attention_mask=pre["video_attention_mask"],
    )
    actual = model._predict_action_noise_with_cache(
        inputs["action"],
        action_t,
        inputs["context"],
        inputs["context_mask"],
        cache,
        mask,
        pre["tokens"].shape[1],
    )
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("method", ("multi_stream", "late_fusion"))
@pytest.mark.parametrize("world_t", (400.0, 1000.0))
def test_world_space_isolation_keeps_action_access(method, world_t):
    """Late world A ignores B in both passes, while action still depends on B."""
    model = _model(method).eval()
    inputs, _, noisy, _, _, _ = _condition(model, _sample())
    noisy[1] = noisy[1].detach().requires_grad_()
    action_pre = model.action_expert.pre_dit(
        action_tokens=inputs["action"],
        timestep=torch.tensor([600.0, 800.0]),
        context=inputs["context"],
        context_mask=inputs["context_mask"],
    )

    def forward(states):
        pre, _ = model._world_pre(
            states,
            timestep=torch.full((2,), world_t),
            grid_size=_GRID,
            context=inputs["context"],
            context_mask=inputs["context_mask"],
        )
        embeds, freqs, contexts, mods = model._payloads(pre, action_pre)
        return model.mot(
            embeds_all=embeds,
            freqs_all=freqs,
            context_all=contexts,
            t_mod_all=mods,
            attention_mask=model._video_action_mask(
                pre, action_pre, action_reads_future=True
            ),
        )

    outputs = forward(noisy)
    world_grad = torch.autograd.grad(
        outputs["video"][:, :_N].square().mean(), noisy[1], retain_graph=True
    )[0]
    action_grad = torch.autograd.grad(
        outputs["action"].square().mean(), noisy[1], retain_graph=True
    )[0]
    assert torch.isfinite(world_grad).all() and torch.isfinite(action_grad).all()
    assert action_grad.abs().sum() > 0
    perturbed = dict(noisy)
    perturbed[1] = noisy[1].detach() + torch.randn_like(noisy[1]) * 5
    altered = forward(perturbed)
    assert not torch.equal(outputs["action"], altered["action"])
    if method == "late_fusion":
        assert world_grad.count_nonzero() == 0
        torch.testing.assert_close(
            outputs["video"][:, :_N], altered["video"][:, :_N], rtol=0, atol=0
        )
    else:
        assert world_grad.abs().sum() > 0
        assert not torch.equal(outputs["video"][:, :_N], altered["video"][:, :_N])


@pytest.mark.parametrize("method", _METHODS)
@pytest.mark.parametrize("primary", ["wan_vae", "dinov3_4l"])
def test_inference_only_current_encoders_and_no_auxiliary_repa(
    method, primary, monkeypatch
):
    """Real infer_action only encodes current input streams and prefills once."""
    model = _model(method, (primary, "siglip"))
    sample = _sample(batch=1)
    captured = []
    original = model._world_pre

    def capture(states, **kwargs):
        captured.append(
            (
                {i: value.clone() for i, value in states.items()},
                kwargs["timestep"].clone(),
            )
        )
        return original(states, **kwargs)

    monkeypatch.setattr(model, "_world_pre", capture)
    output = model.infer_action(
        prompt=None,
        input_image=sample["video"][:, :, 0],
        action_horizon=8,
        num_video_frames=9,
        context=sample["context"],
        context_mask=sample["context_mask"],
        num_inference_steps=2,
        seed=14,
    )
    assert output["action"].shape == (8, _ACTION)
    assert torch.isfinite(output["action"]).all()
    assert len(captured) == 1
    assert torch.equal(captured[0][1], torch.tensor([1000.0]))
    for index, helper in enumerate(model._frozen_spaces):
        if helper is not None:
            assert helper.target_calls == 0
            assert helper.current_calls == int(index in model.input_space_indices)
    assert model.vae.calls == ([1] if primary == "wan_vae" else [])
    _, clean = model._training_states(sample, tiled=False)
    for index in model.input_space_indices:
        actual, target = captured[0][0][index], clean[index]
        if actual.ndim == 5:
            actual, target = actual[:, :, :1], target[:, :, :1]
        else:
            actual, target = actual[:, :_HW], target[:, :_HW]
        torch.testing.assert_close(actual, target, rtol=0, atol=0)


@pytest.mark.parametrize("method", ("multi_stream", "late_fusion"))
def test_packed_stream_heads_read_their_own_slice(monkeypatch, method):
    """Distinct sentinel streams are routed to the matching native/VFM heads."""
    model = _model(method, ("dinov3_4l", "wan_vae", "siglip"))
    inputs, states, _, time, _, local = _condition(model, _sample())
    hidden = torch.cat(
        [torch.full((2, _N, _HIDDEN), float(i + 1)) for i in range(3)], dim=1
    )
    seen = []

    def native(tokens, pre):
        seen.append((1, tokens.clone()))
        return torch.zeros_like(states[1])

    monkeypatch.setattr(model.video_expert, "post_dit", native)
    for index in (0, 2):

        def predict(tokens, pre, _index=index):
            seen.append((_index, tokens.clone()))
            assert pre["tokens"].shape[1] == _N
            return torch.zeros(2, _N - _HW, 32)

        monkeypatch.setattr(
            model.video_expert.composition_adapters[str(index)],
            "predict_velocity",
            predict,
        )
    model._state_losses(
        hidden, local, dict(enumerate(states)), time, inputs["image_is_pad"]
    )
    assert [index for index, _ in seen] == [0, 1, 2]
    for index, tokens in seen:
        assert torch.all(tokens == index + 1)


@pytest.mark.parametrize("method", _METHODS)
def test_total_auxiliary_budget_is_divided_by_count(method):
    """Adding targets does not multiply the specified total auxiliary weight."""
    model = _model(method, ("wan_vae", "dinov3_4l", "siglip"))
    loss, metrics = model.training_loss(_sample())
    expected_aux = (
        1.5 * (metrics["loss_space/dinov3_4l"] + metrics["loss_space/siglip"]) / 2
    )
    assert metrics["loss_auxiliary"] == pytest.approx(expected_aux, abs=1e-6)
    assert float(loss) == pytest.approx(
        metrics["loss_primary"] + metrics["loss_auxiliary"] + metrics["loss_action"],
        abs=1e-6,
    )


def test_repa_is_future_only_and_respects_padding():
    """Current and padded future targets do not contribute to negative cosine."""
    model = _model("repa")
    hidden = torch.randn(2, _N, _HIDDEN, requires_grad=True)
    states = [None, torch.randn(2, _N, 32)]
    pad = torch.zeros(2, 9, dtype=torch.bool)
    pad[:, 5:] = True
    expected = model._repa_losses(hidden, states, _GRID, pad)[0]
    changed = [None, states[1].clone()]
    changed[1][:, :_HW] += 200
    changed[1][:, 2 * _HW :] -= 200
    actual = model._repa_losses(hidden, changed, _GRID, pad)[0]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.backward()
    assert hidden.grad[:, :_HW].count_nonzero() == 0
    assert hidden.grad[:, 2 * _HW :].count_nonzero() == 0
    assert hidden.grad[:, _HW : 2 * _HW].abs().sum() > 0
    assert all(parameter.grad is None for parameter in model.action_expert.parameters())


@pytest.mark.parametrize("method", _METHODS)
def test_checkpoint_roundtrip_and_semantic_identity(method, tmp_path):
    """Shape-compatible method/order/interface changes cannot load silently."""
    names = ("wan_vae", "dinov3_4l", "siglip")
    model = _model(method, names)
    path = tmp_path / "composition.pt"
    model.save_checkpoint(path, step=25)
    restored = _model(method, names, seed=300)
    payload = restored.load_checkpoint(path)
    assert payload["step"] == 25
    assert payload["composition"]["spaces"] == [
        {"name": "wan_vae", "interface": "native", "dim": int(model.vae.model.z_dim)},
        {"name": "dinov3_4l", "interface": "semantic_vae", "dim": 32},
        {"name": "siglip", "interface": "semantic_vae", "dim": 32},
    ]
    for key, value in model.mot.state_dict().items():
        torch.testing.assert_close(
            restored.mot.state_dict()[key], value, rtol=0, atol=0
        )
    wrong_method = _model("fusion" if method != "fusion" else "multi_stream", names)
    with pytest.raises(ValueError, match="another coupling"):
        wrong_method.load_checkpoint(path)
    wrong_order = _model(method, ("wan_vae", "siglip", "dinov3_4l"))
    with pytest.raises(ValueError, match="another coupling"):
        wrong_order.load_checkpoint(path)
    # The frozen interfaces are loaded from their own files; only their kind and width are checked.
    restored._frozen_spaces[1].artifact = "another-frozen-encoder.pt"
    restored.load_checkpoint(path)
    restored._frozen_spaces[1].projection_kind = "pca"
    with pytest.raises(ValueError, match="interface"):
        restored.load_checkpoint(path)
    damaged = copy.deepcopy(payload)
    head_key = next(key for key in damaged["mot"] if "composition_" in key)
    del damaged["mot"][head_key]
    torch.save(damaged, tmp_path / "missing-head.pt")
    with pytest.raises(ValueError, match="missing or incompatible"):
        model.load_checkpoint(tmp_path / "missing-head.pt")


def test_checkpoint_from_earlier_versions_loads_without_its_artifact_hashes(tmp_path):
    """Older checkpoints recorded file hashes and training weights; only method and spaces count."""
    names = ("wan_vae", "dinov3_4l")
    model = _model("repa", names)
    path = tmp_path / "composition.pt"
    model.save_checkpoint(path, step=3)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["composition"] = {
        "version": 1,
        "method": "repa",
        "spaces": [
            {"name": "wan_vae", "frozen": {"model_id": "/internal/Wan2.2-TI2V-5B"}},
            {
                "name": "dinov3_4l",
                "frozen": {
                    "profile": {"name": "dinov3_4l"},
                    "encoder_artifact_sha256": "a" * 64,
                    "encoder_compute_state_sha256": "b" * 64,
                    "normalization": "per_channel_training_distribution_zscore",
                },
            },
        ],
        "primary_weight": 3.0,
        "auxiliary_weight": 0.5,
        "repa_tap_layer": 1,
    }
    old = tmp_path / "old.pt"
    torch.save(payload, old)
    _model("repa", names, seed=300).load_checkpoint(old)
    payload["composition"]["method"] = "fusion"
    torch.save(payload, old)
    with pytest.raises(ValueError, match="another coupling"):
        _model("repa", names, seed=300).load_checkpoint(old)


def test_factory_uses_predictive_prefill_not_legacy_future_state(monkeypatch):
    """Composition never initializes the old DINO adapter or extra expert."""
    called = []

    def pp_factory(cls, **kwargs):
        called.append((cls, kwargs))
        return _model(configure=False)

    def forbidden(*args, **kwargs):
        raise AssertionError("Legacy future-state factory must not be called.")

    monkeypatch.setattr(
        VR4WAMPredictivePrefill, "from_wan22_pretrained", classmethod(pp_factory)
    )
    monkeypatch.setattr(
        VR4WAMFutureState, "from_wan22_pretrained", classmethod(forbidden)
    )
    model = VR4WAMComposition.from_wan22_pretrained(
        method="fusion",
        spaces=_specs(("dinov3_4l", "siglip")),
        action_condition_sigma=1.0,
        action_condition_denoise_steps=0,
        action_condition_schedule_steps=50,
    )
    assert called[0][0] is VR4WAMComposition
    assert called[0][1]["action_condition_schedule_steps"] == 50
    assert model.model_variant == "composition"
    assert not hasattr(model.video_expert, "dino_state_adapter")
    assert tuple(model.mot.mixtures) == ("video", "action")


@pytest.mark.parametrize(
    "option,value",
    [
        ("action_condition_denoise_steps", 1),
        ("action_condition_sigma", 0.9),
    ],
)
def test_factory_rejects_non_endpoint_protocol_before_loading(option, value):
    """Retired K/sigma changes cannot silently enter the new variant."""
    with pytest.raises(ValueError, match="action_condition_denoise_steps=0|sigma=1"):
        VR4WAMComposition.from_wan22_pretrained(
            method="repa", spaces=_specs(("wan_vae", "siglip")), **{option: value}
        )


def test_rejects_external_injection_and_joint_inference():
    """The standalone variant does not inherit unrelated injection/rollout paths."""
    model = _model()
    model.injection = nn.Identity()
    with pytest.raises(ValueError, match="outside injection"):
        model.training_loss(_sample())
    with pytest.raises(ValueError, match="action-only"):
        model.infer_joint()


def test_real_frozen_svae_construction_does_not_perturb_shared_initialization(
    tmp_path, monkeypatch
):
    """Loaded S-VAE initialization is isolated from policy and stream-head RNG."""
    from vr4wam.research.representation.composition_space import FrozenCompositionSpace
    from vr4wam.research.representation.semantic_vae import FrozenSemanticVAEEncoder
    from vr4wam.research.single_space_profiles import (
        get_single_space_profile,
        profile_contract,
    )

    artifacts = {}
    for name in ("dinov3_4l", "siglip"):
        profile = get_single_space_profile(name)
        encoder = FrozenSemanticVAEEncoder(
            input_dim=profile.input_dim,
            latent_dim=32,
            model_dim=16,
            num_layers=1,
            num_heads=2,
            intermediate_size=32,
            num_views=2,
            resample_mode="adaptive_avg",
        )
        artifact = tmp_path / f"{name}-encoder.pt"
        torch.save(
            {
                "format": encoder.artifact_format,
                "architecture": encoder.architecture(),
                "state_dict": encoder.state_dict(),
                "stats": {
                    "latent_mean": torch.zeros(1, 1, 32),
                    "latent_std": torch.ones(1, 1, 32),
                },
                "metadata": {
                    "profile_contract": profile_contract(profile),
                    "stage1_objective": "visual_reconstruction_plus_kl",
                },
            },
            artifact,
        )
        artifacts[name] = artifact

    def construct(spec):
        return FrozenCompositionSpace(spec["name"], str(artifacts[spec["name"]]))

    monkeypatch.setattr(
        VR4WAMComposition, "_make_frozen_space", staticmethod(construct)
    )
    fusion = _model("fusion", ("wan_vae", "dinov3_4l", "siglip"))
    fusion_rng = torch.get_rng_state()

    def with_extra_rng(spec):
        torch.rand(4000)
        return construct(spec)

    monkeypatch.setattr(
        VR4WAMComposition, "_make_frozen_space", staticmethod(with_extra_rng)
    )
    multi = _model("multi_stream", ("wan_vae", "dinov3_4l", "siglip"))
    torch.testing.assert_close(torch.get_rng_state(), fusion_rng, rtol=0, atol=0)
    for key, value in fusion.mot.state_dict().items():
        torch.testing.assert_close(multi.mot.state_dict()[key], value, rtol=0, atol=0)
    for helper in fusion._frozen_spaces[1:]:
        assert helper._teacher is None and helper._cache is None
        assert next(helper.encoder.parameters()).dtype == torch.bfloat16
        assert not any(
            parameter.requires_grad for parameter in helper.encoder.parameters()
        )


@pytest.mark.parametrize("primary", ["wan_vae", "dinov3_4l"])
def test_single_space_control_has_no_auxiliary_loss(primary):
    """One-space controls retain the same packing graph and explicit loss budget."""
    metrics = []
    for method in _METHODS:
        model = _model(method, (primary,))
        torch.manual_seed(800)
        loss, values = model.training_loss(_sample())
        assert values["loss_auxiliary"] == 0.0
        metrics.append((loss.detach(), values))
    for loss, values in metrics[1:]:
        torch.testing.assert_close(loss, metrics[0][0], rtol=0, atol=0)
        assert values == metrics[0][1]


@pytest.mark.parametrize("method", _METHODS)
def test_vfm_primary_with_native_wan_auxiliary(method):
    """Native Wan may be an auxiliary without introducing a separate VAE head."""
    model = _model(method, ("dinov3_4l", "wan_vae"))
    loss, metrics = model.training_loss(_sample())
    loss.backward()
    assert torch.isfinite(loss)
    assert "loss_space/wan_vae" in metrics
    if method == "repa":
        assert model.video_expert.composition_repa_heads[0].out_dim == 2
        assert model.video_expert.patch_embedding.weight.grad is None
    else:
        assert model.video_expert.patch_embedding.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("method", _METHODS)
def test_gradient_checkpointing_is_compatible_with_both_passes(method):
    """Training retains every stream's gradients under the real MoT GC path."""
    model = _model(method)
    model.video_expert.use_gradient_checkpointing = True
    model.action_expert.use_gradient_checkpointing = True
    loss, _ = model.training_loss(_sample())
    loss.backward()
    assert model.video_expert.blocks[0].self_attn.q.weight.grad.abs().sum() > 0
    assert model.action_expert.blocks[0].self_attn.q.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("method", _METHODS)
def test_bfloat16_training_and_inference_are_finite(method):
    """Production-dtype CPU smokes exercise both stream/head and cache paths."""
    model = _model(method, dtype=torch.bfloat16)
    sample = _sample(batch=1)
    loss, _ = model.training_loss(sample)
    loss.backward()
    assert torch.isfinite(loss)
    output = model.infer_action(
        prompt=None,
        input_image=sample["video"][:, :, 0],
        action_horizon=8,
        num_video_frames=9,
        context=sample["context"],
        context_mask=sample["context_mask"],
        num_inference_steps=2,
        seed=5,
    )
    assert torch.isfinite(output["action"]).all()


def test_legacy_video_multiplier_cannot_silently_override_composition_weights():
    """There is one primary state budget, not two independent video weights."""
    with pytest.raises(ValueError, match="primary_weight"):
        VR4WAMComposition.from_wan22_pretrained(
            method="fusion", spaces=_specs(("wan_vae", "siglip")), loss_lambda_video=0.0
        )


def test_factory_rejects_off_protocol_action_weight_before_loading(monkeypatch):
    """The approved action weight is fixed at one before any weights are loaded."""

    def forbidden(*args, **kwargs):
        raise AssertionError("Invalid action weight must fail before model loading.")

    monkeypatch.setattr(
        VR4WAMPredictivePrefill, "from_wan22_pretrained", classmethod(forbidden)
    )
    for weight in (0.0, 0.5, 2.0):
        with pytest.raises(ValueError, match="loss_lambda_action=1"):
            VR4WAMComposition.from_wan22_pretrained(
                method="fusion",
                spaces=_specs(("wan_vae", "siglip")),
                loss_lambda_action=weight,
            )


def test_inference_rejects_proprio_when_its_encoder_is_absent():
    """An unsupported control input cannot be silently discarded by a helper."""
    model = _model()
    sample = _sample(batch=1)
    with pytest.raises(ValueError, match="encoder is disabled"):
        model.infer_action(
            prompt=None,
            input_image=sample["video"][:, :, 0],
            action_horizon=8,
            num_video_frames=9,
            context=sample["context"],
            context_mask=sample["context_mask"],
            proprio=torch.zeros(4),
        )


def _self_target_model(*, repa_self_target=True, method="repa", names=("agibot_vjepa21",), seed=17):
    model = _model(method, names, configure=False, seed=seed)
    model._configure_composition(
        method=method,
        spaces=[{"name": name, "encoder_artifact": name + ".pt", "target_mode": "online",
                 "projection_kind": "pca"} for name in names],
        primary_weight=1.0,
        auxiliary_weight=8.0,
        repa_tap_layer=1,
        repa_projector_hidden=20,
        repa_self_target=repa_self_target,
    )
    return model


def test_same_space_repa_aligns_the_tap_to_the_primary_state(monkeypatch):
    """V-JEPA+V-JEPA REPA: one space, one 32-D head whose target is the primary's own future state."""
    from vr4wam.research.injection.couplings.repa import RepaCoupling

    model = _self_target_model()
    assert model.space_names == ("agibot_vjepa21",) and model.input_space_indices == (0,)
    assert len(model.video_expert.composition_repa_heads) == 1
    seen = []
    original = RepaCoupling.loss

    def loss(head, hidden, target, **kwargs):
        seen.append(target.detach().clone())
        return original(head, hidden, target, **kwargs)

    monkeypatch.setattr(RepaCoupling, "loss", loss)
    states = []
    original_states = type(model)._training_states

    def training_states(self, sample, *, tiled):
        inputs, result = original_states(self, sample, tiled=tiled)
        states.extend(result)
        return inputs, result

    monkeypatch.setattr(type(model), "_training_states", training_states)
    total, metrics = model.training_loss(_sample(proprio=False))
    total.backward()
    assert len(states) == 1 and len(seen) == 1
    torch.testing.assert_close(seen[0], states[0], rtol=0, atol=0)
    assert metrics["loss_auxiliary"] != 0.0
    assert metrics["loss_auxiliary"] == pytest.approx(8.0 * metrics["loss_space/repa_self_target"])
    head = model.video_expert.composition_repa_heads[0]
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())


def test_same_space_repa_contract_and_refusals(tmp_path):
    """The option enters the checkpoint contract only when on; it needs REPA / Feature Forcing and one encoder space."""
    off = _self_target_model(repa_self_target=False)
    assert "repa_self_target" not in off._extra_checkpoint_payload()["composition"]
    on = _self_target_model()
    assert on._extra_checkpoint_payload()["composition"]["repa_self_target"] is True
    path = tmp_path / "self.pt"
    on.save_checkpoint(path, step=1)
    _self_target_model(seed=5).load_checkpoint(path)
    with pytest.raises(ValueError, match="another coupling|missing or incompatible"):
        _self_target_model(repa_self_target=False).load_checkpoint(path)
    for kwargs in ({"method": "fusion"}, {"names": ("agibot_vjepa21", "agibot_dinov3_4l")}):
        with pytest.raises(ValueError, match="same-space REPA / Feature Forcing control"):
            _self_target_model(**kwargs)


def test_same_space_feature_forcing_feeds_back_the_primary_future(monkeypatch):
    """Same-space control: Feature Forcing with B = A (V-JEPA), slot = V-JEPA's own predicted PCA32 future."""
    model = _self_target_model(method="dino_forcing")
    layer = model.video_expert.composition_forcing_slot
    assert layer.bias is None and layer.weight.shape[1] == 32
    assert len(model.video_expert.composition_repa_heads) == 1 and model.input_space_indices == (0,)
    truths = []
    original = type(model)._forcing_slot

    def forcing_slot(predicted, truth_states, zero, truth, hw):
        truths.append(truth_states)
        return original(predicted, truth_states, zero, truth, hw)

    monkeypatch.setattr(type(model), "_forcing_slot", staticmethod(forcing_slot))
    states = []
    original_states = type(model)._training_states

    def training_states(self, sample, *, tiled):
        inputs, result = original_states(self, sample, tiled=tiled)
        states.extend(result)
        return inputs, result

    monkeypatch.setattr(type(model), "_training_states", training_states)
    total, metrics = model.training_loss(_sample(proprio=False))
    total.backward()
    assert len(states) == 1 and len(truths) == 2
    for truth in truths:
        torch.testing.assert_close(truth, states[0], rtol=0, atol=0)
    assert torch.isfinite(total) and "loss_space/repa_self_target" in metrics
    assert layer.weight.grad is not None and layer.weight.grad.abs().sum() > 0
    payload = model._extra_checkpoint_payload()["composition"]
    assert payload["repa_self_target"] is True and payload["method"] == "dino_forcing"


def test_same_space_feature_forcing_refuses_two_spaces():
    """Self forcing aligns one space to itself; a second, different space is refused."""
    with pytest.raises(ValueError, match="same-space REPA / Feature Forcing control"):
        _self_target_model(method="dino_forcing", names=("agibot_vjepa21", "agibot_dinov3_4l"))


@pytest.mark.parametrize("method", ["fusion", "multi_stream", "late_fusion"])
def test_same_space_stream_pairs_vjepa_with_its_alias(method):
    """Same-space control: V-JEPA plus its own alias stream (B = A) builds and trains for Fusion/JA/ME."""
    from vr4wam.research.single_space_profiles import get_single_space_profile, profile_contract

    base, alias = get_single_space_profile("agibot_vjepa21"), get_single_space_profile("agibot_vjepa21_self")
    assert alias.name != base.name and profile_contract(alias) == profile_contract(base)
    model = _self_target_model(repa_self_target=False, method=method,
                               names=("agibot_vjepa21", "agibot_vjepa21_self"))
    assert model.space_names == ("agibot_vjepa21", "agibot_vjepa21_self")
    total, _ = model.training_loss(_sample(proprio=False))
    total.backward()
    assert torch.isfinite(total)


@pytest.mark.parametrize("method", ["repa", "dino_forcing"])
def test_same_space_alias_becomes_self_target_for_alignment(method):
    """space2 = the alias of space under REPA / Feature Forcing is the same-space control (one space, self target)."""
    model = _self_target_model(repa_self_target=False, method=method, names=("agibot_vjepa21", "agibot_vjepa21_self"))
    assert model.space_names == ("agibot_vjepa21",) and model.repa_self_target is True


def test_same_space_alias_must_follow_its_own_space():
    """The alias is only valid as the second space after the space it duplicates."""
    for names in (("agibot_vjepa21_self", "agibot_vjepa21"), ("agibot_dinov3_4l", "agibot_vjepa21_self")):
        with pytest.raises(ValueError):
            _self_target_model(repa_self_target=False, method="fusion", names=names)
