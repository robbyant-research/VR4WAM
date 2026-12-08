# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Unit tests for Training-Time Action Conditioning (TTAC) RTC training and zero-overhead inference."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from vr4wam.models.wan22.action_dit import ActionDiT
from vr4wam.models.wan22.mot import MoT
from vr4wam.models.wan22.schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler
from vr4wam.models.wan22.wan_video_dit import WanVideoDiT
from vr4wam.research.libero_finetune import step_padded_action
from vr4wam.research.rtc_inference import AbsoluteActionAdapter, RTCConfig, infer_action_rtc
from vr4wam.research.ttac_rtc import (
    action_pre_dit_per_token,
    create_ttac_robotwin26_vr4wam,
    enable_ttac_training,
    infer_action_ttac,
    sample_ttac_delays,
)
from scripts.deploy.rtc_policy_runner import AsyncRTCController


def _build_tiny_mot_pair(*, action_dim: int = 26, num_layers: int = 2) -> tuple[WanVideoDiT, ActionDiT, MoT]:
    torch.manual_seed(0)
    video_dit = WanVideoDiT(
        has_image_input=False,
        patch_size=(1, 2, 2),
        in_dim=16,
        hidden_dim=64,
        ffn_dim=128,
        freq_dim=32,
        text_dim=32,
        out_dim=16,
        num_heads=4,
        attn_head_dim=16,
        num_layers=num_layers,
        eps=1e-6,
        seperated_timestep=True,
        require_clip_embedding=False,
        require_vae_embedding=False,
        fuse_vae_embedding_in_latents=True,
        video_attention_mask_mode="first_frame_causal",
        action_conditioned=False,
        action_dim=action_dim,
    )
    action_dit = ActionDiT(
        hidden_dim=64,
        action_dim=action_dim,
        ffn_dim=128,
        text_dim=32,
        freq_dim=32,
        eps=1e-6,
        num_heads=4,
        attn_head_dim=16,
        num_layers=num_layers,
    )
    mot = MoT({"video": video_dit, "action": action_dit})
    return video_dit, action_dit, mot


def test_action_pre_dit_per_token_matches_1d_and_runs_through_mot_cache() -> None:
    video_dit, action_dit, mot = _build_tiny_mot_pair(action_dim=10, num_layers=2)
    bsz, seq_v, seq_a = 2, 6, 8
    act = torch.randn(bsz, seq_a, 10)
    ctx = torch.randn(bsz, 4, 32)
    t_1d = torch.tensor([250.0, 800.0])

    pre_1d = action_dit.pre_dit(act, t_1d, ctx)
    pre_2d_uniform = action_pre_dit_per_token(action_dit, act, t_1d, ctx)
    assert pre_1d["t_mod"].shape == (bsz, 6, 64)
    assert pre_2d_uniform["t_mod"].shape == (bsz, seq_a, 6, 64)
    for j in range(seq_a):
        torch.testing.assert_close(pre_2d_uniform["t_mod"][:, j], pre_1d["t_mod"], atol=1e-6, rtol=1e-5)

    # Verify cached MoT forward gives identical action outputs for uniform 4D vs 3D t_mod.
    vid_tokens = torch.randn(1, seq_v, 64)
    vid_freqs = action_dit.freqs[:seq_v].view(seq_v, 1, -1)
    vid_t_mod = torch.randn(1, seq_v, 6, 64)
    vid_ctx = {"context": torch.randn(1, 4, 64), "mask": torch.ones(1, seq_v, 4, dtype=torch.bool)}
    vid_mask = torch.ones(seq_v, seq_v, dtype=torch.bool)
    cache = mot.prefill_video_cache(vid_tokens, vid_freqs, vid_t_mod, vid_ctx, vid_mask)
    joint_mask = torch.ones(seq_v + seq_a, seq_v + seq_a, dtype=torch.bool)

    pre_single_1d = action_dit.pre_dit(act[:1], t_1d[:1], ctx[:1])
    pre_single_2d = action_pre_dit_per_token(action_dit, act[:1], t_1d[:1], ctx[:1])
    out_3d = mot.forward_action_with_video_cache(
        pre_single_1d["tokens"],
        pre_single_1d["freqs"],
        pre_single_1d["t_mod"],
        {"context": pre_single_1d["context"], "mask": pre_single_1d["context_mask"]},
        cache,
        joint_mask,
        seq_v,
    )
    out_4d = mot.forward_action_with_video_cache(
        pre_single_2d["tokens"],
        pre_single_2d["freqs"],
        pre_single_2d["t_mod"],
        {"context": pre_single_2d["context"], "mask": pre_single_2d["context_mask"]},
        cache,
        joint_mask,
        seq_v,
    )
    torch.testing.assert_close(out_3d, out_4d, atol=1e-6, rtol=1e-6)


def test_sample_ttac_delays_respects_padding_and_nonempty_postfix() -> None:
    gen = torch.Generator().manual_seed(123)
    pad = torch.zeros((64, 16), dtype=torch.bool)
    pad[:16, 5:] = True  # valid_len = 5 -> max delay <= 4
    pad[16:32, 1:] = True  # valid_len = 1 -> delay MUST be 0
    pad[32:48, :] = True  # degenerate all-pad -> delay MUST be 0

    delays, mask = sample_ttac_delays(
        64,
        16,
        max_delay_steps=12,
        zero_delay_prob=0.1,
        action_is_pad=pad,
        generator=gen,
    )
    assert torch.all(delays[:16] <= 4)
    assert torch.all(delays[16:48] == 0)
    assert torch.all((delays[48:] >= 0) & (delays[48:] <= 12))
    for b in range(64):
        d = int(delays[b].item())
        assert torch.all(mask[b, :d]) and not torch.any(mask[b, d:])


class _MiniModel(nn.Module):
    """Minimal VR4WAM-compatible model exercising all three TTAC training and inference hooks."""

    def __init__(self, *, horizon: int = 12, action_dim: int = 8, active_dim: int = 4) -> None:
        super().__init__()
        self.horizon = horizon
        self.video_expert, self.action_expert, self.mot = _build_tiny_mot_pair(
            action_dim=action_dim, num_layers=2
        )
        self.train_action_scheduler = WanContinuousFlowMatchScheduler(num_train_timesteps=1000, shift=3.0)
        self.infer_action_scheduler = WanContinuousFlowMatchScheduler(num_train_timesteps=1000, shift=3.0)
        self.action_interface = {
            "name": "test_rel_interface",
            "action_dim": action_dim,
            "active_dim": active_dim,
        }
        self.model_variant = "composition"
        self.last_seen_tokens: torch.Tensor | None = None
        self.last_seen_t_mod: torch.Tensor | None = None

    def _action_loss(
        self,
        pred_action: torch.Tensor,
        target_action: torch.Tensor,
        action_is_pad: torch.Tensor | None,
        action_dim_is_pad: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del action_dim_is_pad
        active = self.action_interface["active_dim"]
        token_loss = F.mse_loss(
            pred_action[..., :active].float(),
            target_action[..., :active].float(),
            reduction="none",
        ).mean(dim=2)
        if action_is_pad is None:
            return token_loss.mean(dim=1)
        valid = (~action_is_pad).to(device=token_loss.device, dtype=token_loss.dtype)
        return (token_loss * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)

    def _step_action(self, prediction, delta, sample, timestep, next_timestep):
        return step_padded_action(
            self.infer_action_scheduler,
            prediction,
            delta,
            sample,
            timestep,
            next_timestep,
            self.action_interface["active_dim"],
        )

    @torch.no_grad()
    def _predict_action_noise_with_cache(
        self,
        latents_action: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        video_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        video_seq_len: int,
        expert_seq_len: int = 0,
    ) -> torch.Tensor:
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )
        action_tokens = self.mot.forward_action_with_video_cache(
            action_tokens=action_pre["tokens"],
            action_freqs=action_pre["freqs"],
            action_t_mod=action_pre["t_mod"],
            action_context_payload={"context": action_pre["context"], "mask": action_pre["context_mask"]},
            video_kv_cache=video_kv_cache,
            attention_mask=attention_mask,
            video_seq_len=video_seq_len,
            expert_seq_len=expert_seq_len,
        )
        return self.action_expert.post_dit(action_tokens, action_pre)

    def training_loss(self, sample: dict[str, torch.Tensor], tiled: bool = False):
        del tiled
        action = sample["action"]
        bsz, seq_a, _ = action.shape
        ctx = sample["context"]
        ctx_mask = torch.ones((bsz, ctx.shape[1]), dtype=torch.bool, device=action.device)

        noise = torch.randn_like(action)
        action_t = self.train_action_scheduler.sample_training_t(bsz, action.device, action.dtype)
        noisy_action = self.train_action_scheduler.add_noise(action, noise, action_t)
        target_action = self.train_action_scheduler.training_target(action, noise, action_t)

        self.last_seen_tokens = noisy_action.detach().clone()
        action_pre = self.action_expert.pre_dit(
            action_tokens=noisy_action,
            timestep=action_t,
            context=ctx,
            context_mask=ctx_mask,
        )
        self.last_seen_t_mod = action_pre["t_mod"].detach().clone()

        seq_v = 4
        vid_tokens = torch.zeros((bsz, seq_v, 64), device=action.device, dtype=action.dtype)
        vid_freqs = self.action_expert.freqs[:seq_v].view(seq_v, 1, -1).to(action.device)
        vid_t_mod = torch.zeros((bsz, seq_v, 6, 64), device=action.device, dtype=action.dtype)
        vid_ctx = {
            "context": torch.zeros((bsz, ctx.shape[1], 64), device=action.device, dtype=action.dtype),
            "mask": torch.ones((bsz, seq_v, ctx.shape[1]), dtype=torch.bool, device=action.device),
        }
        joint_mask = torch.ones((seq_v + seq_a, seq_v + seq_a), dtype=torch.bool, device=action.device)
        outputs = self.mot(
            embeds_all={"video": vid_tokens, "action": action_pre["tokens"]},
            freqs_all={"video": vid_freqs, "action": action_pre["freqs"]},
            context_all={
                "video": vid_ctx,
                "action": {"context": action_pre["context"], "mask": action_pre["context_mask"]},
            },
            t_mod_all={"video": vid_t_mod, "action": action_pre["t_mod"]},
            attention_mask=joint_mask,
        )
        pred = self.action_expert.post_dit(outputs["action"], action_pre)
        per_sample = self._action_loss(pred, target_action, sample.get("action_is_pad"))
        weight = self.train_action_scheduler.training_weight(action_t)
        loss = (per_sample * weight).mean()
        return loss, {"loss_action": float(loss.detach())}

    @torch.no_grad()
    def infer_action(
        self,
        *,
        action_horizon: int,
        context: torch.Tensor,
        num_inference_steps: int = 10,
        seed: int = 42,
    ) -> dict[str, torch.Tensor]:
        self.eval()
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        action = torch.randn((1, action_horizon, self.action_expert.action_dim), generator=gen)
        ctx_mask = torch.ones((1, context.shape[1]), dtype=torch.bool)
        seq_v = 4
        vid_tokens = torch.zeros((1, seq_v, 64))
        vid_freqs = self.action_expert.freqs[:seq_v].view(seq_v, 1, -1)
        vid_t_mod = torch.zeros((1, seq_v, 6, 64))
        vid_ctx = {"context": torch.zeros((1, context.shape[1], 64)), "mask": torch.ones((1, seq_v, context.shape[1]), dtype=torch.bool)}
        cache = self.mot.prefill_video_cache(
            vid_tokens, vid_freqs, vid_t_mod, vid_ctx, torch.ones((seq_v, seq_v), dtype=torch.bool)
        )
        joint_mask = torch.ones((seq_v + action_horizon, seq_v + action_horizon), dtype=torch.bool)
        ts, deltas = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        for idx, (step_t, delta) in enumerate(zip(ts, deltas)):
            v = self._predict_action_noise_with_cache(
                action, step_t.unsqueeze(0), context, ctx_mask, cache, joint_mask, seq_v
            )
            next_t = ts[idx + 1] if idx + 1 < len(ts) else step_t.new_zeros(())
            action = self._step_action(v, delta, action, step_t, next_t)
        return {"action": action[0].clone()}


def test_enable_ttac_training_preserves_state_dict_and_enforces_clean_prefix_and_loss_mask() -> None:
    model = _MiniModel(horizon=10, action_dim=8, active_dim=4)
    before_keys = set(model.state_dict().keys())
    enable_ttac_training(model, max_delay_steps=6, zero_delay_prob=0.0)
    assert set(model.state_dict().keys()) == before_keys

    model.train()
    torch.manual_seed(99)
    gt = torch.full((8, 10, 8), 2.5)
    gt[:, :, 4:] = 77.0  # junk in padded dims; clean prefix must zero padded dims!
    sample = {
        "action": gt,
        "context": torch.randn(8, 3, 32),
        "action_is_pad": torch.zeros((8, 10), dtype=torch.bool),
    }
    loss, metrics = model.training_loss(sample)
    loss.backward()
    assert "ttac/delay_mean" in metrics
    assert model.last_seen_tokens is not None and model.last_seen_t_mod is not None
    assert model.last_seen_t_mod.shape == (8, 10, 6, 64)

    # Reference t=0 modulation row
    zero_t_mod = action_pre_dit_per_token(
        model.action_expert, gt[:1, :1], torch.zeros((1, 1)), sample["context"][:1]
    )["t_mod"][0, 0]

    saw_positive_delay = False
    for b in range(8):
        # Identify prefix rows where tokens[:, :4] == 2.5 exactly
        is_clean = torch.all(torch.isclose(model.last_seen_tokens[b, :, :4], torch.tensor(2.5)), dim=-1)
        d_b = int(is_clean.sum().item())
        if d_b > 0:
            saw_positive_delay = True
            assert torch.all(is_clean[:d_b])
            assert torch.all(model.last_seen_tokens[b, :d_b, 4:] == 0.0)
            for j in range(d_b):
                torch.testing.assert_close(model.last_seen_t_mod[b, j], zero_t_mod, atol=1e-6, rtol=1e-6)
    assert saw_positive_delay


def test_ttac_factory_builds_with_the_release_factory_and_enables_ttac(monkeypatch) -> None:
    """The Hydra factory builds the model with ``vr4wam.runtime.create_vr4wam`` and attaches the TTAC hooks."""
    from vr4wam import runtime
    from vr4wam.research.robotwin_c2r import ACTION_INTERFACES

    built: dict = {}

    def _fake_create_vr4wam(**kwargs):
        built.update(kwargs)
        return _MiniModel(horizon=10, action_dim=26, active_dim=20)

    monkeypatch.setattr(runtime, "create_vr4wam", _fake_create_vr4wam)
    monkeypatch.delenv("VR4WAM_DIT_COMPILE", raising=False)
    interface = ACTION_INTERFACES["relative_canonical"]
    model_kwargs = {
        "variant": "predictive_prefill",
        "action_dit_config": {"action_dim": 26},
        "proprio_dim": interface["proprio_dim"],
    }
    model = create_ttac_robotwin26_vr4wam(
        action_interface="relative_canonical", ttac_max_delay_steps=6, ttac_zero_delay_prob=0.2, **model_kwargs
    )

    assert built == model_kwargs
    assert model.action_interface == interface and model.action_interface is not interface
    assert model.ttac_config.max_delay_steps == 6 and model.ttac_config.zero_delay_prob == 0.2
    with pytest.raises(ValueError, match="already enabled"):
        enable_ttac_training(model)
    with pytest.raises(ValueError, match="Unknown RoboTwin action interface"):
        create_ttac_robotwin26_vr4wam(action_interface="unknown", **model_kwargs)


def test_ttac_end_to_end_training_and_zero_overhead_inference_mode_disambiguation() -> None:
    """Train a tiny model on bimodal (+1 vs -1) constant chunks where ONLY the prefix reveals the mode."""
    torch.manual_seed(7)
    model = _MiniModel(horizon=8, action_dim=4, active_dim=2)
    enable_ttac_training(model, max_delay_steps=4, zero_delay_prob=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    fixed_ctx = torch.zeros((1, 2, 32))

    model.train()
    for step in range(140):
        signs = torch.where(torch.randint(0, 2, (16, 1, 1)) == 0, -1.0, 1.0)
        gt = torch.zeros((16, 8, 4))
        gt[:, :, :2] = signs * 1.0
        ctx = fixed_ctx.expand(16, -1, -1)
        loss, _ = model.training_loss({"action": gt, "context": ctx})
        opt.zero_grad()
        loss.backward()
        opt.step()

    # At inference (under @torch.no_grad(), zero VJP!), conditioning on +1 vs -1 prefix must steer postfix 3..7!
    pos_prefix = torch.zeros((1, 8, 4))
    pos_prefix[:, :, :2] = 1.0
    neg_prefix = torch.zeros((1, 8, 4))
    neg_prefix[:, :, :2] = -1.0

    out_pos = infer_action_ttac(
        model,
        prefix_target=pos_prefix,
        delay_steps=3,
        action_horizon=8,
        context=fixed_ctx,
        num_inference_steps=12,
        seed=555,
    )["action"]
    out_neg = infer_action_ttac(
        model,
        prefix_target=neg_prefix,
        delay_steps=3,
        action_horizon=8,
        context=fixed_ctx,
        num_inference_steps=12,
        seed=555,
    )["action"]

    torch.testing.assert_close(out_pos[:3, :2], torch.ones((3, 2)), atol=1e-6, rtol=0.0)
    torch.testing.assert_close(out_neg[:3, :2], -torch.ones((3, 2)), atol=1e-6, rtol=0.0)
    assert float(out_pos[3:, :2].mean().item()) > 0.45
    assert float(out_neg[3:, :2].mean().item()) < -0.45
    assert torch.allclose(out_pos[:, 2:], torch.zeros_like(out_pos[:, 2:]), atol=1e-6)

    # Also verify infer_action_rtc(guidance_mode="ttac") and AsyncRTCController integration!
    via_rtc = infer_action_rtc(
        model,
        prefix_target=pos_prefix,
        prefix_weights=None,
        delay_steps=3,
        rtc_config=RTCConfig(guidance_mode="ttac"),
        action_horizon=8,
        context=fixed_ctx,
        num_inference_steps=12,
        seed=555,
    )["action"]
    torch.testing.assert_close(via_rtc, out_pos, atol=0.0, rtol=0.0)

    from vr4wam.datasets.lerobot.utils.normalizer import SingleFieldLinearNormalizer

    norm = SingleFieldLinearNormalizer(
        {"mean": torch.zeros((8, 2)), "std": torch.ones((8, 2))}, mode="z-score"
    )
    adapter = AbsoluteActionAdapter(norm, active_dim=2, horizon=8, model_action_dim=4)
    with AsyncRTCController(
        lambda payload, p_tgt, p_w, d_s, c_i: infer_action_rtc(
            model,
            prefix_target=p_tgt,
            prefix_weights=p_w,
            delay_steps=d_s,
            rtc_config=RTCConfig(guidance_mode="ttac"),
            action_horizon=8,
            context=fixed_ctx,
            num_inference_steps=8,
            seed=100 + c_i,
        )["action"],
        adapter,
        control_hz=30.0,
        replan_every_steps=3,
        initial_delay_steps=2,
        mode="async_rtc",
        rtc_config=RTCConfig(guidance_mode="ttac"),
    ) as ctrl:
        for _ in range(10):
            cmd = ctrl.step({})
            assert cmd.shape == (2,)
