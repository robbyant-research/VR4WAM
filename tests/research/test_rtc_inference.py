# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Unit tests for training-free Real-Time Chunking (RTC) inference, re-anchoring, and async deploy."""

from __future__ import annotations

import math
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.deploy.rtc_policy_runner import AsyncRTCController
from vr4wam.datasets.lerobot.arx5_joint14 import ARX5_ARM_JOINT_INDICES
from vr4wam.datasets.lerobot.transforms.relative_joint import RelativeJointKeepGripperTransform
from vr4wam.datasets.lerobot.transforms.robotwin_eef import (
    EEF16ToRelativeCanonical,
    IDENTITY_FRAME,
)
from vr4wam.datasets.lerobot.utils.normalizer import SingleFieldLinearNormalizer
from vr4wam.models.wan22.schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler
from vr4wam.research.libero_finetune import step_padded_action
from vr4wam.research.rtc_inference import (
    AbsoluteActionAdapter,
    RTCConfig,
    RelativeCanonicalEEF16Adapter,
    RelativeJointAdapter,
    build_frame_adapter_from_processor,
    compute_rtc_prefix_weights,
    infer_action_rtc,
)


def test_rtc_prefix_weights_schedules_and_bounds() -> None:
    horizon = 32
    delay = 5
    overlap = 18

    for schedule in ("exp", "linear", "cosine"):
        w = compute_rtc_prefix_weights(horizon, delay, overlap, schedule=schedule)
        assert w.shape == (horizon,)
        assert torch.all(w[:delay] == 1.0)
        assert torch.all(w[overlap:] == 0.0)
        mid = w[delay:overlap]
        assert torch.all((mid > 0.0) & (mid < 1.0))
        diffs = mid[1:] - mid[:-1]
        assert torch.all(diffs < 0.0), f"{schedule} weights must strictly decrease across overlap"

    w_exp = compute_rtc_prefix_weights(horizon, delay, overlap, schedule="exp")
    c0 = float(overlap - delay) / float(overlap - delay + 1)
    expected0 = c0 * (math.exp(c0) - 1.0) / (math.e - 1.0)
    assert math.isclose(float(w_exp[delay].item()), expected0, rel_tol=1e-5)

    w_hard = compute_rtc_prefix_weights(horizon, delay, overlap, schedule="hard")
    assert torch.all(w_hard[:delay] == 1.0)
    assert torch.all(w_hard[delay:] == 0.0)

    assert torch.all(compute_rtc_prefix_weights(8, 0, 0) == 0.0)
    assert torch.all(compute_rtc_prefix_weights(8, 8, 8) == 1.0)

    with pytest.raises(ValueError):
        compute_rtc_prefix_weights(8, 5, 4)
    with pytest.raises(ValueError):
        compute_rtc_prefix_weights(8, 0, 9)


class _CorrelatedGaussianFlowModel:
    """Tractable correlated Gaussian flow model testing @torch.no_grad unwrapping and VJP sign."""

    def __init__(self, *, horizon: int = 16, active_dim: int = 4, model_dim: int = 8, positional: bool = False):
        self.horizon = horizon
        self.active_dim = active_dim
        self.model_dim = model_dim
        self.positional = positional
        self.infer_action_scheduler = WanContinuousFlowMatchScheduler(num_train_timesteps=1000, shift=3.0)
        self.action_interface = {
            "name": "test_padded_interface",
            "action_dim": model_dim,
            "active_dim": active_dim,
        }
        idx = torch.arange(horizon, dtype=torch.float32)
        raw_cov = torch.exp(-((idx[:, None] - idx[None, :]) / 4.0) ** 2)
        self.cov = raw_cov + 0.05 * torch.eye(horizon, dtype=torch.float32)

    @torch.no_grad()
    def _predict_action_noise_with_cache(
        self,
        latents_action: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        video_kv_cache: list,
        attention_mask: torch.Tensor,
        video_seq_len: int,
        expert_seq_len: int = 0,
    ) -> torch.Tensor:
        del context_mask, video_kv_cache, attention_mask, video_seq_len, expert_seq_len
        sigma = (timestep_action.float() / 1000.0).reshape(-1, 1, 1)
        s = float(sigma.item())
        prior_mean = context
        mat = ((1.0 - s) ** 2) * self.cov + (s**2) * torch.eye(self.horizon, dtype=torch.float32)
        gain = (1.0 - s) * (self.cov @ torch.linalg.inv(mat))
        centered = latents_action.float() - (1.0 - s) * prior_mean.float()
        x0_hat = prior_mean.float() + torch.einsum("ts,bsd->btd", gain, centered)
        v = (latents_action.float() - x0_hat) / max(s, 1e-4)
        return v.to(dtype=latents_action.dtype)

    @torch.no_grad()
    def infer_action(
        self,
        *,
        prior_mean: torch.Tensor,
        num_inference_steps: int = 12,
        seed: int = 42,
        fail_midway: bool = False,
    ) -> dict[str, torch.Tensor]:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        x = torch.randn((1, self.horizon, self.model_dim), generator=gen, dtype=torch.float32)
        ts, deltas = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        dummy = torch.zeros((1,), dtype=torch.float32)
        for idx, (step_t, delta) in enumerate(zip(ts, deltas)):
            if fail_midway and idx == 2:
                raise RuntimeError("simulated mid-inference failure")
            if self.positional:
                v = self._predict_action_noise_with_cache(
                    x, step_t.unsqueeze(0), prior_mean, dummy, [], dummy, 1, 0
                )
            else:
                v = self._predict_action_noise_with_cache(
                    latents_action=x,
                    timestep_action=step_t.unsqueeze(0),
                    context=prior_mean,
                    context_mask=dummy,
                    video_kv_cache=[],
                    attention_mask=dummy,
                    video_seq_len=1,
                    expert_seq_len=0,
                )
            next_t = ts[idx + 1] if idx + 1 < len(ts) else step_t.new_zeros(())
            x = step_padded_action(
                self.infer_action_scheduler, v, delta, x, step_t, next_t, self.active_dim
            )
        return {"action": x[0].clone()}


@pytest.mark.parametrize("positional", [False, True])
def test_pgdm_guidance_convergence_suffix_propagation_and_cleanup(positional: bool) -> None:
    horizon, active_dim, model_dim = 16, 4, 8
    model = _CorrelatedGaussianFlowModel(
        horizon=horizon, active_dim=active_dim, model_dim=model_dim, positional=positional
    )
    prior_mean = torch.zeros((1, horizon, model_dim), dtype=torch.float32)

    prefix_target = torch.full((1, horizon, model_dim), 1.2, dtype=torch.float32)
    prefix_target[:, :, active_dim:] = 99.0

    delay, overlap = 4, 9
    weights = compute_rtc_prefix_weights(horizon, delay, overlap, schedule="exp")

    base = model.infer_action(prior_mean=prior_mean, seed=123)["action"]
    null_rtc = infer_action_rtc(model, prefix_target=None, prefix_weights=None, prior_mean=prior_mean, seed=123)[
        "action"
    ]
    zero_rtc = infer_action_rtc(
        model,
        prefix_target=prefix_target,
        prefix_weights=torch.zeros_like(weights),
        prior_mean=prior_mean,
        seed=123,
    )["action"]
    assert torch.equal(base, null_rtc)
    assert torch.equal(base, zero_rtc)

    pgdm_unpinned = infer_action_rtc(
        model,
        prefix_target=prefix_target,
        prefix_weights=weights,
        delay_steps=delay,
        rtc_config=RTCConfig(guidance_mode="pgdm", max_guidance_weight=8.0, pin_committed_final=False),
        prior_mean=prior_mean,
        num_inference_steps=16,
        seed=123,
    )["action"]
    base_err = float((base[:delay, :active_dim] - 1.2).abs().mean().item())
    pgdm_err = float((pgdm_unpinned[:delay, :active_dim] - 1.2).abs().mean().item())
    assert pgdm_err < 0.08 and pgdm_err < 0.1 * base_err

    repl_out = infer_action_rtc(
        model,
        prefix_target=prefix_target,
        prefix_weights=weights,
        delay_steps=delay,
        rtc_config=RTCConfig(guidance_mode="replacement", pin_committed_final=False),
        prior_mean=prior_mean,
        num_inference_steps=16,
        seed=123,
    )["action"]
    pgdm_suffix_mean = float(pgdm_unpinned[overlap : overlap + 3, :active_dim].mean().item())
    repl_suffix_mean = float(repl_out[overlap : overlap + 3, :active_dim].mean().item())
    assert pgdm_suffix_mean > repl_suffix_mean + 0.10
    assert torch.allclose(pgdm_unpinned[:, active_dim:], torch.zeros_like(pgdm_unpinned[:, active_dim:]), atol=1e-6)

    pgdm_pinned = infer_action_rtc(
        model,
        prefix_target=prefix_target,
        prefix_weights=weights,
        delay_steps=delay,
        rtc_config=RTCConfig(guidance_mode="pgdm", pin_committed_final=True),
        prior_mean=prior_mean,
        seed=123,
    )["action"]
    assert torch.allclose(pgdm_pinned[:delay, :active_dim], prefix_target[0, :delay, :active_dim], atol=1e-7)

    assert "_predict_action_noise_with_cache" not in model.__dict__
    with pytest.raises(RuntimeError, match="simulated mid-inference failure"):
        infer_action_rtc(
            model,
            prefix_target=prefix_target,
            prefix_weights=weights,
            delay_steps=delay,
            prior_mean=prior_mean,
            fail_midway=True,
        )
    assert "_predict_action_noise_with_cache" not in model.__dict__


def _axis_angle_xyzw(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    half = 0.5 * angle_rad
    xyz = axis * math.sin(half)
    w = math.cos(half)
    return np.array([xyz[0], xyz[1], xyz[2], w], dtype=np.float64)


def test_franka_eef16_relative_canonical_reanchoring_roundtrip_with_stepwise_norm() -> None:
    horizon = 32
    transform = EEF16ToRelativeCanonical(
        quaternion_order="xyzw",
        canonical_base=IDENTITY_FRAME,
        canonical_tcp=IDENTITY_FRAME,
    )
    rng = np.random.default_rng(2026)
    identity_arm = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5], dtype=np.float32)
    base_mean = np.tile(identity_arm, (horizon, 2))
    step_mean = torch.from_numpy(base_mean + rng.uniform(-0.02, 0.02, size=(horizon, 20)).astype(np.float32))
    step_std = torch.from_numpy(rng.uniform(0.12, 0.35, size=(horizon, 20)).astype(np.float32))
    normalizer = SingleFieldLinearNormalizer({"mean": step_mean, "std": step_std}, mode="z-score")

    adapter = RelativeCanonicalEEF16Adapter(
        transform,
        normalizer,
        horizon=horizon,
        model_action_dim=26,
    )

    traj_eef16 = np.zeros((horizon + 1, 16), dtype=np.float64)
    for t in range(horizon + 1):
        frac = t / float(horizon)
        left_pos = np.array([0.42 + 0.06 * frac, 0.18 - 0.04 * frac, 0.25 + 0.05 * frac])
        left_q = _axis_angle_xyzw([0.3, 0.5, 0.8], 0.25 + 0.35 * frac)
        left_g = 0.8 - 0.5 * frac

        right_pos = np.array([0.40 + 0.04 * frac, -0.19 + 0.05 * frac, 0.27 - 0.03 * frac])
        right_q = _axis_angle_xyzw([-0.4, 0.7, 0.5], -0.20 + 0.30 * frac)
        right_g = 0.2 + 0.6 * frac

        traj_eef16[t] = np.concatenate([left_pos, left_q, [left_g], right_pos, right_q, [right_g]])

    s_new = traj_eef16[11]
    remaining_targets = traj_eef16[12:]
    prefix_norm, overlap = adapter.reanchor_prefix_to_normalized(remaining_targets, s_new)

    assert overlap == 21
    assert prefix_norm.shape == (1, horizon, 26)
    assert torch.all(prefix_norm[:, :, 20:] == 0.0)

    recovered = adapter.decode_to_absolute(prefix_norm[0], s_new)[:overlap]
    for arm_offset in (0, 8):
        np.testing.assert_allclose(
            recovered[:, arm_offset : arm_offset + 3],
            remaining_targets[:, arm_offset : arm_offset + 3],
            atol=1e-5,
        )
        q_rec = recovered[:, arm_offset + 3 : arm_offset + 7]
        q_gt = remaining_targets[:, arm_offset + 3 : arm_offset + 7]
        dots = np.abs(np.sum(q_rec * q_gt, axis=-1))
        np.testing.assert_allclose(dots, np.ones_like(dots), atol=1e-5)
        np.testing.assert_allclose(
            recovered[:, arm_offset + 7],
            remaining_targets[:, arm_offset + 7],
            atol=1e-5,
        )


def test_arx5_relative_joint14_reanchoring_and_processor_autobuilder() -> None:
    horizon = 32
    transform = RelativeJointKeepGripperTransform(ARX5_ARM_JOINT_INDICES)
    step_mean = torch.linspace(-0.05, 0.05, steps=horizon * 14, dtype=torch.float32).reshape(horizon, 14)
    step_std = torch.full((horizon, 14), 0.4, dtype=torch.float32)
    normalizer = SingleFieldLinearNormalizer({"mean": step_mean, "std": step_std}, mode="z-score")

    mock_processor = SimpleNamespace(
        shape_meta={"action": [{"key": "default"}]},
        normalizer=SimpleNamespace(normalizers={"action": {"default": normalizer}}),
        action_state_transforms=[transform],
        action_output_dim=26,
    )
    mock_model = SimpleNamespace(
        action_interface={"name": "arx5_reljoint14_26d_v1", "action_dim": 26, "active_dim": 14}
    )
    adapter = build_frame_adapter_from_processor(mock_processor, model=mock_model, horizon=horizon)
    assert isinstance(adapter, RelativeJointAdapter)
    assert adapter.active_dim == 14 and adapter.model_action_dim == 26

    rng = np.random.default_rng(77)
    s_new = rng.uniform(-0.8, 0.8, size=(14,)).astype(np.float64)
    s_new[[6, 13]] = [0.035, 0.020]
    remaining = s_new[None, :] + rng.uniform(-0.25, 0.25, size=(19, 14))
    remaining[:, 6] = np.linspace(0.035, 0.050, 19)
    remaining[:, 13] = np.linspace(0.020, 0.010, 19)

    prefix_norm, overlap = adapter.reanchor_prefix_to_normalized(remaining, s_new)
    assert overlap == 19
    assert prefix_norm.shape == (1, horizon, 26)
    assert torch.all(prefix_norm[:, :, 14:] == 0.0)

    recovered = adapter.decode_to_absolute(prefix_norm[0], s_new)[:overlap]
    np.testing.assert_allclose(recovered, remaining, atol=1e-6)


def test_async_rtc_controller_eliminates_stalls_and_discontinuities() -> None:
    horizon = 24
    dim = 4
    control_hz = 50.0
    dt = 1.0 / control_hz
    infer_sleep_sec = 0.065

    normalizer = SingleFieldLinearNormalizer(
        {"mean": torch.zeros((horizon, dim)), "std": torch.ones((horizon, dim))},
        mode="z-score",
    )
    adapter = AbsoluteActionAdapter(normalizer, active_dim=dim, horizon=horizon, model_action_dim=dim)

    def _make_infer_cb():
        def _cb(
            payload: dict,
            p_target: torch.Tensor | None,
            p_weights: torch.Tensor | None,
            d_steps: int,
            chunk_idx: int,
        ) -> torch.Tensor:
            time.sleep(infer_sleep_sec)
            t0 = float(payload["t"])
            future_t = t0 + (np.arange(horizon, dtype=np.float32) + 1.0) * dt
            bias = 0.35 * ((-1) ** chunk_idx)
            raw = np.stack([np.sin(2.0 * future_t) + bias] * dim, axis=-1)
            base_tensor = torch.from_numpy(raw).to(dtype=torch.float32)
            if p_target is not None and p_weights is not None:
                w = p_weights.reshape(horizon, 1)
                tgt = p_target[0, :, :dim]
                blended = (1.0 - w) * base_tensor + w * tgt
                if d_steps > 0:
                    blended[:d_steps] = tgt[:d_steps]
                return blended
            return base_tensor

        return _cb

    with AsyncRTCController(
        _make_infer_cb(),
        adapter,
        control_hz=control_hz,
        replan_every_steps=10,
        initial_delay_steps=4,
        mode="sync_vanilla",
    ) as sync_ctrl:
        for k in range(36):
            t0 = time.perf_counter()
            sync_ctrl.step({"t": k * dt})
            rem = dt - (time.perf_counter() - t0)
            if rem > 0:
                time.sleep(rem)
        sync_diag = sync_ctrl.diagnostics()

    assert sync_diag["stall_count"] >= 3
    assert sync_diag["steady_step_max_ms"] >= 55.0
    assert sync_diag["handoff_jump_max_l2"] > 0.8

    with AsyncRTCController(
        _make_infer_cb(),
        adapter,
        control_hz=control_hz,
        replan_every_steps=10,
        initial_delay_steps=5,
        mode="async_rtc",
    ) as async_ctrl:
        for k in range(36):
            t0 = time.perf_counter()
            async_ctrl.step({"t": k * dt})
            rem = dt - (time.perf_counter() - t0)
            if rem > 0:
                time.sleep(rem)
        async_diag = async_ctrl.diagnostics()
        async_ctrl.step({"t": 36 * dt})
        async_ctrl.reset()
        assert async_ctrl._active_chunk is None

    assert async_diag["async_swaps"] >= 2
    assert async_diag["stall_count"] == 0
    assert async_diag["steady_step_max_ms"] < 25.0
    assert async_diag["handoff_jump_max_l2"] < 0.25 * sync_diag["handoff_jump_max_l2"]
