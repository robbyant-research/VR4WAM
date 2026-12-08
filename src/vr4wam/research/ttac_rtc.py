# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Training-Time Action Conditioning (TTAC) for zero-overhead Real-Time Chunking.

Implements training-time prefix flow matching (Black et al., "Training-Time Action Conditioning
for Efficient Real-Time Chunking", Dec 2025, arXiv:2512.05964) as a 100% additive module with
zero new network parameters and full state-dict parity with existing VR4WAM checkpoints:

- **Training**: For each sample ``b``, draws an inference delay ``d_b in {0, ..., max_delay_steps}``.
  Committed prefix tokens ``0 .. d_b - 1`` receive clean ground-truth actions with per-token
  flow-matching timestep ``t = 0``, while postfix tokens ``d_b .. H - 1`` receive noisy actions
  ``(1 - sigma_b) * x_0 + sigma_b * eps`` with ``t = sigma_b * 1000``. The action flow-matching
  MSE loss is masked to supervise strictly the postfix ``d_b .. H - 1``.
- **Inference** (``infer_action_ttac``): Runs strictly under ``@torch.no_grad()`` with zero VJP
  overhead and constant 4D ``action_t_mod`` shape ``[1, H, 6, hidden_dim]`` (compatible with
  ``torch.compile(..., dynamic=False)`` and CUDA Graph replay across dynamic delays ``d``),
  holding prefix tokens ``0 .. d - 1`` at clean re-anchored targets with ``t = 0`` while
  denoising postfix tokens ``d .. H - 1`` smoothly from Gaussian noise.
"""

from __future__ import annotations

import copy
import dataclasses
import os
from typing import Any

import torch

from vr4wam.models.wan22.wan_video_dit import sinusoidal_embedding_1d
from vr4wam.research.rtc_inference import resolve_model_action_dims


@dataclasses.dataclass(frozen=True)
class TTACConfig:
    """Configuration for Training-Time Action Conditioning (TTAC)."""

    max_delay_steps: int = 18
    zero_delay_prob: float = 0.10

    def __post_init__(self) -> None:
        if self.max_delay_steps < 0:
            raise ValueError(f"max_delay_steps must be >= 0, got {self.max_delay_steps}")
        if not (0.0 <= self.zero_delay_prob <= 1.0):
            raise ValueError(f"zero_delay_prob must be in [0, 1], got {self.zero_delay_prob}")


def action_pre_dit_per_token(
    action_expert: Any,
    action_tokens: torch.Tensor,
    token_timesteps: torch.Tensor,
    context: torch.Tensor,
    context_mask: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Run ``ActionDiT.pre_dit`` with per-token timesteps ``[B, T]`` -> 4D ``t_mod [B, T, 6, D]``.

    ``MoT._split_modulation`` and ``DiTBlock.forward`` natively support 4D ``t_mod`` of shape
    ``[B, T, 6, hidden_dim]``. When ``token_timesteps`` is uniform across ``T``, every token row
    produces the exact same ``(shift, scale, gate)`` modulation as 1D ``ActionDiT.pre_dit``.
    """
    if action_tokens.ndim != 3:
        raise ValueError(f"`action_tokens` must be 3D [B, T, action_dim], got {tuple(action_tokens.shape)}")
    batch_size, seq_len, act_dim = action_tokens.shape
    if act_dim != action_expert.action_dim:
        raise ValueError(f"`action_tokens` last dim must be {action_expert.action_dim}, got {act_dim}")
    if context.ndim != 3 or context.shape[0] != batch_size:
        raise ValueError(
            f"`context` must have shape [{batch_size}, L, D], got {tuple(context.shape)}"
        )

    if token_timesteps.ndim == 1:
        if token_timesteps.shape[0] == 1 and batch_size > 1:
            if action_expert.training:
                raise ValueError("During training, action timestep length must match batch_size.")
            token_timesteps = token_timesteps.expand(batch_size)
        if token_timesteps.shape[0] != batch_size:
            raise ValueError(
                f"1D `token_timesteps` length must be 1 or {batch_size}, got {token_timesteps.shape[0]}"
            )
        token_timesteps = token_timesteps[:, None].expand(batch_size, seq_len)
    elif token_timesteps.ndim == 2:
        if token_timesteps.shape[0] == 1 and batch_size > 1 and not action_expert.training:
            token_timesteps = token_timesteps.expand(batch_size, -1)
        if tuple(token_timesteps.shape) != (batch_size, seq_len):
            raise ValueError(
                f"2D `token_timesteps` must have shape [{batch_size}, {seq_len}], "
                f"got {tuple(token_timesteps.shape)}"
            )
    else:
        raise ValueError(
            f"`token_timesteps` must be 1D [B] or 2D [B, T], got {tuple(token_timesteps.shape)}"
        )

    if context_mask is None:
        context_mask = torch.ones((batch_size, context.shape[1]), dtype=torch.bool, device=context.device)
    else:
        if context_mask.ndim != 2 or tuple(context_mask.shape) != (batch_size, context.shape[1]):
            raise ValueError(
                f"`context_mask` must match [B, L]={(batch_size, context.shape[1])}, "
                f"got {tuple(context_mask.shape)}"
            )

    if seq_len > action_expert.freqs.shape[0]:
        raise ValueError(f"Action token length {seq_len} exceeds RoPE cache {action_expert.freqs.shape[0]}.")

    flat_t = token_timesteps.reshape(-1)
    t_emb = sinusoidal_embedding_1d(action_expert.freq_dim, flat_t)
    t = action_expert.time_embedding(t_emb).reshape(batch_size, seq_len, action_expert.hidden_dim)
    t_mod = action_expert.time_projection(t).unflatten(2, (6, action_expert.hidden_dim))

    tokens = action_expert.action_encoder(action_tokens)
    context_emb = action_expert.text_embedding(context)
    context_attn_mask = context_mask.unsqueeze(1).expand(-1, seq_len, -1)
    freqs = action_expert.freqs[:seq_len].view(seq_len, 1, -1).to(tokens.device)

    return {
        "tokens": tokens,
        "freqs": freqs,
        "t": t,
        "t_mod": t_mod,
        "context": context_emb,
        "context_mask": context_attn_mask,
        "meta": {
            "batch_size": batch_size,
            "seq_len": seq_len,
        },
    }


def sample_ttac_delays(
    batch_size: int,
    horizon: int,
    *,
    max_delay_steps: int,
    zero_delay_prob: float = 0.10,
    action_is_pad: torch.Tensor | None = None,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample per-example prefix delays ``d_b in [0, min(max_delay_steps, valid_len_b - 1)]``.

    Guarantees at least one valid postfix token per sample so the masked action loss denominator
    is strictly positive on every training window.
    """
    if batch_size <= 0 or horizon <= 0:
        raise ValueError(f"batch_size ({batch_size}) and horizon ({horizon}) must be positive")
    eff_max = min(int(max_delay_steps), max(0, int(horizon) - 1))
    if eff_max <= 0 or zero_delay_prob >= 1.0:
        delays = torch.zeros((batch_size,), dtype=torch.long, device=device)
    else:
        delays = torch.randint(
            0,
            eff_max + 1,
            (batch_size,),
            dtype=torch.long,
            device=device,
            generator=generator,
        )
        if zero_delay_prob > 0.0:
            force_zero = (
                torch.rand((batch_size,), dtype=torch.float32, device=device, generator=generator)
                < float(zero_delay_prob)
            )
            delays = torch.where(force_zero, torch.zeros_like(delays), delays)

    if action_is_pad is not None:
        pad_mask = action_is_pad.to(device=device, dtype=torch.bool)
        if tuple(pad_mask.shape) != (batch_size, horizon):
            raise ValueError(
                f"action_is_pad shape {tuple(pad_mask.shape)} != expected {(batch_size, horizon)}"
            )
        valid_counts = (~pad_mask).sum(dim=1)
        max_allowed = (valid_counts - 1).clamp_min(0)
        delays = torch.minimum(delays, max_allowed)

    step_idx = torch.arange(horizon, device=device, dtype=torch.long)[None, :]
    prefix_mask = step_idx < delays[:, None]
    return delays, prefix_mask


@dataclasses.dataclass
class _TTACStepState:
    active: bool = False
    sample_action_is_pad: torch.Tensor | None = None
    delays: torch.Tensor | None = None
    prefix_mask: torch.Tensor | None = None
    add_noise_called: bool = False
    pre_dit_called: bool = False
    action_loss_called: bool = False


def enable_ttac_training(
    model: Any,
    *,
    max_delay_steps: int = 18,
    zero_delay_prob: float = 0.10,
) -> Any:
    """Attach additive Training-Time Action Conditioning hooks to a VR4WAM model instance.

    Leaves ``src/vr4wam/models/wan22/`` and all ``state_dict`` keys untouched, and maintains
    a constant 4D ``action_t_mod`` shape ``[B, H, 6, hidden_dim]`` across training and eval so
    ``VR4WAM_DIT_COMPILE=1`` (``dynamic=False``) compiles once with zero guard misses.
    """
    if getattr(model, "_ttac_enabled", False):
        raise ValueError("TTAC training hooks are already enabled on this model instance.")
    cfg = TTACConfig(max_delay_steps=int(max_delay_steps), zero_delay_prob=float(zero_delay_prob))
    model.ttac_config = cfg
    model._ttac_enabled = True

    state = _TTACStepState()
    orig_add_noise = model.train_action_scheduler.add_noise
    orig_action_loss = model._action_loss
    orig_training_loss = model.training_loss
    orig_extra_payload = getattr(model, "_extra_checkpoint_payload", None)

    def _ttac_add_noise(
        original_samples: torch.Tensor,
        noise: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        noisy = orig_add_noise(original_samples, noise, timestep)
        if not state.active:
            return noisy
        batch_size, horizon, action_dim = original_samples.shape
        _, active_dim = resolve_model_action_dims(model, fallback_action_dim=action_dim)
        delays, prefix_mask = sample_ttac_delays(
            batch_size,
            horizon,
            max_delay_steps=cfg.max_delay_steps,
            zero_delay_prob=cfg.zero_delay_prob,
            action_is_pad=state.sample_action_is_pad,
            device=original_samples.device,
        )
        state.delays = delays
        state.prefix_mask = prefix_mask
        state.add_noise_called = True

        clean = original_samples.clone()
        if active_dim < action_dim:
            clean[..., active_dim:] = 0.0
        return torch.where(prefix_mask.unsqueeze(-1), clean, noisy)

    def _ttac_pre_dit(
        action_tokens: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        batch_size, horizon, _ = action_tokens.shape
        if state.active:
            if state.prefix_mask is None:
                raise RuntimeError("TTAC pre_dit ran before train_action_scheduler.add_noise sampled prefix_mask.")
            state.pre_dit_called = True
            if timestep.ndim == 1:
                if timestep.shape[0] == 1 and batch_size > 1:
                    timestep = timestep.expand(batch_size)
                expanded_t = timestep[:, None].expand(batch_size, horizon)
            else:
                expanded_t = timestep
            token_t = torch.where(state.prefix_mask, torch.zeros_like(expanded_t), expanded_t)
            return action_pre_dit_per_token(
                model.action_expert, action_tokens, token_t, context, context_mask
            )
        # Keep 4D t_mod [B, H, 6, D] in eval/infer as well so compiled dynamic=False graphs match shapes.
        return action_pre_dit_per_token(
            model.action_expert, action_tokens, timestep, context, context_mask
        )

    def _ttac_action_loss(
        pred_action: torch.Tensor,
        target_action: torch.Tensor,
        action_is_pad: torch.Tensor | None,
        action_dim_is_pad: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not state.active:
            return orig_action_loss(pred_action, target_action, action_is_pad, action_dim_is_pad)
        if state.prefix_mask is None:
            raise RuntimeError("TTAC _action_loss ran without an active prefix_mask.")
        state.action_loss_called = True
        if action_is_pad is None:
            merged_pad = state.prefix_mask
        else:
            merged_pad = action_is_pad.to(device=state.prefix_mask.device, dtype=torch.bool) | state.prefix_mask
        return orig_action_loss(pred_action, target_action, merged_pad, action_dim_is_pad)

    def _ttac_training_loss(sample: dict[str, Any], tiled: bool = False) -> tuple[torch.Tensor, dict[str, Any]]:
        if not model.training or cfg.max_delay_steps == 0:
            return orig_training_loss(sample, tiled=tiled)
        state.active = True
        state.sample_action_is_pad = sample.get("action_is_pad")
        state.delays = None
        state.prefix_mask = None
        state.add_noise_called = False
        state.pre_dit_called = False
        state.action_loss_called = False
        try:
            loss, metrics = orig_training_loss(sample, tiled=tiled)
            if not (state.add_noise_called and state.pre_dit_called and state.action_loss_called):
                raise RuntimeError(
                    "TTAC training_loss did not traverse all three action hooks: "
                    f"add_noise={state.add_noise_called}, pre_dit={state.pre_dit_called}, "
                    f"action_loss={state.action_loss_called}"
                )
            assert state.delays is not None
            metrics = dict(metrics)
            metrics["ttac/delay_mean"] = float(state.delays.float().mean().item())
            metrics["ttac/zero_delay_frac"] = float((state.delays == 0).float().mean().item())
            metrics["ttac/max_delay_steps"] = float(cfg.max_delay_steps)
            return loss, metrics
        finally:
            state.active = False
            state.sample_action_is_pad = None
            state.delays = None
            state.prefix_mask = None

    def _ttac_extra_checkpoint_payload() -> dict[str, Any]:
        payload = orig_extra_payload() if callable(orig_extra_payload) else {}
        payload = dict(payload)
        payload["ttac"] = {
            "enabled": True,
            "max_delay_steps": int(cfg.max_delay_steps),
            "zero_delay_prob": float(cfg.zero_delay_prob),
        }
        return payload

    model.train_action_scheduler.add_noise = _ttac_add_noise
    model.action_expert.pre_dit = _ttac_pre_dit
    model._action_loss = _ttac_action_loss
    model.training_loss = _ttac_training_loss
    model._extra_checkpoint_payload = _ttac_extra_checkpoint_payload
    return model


def create_ttac_robotwin26_vr4wam(
    action_interface: str = "absolute",
    *,
    ttac_max_delay_steps: int = 18,
    ttac_zero_delay_prob: float = 0.10,
    **kwargs: Any,
) -> Any:
    """Hydra factory building a 26-D transfer WAM policy with TTAC prefix flow-matching enabled."""
    from vr4wam.research.pretrain import compile_mot_regions
    from vr4wam.research.robotwin_c2r import ACTION_INTERFACES, _validate_model
    from vr4wam.runtime import create_vr4wam

    if action_interface not in ACTION_INTERFACES:
        raise ValueError(f"Unknown RoboTwin action interface {action_interface!r}")
    _validate_model(kwargs, proprio_dim=ACTION_INTERFACES[action_interface]["proprio_dim"])
    model = create_vr4wam(**kwargs)
    model.action_interface = copy.deepcopy(ACTION_INTERFACES[action_interface])
    enable_ttac_training(
        model,
        max_delay_steps=int(ttac_max_delay_steps),
        zero_delay_prob=float(ttac_zero_delay_prob),
    )
    if os.environ.get("VR4WAM_DIT_COMPILE", "0") == "1" and torch.cuda.is_available():
        compile_mot_regions(model)
    return model


def _extract_cached_call_args(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Normalize positional or keyword arguments passed to ``_predict_action_noise_with_cache``."""
    names = (
        "latents_action",
        "timestep_action",
        "context",
        "context_mask",
        "video_kv_cache",
        "attention_mask",
        "video_seq_len",
        "expert_seq_len",
    )
    bound: dict[str, Any] = {"expert_seq_len": 0}
    for idx, val in enumerate(args):
        bound[names[idx]] = val
    bound.update(kwargs)
    return bound


@torch.no_grad()
def infer_action_ttac(
    model: Any,
    *,
    prefix_target: torch.Tensor | None = None,
    delay_steps: int = 0,
    active_dim: int | None = None,
    **infer_kwargs: Any,
) -> dict[str, Any]:
    """Zero-overhead ``@torch.no_grad()`` inference for a TTAC-trained WAM policy.

    Works on both ``create_ttac_robotwin26_vr4wam`` and standard ``create_robotwin26_vr4wam``
    instances loaded from a TTAC checkpoint:
    - Holds tokens ``0 .. delay_steps - 1`` at ``prefix_target[:, :delay_steps]`` with per-token
      timestep ``t = 0`` across all Euler steps.
    - Denoises postfix tokens ``delay_steps .. H - 1`` with ``t = sigma * 1000``.
    - Uses constant 4D ``action_t_mod`` shape ``[1, H, 6, hidden_dim]`` for all ``delay_steps >= 0``,
      enabling a single CUDA Graph capture to replay across arbitrary runtime delays ``d``.
    """
    action_horizon = int(infer_kwargs["action_horizon"])
    model_dim, resolved_active_dim = resolve_model_action_dims(model)
    if active_dim is not None:
        resolved_active_dim = int(active_dim)
    if not (0 < resolved_active_dim <= model_dim):
        raise ValueError(f"active_dim must be in (0, {model_dim}], got {resolved_active_dim}")
    if not (0 <= delay_steps <= action_horizon):
        raise ValueError(f"delay_steps must be in [0, {action_horizon}], got {delay_steps}")

    clean_prefix: torch.Tensor | None = None
    if prefix_target is not None and delay_steps > 0:
        target = torch.as_tensor(prefix_target, dtype=torch.float32)
        if target.ndim == 2:
            target = target.unsqueeze(0)
        if target.ndim != 3 or target.shape[0] != 1 or target.shape[2] < resolved_active_dim:
            raise ValueError(
                f"prefix_target must have shape [H, D] or [1, H, D] with D >= {resolved_active_dim}, "
                f"got {tuple(target.shape)}"
            )
        if target.shape[1] < delay_steps:
            raise ValueError(
                f"prefix_target length ({target.shape[1]}) < delay_steps ({delay_steps})"
            )
        clean_prefix = torch.zeros((1, delay_steps, model_dim), dtype=torch.float32)
        clean_prefix[:, :, :resolved_active_dim] = target[:, :delay_steps, :resolved_active_dim]

    had_predict_override = "_predict_action_noise_with_cache" in getattr(model, "__dict__", {})
    orig_predict = model._predict_action_noise_with_cache
    has_step_action = hasattr(model, "_step_action")
    had_step_override = "_step_action" in getattr(model, "__dict__", {})
    orig_step = getattr(model, "_step_action", None)
    use_state_bridge = hasattr(model, "state_bridge_weight") and hasattr(
        model.mot, "forward_action_with_state_bridge"
    )

    @torch.no_grad()
    def _ttac_predict_with_cache(*args: Any, **kwargs: Any) -> torch.Tensor:
        call = _extract_cached_call_args(args, kwargs)
        x = call["latents_action"]
        t_scalar = call["timestep_action"]
        bsz, seq_len, _ = x.shape

        if clean_prefix is not None and delay_steps > 0:
            x = x.clone()
            x[:, :delay_steps, :] = clean_prefix.to(device=x.device, dtype=x.dtype)
            token_t = t_scalar.reshape(-1, 1).expand(bsz, seq_len).clone()
            token_t[:, :delay_steps] = 0
        else:
            token_t = t_scalar.reshape(-1, 1).expand(bsz, seq_len)

        action_pre = action_pre_dit_per_token(
            model.action_expert,
            action_tokens=x,
            token_timesteps=token_t,
            context=call["context"],
            context_mask=call["context_mask"],
        )
        if use_state_bridge:
            action_tokens = model.mot.forward_action_with_state_bridge(
                action_tokens=action_pre["tokens"],
                action_freqs=action_pre["freqs"],
                action_t_mod=action_pre["t_mod"],
                action_context_payload={
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
                state_kv_cache=call["video_kv_cache"],
                attention_mask=call["attention_mask"],
                state_seq_len=call["video_seq_len"],
                state_weight=model.state_bridge_weight,
            )
        else:
            action_tokens = model.mot.forward_action_with_video_cache(
                action_tokens=action_pre["tokens"],
                action_freqs=action_pre["freqs"],
                action_t_mod=action_pre["t_mod"],
                action_context_payload={
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
                video_kv_cache=call["video_kv_cache"],
                attention_mask=call["attention_mask"],
                video_seq_len=call["video_seq_len"],
                expert_seq_len=int(call.get("expert_seq_len", 0)),
            )
        return model.action_expert.post_dit(action_tokens, action_pre)

    def _ttac_step_action(
        prediction: torch.Tensor,
        delta: torch.Tensor,
        sample: torch.Tensor,
        timestep: torch.Tensor,
        next_timestep: torch.Tensor,
    ) -> torch.Tensor:
        assert orig_step is not None
        out = orig_step(prediction, delta, sample, timestep, next_timestep)
        if clean_prefix is not None and delay_steps > 0:
            out = out.clone()
            out[:, :delay_steps, :] = clean_prefix.to(device=out.device, dtype=out.dtype)
        return out

    model._predict_action_noise_with_cache = _ttac_predict_with_cache
    if has_step_action:
        model._step_action = _ttac_step_action
    try:
        result = model.infer_action(**infer_kwargs)
    finally:
        if had_predict_override:
            model._predict_action_noise_with_cache = orig_predict
        else:
            model.__dict__.pop("_predict_action_noise_with_cache", None)
        if has_step_action:
            if had_step_override:
                model._step_action = orig_step
            else:
                model.__dict__.pop("_step_action", None)

    if clean_prefix is not None and delay_steps > 0 and "action" in result:
        out_action = result["action"].clone()
        pinned = clean_prefix[0, :delay_steps, :resolved_active_dim].to(
            device=out_action.device, dtype=out_action.dtype
        )
        if out_action.ndim == 2:
            out_action[:delay_steps, :resolved_active_dim] = pinned
        elif out_action.ndim == 3:
            out_action[:, :delay_steps, :resolved_active_dim] = pinned.unsqueeze(0)
        result = dict(result)
        result["action"] = out_action

    return result
