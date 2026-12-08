# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Training-free Real-Time Chunking (RTC) inference and coordinate-frame re-anchoring.

Implements training-free real-time action chunking for flow-matching World-Action Models
(adapted from Black et al., "Real-Time Execution of Action Chunking Flow Policies", 2025)
in a purely additive module that leaves all baseline model classes untouched:

1. Soft temporal prefix weights ``w_i`` over the committed execution delay ``0 <= i < d``
   (``w_i = 1``), the overlapping transition window ``d <= i < H - s`` (smooth decay), and
   the newly planned suffix ``H - s <= i < H`` (``w_i = 0``).
2. Pseudoinverse / PiGDM flow-matching guidance through ``ActionDiT`` on top of the frozen
   world/video KV cache (unwrapping ``@torch.no_grad()`` only on the lightweight action
   denoiser step while keeping the 30-layer world prefill detached), plus a zero-grad
   ``"replacement"`` fallback mode.
3. Exact coordinate-frame re-anchoring adapters for chunk-start-relative action spaces
   (dual-arm Franka/RoboTwin relative canonical EEF16 and ARX5 relative-arm / absolute-gripper
   Joint14), as well as absolute action interfaces, preserving stepwise normalizer alignment.
"""

from __future__ import annotations

import dataclasses
import inspect
import math
from typing import Any, Literal, Protocol

import numpy as np
import torch

GuidanceMode = Literal["ttac", "pgdm", "replacement"]
WeightSchedule = Literal["exp", "linear", "cosine", "hard"]


@dataclasses.dataclass(frozen=True)
class RTCConfig:
    """Hyperparameters for Real-Time Chunking (supports both training-time 'ttac' and training-free 'pgdm'/'replacement')."""

    guidance_mode: GuidanceMode = "pgdm"
    schedule: WeightSchedule = "exp"
    max_guidance_weight: float = 5.0
    grad_clip_norm: float | None = None
    pin_committed_final: bool = True
    sigma_eps: float = 1e-4

    def __post_init__(self) -> None:
        if self.guidance_mode not in ("ttac", "pgdm", "replacement"):
            raise ValueError(
                f"Unsupported guidance_mode={self.guidance_mode!r}; expected 'ttac', 'pgdm', or 'replacement'."
            )
        if self.schedule not in ("exp", "linear", "cosine", "hard"):
            raise ValueError(
                f"Unsupported schedule={self.schedule!r}; expected 'exp', 'linear', 'cosine', or 'hard'."
            )
        if self.max_guidance_weight <= 0.0 or not math.isfinite(self.max_guidance_weight):
            raise ValueError(f"max_guidance_weight must be positive and finite, got {self.max_guidance_weight}")
        if self.grad_clip_norm is not None and self.grad_clip_norm <= 0.0:
            raise ValueError(f"grad_clip_norm must be positive when set, got {self.grad_clip_norm}")
        if self.sigma_eps <= 0.0:
            raise ValueError(f"sigma_eps must be positive, got {self.sigma_eps}")


def compute_rtc_prefix_weights(
    horizon: int,
    delay_steps: int,
    overlap_steps: int,
    *,
    schedule: WeightSchedule = "exp",
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build temporal RTC guidance weights ``w`` of shape ``[horizon]`` in ``[0, 1]``.

    Args:
        horizon: Total action chunk length ``H`` (for example, 32).
        delay_steps: Committed execution steps ``d`` elapsed while inference runs (``w[:d] = 1``).
        overlap_steps: Remaining unexecuted prefix length ``L = H - s`` from the previous chunk
            starting at the new observation timestamp (``0 <= d <= L <= H``).
        schedule: Decay profile across ``d <= i < L``:
            - ``"exp"``: Black et al. (2025) exponential ramp ``c_i * (exp(c_i) - 1) / (e - 1)``
              where ``c_i = (L - i) / (L - d + 1)``.
            - ``"linear"``: ``c_i = (L - i) / (L - d + 1)``.
            - ``"cosine"``: ``0.5 * (1 + cos(pi * (i - d + 1) / (L - d + 1)))``.
            - ``"hard"``: ``1`` for ``i < d`` and ``0`` for ``i >= d``.
    """
    if horizon <= 0:
        raise ValueError(f"horizon must be positive, got {horizon}")
    if not (0 <= overlap_steps <= horizon):
        raise ValueError(f"overlap_steps must satisfy 0 <= overlap_steps <= {horizon}, got {overlap_steps}")
    if not (0 <= delay_steps <= overlap_steps):
        raise ValueError(
            f"delay_steps must satisfy 0 <= delay_steps <= overlap_steps ({overlap_steps}), got {delay_steps}"
        )
    if schedule not in ("exp", "linear", "cosine", "hard"):
        raise ValueError(f"Unsupported schedule={schedule!r}")

    weights = torch.zeros((horizon,), device=device, dtype=torch.float64)
    if delay_steps > 0:
        weights[:delay_steps] = 1.0

    transition = overlap_steps - delay_steps
    if transition > 0 and schedule != "hard":
        idx = torch.arange(delay_steps, overlap_steps, device=device, dtype=torch.float64)
        denom = float(transition + 1)
        c = (float(overlap_steps) - idx) / denom
        if schedule == "exp":
            weights[delay_steps:overlap_steps] = c * torch.expm1(c) / math.expm1(1.0)
        elif schedule == "linear":
            weights[delay_steps:overlap_steps] = c
        elif schedule == "cosine":
            progress = (idx - float(delay_steps) + 1.0) / denom
            weights[delay_steps:overlap_steps] = 0.5 * (1.0 + torch.cos(math.pi * progress))

    return weights.to(dtype=dtype)


class ActionFrameAdapter(Protocol):
    """Protocol bridging raw robot command targets and normalized model action chunks."""

    horizon: int
    model_action_dim: int
    active_dim: int
    raw_action_dim: int

    def decode_to_absolute(
        self,
        normalized_action: torch.Tensor,
        anchor_state: np.ndarray | torch.Tensor | None = None,
    ) -> np.ndarray:
        """Decode model output ``[T, model_action_dim]`` into physical robot targets ``[T, raw_action_dim]``."""

    def reanchor_prefix_to_normalized(
        self,
        remaining_abs_actions: np.ndarray | torch.Tensor,
        new_anchor_state: np.ndarray | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, int]:
        """Re-encode remaining physical targets ``[L, raw_action_dim]`` relative to ``new_anchor_state``.

        Returns ``(prefix_target, overlap_steps)`` where ``prefix_target`` has shape
        ``[1, horizon, model_action_dim]`` normalized with stepwise alignment at ``0..L-1``.
        """


def _pad_remaining_rows(
    remaining: torch.Tensor,
    horizon: int,
    expected_dim: int,
) -> tuple[torch.Tensor, int]:
    if remaining.ndim != 2 or remaining.shape[1] != expected_dim:
        raise ValueError(
            f"Expected remaining_abs_actions with shape [L, {expected_dim}], got {tuple(remaining.shape)}"
        )
    overlap = min(int(remaining.shape[0]), int(horizon))
    if overlap == 0:
        return torch.zeros((1, horizon, expected_dim), dtype=torch.float32), 0
    clipped = remaining[:overlap].to(dtype=torch.float32, device="cpu")
    if overlap < horizon:
        # Repeat the last valid row so unit-quaternion constraints remain valid across all H rows
        # before stepwise normalizers ([H, D]) are applied.
        tail = clipped[-1:].expand(horizon - overlap, expected_dim)
        padded = torch.cat((clipped, tail), dim=0)
    else:
        padded = clipped
    return padded.unsqueeze(0), overlap


def _pad_active_to_model_dim(normalized_active: torch.Tensor, model_action_dim: int) -> torch.Tensor:
    active_dim = int(normalized_active.shape[-1])
    if active_dim > model_action_dim:
        raise ValueError(f"active_dim ({active_dim}) exceeds model_action_dim ({model_action_dim})")
    if active_dim == model_action_dim:
        return normalized_active
    pad = torch.zeros(
        (*normalized_active.shape[:-1], model_action_dim - active_dim),
        dtype=normalized_active.dtype,
        device=normalized_active.device,
    )
    return torch.cat((normalized_active, pad), dim=-1)


class RelativeCanonicalEEF16Adapter:
    """Frame adapter for dual-arm relative canonical EEF16 policies (Franka FR3 and RoboTwin C2R).

    Raw robot commands have 16 dims (per arm ``xyz + quaternion + gripper`` in the transform's
    configured ``quaternion_order``). Model chunks have ``active_dim = 20`` relative canonical
    dims padded to ``model_action_dim`` (26).
    """

    def __init__(
        self,
        transform: Any,
        action_normalizer: Any,
        *,
        horizon: int = 32,
        model_action_dim: int = 26,
    ) -> None:
        self.transform = transform
        self.action_normalizer = action_normalizer
        self.horizon = int(horizon)
        self.model_action_dim = int(model_action_dim)
        self.active_dim = 20
        self.raw_action_dim = 16

    def decode_to_absolute(
        self,
        normalized_action: torch.Tensor,
        anchor_state: np.ndarray | torch.Tensor | None = None,
    ) -> np.ndarray:
        if anchor_state is None:
            raise ValueError("RelativeCanonicalEEF16Adapter requires anchor_state (16D EEF observation).")
        act = normalized_action.unsqueeze(0) if normalized_action.ndim == 2 else normalized_action
        denorm = self.action_normalizer.backward(act[..., : self.active_dim].to(dtype=torch.float32, device="cpu"))
        ref = torch.as_tensor(anchor_state, dtype=torch.float32, device="cpu").reshape(-1)
        decoded = self.transform.decode(denorm, ref)
        return decoded[0].double().cpu().numpy()

    def reanchor_prefix_to_normalized(
        self,
        remaining_abs_actions: np.ndarray | torch.Tensor,
        new_anchor_state: np.ndarray | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, int]:
        if new_anchor_state is None:
            raise ValueError("RelativeCanonicalEEF16Adapter requires new_anchor_state (16D EEF observation).")
        rem = torch.as_tensor(remaining_abs_actions, dtype=torch.float32, device="cpu")
        if rem.shape[0] == 0:
            return torch.zeros((1, self.horizon, self.model_action_dim), dtype=torch.float32), 0
        padded_abs, overlap = _pad_remaining_rows(rem, self.horizon, self.raw_action_dim)
        ref = torch.as_tensor(new_anchor_state, dtype=torch.float32, device="cpu").reshape(1, 1, self.raw_action_dim)
        rel20 = self.transform.encode_action(padded_abs, ref).to(dtype=torch.float32, device="cpu")
        norm20 = self.action_normalizer.forward(rel20)
        return _pad_active_to_model_dim(norm20, self.model_action_dim), overlap


class RelativeJointAdapter:
    """Frame adapter for chunk-start-relative joint policies (ARX5 Joint14, RoboCasa-GR1 Joint29)."""

    def __init__(
        self,
        transform: Any,
        action_normalizer: Any,
        *,
        active_dim: int = 14,
        horizon: int = 32,
        model_action_dim: int = 26,
        action_key: str = "default",
    ) -> None:
        self.transform = transform
        self.action_normalizer = action_normalizer
        self.horizon = int(horizon)
        self.model_action_dim = int(model_action_dim)
        self.active_dim = int(active_dim)
        self.raw_action_dim = int(active_dim)
        self.action_key = str(action_key)

    def decode_to_absolute(
        self,
        normalized_action: torch.Tensor,
        anchor_state: np.ndarray | torch.Tensor | None = None,
    ) -> np.ndarray:
        if anchor_state is None:
            raise ValueError("RelativeJointAdapter requires anchor_state.")
        act = normalized_action.unsqueeze(0) if normalized_action.ndim == 2 else normalized_action
        denorm = self.action_normalizer.backward(act[..., : self.active_dim].to(dtype=torch.float32, device="cpu"))
        ref = torch.as_tensor(anchor_state, dtype=torch.float32, device="cpu").reshape(-1)
        decoded = self.transform.decode(denorm, ref)
        return decoded[0].double().cpu().numpy()

    def reanchor_prefix_to_normalized(
        self,
        remaining_abs_actions: np.ndarray | torch.Tensor,
        new_anchor_state: np.ndarray | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, int]:
        if new_anchor_state is None:
            raise ValueError("RelativeJointAdapter requires new_anchor_state.")
        rem = torch.as_tensor(remaining_abs_actions, dtype=torch.float32, device="cpu")
        if rem.shape[0] == 0:
            return torch.zeros((1, self.horizon, self.model_action_dim), dtype=torch.float32), 0
        padded_abs, overlap = _pad_remaining_rows(rem, self.horizon, self.raw_action_dim)
        ref = torch.as_tensor(new_anchor_state, dtype=torch.float32, device="cpu").reshape(1, 1, self.raw_action_dim)
        batch = {
            "action": {self.action_key: padded_abs},
            "state": {self.action_key: ref},
        }
        rel = self.transform.forward(batch)["action"][self.action_key].to(dtype=torch.float32, device="cpu")
        norm = self.action_normalizer.forward(rel)
        return _pad_active_to_model_dim(norm, self.model_action_dim), overlap


class AbsoluteActionAdapter:
    """Frame adapter for absolute or state-independent action interfaces (no anchor state needed)."""

    def __init__(
        self,
        action_normalizer: Any,
        *,
        active_dim: int,
        horizon: int = 32,
        model_action_dim: int = 26,
        transform: Any | None = None,
        raw_action_dim: int | None = None,
    ) -> None:
        self.action_normalizer = action_normalizer
        self.horizon = int(horizon)
        self.model_action_dim = int(model_action_dim)
        self.active_dim = int(active_dim)
        self.transform = transform
        self.raw_action_dim = int(raw_action_dim if raw_action_dim is not None else active_dim)

    def decode_to_absolute(
        self,
        normalized_action: torch.Tensor,
        anchor_state: np.ndarray | torch.Tensor | None = None,
    ) -> np.ndarray:
        del anchor_state
        act = normalized_action.unsqueeze(0) if normalized_action.ndim == 2 else normalized_action
        denorm = self.action_normalizer.backward(act[..., : self.active_dim].to(dtype=torch.float32, device="cpu"))
        if self.transform is not None:
            decoded = self.transform.decode(denorm)
        else:
            decoded = denorm
        return decoded[0].double().cpu().numpy()

    def reanchor_prefix_to_normalized(
        self,
        remaining_abs_actions: np.ndarray | torch.Tensor,
        new_anchor_state: np.ndarray | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, int]:
        del new_anchor_state
        rem = torch.as_tensor(remaining_abs_actions, dtype=torch.float32, device="cpu")
        if rem.shape[0] == 0:
            return torch.zeros((1, self.horizon, self.model_action_dim), dtype=torch.float32), 0
        padded_abs, overlap = _pad_remaining_rows(rem, self.horizon, self.raw_action_dim)
        if self.transform is not None:
            encoded = self.transform.encode(padded_abs).to(dtype=torch.float32, device="cpu")
        else:
            encoded = padded_abs
        norm = self.action_normalizer.forward(encoded)
        return _pad_active_to_model_dim(norm, self.model_action_dim), overlap


def resolve_model_action_dims(model: Any, fallback_action_dim: int = 26) -> tuple[int, int]:
    """Return ``(model_action_dim, active_dim)`` from ``model.action_interface`` or ``action_expert``."""
    interface = getattr(model, "action_interface", None)
    expert = getattr(model, "action_expert", None)
    expert_dim = int(getattr(expert, "action_dim", fallback_action_dim))
    if isinstance(interface, dict):
        model_dim = int(interface.get("action_dim", expert_dim))
        active_dim = int(interface.get("active_dim", model_dim))
        return model_dim, active_dim
    return expert_dim, expert_dim


def build_frame_adapter_from_processor(
    processor: Any,
    *,
    model: Any | None = None,
    horizon: int = 32,
    model_action_dim: int | None = None,
    active_dim: int | None = None,
) -> ActionFrameAdapter:
    """Inspect a configured ``VR4WAMProcessor`` and construct its RTC adapter."""
    action_meta = processor.shape_meta["action"]
    if len(action_meta) != 1:
        raise ValueError(f"Expected a single merged action key in processor.shape_meta['action'], got {action_meta}")
    action_key = str(action_meta[0]["key"])
    action_normalizer = processor.normalizer.normalizers["action"][action_key]

    inferred_model_dim, inferred_active_dim = (
        resolve_model_action_dims(model)
        if model is not None
        else (int(getattr(processor, "action_output_dim", 26) or 26), None)
    )
    resolved_model_dim = int(model_action_dim if model_action_dim is not None else inferred_model_dim)
    stats_dim = int(action_normalizer.scale.shape[-1])
    resolved_active_dim = int(
        active_dim
        if active_dim is not None
        else (inferred_active_dim if inferred_active_dim is not None else stats_dim)
    )

    transforms = list(getattr(processor, "action_state_transforms", None) or [])
    if len(transforms) == 0:
        return AbsoluteActionAdapter(
            action_normalizer,
            active_dim=resolved_active_dim,
            horizon=horizon,
            model_action_dim=resolved_model_dim,
        )
    if len(transforms) == 1:
        transform = transforms[0]
        t_name = type(transform).__name__
        if t_name == "EEF16ToRelativeCanonical":
            return RelativeCanonicalEEF16Adapter(
                transform,
                action_normalizer,
                horizon=horizon,
                model_action_dim=resolved_model_dim,
            )
        if t_name in ("RelativeJointKeepGripperTransform", "RelativeJoint29KeepHandsTransform"):
            return RelativeJointAdapter(
                transform,
                action_normalizer,
                active_dim=resolved_active_dim,
                horizon=horizon,
                model_action_dim=resolved_model_dim,
                action_key=action_key,
            )
        if t_name == "EEF16To20":
            return AbsoluteActionAdapter(
                action_normalizer,
                active_dim=20,
                horizon=horizon,
                model_action_dim=resolved_model_dim,
                transform=transform,
                raw_action_dim=16,
            )
    raise ValueError(
        f"Unsupported processor.action_state_transforms for automatic RTC adapter: "
        f"{[type(t).__name__ for t in transforms]}"
    )


def _extract_action_and_timestep(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Extract ``(latents_action, timestep_action, passed_positionally)`` across all WAM variants."""
    if len(args) >= 2:
        return args[0], args[1], True
    if len(args) == 1:
        return args[0], kwargs["timestep_action"], True
    return kwargs["latents_action"], kwargs["timestep_action"], False


def _replace_action_arg(
    new_action: torch.Tensor,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    passed_positionally: bool,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    if passed_positionally:
        return (new_action, *args[1:]), kwargs
    updated = dict(kwargs)
    updated["latents_action"] = new_action
    return args, updated


def _unwrap_bound_predict(bound_callable: Any) -> Any:
    """Strip ``@torch.no_grad()`` from a bound method without touching the underlying class."""
    func = getattr(bound_callable, "__func__", None)
    instance = getattr(bound_callable, "__self__", None)
    if func is not None and instance is not None:
        raw_func = inspect.unwrap(func)
        return lambda *args, **kwargs: raw_func(instance, *args, **kwargs)
    raw_callable = inspect.unwrap(bound_callable)
    return raw_callable


def compute_rtc_guided_velocity(
    predict_fn: Any,
    latents_action: torch.Tensor,
    timestep_action: torch.Tensor,
    *,
    num_train_timesteps: float,
    prefix_target: torch.Tensor,
    weight_mask: torch.Tensor,
    rtc_config: RTCConfig,
    forward_args: tuple[Any, ...] = (),
    forward_kwargs: dict[str, Any] | None = None,
    passed_positionally: bool = False,
) -> torch.Tensor:
    """Compute one RTC-guided flow-matching velocity ``v_guided`` at noise level ``sigma = t / N``.

    Under ``WanContinuousFlowMatchScheduler``:
        ``x_sigma = (1 - sigma) * x_0 + sigma * eps``,
        ``v(x_sigma, t) = eps - x_0``,
        ``x_0_hat(x_sigma, t) = x_sigma - sigma * v(x_sigma, t)``,
        ``x_next = x_sigma + delta_sigma * v_guided``  with ``delta_sigma < 0``.

    In ``"pgdm"`` mode (Black et al., 2025, Algorithm 1 translated to ``sigma = 1 - tau``):
        ``g = (d x_0_hat / d x_sigma)^T [ W * (y - x_0_hat) ]``,
        ``c_sigma = min(max_guidance_weight, ((1 - sigma)^2 + sigma^2) / (sigma * (1 - sigma) + eps))``,
        ``v_guided = v - c_sigma * g``.
    """
    forward_kwargs = {} if forward_kwargs is None else forward_kwargs
    orig_dtype = latents_action.dtype
    device = latents_action.device

    sigma = (timestep_action.to(device=device, dtype=torch.float32) / float(num_train_timesteps)).clamp(
        min=rtc_config.sigma_eps, max=1.0
    )
    sigma_view = sigma.reshape(-1, *([1] * (latents_action.ndim - 1)))

    target_f32 = prefix_target.to(device=device, dtype=torch.float32)
    weights_f32 = weight_mask.to(device=device, dtype=torch.float32)

    if rtc_config.guidance_mode == "replacement":
        with torch.no_grad():
            call_args, call_kwargs = _replace_action_arg(
                latents_action, forward_args, forward_kwargs, passed_positionally
            )
            v_raw = predict_fn(*call_args, **call_kwargs)
            v_f32 = v_raw.to(dtype=torch.float32)
            x_f32 = latents_action.to(dtype=torch.float32)
            x0_hat = x_f32 - sigma_view * v_f32
            v_guided = v_f32 - (weights_f32 * (target_f32 - x0_hat)) / sigma_view
            return v_guided.to(dtype=orig_dtype)

    with torch.enable_grad():
        x_leaf = latents_action.detach().requires_grad_(True)
        call_args, call_kwargs = _replace_action_arg(
            x_leaf, forward_args, forward_kwargs, passed_positionally
        )
        v_raw = predict_fn(*call_args, **call_kwargs)
        v_f32 = v_raw.to(dtype=torch.float32)
        x0_hat = x_leaf.to(dtype=torch.float32) - sigma_view * v_f32
        weighted_residual = (weights_f32 * (target_f32 - x0_hat)).detach()
        vjp_loss = (x0_hat * weighted_residual).sum()
        grad_x = torch.autograd.grad(vjp_loss, x_leaf, retain_graph=False, create_graph=False)[0]

    g_f32 = grad_x.detach().to(dtype=torch.float32)
    if rtc_config.grad_clip_norm is not None:
        flat_norm = torch.linalg.vector_norm(g_f32.reshape(g_f32.shape[0], -1), dim=-1, keepdim=True)
        clip_scale = (rtc_config.grad_clip_norm / flat_norm.clamp_min(1e-8)).clamp(max=1.0)
        g_f32 = g_f32 * clip_scale.reshape(-1, *([1] * (g_f32.ndim - 1)))

    one_minus_sigma = (1.0 - sigma_view).clamp_min(0.0)
    raw_coeff = (one_minus_sigma.square() + sigma_view.square()) / (
        sigma_view * one_minus_sigma + rtc_config.sigma_eps
    )
    coeff = raw_coeff.clamp(max=float(rtc_config.max_guidance_weight))
    v_guided = v_f32.detach() - coeff * g_f32
    return v_guided.to(dtype=orig_dtype)


def infer_action_rtc(
    model: Any,
    *,
    prefix_target: torch.Tensor | None = None,
    prefix_weights: torch.Tensor | None = None,
    delay_steps: int = 0,
    active_dim: int | None = None,
    rtc_config: RTCConfig | None = None,
    **infer_kwargs: Any,
) -> dict[str, Any]:
    """Run ``model.infer_action(**infer_kwargs)`` with training-free Real-Time Chunking guidance.

    When ``prefix_target`` or ``prefix_weights`` is ``None`` (or all weights are zero, such as on
    the cold-start chunk), calls ``model.infer_action(**infer_kwargs)`` directly with zero overhead
    and bit-identical output.
    """
    cfg = RTCConfig() if rtc_config is None else rtc_config
    if cfg.guidance_mode == "ttac":
        if prefix_target is None or delay_steps <= 0:
            return model.infer_action(**infer_kwargs)
        from vr4wam.research.ttac_rtc import infer_action_ttac

        return infer_action_ttac(
            model,
            prefix_target=prefix_target,
            delay_steps=delay_steps,
            active_dim=active_dim,
            **infer_kwargs,
        )

    if prefix_target is None or prefix_weights is None:
        return model.infer_action(**infer_kwargs)

    weights_1d = torch.as_tensor(prefix_weights, dtype=torch.float32)
    if weights_1d.ndim != 1:
        raise ValueError(f"prefix_weights must be 1D [horizon], got shape {tuple(weights_1d.shape)}")
    if float(weights_1d.max().item()) <= 0.0:
        return model.infer_action(**infer_kwargs)

    target = torch.as_tensor(prefix_target, dtype=torch.float32)
    if target.ndim == 2:
        target = target.unsqueeze(0)
    if target.ndim != 3 or target.shape[0] != 1:
        raise ValueError(f"prefix_target must have shape [H, D] or [1, H, D], got {tuple(target.shape)}")
    horizon, action_dim = int(target.shape[1]), int(target.shape[2])
    if int(weights_1d.shape[0]) != horizon:
        raise ValueError(
            f"prefix_weights length ({weights_1d.shape[0]}) must match prefix_target horizon ({horizon})"
        )

    _, resolved_active_dim = resolve_model_action_dims(model, fallback_action_dim=action_dim)
    if active_dim is not None:
        resolved_active_dim = int(active_dim)
    if not (0 < resolved_active_dim <= action_dim):
        raise ValueError(f"active_dim must be in (0, {action_dim}], got {resolved_active_dim}")
    if not (0 <= delay_steps <= horizon):
        raise ValueError(f"delay_steps must be in [0, {horizon}], got {delay_steps}")

    # Zero out padded/inactive dimensions so guidance never perturbs unused head slots.
    dim_mask = torch.zeros((1, 1, action_dim), dtype=torch.float32)
    dim_mask[:, :, :resolved_active_dim] = 1.0
    weight_mask = weights_1d.reshape(1, horizon, 1) * dim_mask

    scheduler = getattr(model, "infer_action_scheduler", None) or getattr(model, "action_scheduler", None)
    num_train_timesteps = float(getattr(scheduler, "num_train_timesteps", 1000))

    had_instance_override = "_predict_action_noise_with_cache" in getattr(model, "__dict__", {})
    orig_bound = model._predict_action_noise_with_cache
    unwrapped_predict = _unwrap_bound_predict(orig_bound)

    def _guided_predict_action_noise_with_cache(*args: Any, **kwargs: Any) -> torch.Tensor:
        latents_action, timestep_action, positional = _extract_action_and_timestep(args, kwargs)
        return compute_rtc_guided_velocity(
            unwrapped_predict,
            latents_action,
            timestep_action,
            num_train_timesteps=num_train_timesteps,
            prefix_target=target,
            weight_mask=weight_mask,
            rtc_config=cfg,
            forward_args=args,
            forward_kwargs=kwargs,
            passed_positionally=positional,
        )

    model._predict_action_noise_with_cache = _guided_predict_action_noise_with_cache
    try:
        result = model.infer_action(**infer_kwargs)
    finally:
        if had_instance_override:
            model._predict_action_noise_with_cache = orig_bound
        else:
            model.__dict__.pop("_predict_action_noise_with_cache", None)

    if cfg.pin_committed_final and delay_steps > 0 and "action" in result:
        out_action = result["action"].clone()
        pinned = target[0, :delay_steps, :resolved_active_dim].to(
            device=out_action.device, dtype=out_action.dtype
        )
        if out_action.ndim == 2:
            out_action[:delay_steps, :resolved_active_dim] = pinned
        elif out_action.ndim == 3:
            out_action[:, :delay_steps, :resolved_active_dim] = pinned.unsqueeze(0)
        result = dict(result)
        result["action"] = out_action

    return result
