# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Frozen contracts for the single-space S-VAE interface."""

from __future__ import annotations

from typing import Any

import torch
from torch.nn import functional as F

# Keep the original profile imports available to existing scripts and tests.
from vr4wam.research.single_space_profiles import (
    SINGLE_SPACE_PROFILES as SINGLE_SPACE_PROFILES,
)
from vr4wam.research.single_space_profiles import (
    SingleSpaceProfile,
    validate_profile_teacher_config,
)
from vr4wam.research.single_space_profiles import (
    get_single_space_profile as get_single_space_profile,
)


def build_profile_teacher(
    profile: SingleSpaceProfile,
    *,
    device: torch.device | str,
):
    """Instantiate one frozen VFM teacher without loading Wan or the policy."""
    if profile.teacher_name is None:
        raise ValueError(f"Profile {profile.name!r} uses Wan VAE, not a VFM teacher.")
    from vr4wam.research.injection import teachers as _teachers  # noqa: F401
    from vr4wam.research.injection.registry import get_teacher

    config = dict(profile.teacher_config)
    validate_profile_teacher_config(
        profile,
        teacher_name=profile.teacher_name,
        teacher_config=config,
    )
    config["device"] = device
    teacher = get_teacher(profile.teacher_name)(**config)
    teacher.eval().requires_grad_(False)
    return teacher


def _stack_wan_latents(encoded: Any) -> torch.Tensor:
    if isinstance(encoded, list):
        if not encoded or not all(isinstance(value, torch.Tensor) for value in encoded):
            raise TypeError("Wan VAE returned an invalid latent list.")
        encoded = torch.stack(encoded, dim=0)
    if not isinstance(encoded, torch.Tensor) or encoded.ndim != 5:
        raise ValueError(
            "Wan VAE must return [B,C,F,H,W], got "
            f"{type(encoded).__name__}/"
            f"{None if not isinstance(encoded, torch.Tensor) else tuple(encoded.shape)}."
        )
    return encoded


def _frozen_module_compute_dtype(module: torch.nn.Module) -> torch.dtype:
    """Return the floating-point dtype that a frozen encoder expects."""
    for value in module.parameters():
        if value.is_floating_point():
            return value.dtype
    for value in module.buffers():
        if value.is_floating_point():
            return value.dtype
    raise RuntimeError(f"Frozen {type(module).__name__} has no floating-point state.")


def _replace_current_slot(
    profile: SingleSpaceProfile,
    targets: torch.Tensor,
    current: torch.Tensor,
) -> torch.Tensor:
    """Use the action-facing current encoder as the canonical first state slot."""
    tokens_per_slot = (
        profile.native_grid[0] * profile.native_grid[1] * profile.num_views
    )
    expected_targets = (int(targets.shape[0]), 3 * tokens_per_slot, profile.input_dim)
    expected_current = (int(targets.shape[0]), tokens_per_slot, profile.input_dim)
    if tuple(targets.shape) != expected_targets:
        raise ValueError(
            f"Profile {profile.name!r} target shape {tuple(targets.shape)} != "
            f"{expected_targets}."
        )
    if tuple(current.shape) != expected_current:
        raise ValueError(
            f"Profile {profile.name!r} current shape {tuple(current.shape)} != "
            f"{expected_current}."
        )
    current = current.to(device=targets.device, dtype=targets.dtype)
    return torch.cat([current, targets[:, tokens_per_slot:]], dim=1).contiguous()


@torch.no_grad()
def encode_profile_targets(
    profile: SingleSpaceProfile,
    sample: dict[str, Any],
    *,
    teacher=None,
    vae=None,
    device: torch.device | str,
) -> torch.Tensor:
    """Return three native-grid state slots as flattened camera-canvas tokens."""
    video = sample.get("video")
    if not isinstance(video, torch.Tensor) or video.ndim != 5:
        raise ValueError(
            "Single-space targets require sample['video'] [B,3,T,H,W], got "
            f"{None if not isinstance(video, torch.Tensor) else tuple(video.shape)}."
        )
    batch_size = int(video.shape[0])
    grid_size = profile.native_canvas_grid(3)
    if profile.teacher_name is None:
        if vae is None:
            raise RuntimeError("Wan VAE profile requires a loaded VAE.")
        vae_dtype = _frozen_module_compute_dtype(vae)
        encoded = _stack_wan_latents(
            vae.encode(video.to(device=device, dtype=vae_dtype), device=device)
        )
        expected = (batch_size, profile.input_dim, *grid_size)
        if tuple(encoded.shape) != expected:
            raise ValueError(
                f"Wan VAE target shape {tuple(encoded.shape)} != {expected}."
            )
        targets = (
            encoded.permute(0, 2, 3, 4, 1)
            .reshape(batch_size, -1, profile.input_dim)
            .contiguous()
        )
    else:
        if teacher is None:
            raise RuntimeError(f"Profile {profile.name!r} requires its frozen teacher.")
        declared = tuple(int(value) for value in teacher.native_canvas_grid_size(3))
        if declared != grid_size:
            raise ValueError(
                f"Teacher native grid {declared} disagrees with profile {grid_size}."
            )
        targets = teacher.encode(
            sample,
            {"grid_size": grid_size, "batch_size": batch_size},
        )

    if profile.name == "agibot_fourrc_4l_global" and profile.teacher_name == "fourrc_native_views":
        # This teacher encodes each slot independently, including the same four
        # frame-zero repeats and clip batch used by the online current path.
        expected = (batch_size, 3 * grid_size[1] * grid_size[2], profile.input_dim)
        if tuple(targets.shape) != expected:
            raise ValueError(f"Profile {profile.name!r} target shape {tuple(targets.shape)} != {expected}.")
        return targets

    # Full-window and current-only teacher calls can use different GPU kernels
    # because their effective crop batches differ. Construct s0 through the exact
    # online policy path instead of relying on numerical equality between those
    # two otherwise equivalent calls.
    current = encode_profile_current(
        profile,
        video[:, :, 0],
        teacher=teacher,
        vae=vae,
        device=device,
    )
    return _replace_current_slot(profile, targets, current)


@torch.no_grad()
def encode_profile_current(
    profile: SingleSpaceProfile,
    input_image: torch.Tensor,
    *,
    teacher=None,
    vae=None,
    device: torch.device | str,
) -> torch.Tensor:
    """Return one online current-state slot under the profile's exact contract."""
    if input_image.ndim != 4 or int(input_image.shape[1]) != 3:
        raise ValueError(
            "Current single-space image must be [B,3,H,W], got "
            f"{tuple(input_image.shape)}."
        )
    batch_size = int(input_image.shape[0])
    grid_size = profile.native_canvas_grid(1)
    if profile.teacher_name is None:
        if vae is None:
            raise RuntimeError("Wan VAE profile requires a loaded VAE.")
        vae_dtype = _frozen_module_compute_dtype(vae)
        encoded = _stack_wan_latents(
            vae.encode(
                input_image.unsqueeze(2).to(device=device, dtype=vae_dtype),
                device=device,
            )
        )
        expected = (batch_size, profile.input_dim, *grid_size)
        if tuple(encoded.shape) != expected:
            raise ValueError(
                f"Wan VAE current shape {tuple(encoded.shape)} != {expected}."
            )
        return (
            encoded.permute(0, 2, 3, 4, 1)
            .reshape(batch_size, -1, profile.input_dim)
            .contiguous()
        )

    if teacher is None:
        raise RuntimeError(f"Profile {profile.name!r} requires its frozen teacher.")
    encode_current = getattr(teacher, "encode_current_state", None)
    if not callable(encode_current):
        raise TypeError(
            f"Teacher {type(teacher).__name__} lacks encode_current_state()."
        )
    return encode_current(
        input_image,
        {"grid_size": grid_size, "batch_size": batch_size},
    )


def canvas_tokens_to_view_rows(
    tokens: torch.Tensor,
    *,
    profile: SingleSpaceProfile,
    num_slots: int,
) -> torch.Tensor:
    """Split ``[B,F,H,2W,D]`` into independent ``[B*F*2,H*W,D]`` rows."""
    if tokens.ndim != 3 or int(tokens.shape[-1]) != profile.input_dim:
        raise ValueError(
            f"Profile tokens must be [B,N,{profile.input_dim}], got "
            f"{tuple(tokens.shape)}."
        )
    height, width = profile.native_grid
    batch_size = int(tokens.shape[0])
    expected_tokens = int(num_slots) * height * profile.num_views * width
    if int(tokens.shape[1]) != expected_tokens:
        raise ValueError(f"Profile token count {tokens.shape[1]} != {expected_tokens}.")
    canvas = tokens.reshape(
        batch_size,
        int(num_slots),
        height,
        profile.num_views,
        width,
        profile.input_dim,
    )
    views = canvas.permute(0, 1, 3, 2, 4, 5)
    return views.reshape(
        batch_size * int(num_slots) * profile.num_views,
        height * width,
        profile.input_dim,
    ).contiguous()


def resample_canvas_tokens_per_view(
    tokens: torch.Tensor,
    *,
    profile: SingleSpaceProfile,
    num_slots: int,
    target_height: int,
    target_width: int,
) -> torch.Tensor:
    """Average-pool a camera canvas without mixing views or temporal slots."""

    if tokens.ndim != 3:
        raise ValueError(f"Canvas tokens must be [B,N,D], got {tuple(tokens.shape)}.")
    batch_size, token_count, channels = (int(value) for value in tokens.shape)
    source_height, source_width = profile.native_grid
    expected = int(num_slots) * source_height * profile.num_views * source_width
    if token_count != expected:
        raise ValueError(f"Canvas token count {token_count} != {expected}.")
    if min(int(target_height), int(target_width)) <= 0:
        raise ValueError("Target spatial dimensions must be positive.")
    views = (
        tokens.reshape(
            batch_size,
            int(num_slots),
            source_height,
            profile.num_views,
            source_width,
            channels,
        )
        .permute(0, 1, 3, 5, 2, 4)
        .reshape(-1, channels, source_height, source_width)
    )
    if (source_height, source_width) != (int(target_height), int(target_width)):
        dtype = views.dtype
        views = F.adaptive_avg_pool2d(
            views.float(),
            output_size=(int(target_height), int(target_width)),
        ).to(dtype=dtype)
    return (
        views.reshape(
            batch_size,
            int(num_slots),
            profile.num_views,
            channels,
            int(target_height),
            int(target_width),
        )
        .permute(0, 1, 4, 2, 5, 3)
        .reshape(
            batch_size,
            int(num_slots) * int(target_height) * profile.num_views * int(target_width),
            channels,
        )
        .contiguous()
    )


def project_pca_to_policy_canvas(
    projection,
    tokens: torch.Tensor,
    *,
    profile: SingleSpaceProfile,
    target_grid: tuple[int, int, int],
) -> torch.Tensor:
    """Preserve legacy PCA; new camera profiles calibrate on the final grid."""
    frames, height, width = target_grid
    if profile.policy_camera_layout == "robotwin":
        from .camera_state_layout import pool_native_robotwin_canvas

        projected = projection(tokens.float(), calibrate=False)
        pooled = pool_native_robotwin_canvas(
            projected, source_grid=profile.native_canvas_grid(frames),
            target_grid=target_grid,
        )
        return projection.calibrate_output(pooled)
    return resample_canvas_tokens_per_view(
        projection(tokens.float()), profile=profile, num_slots=frames,
        target_height=height, target_width=width // profile.num_views,
    )
