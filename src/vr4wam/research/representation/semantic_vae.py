# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Transformer VAE for compacting dense semantic feature grids.

This module follows the S-VAE adapter used by Semantic-WM: transformer blocks
operate at the teacher width, a diagonal Gaussian maps each patch token to a
compact latent, and a symmetric transformer decoder reconstructs the teacher
feature grid. It is not imported by the baseline model path.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.vit_mae.configuration_vit_mae import ViTMAEConfig
from transformers.models.vit_mae.modeling_vit_mae import ViTMAELayer


@dataclass(frozen=True)
class SemanticVAEOutput:
    """Outputs required by reconstruction and KL objectives."""

    latents: torch.Tensor
    mean: torch.Tensor
    logvar: torch.Tensor
    reconstruction: torch.Tensor


@dataclass(frozen=True)
class SemanticVAEEncoding:
    """Posterior statistics for an endpoint that is not reconstructed."""

    mean: torch.Tensor
    logvar: torch.Tensor


class SemanticFeatureVAE(nn.Module):
    """Compress ``[B,N,D]`` teacher tokens to ``[B,N,d]`` and reconstruct them."""

    def __init__(
        self,
        *,
        input_dim: int,
        latent_dim: int,
        model_dim: int | None = None,
        num_layers: int = 3,
        num_heads: int = 12,
        intermediate_size: int = 3072,
        logvar_min: float = -30.0,
        logvar_max: float = 20.0,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.latent_dim = int(latent_dim)
        self.model_dim = self.input_dim if model_dim is None else int(model_dim)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.intermediate_size = int(intermediate_size)
        self.logvar_min = float(logvar_min)
        self.logvar_max = float(logvar_max)
        if min(
            self.input_dim,
            self.latent_dim,
            self.model_dim,
            self.num_layers,
            self.num_heads,
            self.intermediate_size,
        ) <= 0:
            raise ValueError("S-VAE dimensions, layers, and heads must be positive.")
        if self.model_dim % self.num_heads:
            raise ValueError(
                f"model_dim={self.model_dim} must be divisible by heads={self.num_heads}."
            )
        if self.latent_dim > self.input_dim:
            raise ValueError("S-VAE latent_dim must not exceed input_dim.")
        if not self.logvar_min < self.logvar_max:
            raise ValueError("S-VAE log-variance bounds are invalid.")

        block_config = ViTMAEConfig(
            hidden_size=self.model_dim,
            num_hidden_layers=self.num_layers,
            num_attention_heads=self.num_heads,
            intermediate_size=self.intermediate_size,
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
            _attn_implementation="eager",
        )
        self.encoder_input = (
            nn.Identity()
            if self.model_dim == self.input_dim
            else nn.Linear(self.input_dim, self.model_dim)
        )
        self.encoder_blocks = nn.ModuleList(
            ViTMAELayer(block_config) for _ in range(self.num_layers)
        )
        self.encoder_norm = nn.LayerNorm(self.model_dim)
        self.posterior = nn.Linear(self.model_dim, 2 * self.latent_dim)

        self.decoder_input = nn.Linear(self.latent_dim, self.model_dim)
        self.decoder_blocks = nn.ModuleList(
            ViTMAELayer(block_config) for _ in range(self.num_layers)
        )
        self.decoder_norm = nn.LayerNorm(self.model_dim)
        self.decoder_output = (
            nn.Identity()
            if self.model_dim == self.input_dim
            else nn.Linear(self.model_dim, self.input_dim)
        )

    @staticmethod
    def _validate_tokens(tokens: torch.Tensor, width: int) -> None:
        if tokens.ndim != 3 or int(tokens.shape[-1]) != int(width):
            raise ValueError(
                f"Expected feature tokens [B,N,{width}], got {tuple(tokens.shape)}."
            )
        if int(tokens.shape[0]) <= 0 or int(tokens.shape[1]) <= 0:
            raise ValueError("S-VAE feature batches and token sequences must be non-empty.")

    @staticmethod
    def _run_blocks(tokens: torch.Tensor, blocks: nn.ModuleList) -> torch.Tensor:
        hidden = tokens
        for block in blocks:
            output = block(hidden)
            hidden = output[0] if isinstance(output, tuple) else output
        return hidden

    def encode(
        self,
        tokens: torch.Tensor,
        *,
        sample_posterior: bool,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._validate_tokens(tokens, self.input_dim)
        hidden = self.encoder_input(tokens)
        hidden = self.encoder_norm(self._run_blocks(hidden, self.encoder_blocks))
        mean, logvar = self.posterior(hidden).chunk(2, dim=-1)
        logvar = logvar.float().clamp(self.logvar_min, self.logvar_max).to(mean.dtype)
        if not sample_posterior:
            return mean, mean, logvar
        std = torch.exp(0.5 * logvar.float()).to(mean.dtype)
        noise = torch.randn(
            mean.shape,
            dtype=mean.dtype,
            device=mean.device,
            generator=generator,
        )
        return mean + std * noise, mean, logvar

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        self._validate_tokens(latents, self.latent_dim)
        hidden = self.decoder_input(latents)
        hidden = self.decoder_norm(self._run_blocks(hidden, self.decoder_blocks))
        return self.decoder_output(hidden)

    def forward(
        self,
        tokens: torch.Tensor,
        *,
        sample_posterior: bool | None = None,
        generator: torch.Generator | None = None,
    ) -> SemanticVAEOutput:
        if sample_posterior is None:
            sample_posterior = self.training
        latents, mean, logvar = self.encode(
            tokens,
            sample_posterior=bool(sample_posterior),
            generator=generator,
        )
        return SemanticVAEOutput(
            latents=latents,
            mean=mean,
            logvar=logvar,
            reconstruction=self.decode(latents),
        )

    @staticmethod
    def reconstruction_losses(
        output: SemanticVAEOutput,
        target: torch.Tensor,
        *,
        cosine_weight: float = 1.0,
        spectral_weight: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        if tuple(output.reconstruction.shape) != tuple(target.shape):
            raise ValueError(
                "S-VAE reconstruction/target mismatch: "
                f"{tuple(output.reconstruction.shape)} vs {tuple(target.shape)}."
            )
        reconstruction = output.reconstruction.float()
        target = target.float()
        mse = F.mse_loss(reconstruction, target)
        cosine = 1.0 - F.cosine_similarity(
            reconstruction.reshape(-1, reconstruction.shape[-1]),
            target.reshape(-1, target.shape[-1]),
            dim=-1,
        ).mean()
        spectral = reconstruction.new_zeros(())
        if float(spectral_weight) > 0.0:
            target_spectrum = torch.fft.rfft(target, dim=1).abs()
            reconstruction_spectrum = torch.fft.rfft(reconstruction, dim=1).abs()
            spectral = F.l1_loss(reconstruction_spectrum, target_spectrum)
        kl = 0.5 * (
            output.mean.float().square()
            + output.logvar.float().exp()
            - 1.0
            - output.logvar.float()
        ).mean()
        reconstruction_loss = (
            mse + float(cosine_weight) * cosine + float(spectral_weight) * spectral
        )
        return {
            "reconstruction": reconstruction_loss,
            "mse": mse,
            "cosine": cosine,
            "spectral": spectral,
            "kl": kl,
        }

    def architecture(self) -> dict[str, int | float]:
        architecture: dict[str, int | float] = {
            "input_dim": self.input_dim,
            "latent_dim": self.latent_dim,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "intermediate_size": self.intermediate_size,
            "logvar_min": self.logvar_min,
            "logvar_max": self.logvar_max,
        }
        if self.model_dim != self.input_dim:
            architecture["model_dim"] = self.model_dim
        return architecture


_ACTION_AUX_MODES = {"visual", "temporal", "fdm", "idm", "fdm_idm"}


@dataclass(frozen=True)
class ActionAwareSemanticVAEOutput:
    """S-VAE codec outputs plus optional action-aware predictions."""

    current: SemanticVAEOutput
    future: SemanticVAEOutput | SemanticVAEEncoding | None
    predicted_delta: torch.Tensor | None
    target_delta: torch.Tensor | None
    predicted_action: torch.Tensor | None


def _fixed_2d_sincos(
    *, height: int, width: int, hidden_dim: int
) -> torch.Tensor:
    """Return a deterministic ``[H*W,D]`` two-dimensional position encoding."""
    if min(height, width, hidden_dim) <= 0 or hidden_dim % 4:
        raise ValueError(
            "2D sin/cos encoding requires positive H/W and D divisible by 4."
        )
    axis_dim = hidden_dim // 2
    frequencies = torch.arange(axis_dim // 2, dtype=torch.float32)
    frequencies = torch.pow(10000.0, -frequencies / max(axis_dim // 2, 1))

    def encode_axis(length: int) -> torch.Tensor:
        phases = torch.arange(length, dtype=torch.float32)[:, None] * frequencies[None]
        return torch.cat([phases.sin(), phases.cos()], dim=1)

    y = encode_axis(height)[:, None, :].expand(height, width, axis_dim)
    x = encode_axis(width)[None, :, :].expand(height, width, axis_dim)
    return torch.cat([y, x], dim=2).reshape(height * width, hidden_dim)


class _ActionAwareTokenHead(nn.Module):
    """Shared spatial-token preparation for the auxiliary heads (discarded after S-VAE training)."""

    def __init__(
        self,
        *,
        latent_dim: int,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        num_views: int,
        grid_size: tuple[int, int],
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.num_views = int(num_views)
        if len(grid_size) != 2:
            raise ValueError(
                f"Action-aware head grid_size must be (H,W), got {grid_size}."
            )
        self.grid_size = (int(grid_size[0]), int(grid_size[1]))
        if min(
            self.latent_dim,
            int(input_dim),
            self.hidden_dim,
            self.num_layers,
            self.num_heads,
            self.num_views,
            *self.grid_size,
        ) <= 0:
            raise ValueError("Action-aware head dimensions must be positive.")
        if self.hidden_dim % self.num_heads:
            raise ValueError("Action-aware hidden_dim must be divisible by num_heads.")
        if self.hidden_dim % 4:
            raise ValueError("Action-aware hidden_dim must be divisible by 4.")

        config = ViTMAEConfig(
            hidden_size=self.hidden_dim,
            num_hidden_layers=self.num_layers,
            num_attention_heads=self.num_heads,
            intermediate_size=4 * self.hidden_dim,
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
            _attn_implementation="eager",
        )
        self.input_projection = nn.Linear(int(input_dim), self.hidden_dim)
        self.blocks = nn.ModuleList(ViTMAELayer(config) for _ in range(self.num_layers))
        self.norm = nn.LayerNorm(self.hidden_dim)
        self.camera_embedding = nn.Embedding(self.num_views, self.hidden_dim)
        position = _fixed_2d_sincos(
            height=self.grid_size[0],
            width=self.grid_size[1],
            hidden_dim=self.hidden_dim,
        )
        self.register_buffer("position_embedding", position, persistent=False)

    def _state_tokens(self, values: torch.Tensor) -> torch.Tensor:
        if values.ndim != 4:
            raise ValueError(
                "Action-aware state must be [B,V,N,D], got " f"{tuple(values.shape)}."
            )
        batch_size, num_views, token_count = (int(value) for value in values.shape[:3])
        expected_tokens = self.grid_size[0] * self.grid_size[1]
        if num_views != self.num_views or token_count != expected_tokens:
            raise ValueError(
                "Action-aware state/view grid mismatch: "
                f"got V={num_views}, N={token_count}; expected "
                f"V={self.num_views}, N={expected_tokens}."
            )
        hidden = self.input_projection(values).reshape(
            batch_size, self.num_views, token_count, self.hidden_dim
        )
        hidden = hidden + self.position_embedding.to(dtype=hidden.dtype)[None, None]
        camera_ids = torch.arange(self.num_views, device=hidden.device)
        hidden = hidden + self.camera_embedding(camera_ids)[None, :, None]
        return hidden.reshape(batch_size, self.num_views * token_count, self.hidden_dim)

    def _transform(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.norm(SemanticFeatureVAE._run_blocks(tokens, self.blocks))


class LatentDynamicsHead(_ActionAwareTokenHead):
    """Predict one-step per-patch latent change, optionally conditioned on action."""

    def __init__(
        self,
        *,
        latent_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 8,
        num_views: int = 2,
        grid_size: tuple[int, int] = (16, 16),
    ) -> None:
        super().__init__(
            latent_dim=latent_dim,
            input_dim=latent_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            num_views=num_views,
            grid_size=grid_size,
        )
        self.action_dim = int(action_dim)
        if self.action_dim <= 0:
            raise ValueError("Action dimension must be positive.")
        self.action_projection = nn.Linear(self.action_dim, self.hidden_dim)
        self.null_action = nn.Parameter(torch.zeros(1, 1, self.hidden_dim))
        self.output_projection = nn.Linear(self.hidden_dim, self.latent_dim)

    def forward(
        self,
        current: torch.Tensor,
        action: torch.Tensor,
        *,
        condition_on_action: bool,
    ) -> torch.Tensor:
        if action.ndim != 2 or int(action.shape[-1]) != self.action_dim:
            raise ValueError(
                f"Action must be [B,{self.action_dim}], got {tuple(action.shape)}."
            )
        state = self._state_tokens(current)
        if int(action.shape[0]) != int(state.shape[0]):
            raise ValueError("Action batch does not match latent-state batch.")
        projected_action = self.action_projection(action).unsqueeze(1)
        null_action = self.null_action.expand(int(state.shape[0]), -1, -1)
        # Keep both token branches in the autograd graph. The zero-valued branch
        # preserves the exact treatment semantics while avoiding unused DDP
        # parameters in both Temporal and action-conditioned variants.
        action_token = (
            projected_action + 0.0 * null_action
            if condition_on_action
            else null_action + 0.0 * projected_action
        )
        hidden = self._transform(torch.cat([state, action_token], dim=1))
        state_hidden = hidden[:, : int(state.shape[1])]
        return self.output_projection(state_hidden).reshape_as(current)


class InverseDynamicsHead(_ActionAwareTokenHead):
    """Infer one normalized low-level action from adjacent latent states."""

    def __init__(
        self,
        *,
        latent_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 8,
        num_views: int = 2,
        grid_size: tuple[int, int] = (16, 16),
    ) -> None:
        super().__init__(
            latent_dim=latent_dim,
            input_dim=3 * latent_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            num_views=num_views,
            grid_size=grid_size,
        )
        self.action_dim = int(action_dim)
        if self.action_dim <= 0:
            raise ValueError("Action dimension must be positive.")
        self.action_query = nn.Parameter(torch.zeros(1, 1, self.hidden_dim))
        nn.init.normal_(self.action_query, std=0.02)
        self.output_projection = nn.Linear(self.hidden_dim, self.action_dim)

    def forward(self, current: torch.Tensor, future: torch.Tensor) -> torch.Tensor:
        if tuple(current.shape) != tuple(future.shape):
            raise ValueError(
                "Inverse-dynamics endpoint shapes differ: "
                f"{tuple(current.shape)} vs {tuple(future.shape)}."
            )
        transition = torch.cat([current, future, future - current], dim=-1)
        state = self._state_tokens(transition)
        query = self.action_query.expand(int(state.shape[0]), -1, -1)
        hidden = self._transform(torch.cat([state, query], dim=1))
        return self.output_projection(hidden[:, -1])


class ActionAwareSemanticVAE(nn.Module):
    """Train-only wrapper that augments an S-VAE with one-step action objectives."""

    def __init__(
        self,
        codec: SemanticFeatureVAE,
        *,
        mode: str,
        action_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 8,
        num_views: int = 2,
        grid_size: tuple[int, int] = (16, 16),
        reconstruct_future: bool = True,
    ) -> None:
        super().__init__()
        normalized_mode = str(mode).lower()
        if normalized_mode not in _ACTION_AUX_MODES:
            raise ValueError(
                f"Unknown action-aware mode {mode!r}; expected "
                f"{sorted(_ACTION_AUX_MODES)}."
            )
        self.codec = codec
        self.mode = normalized_mode
        self.reconstruct_future = bool(reconstruct_future)
        self.action_dim = int(action_dim)
        if self.action_dim <= 0:
            raise ValueError("Action dimension must be positive.")
        self.num_views = int(num_views)
        if len(grid_size) != 2:
            raise ValueError(
                f"Action-aware codec grid_size must be (H,W), got {grid_size}."
            )
        self.grid_size = (int(grid_size[0]), int(grid_size[1]))
        head_kwargs = {
            "latent_dim": codec.latent_dim,
            "action_dim": int(action_dim),
            "hidden_dim": int(hidden_dim),
            "num_layers": int(num_layers),
            "num_heads": int(num_heads),
            "num_views": self.num_views,
            "grid_size": self.grid_size,
        }
        self.dynamics = (
            LatentDynamicsHead(**head_kwargs)
            if self.mode in {"temporal", "fdm", "fdm_idm"}
            else None
        )
        self.inverse_dynamics = (
            InverseDynamicsHead(**head_kwargs)
            if self.mode in {"idm", "fdm_idm"}
            else None
        )

    @property
    def condition_on_action(self) -> bool:
        return self.mode in {"fdm", "fdm_idm"}

    @property
    def requires_future(self) -> bool:
        """Whether the selected protocol consumes a future endpoint at all."""
        return self.reconstruct_future or self.mode != "visual"

    @property
    def future_encoder_requires_grad(self) -> bool:
        """Whether a non-reconstructed future endpoint may update the codec."""
        return self.reconstruct_future or self.mode in {"idm", "fdm_idm"}

    def _reshape_latents(
        self, values: torch.Tensor, *, batch_size: int
    ) -> torch.Tensor:
        expected = batch_size * self.num_views
        if values.ndim != 3 or int(values.shape[0]) != expected:
            raise ValueError(
                "Codec endpoint latents must be flattened [B*V,N,D], got "
                f"{tuple(values.shape)} for B={batch_size}, V={self.num_views}."
            )
        return values.reshape(
            batch_size,
            self.num_views,
            int(values.shape[1]),
            int(values.shape[2]),
        )

    def forward(
        self,
        current_tokens: torch.Tensor,
        future_tokens: torch.Tensor | None,
        action: torch.Tensor,
        *,
        sample_posterior: bool,
    ) -> ActionAwareSemanticVAEOutput:
        if not self.requires_future:
            # Strict Visual is intentionally identical to the original
            # current-only codec even if a generic caller supplies a future.
            future_tokens = None
        elif future_tokens is None:
            raise ValueError(
                f"Action-aware mode {self.mode!r} requires future DINO tokens."
            )
        if future_tokens is not None and tuple(current_tokens.shape) != tuple(
            future_tokens.shape
        ):
            raise ValueError("Current and future DINO token shapes must match.")
        batch_size = int(action.shape[0])
        current = self.codec(
            current_tokens,
            sample_posterior=sample_posterior,
        )
        current_mean = self._reshape_latents(current.mean, batch_size=batch_size)
        future: SemanticVAEOutput | SemanticVAEEncoding | None = None
        future_mean = None
        if future_tokens is not None and self.reconstruct_future:
            future = self.codec(
                future_tokens,
                sample_posterior=sample_posterior,
            )
        elif future_tokens is not None and self.future_encoder_requires_grad:
            _, mean, logvar = self.codec.encode(
                future_tokens,
                sample_posterior=False,
            )
            future = SemanticVAEEncoding(mean=mean, logvar=logvar)
        elif future_tokens is not None:
            with torch.no_grad():
                _, mean, logvar = self.codec.encode(
                    future_tokens,
                    sample_posterior=False,
                )
            future = SemanticVAEEncoding(mean=mean, logvar=logvar)
        if future is not None:
            future_mean = self._reshape_latents(
                future.mean, batch_size=batch_size
            )
        predicted_delta = None
        target_delta = None
        if self.dynamics is not None:
            if future_mean is None:
                raise RuntimeError("Dynamics objective requires a future endpoint.")
            predicted_delta = self.dynamics(
                current_mean,
                action,
                condition_on_action=self.condition_on_action,
            )
            target_delta = (future_mean - current_mean).detach()
        predicted_action = None
        if self.inverse_dynamics is not None:
            if future_mean is None:
                raise RuntimeError("Inverse dynamics requires a future endpoint.")
            predicted_action = self.inverse_dynamics(current_mean, future_mean)
        return ActionAwareSemanticVAEOutput(
            current=current,
            future=future,
            predicted_delta=predicted_delta,
            target_delta=target_delta,
            predicted_action=predicted_action,
        )

    def architecture(self) -> dict[str, Any]:
        dynamics = self.dynamics
        inverse = self.inverse_dynamics
        head = dynamics if dynamics is not None else inverse
        return {
            "mode": self.mode,
            "reconstruct_future": self.reconstruct_future,
            "action_dim": self.action_dim,
            "hidden_dim": int(head.hidden_dim) if head is not None else None,
            "num_layers": int(head.num_layers) if head is not None else 0,
            "num_heads": int(head.num_heads) if head is not None else 0,
            "num_views": self.num_views,
            "grid_size": list(self.grid_size),
        }


class FrozenSemanticVAEEncoder(nn.Module):
    """Frozen posterior-mean encoder exported from a trained semantic VAE.

    The S-VAE codec is trained on one camera frame at a time. This adapter
    preserves that contract for a flattened WAM canvas by splitting every frame
    and camera before the transformer and reassembling the latent tokens after
    encoding. The decoder and stochastic posterior are intentionally absent.
    """

    artifact_format = "fastwam_semantic_feature_encoder_v1"

    def __init__(
        self,
        *,
        input_dim: int,
        latent_dim: int,
        model_dim: int | None = None,
        num_layers: int = 3,
        num_heads: int = 12,
        intermediate_size: int = 3072,
        num_views: int = 2,
        view_layout: str = "horizontal",
        resample_mode: str = "bilinear",
        output_view_layout: str | None = None,
        normalize_after_resample: bool = False,
        codec_variant: str = "semantic",
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.latent_dim = int(latent_dim)
        self.model_dim = self.input_dim if model_dim is None else int(model_dim)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.intermediate_size = int(intermediate_size)
        self.num_views = int(num_views)
        self.view_layout = str(view_layout).lower()
        self.resample_mode = str(resample_mode).lower()
        self.output_view_layout = output_view_layout or self.view_layout
        self.normalize_after_resample = bool(normalize_after_resample)
        self.codec_variant = str(codec_variant)
        if self.codec_variant != "semantic":
            raise ValueError("Unknown semantic encoder codec variant.")
        if self.output_view_layout not in {self.view_layout, "robotwin"}:
            raise ValueError("Unsupported output camera layout.")
        if self.output_view_layout == "robotwin" and (
            self.num_views != 3 or self.view_layout != "horizontal"
        ):
            raise ValueError("Three-camera output requires three horizontal native grids.")
        if self.normalize_after_resample and self.output_view_layout != "robotwin":
            raise ValueError("Post-pool normalization currently requires the three-camera profile.")
        if min(
            self.input_dim,
            self.latent_dim,
            self.model_dim,
            self.num_layers,
            self.num_heads,
            self.intermediate_size,
            self.num_views,
        ) <= 0:
            raise ValueError("Semantic encoder dimensions and view count must be positive.")
        if self.model_dim % self.num_heads:
            raise ValueError(
                f"model_dim={self.model_dim} must be divisible by heads={self.num_heads}."
            )
        if self.latent_dim > self.input_dim:
            raise ValueError("Semantic encoder latent_dim must not exceed input_dim.")
        if self.view_layout not in {"horizontal", "vertical"}:
            raise ValueError(
                "Semantic encoder view_layout must be 'horizontal' or 'vertical'."
            )
        if self.resample_mode not in {"bilinear", "adaptive_avg"}:
            raise ValueError(
                "Semantic encoder resample_mode must be 'bilinear' or "
                f"'adaptive_avg', got {self.resample_mode!r}."
            )

        block_config = ViTMAEConfig(
            hidden_size=self.model_dim,
            num_hidden_layers=self.num_layers,
            num_attention_heads=self.num_heads,
            intermediate_size=self.intermediate_size,
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
            _attn_implementation="eager",
        )
        self.encoder_input = (
            nn.Identity()
            if self.model_dim == self.input_dim
            else nn.Linear(self.input_dim, self.model_dim)
        )
        self.encoder_blocks = nn.ModuleList(
            ViTMAELayer(block_config) for _ in range(self.num_layers)
        )
        self.encoder_norm = nn.LayerNorm(self.model_dim)
        self.posterior = nn.Linear(self.model_dim, 2 * self.latent_dim)
        self.register_buffer(
            "latent_mean",
            torch.zeros(1, 1, self.latent_dim, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "latent_std",
            torch.ones(1, 1, self.latent_dim, dtype=torch.float32),
            persistent=True,
        )
        self.artifact_metadata: dict[str, Any] = {}

    def _apply(self, fn, recurse: bool = True):
        """Move encoder weights while retaining fp32 normalization statistics."""
        original_stats = (
            {name: self._buffers[name] for name in ("latent_mean", "latent_std")}
            if self.normalize_after_resample
            else None
        )
        result = super()._apply(fn, recurse=recurse)
        for name in ("latent_mean", "latent_std"):
            converted = self._buffers[name]
            self._buffers[name] = (
                original_stats[name].to(device=converted.device, dtype=torch.float32)
                if original_stats is not None
                else converted.float()
            )
        return result

    @property
    def output_dim(self) -> int:
        return self.latent_dim

    @classmethod
    def from_artifact(cls, artifact_path: str | Path) -> FrozenSemanticVAEEncoder:
        artifact_path = Path(artifact_path)
        if not artifact_path.is_file():
            raise FileNotFoundError(
                f"Semantic encoder artifact does not exist: {artifact_path}"
            )
        artifact = torch.load(artifact_path, map_location="cpu", weights_only=True)
        if not isinstance(artifact, dict):
            raise TypeError("Semantic encoder artifact must be a dictionary.")
        if artifact.get("format") != cls.artifact_format:
            raise ValueError(
                "Unsupported semantic encoder artifact format: "
                f"{artifact.get('format')!r}."
            )
        architecture = artifact.get("architecture")
        state_dict = artifact.get("state_dict")
        stats = artifact.get("stats")
        if not isinstance(architecture, dict) or not isinstance(state_dict, dict):
            raise TypeError(
                "Semantic encoder artifact requires architecture and state_dict mappings."
            )
        if not isinstance(stats, dict):
            raise TypeError("Semantic encoder artifact requires a stats mapping.")
        encoder = cls(**architecture)
        state_dict = dict(state_dict)
        state_dict.pop("latent_mean", None)
        state_dict.pop("latent_std", None)
        missing, unexpected = encoder.load_state_dict(state_dict, strict=False)
        if set(missing) != {"latent_mean", "latent_std"} or unexpected:
            raise ValueError(
                "Semantic encoder artifact state mismatch: "
                f"missing={missing}, unexpected={unexpected}."
            )
        encoder.set_latent_stats(
            mean=stats.get("latent_mean"),
            std=stats.get("latent_std"),
        )
        metadata = artifact.get("metadata", {})
        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError("Semantic encoder artifact metadata must be a mapping.")
        encoder.artifact_metadata = dict(metadata or {})
        encoder.artifact_metadata["artifact_path"] = str(artifact_path)
        encoder.eval()
        encoder.requires_grad_(False)
        return encoder

    @classmethod
    def checkpoint_placeholder(
        cls,
        *,
        input_dim: int,
        latent_dim: int,
        num_layers: int,
        num_heads: int,
        intermediate_size: int,
        num_views: int,
        view_layout: str,
        model_dim: int | None = None,
        resample_mode: str = "bilinear",
        output_view_layout: str | None = None,
        normalize_after_resample: bool = False,
        codec_variant: str = "semantic",
    ) -> FrozenSemanticVAEEncoder:
        """Create shape-correct state that a terminal WAM checkpoint replaces."""
        encoder = cls(
            input_dim=input_dim,
            latent_dim=latent_dim,
            model_dim=model_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            intermediate_size=intermediate_size,
            num_views=num_views,
            view_layout=view_layout,
            resample_mode=resample_mode,
            output_view_layout=output_view_layout,
            normalize_after_resample=normalize_after_resample,
            codec_variant=codec_variant,
        )
        encoder.eval()
        encoder.requires_grad_(False)
        return encoder

    def set_latent_stats(
        self,
        *,
        mean: torch.Tensor | None,
        std: torch.Tensor | None,
    ) -> None:
        for name, value in (("latent_mean", mean), ("latent_std", std)):
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"Semantic encoder stats[{name!r}] must be a tensor.")
            flat = value.detach().float().reshape(-1)
            if int(flat.numel()) != self.latent_dim:
                raise ValueError(
                    f"Semantic encoder {name} has {flat.numel()} entries; "
                    f"expected {self.latent_dim}."
                )
            if not torch.isfinite(flat).all():
                raise ValueError(f"Semantic encoder {name} contains non-finite values.")
            if name == "latent_std" and not torch.all(flat > 0):
                raise ValueError("Semantic encoder latent_std must be strictly positive.")
            getattr(self, name).copy_(flat.view_as(getattr(self, name)))

    @staticmethod
    def _validate_grid(grid_size: tuple[int, int, int]) -> tuple[int, int, int]:
        if len(grid_size) != 3:
            raise ValueError(f"grid_size must be (F,H,W), got {grid_size!r}.")
        f, h, w = (int(value) for value in grid_size)
        if min(f, h, w) <= 0:
            raise ValueError(f"Semantic encoder grid values must be positive: {grid_size}.")
        return f, h, w

    def _view_grid(self, grid_size: tuple[int, int, int]) -> tuple[int, int, int]:
        f, h, w = self._validate_grid(grid_size)
        if self.num_views == 1:
            return f, h, w
        if self.view_layout == "horizontal":
            if w % self.num_views:
                raise ValueError(
                    f"Semantic encoder grid width {w} is not divisible by "
                    f"num_views={self.num_views}."
                )
            return f, h, w // self.num_views
        if h % self.num_views:
            raise ValueError(
                f"Semantic encoder grid height {h} is not divisible by "
                f"num_views={self.num_views}."
            )
        return f, h // self.num_views, w

    def _tokens_to_views(
        self,
        tokens: torch.Tensor,
        *,
        grid_size: tuple[int, int, int],
        channels: int,
    ) -> tuple[torch.Tensor, int]:
        if tokens.ndim != 3 or int(tokens.shape[-1]) != int(channels):
            raise ValueError(
                f"Semantic encoder tokens must be [B,N,{channels}], got "
                f"{tuple(tokens.shape)}."
            )
        f, h, w = self._validate_grid(grid_size)
        batch_size, token_count = (int(value) for value in tokens.shape[:2])
        if token_count != f * h * w:
            raise ValueError(
                f"Semantic encoder token/grid mismatch: N={token_count}, "
                f"grid={(f, h, w)}."
            )
        canvas = tokens.reshape(batch_size, f, h, w, channels)
        _, view_h, view_w = self._view_grid(grid_size)
        if self.num_views == 1:
            views = canvas.unsqueeze(2)
        elif self.view_layout == "horizontal":
            views = canvas.reshape(
                batch_size, f, h, self.num_views, view_w, channels
            ).permute(0, 1, 3, 2, 4, 5)
        else:
            views = canvas.reshape(batch_size, f, self.num_views, view_h, w, channels)
        return (
            views.reshape(
                batch_size * f * self.num_views,
                view_h * view_w,
                channels,
            ).contiguous(),
            batch_size,
        )

    def _views_to_tokens(
        self,
        views: torch.Tensor,
        *,
        batch_size: int,
        grid_size: tuple[int, int, int],
    ) -> torch.Tensor:
        f, h, w = self._validate_grid(grid_size)
        _, view_h, view_w = self._view_grid(grid_size)
        expected = (batch_size * f * self.num_views, view_h * view_w)
        if views.ndim != 3 or tuple(views.shape[:2]) != expected:
            raise ValueError(
                "Semantic encoder view/grid mismatch: "
                f"views={tuple(views.shape)}, B={batch_size}, grid={(f, h, w)}."
            )
        channels = int(views.shape[-1])
        views = views.reshape(
            batch_size,
            f,
            self.num_views,
            view_h,
            view_w,
            channels,
        )
        if self.num_views == 1:
            canvas = views[:, :, 0]
        elif self.view_layout == "horizontal":
            canvas = views.permute(0, 1, 3, 2, 4, 5).reshape(
                batch_size, f, h, w, channels
            )
        else:
            canvas = views.reshape(batch_size, f, h, w, channels)
        return canvas.reshape(batch_size, f * h * w, channels).contiguous()

    def raw_posterior_mean(
        self,
        tokens: torch.Tensor,
        *,
        grid_size: tuple[int, int, int],
    ) -> torch.Tensor:
        views, batch_size = self._tokens_to_views(
            tokens,
            grid_size=grid_size,
            channels=self.input_dim,
        )
        hidden = self.encoder_input(views)
        hidden = SemanticFeatureVAE._run_blocks(hidden, self.encoder_blocks)
        hidden = self.encoder_norm(hidden)
        mean, _ = self.posterior(hidden).chunk(2, dim=-1)
        return self._views_to_tokens(
            mean,
            batch_size=batch_size,
            grid_size=grid_size,
        )

    def encode(
        self,
        tokens: torch.Tensor,
        *,
        grid_size: tuple[int, int, int],
    ) -> torch.Tensor:
        mean = self.raw_posterior_mean(tokens, grid_size=grid_size)
        if self.normalize_after_resample:
            return mean
        standardized = (
            (mean.float() - self.latent_mean.float())
            / self.latent_std.float().clamp_min(1e-8)
        )
        return standardized.to(dtype=mean.dtype).contiguous()

    def forward(
        self,
        tokens: torch.Tensor,
        *,
        grid_size: tuple[int, int, int],
    ) -> torch.Tensor:
        return self.encode(tokens, grid_size=grid_size)

    def resample_tokens(
        self,
        tokens: torch.Tensor,
        *,
        source_grid: tuple[int, int, int],
        target_grid: tuple[int, int, int],
    ) -> torch.Tensor:
        source_f, _, _ = self._validate_grid(source_grid)
        target_f, _, _ = self._validate_grid(target_grid)
        if source_f != target_f:
            raise ValueError(
                "Semantic encoder resampling cannot change frame count: "
                f"{source_f} != {target_f}."
            )
        if self.output_view_layout == "robotwin":
            from .camera_state_layout import pool_native_robotwin_canvas

            resized = pool_native_robotwin_canvas(
                tokens, source_grid=source_grid, target_grid=target_grid
            )
            if self.normalize_after_resample:
                resized = ((resized.float() - self.latent_mean.float())
                           / self.latent_std.float().clamp_min(1e-8))
            return resized.to(dtype=tokens.dtype).contiguous()
        channels = int(tokens.shape[-1])
        views, batch_size = self._tokens_to_views(
            tokens,
            grid_size=source_grid,
            channels=channels,
        )
        _, source_h, source_w = self._view_grid(source_grid)
        _, target_h, target_w = self._view_grid(target_grid)
        maps = views.reshape(-1, source_h, source_w, channels).permute(0, 3, 1, 2)
        if (source_h, source_w) != (target_h, target_w):
            dtype = maps.dtype
            if self.resample_mode == "adaptive_avg":
                maps = F.adaptive_avg_pool2d(
                    maps.float(),
                    output_size=(target_h, target_w),
                ).to(dtype=dtype)
            else:
                maps = F.interpolate(
                    maps.float(),
                    size=(target_h, target_w),
                    mode="bilinear",
                    align_corners=False,
                ).to(dtype=dtype)
        resized = maps.permute(0, 2, 3, 1).reshape(
            -1, target_h * target_w, channels
        )
        return self._views_to_tokens(
            resized,
            batch_size=batch_size,
            grid_size=target_grid,
        )

    def architecture(self) -> dict[str, int | str]:
        architecture: dict[str, int | str] = {
            "input_dim": self.input_dim,
            "latent_dim": self.latent_dim,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "intermediate_size": self.intermediate_size,
            "num_views": self.num_views,
            "view_layout": self.view_layout,
        }
        if self.model_dim != self.input_dim:
            architecture["model_dim"] = self.model_dim
        if self.resample_mode != "bilinear":
            architecture["resample_mode"] = self.resample_mode
        if self.output_view_layout != self.view_layout:
            architecture["output_view_layout"] = self.output_view_layout
        if self.normalize_after_resample:
            architecture["normalize_after_resample"] = True
        if self.codec_variant != "semantic":
            architecture["codec_variant"] = self.codec_variant
        return architecture
