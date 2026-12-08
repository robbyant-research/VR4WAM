# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Channel-compressing VAE for dense visual-foundation-model features."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import torch
from torch import nn
from torch.nn import functional as F


class IsotropicConvNeXtBlock(nn.Module):
    """VFMF ConvNeXt block that preserves feature-map resolution and width."""

    def __init__(self, dim: int, *, kernel_size: int = 7) -> None:
        super().__init__()
        dim = int(dim)
        kernel_size = int(kernel_size)
        if dim <= 0 or kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("ConvNeXt dim and odd kernel_size must be positive.")
        self.depthwise = nn.Conv2d(
            dim,
            dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=dim,
        )
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.expand = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.project = nn.Linear(4 * dim, dim)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = inputs
        hidden = self.depthwise(inputs).permute(0, 2, 3, 1)
        hidden = self.project(self.act(self.expand(self.norm(hidden))))
        return residual + hidden.permute(0, 3, 1, 2)


@dataclass(frozen=True)
class FeatureVAEOutput:
    """Outputs needed by state generation and the beta-VAE objective."""

    latents: torch.Tensor
    mean: torch.Tensor
    logvar: torch.Tensor
    reconstruction: torch.Tensor


class FeatureVAE(nn.Module):
    """Compress VFM channels while preserving every frame and spatial position.

    Inputs and outputs use flattened WAM token order ``[B, F*H*W, C]``. The
    codec reshapes them to per-frame, per-view feature maps and never mixes
    camera views inside a spatial convolution. This matters for mosaics: the
    seam between two cameras is not a physical image neighbourhood.
    """

    def __init__(
        self,
        *,
        input_dim: int,
        latent_dim: int,
        hidden_dim: int = 384,
        depth: int = 18,
        kernel_size: int = 7,
        logvar_min: float = -30.0,
        logvar_max: float = 20.0,
        num_views: int = 1,
        view_layout: str = "horizontal",
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.depth = int(depth)
        self.kernel_size = int(kernel_size)
        self.logvar_min = float(logvar_min)
        self.logvar_max = float(logvar_max)
        self.num_views = int(num_views)
        self.view_layout = str(view_layout).lower()
        if min(self.input_dim, self.latent_dim, self.hidden_dim, self.depth) <= 0:
            raise ValueError("Feature-VAE dimensions and depth must be positive.")
        if self.num_views <= 0:
            raise ValueError("Feature-VAE num_views must be positive.")
        if self.view_layout not in {"horizontal", "vertical"}:
            raise ValueError(
                "Feature-VAE view_layout must be 'horizontal' or 'vertical'."
            )
        if self.latent_dim > self.input_dim:
            raise ValueError("Feature-VAE latent_dim must not exceed input_dim.")
        if not self.logvar_min < self.logvar_max:
            raise ValueError("Feature-VAE logvar bounds are invalid.")

        self.encoder_stem = nn.Conv2d(self.input_dim, self.hidden_dim, 1)
        self.encoder_blocks = nn.ModuleList(
            IsotropicConvNeXtBlock(self.hidden_dim, kernel_size=kernel_size)
            for _ in range(self.depth)
        )
        self.to_latents_norm = nn.LayerNorm(self.hidden_dim)
        self.posterior_head = nn.Linear(self.hidden_dim, 2 * self.latent_dim)

        self.from_latents = nn.Linear(self.latent_dim, self.hidden_dim)
        self.decoder_stem = nn.Conv2d(self.hidden_dim, self.hidden_dim, 1)
        self.decoder_blocks = nn.ModuleList(
            IsotropicConvNeXtBlock(self.hidden_dim, kernel_size=kernel_size)
            for _ in range(self.depth)
        )
        self.decoder_head = nn.Linear(self.hidden_dim, self.input_dim)

        # Identity by default. Official VFMF checkpoints override both pairs:
        # raw DINO features are normalized before the codec, and posterior
        # latents are standardized before the world model consumes them.
        self.register_buffer(
            "input_mean",
            torch.zeros(1, self.input_dim, 1, 1, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "input_std",
            torch.ones(1, self.input_dim, 1, 1, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "latent_mean",
            torch.zeros(1, self.latent_dim, 1, 1, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "latent_std",
            torch.ones(1, self.latent_dim, 1, 1, dtype=torch.float32),
            persistent=False,
        )
        self.artifact_metadata: dict[str, Any] = {}

        self._init_convnext(self.encoder_stem, self.encoder_blocks)
        self._init_convnext(self.decoder_stem, self.decoder_blocks)
        nn.init.normal_(self.posterior_head.weight, std=0.02)
        nn.init.normal_(self.from_latents.weight, std=0.02)
        nn.init.normal_(self.decoder_head.weight, std=0.02)

    @classmethod
    def from_artifact(cls, artifact_path: str | Path) -> FeatureVAE:
        """Load a converted, self-describing VFMF feature-codec artifact."""
        artifact_path = Path(artifact_path)
        if not artifact_path.is_file():
            raise FileNotFoundError(
                f"Feature-VAE artifact does not exist: {artifact_path}"
            )
        artifact = torch.load(artifact_path, map_location="cpu", weights_only=True)
        if not isinstance(artifact, dict):
            raise TypeError("Feature-VAE artifact must be a dictionary.")
        if artifact.get("format") != "fastwam_feature_vae_v1":
            raise ValueError(
                f"Unsupported Feature-VAE artifact format: {artifact.get('format')!r}."
            )
        architecture = artifact.get("architecture")
        state_dict = artifact.get("state_dict")
        stats = artifact.get("stats")
        if not isinstance(architecture, dict) or not isinstance(state_dict, dict):
            raise TypeError(
                "Feature-VAE artifact requires architecture and state_dict mappings."
            )
        if not isinstance(stats, dict):
            raise TypeError("Feature-VAE artifact requires a stats mapping.")

        codec = cls(**architecture)
        codec.load_state_dict(state_dict, strict=True)
        codec.set_normalization_stats(
            input_mean=stats.get("input_mean"),
            input_std=stats.get("input_std"),
            latent_mean=stats.get("latent_mean"),
            latent_std=stats.get("latent_std"),
        )
        metadata = artifact.get("metadata", {})
        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError("Feature-VAE artifact metadata must be a mapping.")
        codec.artifact_metadata = dict(metadata or {})
        codec.artifact_metadata["artifact_path"] = str(artifact_path)
        return codec

    def set_normalization_stats(
        self,
        *,
        input_mean: torch.Tensor | None,
        input_std: torch.Tensor | None,
        latent_mean: torch.Tensor | None,
        latent_std: torch.Tensor | None,
    ) -> None:
        """Install VFMF feature and latent statistics with strict shape checks."""

        def _copy(name: str, value: torch.Tensor | None, width: int) -> None:
            if not isinstance(value, torch.Tensor):
                raise TypeError(
                    f"Feature-VAE artifact stats[{name!r}] must be a tensor."
                )
            value = value.detach().float().reshape(-1)
            if int(value.numel()) != int(width):
                raise ValueError(
                    f"Feature-VAE {name} has {value.numel()} entries; expected {width}."
                )
            if not torch.isfinite(value).all():
                raise ValueError(f"Feature-VAE {name} contains non-finite values.")
            if name.endswith("std") and not torch.all(value > 0):
                raise ValueError(f"Feature-VAE {name} must be strictly positive.")
            target = getattr(self, name)
            target.copy_(value.view_as(target))

        _copy("input_mean", input_mean, self.input_dim)
        _copy("input_std", input_std, self.input_dim)
        _copy("latent_mean", latent_mean, self.latent_dim)
        _copy("latent_std", latent_std, self.latent_dim)

    @staticmethod
    def _normalize_maps(
        maps: torch.Tensor, mean: torch.Tensor, std: torch.Tensor
    ) -> torch.Tensor:
        normalized = (maps.float() - mean.float()) / std.float().clamp_min(1e-8)
        return normalized.to(dtype=maps.dtype)

    @staticmethod
    def _inverse_normalize_maps(
        maps: torch.Tensor, mean: torch.Tensor, std: torch.Tensor
    ) -> torch.Tensor:
        restored = maps.float() * std.float() + mean.float()
        return restored.to(dtype=maps.dtype)

    @staticmethod
    def _init_convnext(stem: nn.Conv2d, blocks: nn.ModuleList) -> None:
        """Match the official VFMF ConvNeXt backbone initialization."""

        def init_module(module: nn.Module) -> None:
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        stem.apply(init_module)
        blocks.apply(init_module)

    @property
    def output_dim(self) -> int:
        """Compact width, matching the projection interface used by WAM state."""
        return self.latent_dim

    def _apply(self, fn, recurse: bool = True):
        """Move codec weights while retaining fp32 normalization statistics."""
        result = super()._apply(fn, recurse=recurse)
        for name in ("input_mean", "input_std", "latent_mean", "latent_std"):
            self._buffers[name] = getattr(self, name).float()
        return result

    @staticmethod
    def _validate_grid(grid_size: tuple[int, int, int]) -> tuple[int, int, int]:
        if len(grid_size) != 3:
            raise ValueError(f"grid_size must be (F,H,W), got {grid_size!r}.")
        f, h, w = (int(value) for value in grid_size)
        if min(f, h, w) <= 0:
            raise ValueError(f"Feature-VAE grid values must be positive: {grid_size}.")
        return f, h, w

    def _view_grid(self, grid_size: tuple[int, int, int]) -> tuple[int, int, int]:
        f, h, w = self._validate_grid(grid_size)
        if self.num_views == 1:
            return f, h, w
        if self.view_layout == "horizontal":
            if w % self.num_views != 0:
                raise ValueError(
                    f"Feature-VAE grid width {w} is not divisible by "
                    f"num_views={self.num_views}."
                )
            return f, h, w // self.num_views
        if h % self.num_views != 0:
            raise ValueError(
                f"Feature-VAE grid height {h} is not divisible by "
                f"num_views={self.num_views}."
            )
        return f, h // self.num_views, w

    def _tokens_to_view_maps(
        self,
        tokens: torch.Tensor,
        *,
        grid_size: tuple[int, int, int],
        channels: int,
    ) -> tuple[torch.Tensor, int]:
        if tokens.ndim != 3 or int(tokens.shape[-1]) != int(channels):
            raise ValueError(
                f"Feature-VAE tokens must be [B,N,{channels}], got "
                f"{tuple(tokens.shape)}."
            )
        f, h, w = self._validate_grid(grid_size)
        batch_size, token_count = (int(value) for value in tokens.shape[:2])
        if token_count != f * h * w:
            raise ValueError(
                f"Feature-VAE token/grid mismatch: N={token_count}, grid={(f, h, w)}."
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
        maps = views.permute(0, 1, 2, 5, 3, 4).reshape(
            batch_size * f * self.num_views,
            channels,
            view_h,
            view_w,
        )
        return maps.contiguous(), batch_size

    def _view_maps_to_tokens(
        self,
        maps: torch.Tensor,
        *,
        batch_size: int,
        grid_size: tuple[int, int, int],
    ) -> torch.Tensor:
        f, h, w = self._validate_grid(grid_size)
        _, view_h, view_w = self._view_grid(grid_size)
        expected = (int(batch_size) * f * self.num_views, view_h, view_w)
        if maps.ndim != 4 or tuple(maps.shape[:1] + maps.shape[2:]) != expected:
            raise ValueError(
                "Feature-VAE map/grid mismatch: "
                f"maps={tuple(maps.shape)}, B={batch_size}, grid={(f, h, w)}."
            )
        channels = int(maps.shape[1])
        views = maps.reshape(
            batch_size,
            f,
            self.num_views,
            channels,
            view_h,
            view_w,
        ).permute(0, 1, 2, 4, 5, 3)
        if self.num_views == 1:
            canvas = views[:, :, 0]
        elif self.view_layout == "horizontal":
            canvas = views.permute(0, 1, 3, 2, 4, 5).reshape(
                batch_size, f, h, w, channels
            )
        else:
            canvas = views.reshape(batch_size, f, h, w, channels)
        return canvas.reshape(batch_size, f * h * w, channels).contiguous()

    def resample_tokens(
        self,
        tokens: torch.Tensor,
        *,
        source_grid: tuple[int, int, int],
        target_grid: tuple[int, int, int],
    ) -> torch.Tensor:
        """Resize every camera grid independently while preserving token order."""
        source_f, _, _ = self._validate_grid(source_grid)
        target_f, _, _ = self._validate_grid(target_grid)
        if source_f != target_f:
            raise ValueError(
                "Feature-VAE resampling cannot change the number of frames: "
                f"{source_f} != {target_f}."
            )
        channels = int(tokens.shape[-1])
        maps, batch_size = self._tokens_to_view_maps(
            tokens,
            grid_size=source_grid,
            channels=channels,
        )
        _, target_h, target_w = self._view_grid(target_grid)
        if tuple(maps.shape[-2:]) != (target_h, target_w):
            dtype = maps.dtype
            maps = F.interpolate(
                maps.float(),
                size=(target_h, target_w),
                mode="bilinear",
                align_corners=False,
            ).to(dtype=dtype)
        return self._view_maps_to_tokens(
            maps,
            batch_size=batch_size,
            grid_size=target_grid,
        )

    @staticmethod
    def _run_blocks(hidden: torch.Tensor, blocks: nn.ModuleList) -> torch.Tensor:
        for block in blocks:
            hidden = block(hidden)
        return hidden

    def encode(
        self,
        tokens: torch.Tensor,
        *,
        grid_size: tuple[int, int, int],
        sample_posterior: bool,
        posterior_generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        maps, batch_size = self._tokens_to_view_maps(
            tokens, grid_size=grid_size, channels=self.input_dim
        )
        maps = self._normalize_maps(maps, self.input_mean, self.input_std)
        hidden = self._run_blocks(self.encoder_stem(maps), self.encoder_blocks)
        hidden = self.to_latents_norm(hidden.permute(0, 2, 3, 1))
        posterior = self.posterior_head(hidden).permute(0, 3, 1, 2)
        mean, logvar = posterior.chunk(2, dim=1)
        mean = self._normalize_maps(mean, self.latent_mean, self.latent_std)
        logvar = (
            (logvar.float() - 2.0 * self.latent_std.float().log())
            .clamp(min=self.logvar_min, max=self.logvar_max)
            .to(dtype=mean.dtype)
        )
        if sample_posterior:
            std = torch.exp(0.5 * logvar.float()).to(dtype=mean.dtype)
            noise = torch.randn(
                mean.shape,
                generator=posterior_generator,
                device=mean.device,
                dtype=mean.dtype,
            )
            latents = mean + std * noise
        else:
            latents = mean
        return tuple(
            self._view_maps_to_tokens(value, batch_size=batch_size, grid_size=grid_size)
            for value in (latents, mean, logvar)
        )

    def decode(
        self,
        latents: torch.Tensor,
        *,
        grid_size: tuple[int, int, int],
    ) -> torch.Tensor:
        maps, batch_size = self._tokens_to_view_maps(
            latents, grid_size=grid_size, channels=self.latent_dim
        )
        maps = self._inverse_normalize_maps(maps, self.latent_mean, self.latent_std)
        hidden = self.from_latents(maps.permute(0, 2, 3, 1))
        hidden = hidden.permute(0, 3, 1, 2)
        hidden = self._run_blocks(self.decoder_stem(hidden), self.decoder_blocks)
        reconstruction = self.decoder_head(hidden.permute(0, 2, 3, 1))
        reconstruction = reconstruction.permute(0, 3, 1, 2)
        reconstruction = self._inverse_normalize_maps(
            reconstruction, self.input_mean, self.input_std
        )
        return self._view_maps_to_tokens(
            reconstruction, batch_size=batch_size, grid_size=grid_size
        )

    def forward(
        self,
        tokens: torch.Tensor,
        *,
        grid_size: tuple[int, int, int],
        sample_posterior: bool = True,
        posterior_generator: torch.Generator | None = None,
    ) -> FeatureVAEOutput:
        latents, mean, logvar = self.encode(
            tokens,
            grid_size=grid_size,
            sample_posterior=sample_posterior,
            posterior_generator=posterior_generator,
        )
        return FeatureVAEOutput(
            latents=latents,
            mean=mean,
            logvar=logvar,
            reconstruction=self.decode(latents, grid_size=grid_size),
        )

    @staticmethod
    def token_losses(
        output: FeatureVAEOutput,
        target: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return per-token reconstruction and KL losses in fp32."""
        if tuple(output.reconstruction.shape) != tuple(target.shape):
            raise ValueError(
                "Feature-VAE reconstruction/target mismatch: "
                f"{tuple(output.reconstruction.shape)} vs {tuple(target.shape)}."
            )
        reconstruction = 0.5 * (output.reconstruction.float() - target.float()).pow(2)
        reconstruction = reconstruction.mean(dim=-1)
        mean = output.mean.float()
        logvar = output.logvar.float()
        kl = 0.5 * (mean.square() + logvar.exp() - 1.0 - logvar)
        return reconstruction, kl.mean(dim=-1)

    def extra_repr(self) -> str:
        return (
            f"input_dim={self.input_dim}, latent_dim={self.latent_dim}, "
            f"hidden_dim={self.hidden_dim}, depth={self.depth}, "
            f"num_views={self.num_views}, view_layout={self.view_layout!r}"
        )

    def architecture(self) -> dict[str, int | float | str]:
        """Return the self-contained architecture stored in codec artifacts."""
        return {
            "input_dim": self.input_dim,
            "latent_dim": self.latent_dim,
            "hidden_dim": self.hidden_dim,
            "depth": self.depth,
            "kernel_size": self.kernel_size,
            "logvar_min": self.logvar_min,
            "logvar_max": self.logvar_max,
            "num_views": self.num_views,
            "view_layout": self.view_layout,
        }


class LinearFeatureVAE(FeatureVAE):
    """Token-wise linear VAE used as the learned linear compression control.

    The posterior and decoder are both linear. With a Gaussian posterior and
    reconstruction objective this is the probabilistic-PCA member of the same
    codec family as :class:`FeatureVAE`; the nonlinear ConvNeXt codec then
    differs only in function class rather than supervision or inference route.
    """

    def __init__(
        self,
        *,
        input_dim: int,
        latent_dim: int,
        logvar_min: float = -30.0,
        logvar_max: float = 20.0,
        num_views: int = 1,
        view_layout: str = "horizontal",
    ) -> None:
        nn.Module.__init__(self)
        self.input_dim = int(input_dim)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = 0
        self.depth = 0
        self.logvar_min = float(logvar_min)
        self.logvar_max = float(logvar_max)
        self.num_views = int(num_views)
        self.view_layout = str(view_layout).lower()
        if min(self.input_dim, self.latent_dim) <= 0:
            raise ValueError("Linear Feature-VAE dimensions must be positive.")
        if self.latent_dim > self.input_dim:
            raise ValueError("Linear Feature-VAE latent_dim must not exceed input_dim.")
        if self.num_views <= 0:
            raise ValueError("Linear Feature-VAE num_views must be positive.")
        if self.view_layout not in {"horizontal", "vertical"}:
            raise ValueError(
                "Linear Feature-VAE view_layout must be 'horizontal' or 'vertical'."
            )
        if not self.logvar_min < self.logvar_max:
            raise ValueError("Linear Feature-VAE logvar bounds are invalid.")

        self.posterior_head = nn.Linear(self.input_dim, 2 * self.latent_dim)
        self.decoder_head = nn.Linear(self.latent_dim, self.input_dim)
        self.register_buffer(
            "input_mean",
            torch.zeros(1, 1, self.input_dim, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "input_std",
            torch.ones(1, 1, self.input_dim, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "latent_mean",
            torch.zeros(1, 1, self.latent_dim, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "latent_std",
            torch.ones(1, 1, self.latent_dim, dtype=torch.float32),
            persistent=False,
        )
        self.artifact_metadata: dict[str, Any] = {}
        nn.init.trunc_normal_(self.posterior_head.weight, std=0.02)
        nn.init.zeros_(self.posterior_head.bias)
        nn.init.trunc_normal_(self.decoder_head.weight, std=0.02)
        nn.init.zeros_(self.decoder_head.bias)

    @classmethod
    def from_artifact(cls, artifact_path: str | Path) -> LinearFeatureVAE:
        del artifact_path
        raise ValueError(
            "LinearFeatureVAE is a random-init control and cannot load an artifact."
        )

    @staticmethod
    def _token_stats(buffer: torch.Tensor) -> torch.Tensor:
        return buffer.reshape(1, 1, -1)

    def _validate_tokens(
        self,
        tokens: torch.Tensor,
        *,
        grid_size: tuple[int, int, int],
        channels: int,
    ) -> None:
        if tokens.ndim != 3 or int(tokens.shape[-1]) != int(channels):
            raise ValueError(
                f"Linear Feature-VAE tokens must be [B,N,{channels}], got "
                f"{tuple(tokens.shape)}."
            )
        f, h, w = self._validate_grid(grid_size)
        if int(tokens.shape[1]) != f * h * w:
            raise ValueError(
                "Linear Feature-VAE token/grid mismatch: "
                f"N={tokens.shape[1]}, grid={(f, h, w)}."
            )

    def encode(
        self,
        tokens: torch.Tensor,
        *,
        grid_size: tuple[int, int, int],
        sample_posterior: bool,
        posterior_generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._validate_tokens(tokens, grid_size=grid_size, channels=self.input_dim)
        normalized = (
            tokens.float() - self._token_stats(self.input_mean).float()
        ) / self._token_stats(self.input_std).float().clamp_min(1e-8)
        normalized = normalized.to(
            device=self.posterior_head.weight.device,
            dtype=self.posterior_head.weight.dtype,
        )
        posterior = self.posterior_head(normalized)
        mean, logvar = posterior.chunk(2, dim=-1)
        latent_mean = self._token_stats(self.latent_mean).float()
        latent_std = self._token_stats(self.latent_std).float().clamp_min(1e-8)
        mean = ((mean.float() - latent_mean) / latent_std).to(dtype=posterior.dtype)
        logvar = (
            (logvar.float() - 2.0 * latent_std.log())
            .clamp(min=self.logvar_min, max=self.logvar_max)
            .to(dtype=posterior.dtype)
        )
        if sample_posterior:
            std = torch.exp(0.5 * logvar.float()).to(dtype=mean.dtype)
            noise = torch.randn(
                mean.shape,
                generator=posterior_generator,
                device=mean.device,
                dtype=mean.dtype,
            )
            latents = mean + std * noise
        else:
            latents = mean
        return latents, mean, logvar

    def decode(
        self,
        latents: torch.Tensor,
        *,
        grid_size: tuple[int, int, int],
    ) -> torch.Tensor:
        self._validate_tokens(latents, grid_size=grid_size, channels=self.latent_dim)
        latent_mean = self._token_stats(self.latent_mean).float()
        latent_std = self._token_stats(self.latent_std).float()
        restored = latents.float() * latent_std + latent_mean
        restored = restored.to(
            device=self.decoder_head.weight.device,
            dtype=self.decoder_head.weight.dtype,
        )
        reconstruction = self.decoder_head(restored).float()
        reconstruction = (
            reconstruction * self._token_stats(self.input_std).float()
            + self._token_stats(self.input_mean).float()
        )
        return reconstruction.to(dtype=latents.dtype)

    def extra_repr(self) -> str:
        return (
            f"input_dim={self.input_dim}, latent_dim={self.latent_dim}, "
            f"num_views={self.num_views}, view_layout={self.view_layout!r}"
        )

    def architecture(self) -> dict[str, int | float | str]:
        return {
            "input_dim": self.input_dim,
            "latent_dim": self.latent_dim,
            "logvar_min": self.logvar_min,
            "logvar_max": self.logvar_max,
            "num_views": self.num_views,
            "view_layout": self.view_layout,
        }


FEATURE_ENCODER_ARTIFACT_FORMAT = "fastwam_feature_vae_encoder_v1"


class FeatureVAEEncoder(FeatureVAE):
    """Encoder-only VFMF codec used as a fixed future-state space.

    The class intentionally owns no decoder modules. It inherits the validated
    grid/view utilities from :class:`FeatureVAE`, but removes decoder parameters
    immediately after construction and refuses decode calls. Encoder artifacts
    therefore cannot silently reintroduce reconstruction or KL objectives.
    """

    _DECODER_MODULES = (
        "from_latents",
        "decoder_stem",
        "decoder_blocks",
        "decoder_head",
    )
    _ARTIFACT_BUFFER_KEYS: ClassVar[frozenset[str]] = frozenset(
        {
            "input_mean",
            "input_std",
            "latent_mean",
            "latent_std",
            "_input_keep_start_buffer",
            "_output_calibration_enabled",
            "output_source_mean",
            "output_source_std",
            "output_target_mean",
            "output_target_std",
        }
    )

    def __init__(self, **kwargs: Any) -> None:
        # Artifact-backed construction must not perturb fixed-init model RNG.
        with torch.random.fork_rng(devices=[]):
            super().__init__(**kwargs)
        self._initialize_encoder_only_state()

    def _initialize_encoder_only_state(self) -> None:
        """Remove decoder modules and persist the state needed by a policy."""
        for name in self._DECODER_MODULES:
            delattr(self, name)
        # A terminal checkpoint must retain the exact representation space even
        # when the original artifact is unavailable. The full FeatureVAE keeps
        # these as artifact-owned stats; encoder-only use makes them part of the
        # policy state.
        for name in ("input_mean", "input_std", "latent_mean", "latent_std"):
            self.register_buffer(name, getattr(self, name), persistent=True)
        self.register_buffer(
            "_input_keep_start_buffer",
            torch.zeros((), dtype=torch.int64),
            persistent=True,
        )
        self.register_buffer(
            "_output_calibration_enabled",
            torch.zeros((), dtype=torch.bool),
            persistent=True,
        )
        self.register_buffer(
            "output_source_mean",
            torch.zeros(1, 1, self.latent_dim, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "output_source_std",
            torch.ones(1, 1, self.latent_dim, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "output_target_mean",
            torch.zeros(1, 1, self.latent_dim, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "output_target_std",
            torch.ones(1, 1, self.latent_dim, dtype=torch.float32),
            persistent=True,
        )

    @classmethod
    def from_artifact(cls, artifact_path: str | Path) -> FeatureVAEEncoder:
        artifact_path = Path(artifact_path)
        if not artifact_path.is_file():
            raise FileNotFoundError(
                f"Feature encoder artifact does not exist: {artifact_path}"
            )
        artifact = torch.load(artifact_path, map_location="cpu", weights_only=True)
        if not isinstance(artifact, dict):
            raise TypeError("Feature encoder artifact must be a dictionary.")
        if artifact.get("format") != FEATURE_ENCODER_ARTIFACT_FORMAT:
            raise ValueError(
                "Unsupported feature encoder artifact format: "
                f"{artifact.get('format')!r}."
            )
        architecture = artifact.get("architecture")
        state_dict = artifact.get("state_dict")
        stats = artifact.get("stats")
        if not isinstance(architecture, dict) or not isinstance(state_dict, dict):
            raise TypeError(
                "Feature encoder artifact requires architecture and state_dict mappings."
            )
        if not isinstance(stats, dict):
            raise TypeError("Feature encoder artifact requires a stats mapping.")

        encoder = cls(**architecture)
        decoder_keys = [
            key
            for key in state_dict
            if key.startswith(
                ("from_latents.", "decoder_stem.", "decoder_blocks.", "decoder_head.")
            )
        ]
        if decoder_keys:
            raise ValueError(
                "Encoder-only artifact contains decoder parameters: "
                f"{decoder_keys[:4]}."
            )
        incompatible = encoder.load_state_dict(state_dict, strict=False)
        missing = set(incompatible.missing_keys)
        unexpected = set(incompatible.unexpected_keys)
        if unexpected or missing - cls._ARTIFACT_BUFFER_KEYS:
            raise ValueError(
                "Feature encoder state is incompatible with its architecture: "
                f"missing={sorted(missing)}, unexpected={sorted(unexpected)}."
            )
        encoder.set_normalization_stats(
            input_mean=stats.get("input_mean"),
            input_std=stats.get("input_std"),
            latent_mean=stats.get("latent_mean"),
            latent_std=stats.get("latent_std"),
        )
        encoder.set_input_keep_start(int(artifact.get("input_keep_start", 0)))
        output_calibration = artifact.get("output_calibration")
        if output_calibration is not None:
            if not isinstance(output_calibration, dict):
                raise TypeError("output_calibration must be a mapping or null.")
            encoder.set_output_calibration(
                source_mean=output_calibration.get("source_mean"),
                source_std=output_calibration.get("source_std"),
                target_mean=output_calibration.get("target_mean"),
                target_std=output_calibration.get("target_std"),
            )
        metadata = artifact.get("metadata", {})
        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError("Feature encoder artifact metadata must be a mapping.")
        encoder.artifact_metadata = dict(metadata or {})
        encoder.artifact_metadata["artifact_path"] = str(artifact_path)
        encoder.eval()
        encoder.requires_grad_(False)
        return encoder

    def set_input_keep_start(self, input_keep_start: int) -> None:
        input_keep_start = int(input_keep_start)
        if not 0 <= input_keep_start < self.input_dim:
            raise ValueError(
                "input_keep_start must lie in [0,input_dim), got "
                f"{input_keep_start} for input_dim={self.input_dim}."
            )
        self._input_keep_start_buffer.fill_(input_keep_start)

    @property
    def input_keep_start(self) -> int:
        return int(self._input_keep_start_buffer.item())

    @property
    def _has_output_calibration(self) -> bool:
        return bool(self._output_calibration_enabled.item())

    def set_output_calibration(
        self,
        *,
        source_mean: torch.Tensor | None,
        source_std: torch.Tensor | None,
        target_mean: torch.Tensor | None,
        target_std: torch.Tensor | None,
    ) -> None:
        values = {
            "output_source_mean": source_mean,
            "output_source_std": source_std,
            "output_target_mean": target_mean,
            "output_target_std": target_std,
        }
        for name, value in values.items():
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"Feature encoder {name} must be a tensor.")
            value = value.detach().float().reshape(-1)
            if int(value.numel()) != self.latent_dim:
                raise ValueError(
                    f"Feature encoder {name} has width {value.numel()}; "
                    f"expected {self.latent_dim}."
                )
            if not torch.isfinite(value).all():
                raise ValueError(f"Feature encoder {name} contains non-finite values.")
            if name.endswith("std") and not torch.all(value > 0):
                raise ValueError(f"Feature encoder {name} must be strictly positive.")
            getattr(self, name).copy_(value.view(1, 1, -1))
        self._output_calibration_enabled.fill_(True)

    def _mask_input(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.input_keep_start == 0:
            return tokens
        if tokens.ndim != 3 or int(tokens.shape[-1]) != self.input_dim:
            raise ValueError(
                f"Feature encoder tokens must be [B,N,{self.input_dim}], got "
                f"{tuple(tokens.shape)}."
            )
        dropped_mean = self.input_mean.reshape(-1)[: self.input_keep_start].to(
            device=tokens.device, dtype=tokens.dtype
        )
        return torch.cat(
            [
                dropped_mean.view(1, 1, -1).expand(
                    int(tokens.shape[0]), int(tokens.shape[1]), -1
                ),
                tokens[..., self.input_keep_start :],
            ],
            dim=-1,
        ).contiguous()

    def _calibrate_output(self, value: torch.Tensor) -> torch.Tensor:
        if not self._has_output_calibration:
            return value
        calibrated = (
            value.float() - self.output_source_mean.float()
        ) / self.output_source_std.float().clamp_min(
            1e-8
        ) * self.output_target_std.float() + self.output_target_mean.float()
        return calibrated.to(dtype=value.dtype)

    def _calibrate_posterior(
        self,
        latents: torch.Tensor,
        mean: torch.Tensor,
        logvar: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self._has_output_calibration:
            return latents, mean, logvar
        scale = (
            self.output_target_std.float()
            / self.output_source_std.float().clamp_min(1e-8)
        )
        calibrated_logvar = (logvar.float() + 2.0 * scale.log()).to(dtype=logvar.dtype)
        return (
            self._calibrate_output(latents),
            self._calibrate_output(mean),
            calibrated_logvar,
        )

    def encode(
        self,
        tokens: torch.Tensor,
        *,
        grid_size: tuple[int, int, int],
        sample_posterior: bool,
        posterior_generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        latents, mean, logvar = super().encode(
            self._mask_input(tokens),
            grid_size=grid_size,
            sample_posterior=sample_posterior,
            posterior_generator=posterior_generator,
        )
        return self._calibrate_posterior(latents, mean, logvar)

    def decode(
        self,
        latents: torch.Tensor,
        *,
        grid_size: tuple[int, int, int],
    ) -> torch.Tensor:
        del latents, grid_size
        raise RuntimeError("FeatureVAEEncoder has no decoder by construction.")

    def forward(
        self,
        tokens: torch.Tensor,
        *,
        grid_size: tuple[int, int, int],
        sample_posterior: bool = False,
        posterior_generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        latents, _, _ = self.encode(
            tokens,
            grid_size=grid_size,
            sample_posterior=sample_posterior,
            posterior_generator=posterior_generator,
        )
        return latents

    def extra_repr(self) -> str:
        return (
            f"input_dim={self.input_dim}, latent_dim={self.latent_dim}, "
            f"hidden_dim={self.hidden_dim}, depth={self.depth}, "
            f"num_views={self.num_views}, view_layout={self.view_layout!r}, "
            f"input_keep_start={self.input_keep_start}, "
            f"output_calibration={self._has_output_calibration}"
        )


class LinearFeatureVAEEncoder(FeatureVAEEncoder, LinearFeatureVAE):
    """Decoder-free posterior-mean encoder exported from a trained linear feature VAE."""

    _DECODER_MODULES = ("decoder_head",)

    def __init__(
        self,
        *,
        input_dim: int,
        latent_dim: int,
        logvar_min: float = -30.0,
        logvar_max: float = 20.0,
        num_views: int = 1,
        view_layout: str = "horizontal",
    ) -> None:
        with torch.random.fork_rng(devices=[]):
            LinearFeatureVAE.__init__(
                self,
                input_dim=input_dim,
                latent_dim=latent_dim,
                logvar_min=logvar_min,
                logvar_max=logvar_max,
                num_views=num_views,
                view_layout=view_layout,
            )
        self._initialize_encoder_only_state()

    def encode(
        self,
        tokens: torch.Tensor,
        *,
        grid_size: tuple[int, int, int],
        sample_posterior: bool,
        posterior_generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        latents, mean, logvar = LinearFeatureVAE.encode(
            self,
            self._mask_input(tokens),
            grid_size=grid_size,
            sample_posterior=sample_posterior,
            posterior_generator=posterior_generator,
        )
        return self._calibrate_posterior(latents, mean, logvar)

    def architecture(self) -> dict[str, int | float | str]:
        return LinearFeatureVAE.architecture(self)

    def extra_repr(self) -> str:
        return (
            f"input_dim={self.input_dim}, latent_dim={self.latent_dim}, "
            f"num_views={self.num_views}, view_layout={self.view_layout!r}, "
            f"input_keep_start={self.input_keep_start}, "
            f"output_calibration={self._has_output_calibration}"
        )
