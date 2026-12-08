# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Frozen and learned projections for generative visual-representation state."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

PCA_ARTIFACT_FORMAT_VERSION = 1
PCA_ARTIFACT_KIND = "centered_pca"


class FrozenPCAProjection(nn.Module):
    """Apply a fixed, mean-centered PCA projection to teacher tokens.

    The mean and components are persistent buffers. They therefore travel with
    the WAM checkpoint even though the projection has no trainable parameters.
    """

    def __init__(
        self,
        *,
        mean: torch.Tensor,
        components: torch.Tensor,
        input_keep_start: int = 0,
        output_calibration: dict[str, torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        mean = torch.as_tensor(mean, dtype=torch.float32).detach().flatten()
        components = torch.as_tensor(components, dtype=torch.float32).detach()
        if mean.ndim != 1 or not mean.numel():
            raise ValueError("PCA mean must be a non-empty rank-1 tensor.")
        if components.ndim != 2:
            raise ValueError("PCA components must have shape [output_dim,input_dim].")
        if int(components.shape[1]) != int(mean.numel()):
            raise ValueError(
                "PCA component input width must match the mean: "
                f"{tuple(components.shape)} vs {tuple(mean.shape)}."
            )
        if not 0 < int(components.shape[0]) <= int(components.shape[1]):
            raise ValueError(
                "PCA output width must lie in [1,input_dim], got "
                f"{tuple(components.shape)}."
            )
        if not torch.isfinite(mean).all() or not torch.isfinite(components).all():
            raise ValueError("PCA mean and components must be finite.")

        self.register_buffer("mean", mean.contiguous(), persistent=True)
        self.register_buffer("components", components.contiguous(), persistent=True)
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
            torch.zeros(1, int(components.shape[0]), dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "output_source_std",
            torch.ones(1, int(components.shape[0]), dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "output_target_mean",
            torch.zeros(1, int(components.shape[0]), dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "output_target_std",
            torch.ones(1, int(components.shape[0]), dtype=torch.float32),
            persistent=True,
        )
        self.artifact_metadata: dict[str, Any] = {}
        self.set_input_keep_start(input_keep_start)
        if output_calibration is not None:
            if not isinstance(output_calibration, dict):
                raise TypeError("PCA output_calibration must be a mapping or null.")
            self.set_output_calibration(
                source_mean=output_calibration.get("source_mean"),
                source_std=output_calibration.get("source_std"),
                target_mean=output_calibration.get("target_mean"),
                target_std=output_calibration.get("target_std"),
            )

    def _apply(self, fn, recurse: bool = True):
        """Move buffers with the module while preserving the fp32 PCA contract."""
        fp32_buffer_names = (
            "mean",
            "components",
            "output_source_mean",
            "output_source_std",
            "output_target_mean",
            "output_target_std",
        )
        fp32_buffers = {name: self._buffers[name] for name in fp32_buffer_names}
        for name in fp32_buffer_names:
            self._buffers[name] = None
        try:
            result = super()._apply(fn, recurse=recurse)
            for name, buffer in fp32_buffers.items():
                transformed = fn(buffer)
                if transformed.dtype != torch.float32:
                    transformed = buffer.to(
                        device=transformed.device,
                        dtype=torch.float32,
                    )
                self._buffers[name] = transformed
        except Exception:
            for name, buffer in fp32_buffers.items():
                self._buffers[name] = buffer
            raise
        return result

    @property
    def input_dim(self) -> int:
        return int(self.components.shape[1])

    @property
    def input_keep_start(self) -> int:
        return int(self._input_keep_start_buffer.item())

    @property
    def _has_output_calibration(self) -> bool:
        return bool(self._output_calibration_enabled.item())

    @property
    def output_dim(self) -> int:
        return int(self.components.shape[0])

    @classmethod
    def from_artifact(cls, path: str | Path) -> FrozenPCAProjection:
        from vr4wam.checkpoint_io import load_checkpoint_payload

        artifact_path = Path(path)
        # .pt (torch.save, read with weights_only) or the released .safetensors file.
        payload = load_checkpoint_payload(artifact_path, weights_only=True)
        if not isinstance(payload, dict):
            raise TypeError(f"PCA artifact must contain a dict, got {type(payload)}.")
        version = int(payload.get("format_version", -1))
        if version != PCA_ARTIFACT_FORMAT_VERSION:
            raise ValueError(
                "Unsupported PCA artifact format_version: "
                f"{version}; expected {PCA_ARTIFACT_FORMAT_VERSION}."
            )
        if payload.get("kind") != PCA_ARTIFACT_KIND:
            raise ValueError(
                f"PCA artifact kind must be {PCA_ARTIFACT_KIND!r}, got "
                f"{payload.get('kind')!r}."
            )
        projection = cls(
            mean=payload.get("mean"),
            components=payload.get("components"),
            input_keep_start=int(payload.get("input_keep_start", 0)),
            output_calibration=payload.get("output_calibration"),
        )
        declared_input = int(payload.get("input_dim", -1))
        declared_output = int(payload.get("output_dim", -1))
        if (declared_input, declared_output) != (
            projection.input_dim,
            projection.output_dim,
        ):
            raise ValueError(
                "PCA artifact dimensions disagree with its tensors: "
                f"declared=({declared_input},{declared_output}), "
                f"actual=({projection.input_dim},{projection.output_dim})."
            )
        metadata = payload.get("metadata", {})
        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError("PCA artifact metadata must be a mapping.")
        projection.artifact_metadata = dict(metadata or {})
        projection.artifact_metadata["artifact_path"] = str(artifact_path)
        projection.eval()
        projection.requires_grad_(False)
        return projection

    @classmethod
    def checkpoint_placeholder(
        cls, *, input_dim: int, output_dim: int
    ) -> FrozenPCAProjection:
        """Build shape-only buffers that a terminal checkpoint must replace."""
        return cls(
            mean=torch.zeros(int(input_dim), dtype=torch.float32),
            components=torch.zeros(
                int(output_dim), int(input_dim), dtype=torch.float32
            ),
        )

    def set_input_keep_start(self, input_keep_start: int) -> None:
        input_keep_start = int(input_keep_start)
        if not 0 <= input_keep_start < self.input_dim:
            raise ValueError(
                "PCA input_keep_start must lie in [0,input_dim), got "
                f"{input_keep_start} for input_dim={self.input_dim}."
            )
        self._input_keep_start_buffer.fill_(input_keep_start)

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
                raise TypeError(f"PCA {name} must be a tensor.")
            value = value.detach().float().reshape(-1)
            if int(value.numel()) != self.output_dim:
                raise ValueError(
                    f"PCA {name} has width {value.numel()}; "
                    f"expected {self.output_dim}."
                )
            if not torch.isfinite(value).all():
                raise ValueError(f"PCA {name} contains non-finite values.")
            if name.endswith("std") and not torch.all(value > 0):
                raise ValueError(f"PCA {name} must be strictly positive.")
            getattr(self, name).copy_(value.view(1, -1))
        self._output_calibration_enabled.fill_(True)

    def forward(self, tokens: torch.Tensor, *, calibrate: bool = True) -> torch.Tensor:
        if tokens.ndim < 2 or int(tokens.shape[-1]) != self.input_dim:
            raise ValueError(
                f"PCA input must end in width {self.input_dim}, got "
                f"{tuple(tokens.shape)}."
            )
        # Teacher/cache values and the PCA artifact are fp32. Keep the fixed
        # projection in fp32, then let the caller cast the compact state once.
        work = tokens.to(device=self.mean.device, dtype=torch.float32)
        mean = self.mean.to(dtype=torch.float32)
        components = self.components.to(dtype=torch.float32)
        centered = work - mean
        if self.input_keep_start:
            centered = centered.clone()
            centered[..., : self.input_keep_start] = 0
        projected = torch.matmul(centered, components.transpose(0, 1))
        return self.calibrate_output(projected) if calibrate else projected

    def calibrate_output(self, projected: torch.Tensor) -> torch.Tensor:
        """Apply the fixed affine calibration after an optional spatial reduction."""
        if self._has_output_calibration:
            projected = (
                (projected - self.output_source_mean)
                / self.output_source_std.clamp_min(1e-8)
                * self.output_target_std
                + self.output_target_mean
            )
        return projected

    def extra_repr(self) -> str:
        return (
            f"input_dim={self.input_dim}, output_dim={self.output_dim}, "
            f"input_keep_start={self.input_keep_start}, "
            f"output_calibration={self._has_output_calibration}"
        )


class LearnedLinearProjection(nn.Module):
    """Jointly learned linear bottleneck for online visual-state encoders."""

    def __init__(self, *, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self._input_dim = int(input_dim)
        self._output_dim = int(output_dim)
        if self._input_dim <= 0 or self._output_dim <= 0:
            raise ValueError("Projection dimensions must be positive.")
        if self._output_dim > self._input_dim:
            raise ValueError(
                "Learned state projection must be a bottleneck: "
                f"output_dim={self._output_dim} > input_dim={self._input_dim}."
            )
        self.linear = nn.Linear(self._input_dim, self._output_dim)

    @property
    def input_dim(self) -> int:
        return self._input_dim

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim < 2 or int(tokens.shape[-1]) != self.input_dim:
            raise ValueError(
                f"Learned projection input must end in width {self.input_dim}, got "
                f"{tuple(tokens.shape)}."
            )
        return self.linear(
            tokens.to(device=self.linear.weight.device, dtype=self.linear.weight.dtype)
        )

    def extra_repr(self) -> str:
        return f"input_dim={self.input_dim}, output_dim={self.output_dim}"


def build_pca_artifact(
    *,
    features: torch.Tensor,
    output_dim: int,
    source: dict[str, Any] | None = None,
    input_keep_start: int = 0,
    output_calibration: dict[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Fit deterministic centered PCA to a sampled ``[N,D]`` feature matrix."""
    if features.ndim != 2:
        raise ValueError(f"PCA features must be [N,D], got {tuple(features.shape)}.")
    count, input_dim = (int(value) for value in features.shape)
    output_dim = int(output_dim)
    if count < 2:
        raise ValueError("PCA requires at least two sampled feature tokens.")
    if not 0 < output_dim <= min(input_dim, count - 1):
        raise ValueError(
            "PCA output_dim must lie in [1,min(input_dim,N-1)], got "
            f"output_dim={output_dim}, shape={tuple(features.shape)}."
        )
    features = features.detach().to(device="cpu", dtype=torch.float32)
    if not torch.isfinite(features).all():
        raise ValueError("PCA samples contain non-finite values.")

    mean = features.mean(dim=0)
    centered = features - mean
    covariance = centered.transpose(0, 1).matmul(centered)
    covariance.div_(count - 1)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance.to(torch.float64))
    order = torch.argsort(eigenvalues, descending=True)[:output_dim]
    selected_values = eigenvalues.index_select(0, order).clamp_min_(0.0)
    components = eigenvectors.index_select(1, order).transpose(0, 1)

    # Fix each eigenvector's arbitrary sign so repeated fits serialize equally.
    pivots = components.abs().argmax(dim=1, keepdim=True)
    signs = components.gather(1, pivots).sign()
    signs[signs == 0] = 1
    components = (components * signs).to(torch.float32).contiguous()
    total_variance = eigenvalues.clamp_min(0.0).sum()
    if float(total_variance) > 0.0:
        variance_ratio = selected_values / total_variance
    else:
        variance_ratio = torch.zeros_like(selected_values)

    return {
        "format_version": PCA_ARTIFACT_FORMAT_VERSION,
        "kind": PCA_ARTIFACT_KIND,
        "input_dim": input_dim,
        "output_dim": output_dim,
        "sample_count": count,
        "mean": mean.contiguous(),
        "components": components,
        "explained_variance": selected_values.to(torch.float32).contiguous(),
        "explained_variance_ratio": variance_ratio.to(torch.float32).contiguous(),
        "input_keep_start": int(input_keep_start),
        "output_calibration": output_calibration,
        "source": dict(source or {}),
    }


def build_randomized_pca_artifact(
    *,
    features: torch.Tensor,
    output_dim: int,
    source: dict[str, Any] | None,
    device: torch.device,
    seed: int,
    niter: int = 4,
    output_zscore: bool = True,
) -> dict[str, Any]:
    """Fit deterministic low-rank PCA and optionally standardize its outputs."""

    if features.ndim != 2:
        raise ValueError(f"PCA features must be [N,D], got {tuple(features.shape)}.")
    count, input_dim = (int(value) for value in features.shape)
    output_dim = int(output_dim)
    if not 0 < output_dim <= min(input_dim, count - 1):
        raise ValueError(
            "PCA output_dim must lie in [1,min(input_dim,N-1)], got "
            f"output_dim={output_dim}, shape={tuple(features.shape)}."
        )
    if int(niter) <= 0:
        raise ValueError("PCA power-iteration count must be positive.")
    work = features.detach().to(device=device, dtype=torch.float32)
    if not torch.isfinite(work).all():
        raise ValueError("PCA samples contain non-finite values.")
    mean = work.mean(dim=0)
    rng_devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=rng_devices):
        torch.manual_seed(int(seed))
        _, singular_values, vectors = torch.pca_lowrank(
            work,
            q=output_dim,
            center=True,
            niter=int(niter),
        )
    components = vectors.transpose(0, 1)
    pivots = components.abs().argmax(dim=1, keepdim=True)
    signs = components.gather(1, pivots).sign()
    signs[signs == 0] = 1
    components = components * signs
    explained_variance = singular_values.square() / float(count - 1)
    total_variance = work.var(dim=0, unbiased=True).sum().clamp_min(1e-12)
    output_calibration = None
    if output_zscore:
        projected = (work - mean) @ components.transpose(0, 1)
        output_calibration = {
            "source_mean": projected.mean(dim=0).float().cpu().contiguous(),
            "source_std": projected.std(dim=0, unbiased=False)
            .clamp_min(1e-6)
            .float()
            .cpu()
            .contiguous(),
            "target_mean": torch.zeros(output_dim, dtype=torch.float32),
            "target_std": torch.ones(output_dim, dtype=torch.float32),
        }
    pca_source = dict(source or {})
    pca_source.update(
        {
            "algorithm": "torch.pca_lowrank",
            "power_iterations": int(niter),
            "random_seed": int(seed),
            "fit_device": str(device),
            "output_calibration": "per_channel_zscore" if output_zscore else "none",
        }
    )
    return {
        "format_version": PCA_ARTIFACT_FORMAT_VERSION,
        "kind": PCA_ARTIFACT_KIND,
        "input_dim": input_dim,
        "output_dim": output_dim,
        "sample_count": count,
        "mean": mean.float().cpu().contiguous(),
        "components": components.float().cpu().contiguous(),
        "explained_variance": explained_variance.float().cpu().contiguous(),
        "explained_variance_ratio": (explained_variance / total_variance)
        .float()
        .cpu()
        .contiguous(),
        "input_keep_start": 0,
        "output_calibration": output_calibration,
        "source": pca_source,
    }
