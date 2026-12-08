# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Full-cache PCA fitting for frozen single-space visual adapters."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import torch
import torch.distributed as dist

from vr4wam.models.wan22.state_projection import (
    PCA_ARTIFACT_FORMAT_VERSION,
    PCA_ARTIFACT_KIND,
)

ProgressCallback = Callable[[str, int, int], None]


def _dataset_layout(dataset: Any) -> tuple[int, int, int]:
    row_count = len(dataset)
    if row_count <= 0:
        raise ValueError("Raw PCA cache contains no training rows.")
    first = dataset[0]
    if not isinstance(first, torch.Tensor) or first.ndim != 2:
        shape = tuple(first.shape) if isinstance(first, torch.Tensor) else type(first)
        raise ValueError(f"Raw feature row must be [N,D], got {shape}.")
    tokens_per_row, input_dim = (int(value) for value in first.shape)
    if tokens_per_row <= 0 or input_dim <= 0:
        raise ValueError(
            f"Raw feature row must be non-empty, got {tuple(first.shape)}."
        )
    return row_count, tokens_per_row, input_dim


def iter_full_cache_token_batches(
    dataset: Any,
    *,
    batch_tokens: int,
    row_start: int = 0,
    row_end: int | None = None,
) -> Iterator[tuple[torch.Tensor, int, int]]:
    """Yield every cached token exactly once in deterministic row order."""

    row_count, tokens_per_row, input_dim = _dataset_layout(dataset)
    batch_tokens = int(batch_tokens)
    if batch_tokens <= 0:
        raise ValueError("PCA batch_tokens must be positive.")
    rows_per_batch = max(1, batch_tokens // tokens_per_row)
    row_end = row_count if row_end is None else int(row_end)
    if not 0 <= row_start <= row_end <= row_count:
        raise ValueError("Invalid PCA row partition.")
    total_tokens = (row_end - row_start) * tokens_per_row
    processed = 0
    for start in range(row_start, row_end, rows_per_batch):
        rows: list[torch.Tensor] = []
        for row_index in range(start, min(start + rows_per_batch, row_end)):
            row = dataset[row_index]
            if not isinstance(row, torch.Tensor) or tuple(row.shape) != (
                tokens_per_row,
                input_dim,
            ):
                shape = tuple(row.shape) if isinstance(row, torch.Tensor) else type(row)
                raise ValueError(
                    f"Raw feature row {row_index} shape drifted to {shape}; expected "
                    f"({tokens_per_row},{input_dim})."
                )
            rows.append(row)
        batch = torch.stack(rows, dim=0).reshape(-1, input_dim).contiguous()
        processed += int(batch.shape[0])
        yield batch, processed, total_tokens


def _merge_covariance_moments(
    *,
    count: int,
    mean: torch.Tensor | None,
    m2: torch.Tensor | None,
    batch_count: int,
    batch_mean: torch.Tensor,
    batch_m2: torch.Tensor,
) -> tuple[int, torch.Tensor, torch.Tensor]:
    if count == 0:
        return batch_count, batch_mean.clone(), batch_m2.clone()
    assert mean is not None and m2 is not None
    total = count + batch_count
    delta = batch_mean - mean
    correction = torch.outer(delta, delta) * (count * batch_count / total)
    return (
        total,
        mean + delta * (batch_count / total),
        m2 + batch_m2 + correction,
    )


def _merge_variance_moments(
    *,
    count: int,
    mean: torch.Tensor | None,
    m2: torch.Tensor | None,
    batch_count: int,
    batch_mean: torch.Tensor,
    batch_m2: torch.Tensor,
) -> tuple[int, torch.Tensor, torch.Tensor]:
    if count == 0:
        return batch_count, batch_mean.clone(), batch_m2.clone()
    assert mean is not None and m2 is not None
    total = count + batch_count
    delta = batch_mean - mean
    correction = delta.square() * (count * batch_count / total)
    return (
        total,
        mean + delta * (batch_count / total),
        m2 + batch_m2 + correction,
    )


def _report_progress(
    callback: ProgressCallback | None,
    *,
    phase: str,
    processed: int,
    total: int,
    batch_index: int,
) -> None:
    if callback is not None and (batch_index % 32 == 0 or processed == total):
        callback(phase, processed, total)


def _distributed_moments(count, mean, m2, group=None):
    """Merge centered FP64 CPU moments without subtracting large raw moments."""
    total = torch.tensor(count, dtype=torch.int64)
    dist.all_reduce(total, group=group)
    total_count = int(total.item())
    if total_count <= 0:
        raise ValueError("No tokens across PCA partitions.")
    global_mean = mean * (count / total_count)
    dist.all_reduce(global_mean, group=group)
    delta = mean - global_mean
    correction = delta.square() if m2.ndim == 1 else torch.outer(delta, delta)
    global_m2 = m2 + correction * count
    dist.all_reduce(global_m2, group=group)
    return total_count, global_mean, global_m2


def _principal_components(mean, m2, count, output_dim):
    covariance = (m2 + m2.transpose(0, 1)) / (2.0 * (count - 1))
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    order = torch.argsort(eigenvalues, descending=True)[:output_dim]
    selected_values = eigenvalues.index_select(0, order).clamp_min(0.0)
    components = eigenvectors.index_select(1, order).transpose(0, 1)
    pivots = components.abs().argmax(dim=1, keepdim=True)
    signs = components.gather(1, pivots).sign()
    signs[signs == 0] = 1
    return (
        mean.to(torch.float32).contiguous(),
        (components * signs).to(torch.float32).contiguous(),
        selected_values,
        eigenvalues.clamp_min(0.0).sum().clamp_min(1e-12),
    )


@torch.no_grad()
def fit_full_cache_pca_artifact(
    *,
    dataset: Any,
    output_dim: int,
    source: dict[str, Any] | None,
    device: torch.device,
    batch_tokens: int = 8192,
    output_zscore: bool = True,
    calibration_transform: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
    progress: ProgressCallback | None = None,
    distributed: bool = False,
) -> dict[str, Any]:
    """Fit exact top components from all cached training tokens.

    Each batch is centered before its FP32 Gram matrix is formed. Batch moments
    are then merged into FP64 CPU accumulators, avoiding the catastrophic
    cancellation of ``sum(x x^T) - n mean mean^T`` on large caches.
    """

    row_count, tokens_per_row, input_dim = _dataset_layout(dataset)
    if calibration_transform is not None and not output_zscore:
        raise ValueError("A PCA calibration transform requires output_zscore=True.")
    output_dim = int(output_dim)
    total_tokens = row_count * tokens_per_row
    if not 0 < output_dim <= min(input_dim, total_tokens - 1):
        raise ValueError(
            "PCA output_dim must lie in [1,min(input_dim,N-1)], got "
            f"output_dim={output_dim}, tokens={total_tokens}, input_dim={input_dim}."
        )
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested PCA device {device}, but CUDA is unavailable.")
    rank, world_size = 0, 1
    if distributed:
        if not dist.is_initialized() or dist.get_backend() != "gloo":
            raise ValueError("Distributed PCA requires an initialized Gloo group.")
        rank, world_size = dist.get_rank(), dist.get_world_size()
    if batch_tokens <= 0:
        raise ValueError("PCA batch_tokens must be positive.")
    # Partition whole batches, preserving serial batch centering and row locality.
    rows_per_batch = max(1, batch_tokens // tokens_per_row)
    batches = (row_count + rows_per_batch - 1) // rows_per_batch
    row_start = min(row_count, (batches * rank // world_size) * rows_per_batch)
    row_end = min(row_count, (batches * (rank + 1) // world_size) * rows_per_batch)

    def token_batches():
        return iter_full_cache_token_batches(
            dataset, batch_tokens=batch_tokens, row_start=row_start, row_end=row_end,
        )

    previous_tf32 = None
    if device.type == "cuda":
        previous_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        count = 0
        mean: torch.Tensor | None = None
        m2: torch.Tensor | None = None
        for batch_index, (batch, processed, total) in enumerate(
            token_batches(),
            start=1,
        ):
            work = batch.to(device=device, dtype=torch.float32, non_blocking=True)
            if not torch.isfinite(work).all():
                raise ValueError("Raw PCA cache contains non-finite feature tokens.")
            batch_count = int(work.shape[0])
            batch_mean_device = work.mean(dim=0)
            centered = work - batch_mean_device
            batch_m2_device = centered.transpose(0, 1).matmul(centered)
            count, mean, m2 = _merge_covariance_moments(
                count=count,
                mean=mean,
                m2=m2,
                batch_count=batch_count,
                batch_mean=batch_mean_device.to(device="cpu", dtype=torch.float64),
                batch_m2=batch_m2_device.to(device="cpu", dtype=torch.float64),
            )
            _report_progress(
                progress,
                phase="covariance",
                processed=processed,
                total=total,
                batch_index=batch_index,
            )
        if distributed:
            if count == 0:
                mean = torch.zeros(input_dim, dtype=torch.float64)
                m2 = torch.zeros(input_dim, input_dim, dtype=torch.float64)
            count, mean, m2 = _distributed_moments(count, mean, m2)
        assert mean is not None and m2 is not None
        if count != total_tokens:
            raise RuntimeError(f"PCA consumed {count} tokens; expected {total_tokens}.")

        basis = [_principal_components(mean, m2, count, output_dim) if rank == 0 else None]
        if distributed:
            dist.broadcast_object_list(basis, src=0)
        mean_fp32, components, selected_values, total_variance = basis[0]
        del m2

        output_calibration = None
        if output_zscore:
            projection_mean = mean_fp32.to(device=device)
            projection_components = components.to(device=device)
            projected_count = 0
            projected_mean: torch.Tensor | None = None
            projected_m2: torch.Tensor | None = None
            for batch_index, (batch, processed, total) in enumerate(
                token_batches(),
                start=1,
            ):
                work = batch.to(device=device, dtype=torch.float32, non_blocking=True)
                projected = (work - projection_mean).matmul(
                    projection_components.transpose(0, 1)
                )
                if calibration_transform is not None:
                    batch_row_start = row_start + (processed - int(work.shape[0])) // tokens_per_row
                    projected = calibration_transform(
                        projected.reshape(-1, tokens_per_row, output_dim), batch_row_start
                    )
                    if projected.ndim != 2 or projected.shape[1] != output_dim:
                        raise ValueError("PCA calibration transform must return [N,output_dim].")
                batch_count = int(projected.shape[0])
                batch_mean_device = projected.mean(dim=0)
                centered = projected - batch_mean_device
                batch_m2_device = centered.square().sum(dim=0)
                projected_count, projected_mean, projected_m2 = _merge_variance_moments(
                    count=projected_count,
                    mean=projected_mean,
                    m2=projected_m2,
                    batch_count=batch_count,
                    batch_mean=batch_mean_device.to(device="cpu", dtype=torch.float64),
                    batch_m2=batch_m2_device.to(device="cpu", dtype=torch.float64),
                )
                _report_progress(
                    progress,
                    phase="calibration",
                    processed=processed,
                    total=total,
                    batch_index=batch_index,
                )
            if distributed:
                if projected_count == 0:
                    projected_mean = torch.zeros(output_dim, dtype=torch.float64)
                    projected_m2 = torch.zeros(output_dim, dtype=torch.float64)
                projected_count, projected_mean, projected_m2 = _distributed_moments(
                    projected_count, projected_mean, projected_m2,
                )
            assert projected_mean is not None and projected_m2 is not None
            if calibration_transform is None and projected_count != count:
                raise RuntimeError(
                    "PCA output calibration did not consume the full training cache."
                )
            output_calibration = {
                "source_mean": projected_mean.to(torch.float32).contiguous(),
                "source_std": (projected_m2 / projected_count)
                .sqrt()
                .clamp_min(1e-6)
                .to(torch.float32)
                .contiguous(),
                "target_mean": torch.zeros(output_dim, dtype=torch.float32),
                "target_std": torch.ones(output_dim, dtype=torch.float32),
            }
    finally:
        if previous_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = previous_tf32

    pca_source = dict(source or {})
    pca_source.update(
        {
            "algorithm": "full_cache_covariance_eigh",
            "fit_scope": "all_training_cache_tokens",
            "fit_token_count": count,
            "batch_tokens": int(batch_tokens),
            "batch_gram_dtype": "float32",
            "moment_accumulation_dtype": "float64",
            "eigensolver": "torch.linalg.eigh_float64_cpu",
            "fit_device": str(device),
            "output_calibration": (
                "full_cache_per_channel_zscore" if output_zscore else "none"
            ),
        }
    )
    if distributed:
        pca_source["fit_world_size"] = world_size
        pca_source["partition"] = "contiguous_complete_batches"
    if calibration_transform is not None:
        pca_source["output_calibration"] = "pooled_training_grid_per_channel_zscore"
        pca_source["calibration_token_count"] = projected_count
    return {
        "format_version": PCA_ARTIFACT_FORMAT_VERSION,
        "kind": PCA_ARTIFACT_KIND,
        "input_dim": input_dim,
        "output_dim": output_dim,
        # Kept for compatibility with the existing PCA artifact reader.
        "sample_count": count,
        "fit_token_count": count,
        "mean": mean_fp32,
        "components": components,
        "explained_variance": selected_values.to(torch.float32).contiguous(),
        "explained_variance_ratio": (selected_values / total_variance)
        .to(torch.float32)
        .contiguous(),
        "input_keep_start": 0,
        "output_calibration": output_calibration,
        "source": pca_source,
    }


class StreamedPCAMoments:
    """Token moments accumulated while features are extracted, without a raw cache.

    Each added batch is centered before its FP32 Gram matrix is formed and merged
    into FP64 CPU moments, as in ``fit_full_cache_pca_artifact``. Calibration rows
    (for example the pooled policy grid) keep their own raw moments: projection and
    average pooling are linear, so the projected per-channel mean and variance follow
    in closed form and no second extraction pass is needed.
    """

    def __init__(self, input_dim: int, *, separate_calibration: bool):
        self.input_dim = int(input_dim)
        self.separate_calibration = bool(separate_calibration)
        self.tokens: tuple[int, torch.Tensor | None, torch.Tensor | None] = (0, None, None)
        self.calibration: tuple[int, torch.Tensor | None, torch.Tensor | None] = (0, None, None)

    def _merge(self, state, batch: torch.Tensor):
        if batch.ndim != 2 or int(batch.shape[1]) != self.input_dim:
            raise ValueError(f"PCA batch must be [N,{self.input_dim}], got {tuple(batch.shape)}.")
        work = batch.to(dtype=torch.float32)
        if not torch.isfinite(work).all():
            raise ValueError("PCA stream contains non-finite feature tokens.")
        batch_mean = work.mean(dim=0)
        centered = work - batch_mean
        count, mean, m2 = _merge_covariance_moments(
            count=state[0],
            mean=state[1],
            m2=state[2],
            batch_count=int(work.shape[0]),
            batch_mean=batch_mean.to(device="cpu", dtype=torch.float64),
            batch_m2=centered.transpose(0, 1).matmul(centered).to(device="cpu", dtype=torch.float64),
        )
        return count, mean, m2

    @torch.no_grad()
    def add(self, tokens: torch.Tensor, calibration: torch.Tensor | None = None) -> None:
        if (calibration is not None) != self.separate_calibration:
            raise ValueError("Pass calibration rows exactly when the stream keeps them separately.")
        previous_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            self.tokens = self._merge(self.tokens, tokens)
            if calibration is not None:
                self.calibration = self._merge(self.calibration, calibration)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous_tf32


@torch.no_grad()
def fit_streamed_pca_artifact(
    moments: StreamedPCAMoments,
    *,
    output_dim: int,
    expected_tokens: int,
    source: dict[str, Any] | None,
    distributed: bool = False,
    group=None,
) -> dict[str, Any] | None:
    """Same artifact as ``fit_full_cache_pca_artifact`` with output z-score, from streamed moments.

    Returns the artifact on rank 0 and ``None`` on the other ranks.
    """

    input_dim = moments.input_dim
    states = {"tokens": moments.tokens}
    if moments.separate_calibration:
        states["calibration"] = moments.calibration
    for name, (count, mean, m2) in list(states.items()):
        if mean is None:
            mean = torch.zeros(input_dim, dtype=torch.float64)
            m2 = torch.zeros(input_dim, input_dim, dtype=torch.float64)
        states[name] = (
            _distributed_moments(count, mean, m2, group=group) if distributed else (count, mean, m2)
        )
    count, mean, m2 = states["tokens"]
    if count != int(expected_tokens):
        raise RuntimeError(f"PCA consumed {count} tokens; expected {int(expected_tokens)}.")
    output_dim = int(output_dim)
    if not 0 < output_dim <= min(input_dim, count - 1):
        raise ValueError(f"PCA output_dim {output_dim} is invalid for {count} tokens of width {input_dim}.")
    if distributed and dist.get_rank(group) != 0:
        return None
    mean_fp32, components, selected_values, total_variance = _principal_components(
        mean, m2, count, output_dim
    )
    calibration_count, calibration_mean, calibration_m2 = states.get("calibration", states["tokens"])
    weights = components.to(torch.float64)
    projected_mean = (calibration_mean - mean_fp32.to(torch.float64)).matmul(weights.transpose(0, 1))
    projected_variance = (weights.matmul(calibration_m2 / calibration_count) * weights).sum(dim=1)
    pca_source = dict(source or {})
    pca_source.update(
        {
            "algorithm": "full_cache_covariance_eigh",
            "fit_scope": "all_training_tokens_streamed_without_raw_cache",
            "fit_token_count": count,
            "batch_gram_dtype": "float32",
            "moment_accumulation_dtype": "float64",
            "eigensolver": "torch.linalg.eigh_float64_cpu",
            "output_calibration": (
                "pooled_training_grid_per_channel_zscore"
                if moments.separate_calibration
                else "full_cache_per_channel_zscore"
            ),
            "output_calibration_method": "closed_form_from_streamed_fp64_moments",
            "calibration_token_count": calibration_count,
        }
    )
    if distributed:
        pca_source["fit_world_size"] = dist.get_world_size(group)
    return {
        "format_version": PCA_ARTIFACT_FORMAT_VERSION,
        "kind": PCA_ARTIFACT_KIND,
        "input_dim": input_dim,
        "output_dim": output_dim,
        "sample_count": count,
        "fit_token_count": count,
        "mean": mean_fp32,
        "components": components,
        "explained_variance": selected_values.to(torch.float32).contiguous(),
        "explained_variance_ratio": (selected_values / total_variance).to(torch.float32).contiguous(),
        "input_keep_start": 0,
        "output_calibration": {
            "source_mean": projected_mean.to(torch.float32).contiguous(),
            "source_std": projected_variance.clamp_min(0.0).sqrt().clamp_min(1e-6).to(torch.float32).contiguous(),
            "target_mean": torch.zeros(output_dim, dtype=torch.float32),
            "target_std": torch.ones(output_dim, dtype=torch.float32),
        },
        "source": pca_source,
    }
