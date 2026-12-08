# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Keep native camera grids separate until assembling the policy token canvas."""

from __future__ import annotations

import torch
from torch.nn import functional as F


def robotwin_view_shapes(height: int, width: int) -> tuple[tuple[int, int], ...]:
    if height <= 0 or width <= 0 or height % 3 or width % 2:
        raise ValueError("Three-camera canvas requires H divisible by 3 and W by 2.")
    return (
        (2 * height // 3, width),
        (height // 3, width // 2),
        (height // 3, width // 2),
    )


def pool_view_tokens(
    tokens: torch.Tensor,
    *,
    source_grid: tuple[int, int],
    target_grid: tuple[int, int],
) -> torch.Tensor:
    """Pool [B,H*W,D] without mixing channel, batch, camera or time axes."""
    height, width = source_grid
    if tokens.ndim != 3 or tokens.shape[1] != height * width:
        raise ValueError("View tokens do not match the declared native grid.")
    maps = tokens.reshape(tokens.shape[0], height, width, tokens.shape[-1])
    pooled = F.adaptive_avg_pool2d(maps.permute(0, 3, 1, 2).float(), target_grid)
    return pooled.permute(0, 2, 3, 1).reshape(tokens.shape[0], -1, tokens.shape[-1])


def pool_native_robotwin_canvas(
    tokens: torch.Tensor,
    *,
    source_grid: tuple[int, int, int],
    target_grid: tuple[int, int, int],
) -> torch.Tensor:
    """Three equal native grids are stored horizontally, not as an RGB mosaic."""
    frames, height, width = source_grid
    target_frames, target_height, target_width = target_grid
    if frames != target_frames or width % 3:
        raise ValueError("Native camera canvas must preserve time and three views.")
    if tokens.ndim != 3 or tokens.shape[1] != frames * height * width:
        raise ValueError("Native camera token count does not match its grid.")
    shapes = robotwin_view_shapes(target_height, target_width)
    batch, _, channels = tokens.shape
    views = tokens.reshape(batch, frames, height, 3, width // 3, channels)
    views = views.permute(0, 1, 3, 2, 4, 5)
    pooled = []
    for camera, shape in enumerate(shapes):
        values = views[:, :, camera].reshape(
            batch * frames, height * (width // 3), channels
        )
        values = pool_view_tokens(
            values, source_grid=(height, width // 3), target_grid=shape
        )
        pooled.append(values.reshape(batch, frames, *shape, channels))
    canvas = torch.cat((pooled[0], torch.cat(pooled[1:], dim=3)), dim=2)
    return canvas.reshape(
        batch, frames * target_height * target_width, channels
    ).contiguous()


def pool_robotwin_rows(
    rows: torch.Tensor,
    *,
    row_indices: torch.Tensor,
    source_grid: tuple[int, int],
    target_grid: tuple[int, int],
) -> torch.Tensor:
    """Flatten final-grid samples for global statistics; raw rows are slot/view ordered."""
    if rows.shape[0] != row_indices.numel():
        raise ValueError("Each raw feature row needs its original camera index.")
    values = []
    for camera, shape in enumerate(robotwin_view_shapes(*target_grid)):
        selected = rows[row_indices.to(rows.device).remainder(3) == camera]
        if selected.shape[0]:
            values.append(
                pool_view_tokens(
                    selected, source_grid=source_grid, target_grid=shape
                ).reshape(-1, rows.shape[-1])
            )
    if not values:
        return rows.new_empty((0, rows.shape[-1]), dtype=torch.float32)
    return torch.cat(values, dim=0)
