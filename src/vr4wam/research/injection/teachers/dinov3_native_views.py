# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""DINO camera crops with an unresized, equal-grid compression payload."""

from __future__ import annotations

import torch

from vr4wam.research.injection.registry import register_teacher
from vr4wam.research.injection.teachers.dinov3 import DINOv3Teacher


@register_teacher("dinov3_native_views")
class DINOv3NativeViewsTeacher(DINOv3Teacher):
    """RGB uses the three-camera mosaic; native feature grids stay horizontal."""

    def _backbone_patch_grid(self, frame: torch.Tensor) -> torch.Tensor:
        # FP32 patch convolution otherwise selects batch-dependent TF32 kernels.
        # Keep this precision choice local to the new teacher, not the WAM.
        cudnn = torch.backends.cudnn
        with cudnn.flags(
            enabled=cudnn.enabled,
            benchmark=cudnn.benchmark,
            benchmark_limit=cudnn.benchmark_limit,
            deterministic=cudnn.deterministic,
            allow_tf32=False,
        ):
            return super()._backbone_patch_grid(frame)

    def native_canvas_grid_size(self, num_frames: int) -> tuple[int, int, int]:
        if self.multicam != "per_camera" or self.num_cameras != 3:
            raise ValueError("Native-view DINO requires three independent cameras.")
        if self.camera_layout != "robotwin" or self.resize_mode != "stretch":
            raise ValueError(
                "Native-view DINO requires the AgiBot crop layout."
            )
        if int(num_frames) <= 0:
            raise ValueError("num_frames must be positive.")
        side = self.input_size // self.patch_size
        return int(num_frames), side, 3 * side

    def _assemble_cameras(self, cam_grids, h: int, w: int) -> torch.Tensor:
        if len(cam_grids) != 3 or any(
            tuple(grid.shape[-2:]) != (h, w // 3) for grid in cam_grids
        ):
            raise ValueError("DINO compression must preserve each native patch grid.")
        return torch.cat(cam_grids, dim=-1)
