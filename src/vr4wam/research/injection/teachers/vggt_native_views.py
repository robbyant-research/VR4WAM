# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""VGGT-Omega temporal targets on unpooled AgiBot camera grids."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from vr4wam.research.injection.registry import register_teacher
from vr4wam.research.injection.teachers.vggt import VGGTOmegaTeacher


@register_teacher("vggt_native_views")
class VGGTOmegaNativeViewsTeacher(VGGTOmegaTeacher):
    """Reuse Omega's strict-block encoder, preserving each native 32x32 grid."""

    def native_canvas_grid_size(self, num_frames: int) -> tuple[int, int, int]:
        if (
            self.multicam != "per_camera"
            or self.num_cameras != 3
            or self.camera_layout != "robotwin"
            or self.resize_mode != "stretch"
            or self.temporal_mode != "vae_block"
            or self.current_repeat_views != 4
            or self.cache_mode != "off"
            or self.input_size != 512
            or self.patch_size != 16
            or self.out_dim != 2048
            or list(self.feature_layers) != [11]
            or self.feature_stream != "both"
        ):
            raise ValueError(
                "AgiBot Omega requires native L11/both independent strict blocks"
            )
        if int(num_frames) not in (1, 3):
            raise ValueError("AgiBot Omega requires one or three state slots")
        return int(num_frames), 32, 96

    def _encode(self, sample: dict, video_meta: dict) -> torch.Tensor:
        grid = tuple(int(value) for value in video_meta["grid_size"])
        if grid != self.native_canvas_grid_size(grid[0]):
            raise ValueError("Omega compression must preserve the native camera canvas")
        return super()._encode(sample, video_meta)

    def _assemble_cameras(
        self, cam_grids: Sequence[torch.Tensor], h: int, w: int
    ) -> torch.Tensor:
        if (h, w) != self.native_canvas_grid_size(1)[1:]:
            raise ValueError("Omega compression cannot resize before the interface")
        if len(cam_grids) != 3 or any(
            grid.ndim != 4 or tuple(grid.shape[1:]) != (2048, 32, 32)
            for grid in cam_grids
        ):
            raise ValueError("Omega requires three native 2048D camera grids")
        return torch.cat(list(cam_grids), dim=-1)
