# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""SigLIP camera crops with unresized native grids for AgiBot compression."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from vr4wam.research.injection.registry import register_teacher
from vr4wam.research.injection.teachers.siglip import SiglipTeacher


@register_teacher("siglip_native_views")
class SiglipNativeViewsTeacher(SiglipTeacher):
    """Reuse SigLIP post-norm readouts; join native grids before S-VAE pooling."""

    def _backbone_patch_grid(self, frame: torch.Tensor) -> torch.Tensor:
        # Current and grouped future crops use different batch sizes. Keep FP32
        # convolution/GEMM precision and SDPA backend fixed, then restore the caller.
        cudnn = torch.backends.cudnn
        matmul_precision = torch.get_float32_matmul_precision()
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            with cudnn.flags(
                enabled=cudnn.enabled,
                benchmark=cudnn.benchmark,
                benchmark_limit=cudnn.benchmark_limit,
                deterministic=cudnn.deterministic,
                allow_tf32=False,
            ), sdpa_kernel(SDPBackend.MATH):
                return super()._backbone_patch_grid(frame)
        finally:
            torch.set_float32_matmul_precision(matmul_precision)

    def native_canvas_grid_size(self, num_frames: int) -> tuple[int, int, int]:
        if (
            self.multicam != "per_camera"
            or self.num_cameras != 3
            or self.camera_layout != "robotwin"
            or self.resize_mode != "stretch"
        ):
            raise ValueError("Native-view SigLIP requires three independent AgiBot cameras.")
        if (
            self.input_size != 256
            or self.patch_size != 16
            or self.out_dim != 4096
            or self.intermediate_layers != (5, 11, 17, 23)
        ):
            raise ValueError("Native-view SigLIP requires four-layer 4096D, 16x16 grids.")
        if self.frame_target_mode != "block_mean" or self.cache_mode != "off" or self.trainable:
            raise ValueError("Native-view SigLIP requires frozen online strict-block means.")
        if int(num_frames) not in (1, 3):
            raise ValueError("Native-view SigLIP requires one or three state slots.")
        return int(num_frames), 16, 48

    def _encode(self, sample: dict, video_meta: dict) -> torch.Tensor:
        grid = tuple(int(value) for value in video_meta["grid_size"])
        if grid != self.native_canvas_grid_size(grid[0]):
            raise ValueError("SigLIP compression must preserve the native canvas.")
        return super()._encode(sample, video_meta)

    def _assemble_cameras(
        self, cam_grids: Sequence[torch.Tensor], h: int, w: int
    ) -> torch.Tensor:
        if (h, w) != self.native_canvas_grid_size(1)[1:] or len(cam_grids) != 3 or any(
            grid.ndim != 4 or tuple(grid.shape[1:]) != (self.out_dim, 16, 16)
            for grid in cam_grids
        ):
            raise ValueError("SigLIP compression requires three native camera grids.")
        return torch.cat(cam_grids, dim=-1)
