# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""V-JEPA 2.1 camera clips with unresized native compression payloads."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from vr4wam.research.injection.registry import register_teacher
from vr4wam.research.injection.teachers.vjepa21 import VJEPA21Teacher


@register_teacher("vjepa21_native_views")
class VJEPA21NativeViewsTeacher(VJEPA21Teacher):
    """Split robotwin RGB, encode independent blocks, then join native grids."""

    def native_canvas_grid_size(self, num_frames: int) -> tuple[int, int, int]:
        if self.multicam != "per_camera" or self.num_cameras != 3:
            raise ValueError(
                "Native-view V-JEPA 2.1 requires three independent cameras."
            )
        if self.camera_layout != "robotwin" or self.resize_mode != "stretch":
            raise ValueError("Native-view V-JEPA 2.1 requires the AgiBot crop layout.")
        if (
            self.temporal_target_mode != "vae_block"
            or self.current_repeat_frames != 4
            or self.swap_future_blocks
            or self.payload_mode != "latent_grid"
            or self.cache_mode != "off"
        ):
            raise ValueError(
                "Native-view V-JEPA 2.1 requires independent strict blocks."
            )
        if (
            self.input_size != 384
            or self.patch_size != 16
            or self.patch_t != 2
            or self.out_dim != 1408
        ):
            raise ValueError(
                "Native-view V-JEPA 2.1 requires native 24x24, 1408D grids."
            )
        if int(num_frames) not in (1, 3):
            raise ValueError(
                "Native-view V-JEPA 2.1 requires one or three state slots."
            )
        return int(num_frames), 24, 72

    def _encode(self, sample: dict, video_meta: dict) -> torch.Tensor:
        grid = tuple(int(value) for value in video_meta["grid_size"])
        if grid != self.native_canvas_grid_size(grid[0]):
            raise ValueError("V-JEPA 2.1 compression must preserve the native canvas.")
        return super()._encode(sample, video_meta)

    def _volume_to_tokens(
        self,
        cam_volumes: Sequence[torch.Tensor],
        f: int,
        h: int,
        w: int,
        *,
        resample_temporal: bool = True,
    ) -> torch.Tensor:
        if (f, h, w) != self.native_canvas_grid_size(f):
            raise ValueError("V-JEPA 2.1 compression must preserve the native canvas.")
        if len(cam_volumes) != 3 or any(
            volume.ndim != 5 or tuple(volume.shape[1:]) != (self.out_dim, f, 24, 24)
            for volume in cam_volumes
        ):
            raise ValueError(
                "V-JEPA 2.1 compression requires three native block grids."
            )
        # The inherited strict-block encoder already reduced time. Do not resize
        # or apply the RGB mosaic layout until after the compressor.
        canvas = torch.cat(cam_volumes, dim=-1)
        return (
            canvas.permute(0, 2, 3, 4, 1)
            .reshape(canvas.shape[0], f * h * w, self.out_dim)
            .contiguous()
        )
