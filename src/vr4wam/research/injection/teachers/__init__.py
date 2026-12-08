# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Frozen visual encoders (teachers ``Φ``) that produce the states of the world–action model.

Each teacher consumes the raw RGB ``sample['video']`` ``[B, 3, T, H, W]`` plus the
video-token ``video_meta`` and returns frozen features ``z_Φ`` of shape
``[B, f*h*w, out_dim]`` in ``(f h w)`` flattened order (matching the MoT video
token order). Concrete teachers register themselves by name on import via
:func:`vr4wam.research.injection.registry.register_teacher`; importing this package
populates the registry without loading any encoder weights.
"""

from __future__ import annotations

from vr4wam.research.injection.teachers.base import Teacher
from vr4wam.research.injection.teachers.d4rt import D4RTTeacher
from vr4wam.research.injection.teachers.dinov2 import DINOv2Teacher
from vr4wam.research.injection.teachers.dinov3 import DINOv3Teacher
from vr4wam.research.injection.teachers.dinov3_native_views import (
    DINOv3NativeViewsTeacher,
)
from vr4wam.research.injection.teachers.native_tokenizer import (
    NativeTokenizerLatentTeacher,
    NativeTokenizerRobotwinTeacher,
    NativeTokenizerTeacher,
    TokenizerLatentNativeViewsTeacher,
)
from vr4wam.research.injection.teachers.siglip import SiglipTeacher
from vr4wam.research.injection.teachers.siglip_native_views import SiglipNativeViewsTeacher
from vr4wam.research.injection.teachers.single_space_repa import (
    SingleSpaceRepaTeacher,
)
from vr4wam.research.injection.teachers.vggt import VGGTOmegaTeacher
from vr4wam.research.injection.teachers.vggt_native_views import VGGTOmegaNativeViewsTeacher
from vr4wam.research.injection.teachers.vjepa2 import VJEPA2Teacher
from vr4wam.research.injection.teachers.vjepa21 import VJEPA21Teacher
from vr4wam.research.injection.teachers.vjepa21_native_views import (
    VJEPA21NativeViewsTeacher,
)
from vr4wam.research.injection.teachers.wan_vae_native_views import (
    WanVAENativeViewsTeacher,
)

__all__ = [
    "D4RTTeacher",
    "DINOv2Teacher",
    "DINOv3NativeViewsTeacher",
    "DINOv3Teacher",
    "NativeTokenizerLatentTeacher",
    "NativeTokenizerRobotwinTeacher",
    "NativeTokenizerTeacher",
    "SiglipNativeViewsTeacher",
    "SiglipTeacher",
    "SingleSpaceRepaTeacher",
    "Teacher",
    "TokenizerLatentNativeViewsTeacher",
    "VGGTOmegaTeacher",
    "VGGTOmegaNativeViewsTeacher",
    "VJEPA2Teacher",
    "VJEPA21NativeViewsTeacher",
    "VJEPA21Teacher",
    "WanVAENativeViewsTeacher",
]
