# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Teacher base class: a frozen visual encoder Φ.

Every concrete teacher under :mod:`vr4wam.research.injection.teachers` subclasses
:class:`Teacher`. The contract for a frozen teacher ``Φ`` is:

* attribute ``out_dim: int`` — the teacher feature width ``d``;
* ``encode(sample, video_meta) -> Tensor`` of shape ``[B, f*h*w, out_dim]`` in
  ``(f h w)`` flattened order (matching the MoT video token order), computed
  under ``torch.no_grad`` and returned **without** grad. The teacher is always
  frozen (``eval`` + ``requires_grad_(False)``); only the coupling ``C`` trains.

``sample['video']`` is raw RGB ``[B, 3, T, H, W]`` (already multi-camera
concatenated by the dataset); teachers that consume it must use the Wan2.2 VAE
temporal mapping (1+4k: latent frame 0 -> RGB index 0; latent frame ``t>=1`` ->
RGB index ``1 + 4*(t-1)``) to align their per-frame features with the ``f``
latent frames in ``video_meta['grid_size']``.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from vr4wam.utils.logging_config import get_logger

logger = get_logger(__name__)


class Teacher(nn.Module):
    """Frozen vision-foundation-model teacher Φ.

    Subclasses implement :meth:`_encode` and set ``out_dim`` (the teacher
    feature width ``d``). The teacher is always frozen: :meth:`encode` runs under
    ``torch.no_grad`` and returns ``z_Φ`` of shape ``[B, f*h*w, out_dim]`` in
    ``(f h w)`` flattened order.
    """

    out_dim: int

    def __init__(self, out_dim: int) -> None:
        super().__init__()
        self.out_dim = int(out_dim)

    def _encode(self, sample: dict, video_meta: dict) -> torch.Tensor:
        raise NotImplementedError("Teacher subclasses must implement `_encode`.")

    def supports_latent_frame_subset(self) -> bool:
        """Whether independent latent-frame targets may be computed sparsely."""
        return False

    @torch.no_grad()
    def encode(self, sample: dict, video_meta: dict) -> torch.Tensor:
        """Return frozen teacher features ``z_Φ`` of shape ``[B, f*h*w, out_dim]``.

        Tokens are in ``(f h w)`` flattened order to match the MoT video token
        order. Runs under ``torch.no_grad``; the returned tensor is detached.

        The backbone forward runs with autocast **disabled**: ``training_loss``
        executes inside the trainer's bf16 autocast region, and ``torch.no_grad``
        does NOT disable autocast — so without this guard the (deliberately fp32)
        teacher's GEMMs would downcast to bf16 and z_Φ (the alignment target) would
        be bf16-precision, defeating the fp32-teacher design.
        """
        video_key = str(getattr(self, "video_key", "video"))
        teacher_video = sample.get(video_key)
        if not isinstance(teacher_video, torch.Tensor):
            prefetched_key = str(getattr(self, "prefetched_target_key", ""))
            prefetched = sample.get(prefetched_key) if prefetched_key else None
            if not isinstance(prefetched, torch.Tensor):
                raise KeyError(
                    f"Teacher input {video_key!r} is missing or is not a tensor; "
                    f"sample keys={sorted(sample)}."
                )
            device_type = prefetched.device.type
        else:
            device_type = teacher_video.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            z = self._encode(sample, video_meta)
        f, h, w = video_meta["grid_size"]
        batch_size = int(video_meta["batch_size"])
        expected = (batch_size, int(f) * int(h) * int(w), self.out_dim)
        if tuple(z.shape) != expected:
            raise ValueError(
                f"Teacher.encode must return [B, f*h*w, out_dim]={expected}, "
                f"got {tuple(z.shape)}."
            )
        return z.detach()

__all__ = ["Teacher"]
