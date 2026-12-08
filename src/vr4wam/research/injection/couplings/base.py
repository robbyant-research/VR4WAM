# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Coupling base class: a head between the world Transformer's hidden states and a teacher's features.

The contract for a coupling ``C`` is:

* attribute ``drop_at_inference: bool`` — ``True`` marks an auxiliary head that
  is discarded at inference time (no inference-time cost);
* ``loss(tap_hidden [B, N, 3072], z_phi [B, N, d]) -> (Tensor, dict[str, float])``
  — ``tap_hidden`` is the tapped video hidden state (has grad), ``z_phi`` the
  frozen teacher features (no grad). Returns the *raw* scalar loss (before the
  ``lam`` scaling) and a dict of python-float metrics (e.g. ``{"align_cos": ...}``).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from vr4wam.utils.logging_config import get_logger

logger = get_logger(__name__)


class Coupling(nn.Module):
    """Coupling C between tapped video hidden states and teacher features.

    Subclasses implement :meth:`loss` and may declare trainable parameters (e.g.
    a projection head). ``drop_at_inference`` marks couplings whose head is
    discarded at inference time (auxiliary objective, no inference cost).

    ``is_input_coupling`` marks couplings that consume ``z_Φ`` inside the forward
    instead of through a tap loss; the released couplings are all loss couplings.
    """

    drop_at_inference: bool
    is_input_coupling: bool = False

    def __init__(self, drop_at_inference: bool = True) -> None:
        super().__init__()
        self.drop_at_inference = bool(drop_at_inference)

    def loss(
        self,
        tap_hidden: torch.Tensor,
        z_phi: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        grid_size: Optional[Tuple[int, int, int]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute the coupling loss.

        Args:
            tap_hidden: Tapped video hidden states ``[B, N, 3072]`` (has grad).
            z_phi: Teacher features ``[B, N, d]`` (no grad).
            valid_mask: Optional ``[B, N]`` mask of valid (non-padded) tokens.
            grid_size: Optional latent ``(f, h, w)``; lets view-aware couplings mask
                the multi-camera concat by half (e.g. REPA ``align_views``). Plain
                couplings ignore it.

        Returns:
            ``(raw_loss, metrics)`` where ``raw_loss`` is a scalar tensor (before
            the ``lam`` scaling) and ``metrics`` is a dict of python floats
            (e.g. ``{"align_cos": ...}``).
        """
        raise NotImplementedError("Coupling subclasses must implement `loss`.")

__all__ = ["Coupling"]
