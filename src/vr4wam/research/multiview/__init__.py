# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Multi-view encoder scaffold for the baseline (additive; inert when off).

The released Fast-WAM feeds multi-camera observations to the video expert as a
**pixel-level horizontal concat** (e.g. LIBERO's two 224×224 views glued into a
224×448 franken-frame) that is then VAE-encoded and tokenized as one grid. This
package adds two orthogonal, **parameter-free** options on top of that (2×2 combinations):

* ``encoding`` — ``concat`` (baseline) vs ``perview`` (VAE each view independently, then
  concat the per-view latents back to the *same* grid shape; cuts the Wan-VAE
  bottleneck's global cross-view coupling).
* ``camera_rope`` — off (the baseline's continuous RoPE) vs on (an explicit binary camera
  RoPE axis borrowed from the lowest-freq split-axis pairs).

Public API:

* :class:`MultiView` — the two options (per-view VAE + camera RoPE axis).
* :func:`build_multiview` / :func:`maybe_attach_multiview` — construct and attach
  from a ``multiview`` config block (no-op when absent / ``name`` falsy).

This is an **inert-when-off extension seam**: with no ``multiview`` block (or
``name: null``), :func:`maybe_attach_multiview` leaves ``model.multiview = None``
and every gated branch in the baseline model takes its original path
(bit-identical).
"""

from __future__ import annotations

from .multiview import MultiView, build_multiview, maybe_attach_multiview

__all__ = ["MultiView", "build_multiview", "maybe_attach_multiview"]
