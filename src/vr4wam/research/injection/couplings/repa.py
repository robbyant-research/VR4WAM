# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""REPA coupling: align tapped video hidden states with a frozen VFM teacher.

:class:`RepaCoupling` is the canonical REPA-style coupling ``C``. It projects the
tapped video hidden states ``h`` ``[B, N, 3072]`` through a small MLP and
maximizes the per-token cosine similarity to the frozen teacher features
``z_Φ`` ``[B, N, d]`` (REPA, Yu et al., 2024). The projection head is auxiliary:
``drop_at_inference=True`` — it is trained only to shape the backbone's hidden
states and is discarded at inference, so there is no inference-time cost.

The default projector mirrors the original REPA head: a
``Linear -> SiLU -> Linear`` MLP from the video-expert width (``in_dim=3072``)
to the teacher width (``out_dim``). ``proj_type='linear'`` is the weak-head
ablation used to test whether the MLP can absorb the alignment objective without
meaningfully moving the backbone. The alignment is computed in ``float32`` so
the small cosine signal stays stable under ``bf16`` autocast.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from vr4wam.research.injection.couplings.base import Coupling
from vr4wam.research.injection.registry import register_coupling
from vr4wam.utils.logging_config import get_logger

logger = get_logger(__name__)

# Width of the world Transformer's hidden states (Wan2.2-TI2V-5B).
VIDEO_HIDDEN_DIM = 3072

# Loss forms supported by ``RepaCoupling.loss``.
_NEG_COS = "neg_cos"
_L2 = "l2"
_LOSS_FORMS = (_NEG_COS, _L2)

_MLP, _LINEAR = "mlp", "linear"
_PROJ_TYPES = (_MLP, _LINEAR)

# Which camera region of the multi-camera latent grid to align on. LIBERO uses
# ``horizontal`` with ``[agentview | wrist]``. RoboTwin uses one main camera in
# the top 2/3 and two wrist cameras in the bottom third.
_BOTH, _LEFT, _RIGHT = "both", "left", "right"
_TOP, _BOTTOM = "top", "bottom"
_MAIN = "main"
_LEFT_WRIST, _RIGHT_WRIST, _WRISTS = "left_wrist", "right_wrist", "wrists"
_ALIGN_VIEWS = (
    _BOTH,
    _LEFT,
    _RIGHT,
    _TOP,
    _BOTTOM,
    _MAIN,
    _LEFT_WRIST,
    _RIGHT_WRIST,
    _WRISTS,
)

_HORIZONTAL, _VERTICAL, _ROBOTWIN = "horizontal", "vertical", "robotwin"
_CAMERA_LAYOUTS = (_HORIZONTAL, _VERTICAL, _ROBOTWIN)
_LAYOUT_ALIGN_VIEWS = {
    _HORIZONTAL: frozenset({_BOTH, _LEFT, _RIGHT}),
    _VERTICAL: frozenset({_BOTH, _TOP, _BOTTOM}),
    _ROBOTWIN: frozenset(
        {_BOTH, _MAIN, _LEFT_WRIST, _RIGHT_WRIST, _WRISTS}
    ),
}

# Which latent frames the REPA loss aligns on. ``"all"`` (default) is the AGRA-style
# all-frame alignment: future-frame tokens (noised ground-truth futures) are aligned to
# the teacher features of their clean future RGB frames. ``"first"`` restricts the loss
# to latent frame 0 — the clean conditioning/observation frame, i.e. the only tokens the
# action expert can attend (obs-only, Spatial-Forcing-style). Ablation for "does aligning
# the imagined future help beyond aligning the observation representation?".
_ALL, _FIRST, _FUTURE = "all", "first", "future"
_ALIGN_FRAMES = (_ALL, _FIRST, _FUTURE)


@register_coupling("repa")
class RepaCoupling(Coupling):
    """REPA representation-alignment coupling (negative cosine by default).

    Args:
        in_dim: Width of the tapped video hidden states (Wan2.2 video expert,
            ``3072``). ``build_injection`` passes this from
            ``model.video_expert.hidden_dim``.
        out_dim: Width of the teacher features ``z_Φ`` (``d``).
            ``build_injection`` passes this from ``teacher.out_dim``.
        proj_hidden: Hidden width of the 2-layer projection MLP.
        proj_type: ``"mlp"`` (default, ``Linear -> SiLU -> Linear``) or
            ``"linear"`` (one ``Linear``; weak-head ablation).
        loss_form: ``"neg_cos"`` (maximize cosine similarity, the REPA default)
            or ``"l2"`` (minimize MSE between L2-normalized projection and
            teacher features).
        align_views: Camera region aligned by the loss. ``"both"`` is the
            layout-independent default. A 2-camera horizontal layout supports
            ``"left"`` / ``"right"``; a vertical layout supports ``"top"`` /
            ``"bottom"``; RoboTwin supports ``"main"`` / ``"left_wrist"`` /
            ``"right_wrist"`` / ``"wrists"``.
        camera_layout: Multi-camera token layout: ``"horizontal"``,
            ``"vertical"``, or ``"robotwin"``. The injection builder binds this
            to the teacher's camera contract automatically.
        num_cameras: Number of cameras in the layout. Camera-selective masks
            require 2 for horizontal/vertical and 3 for RoboTwin.
        align_frames: ``"all"`` (default: every latent frame), ``"first"``
            (latent frame 0 only), or ``"future"`` (all latent frames after frame
            0). ``future`` is the route-matched predictive-prefill diagnostic;
            the masks compose with ``align_views`` (AND).

    The injection config's ``coupling`` block may also carry routing metadata
    (``tap_layer`` selects the video-expert block; ``tap_expert`` selects the
    expert) which ``build_injection`` forwards as keyword args; those are
    consumed by the orchestrator, not the coupling head, so they are accepted
    and ignored here.
    """

    drop_at_inference: bool = True
    uses_camera_layout: bool = True

    def __init__(
        self,
        in_dim: int = VIDEO_HIDDEN_DIM,
        out_dim: int = 1024,
        proj_hidden: int = 2048,
        proj_type: str = _MLP,
        loss_form: str = _NEG_COS,
        align_views: str = _BOTH,
        camera_layout: str = _HORIZONTAL,
        num_cameras: int = 2,
        align_frames: str = _ALL,
        **_ignored: Any,
    ) -> None:
        super().__init__(drop_at_inference=True)

        loss_form = str(loss_form).lower()
        if loss_form not in _LOSS_FORMS:
            raise ValueError(
                f"Unknown loss_form '{loss_form}'; expected one of {_LOSS_FORMS}."
            )

        camera_layout = str(camera_layout).lower()
        if camera_layout not in _CAMERA_LAYOUTS:
            raise ValueError(
                f"Unknown camera_layout '{camera_layout}'; "
                f"expected one of {_CAMERA_LAYOUTS}."
            )
        self.camera_layout = camera_layout
        self.num_cameras = int(num_cameras)

        # The teacher still fills the whole grid and the WAM still generates every
        # view; only alignment supervision outside the selected camera region is
        # removed. View names are layout-specific so a RoboTwin wrist ablation cannot
        # silently turn into a spatial half-canvas ablation.
        align_views = str(align_views).lower()
        if align_views not in _ALIGN_VIEWS:
            raise ValueError(
                f"Unknown align_views '{align_views}'; expected one of {_ALIGN_VIEWS}."
            )
        allowed_views = _LAYOUT_ALIGN_VIEWS[self.camera_layout]
        if align_views not in allowed_views:
            raise ValueError(
                f"align_views='{align_views}' is ambiguous or invalid for "
                f"camera_layout='{self.camera_layout}'; expected one of "
                f"{tuple(sorted(allowed_views))}."
            )
        if align_views != _BOTH:
            expected_cameras = 3 if self.camera_layout == _ROBOTWIN else 2
            if self.num_cameras != expected_cameras:
                raise ValueError(
                    f"camera_layout='{self.camera_layout}' with "
                    f"align_views='{align_views}' requires num_cameras="
                    f"{expected_cameras}, got {self.num_cameras}."
                )
        self.align_views = align_views

        # ``align_frames`` — which latent frames the REPA loss aligns: ``"all"``
        # (default, AGRA-style all-frame alignment incl. noised future-frame tokens),
        # ``"first"`` (latent frame 0 only) or ``"future"`` (latent frames 1:).
        # Masks the leading f dim at loss time; teacher/WAM forward unchanged.
        # Composes with ``align_views`` (masks AND). Inert for "all".
        align_frames = str(align_frames).lower()
        if align_frames not in _ALIGN_FRAMES:
            raise ValueError(
                f"Unknown align_frames '{align_frames}'; expected one of {_ALIGN_FRAMES}."
            )
        self.align_frames = align_frames

        # `tap_layer` / `tap_expert` are routing metadata used by the Injection
        # orchestrator (which block / expert to tap), not by the head; ignore
        # them here but warn on any other unexpected kwarg so typos surface.
        unexpected = set(_ignored) - {"tap_layer", "tap_expert"}
        if unexpected:
            logger.warning(
                "RepaCoupling ignoring unexpected kwargs: %s", sorted(unexpected)
            )

        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.proj_hidden = int(proj_hidden)
        self.proj_type = str(proj_type).lower()
        if self.proj_type not in _PROJ_TYPES:
            raise ValueError(
                f"Unknown proj_type '{proj_type}'; expected one of {_PROJ_TYPES}."
            )
        self.loss_form = loss_form

        if self.proj_type == _MLP:
            self.proj = nn.Sequential(
                nn.Linear(self.in_dim, self.proj_hidden),
                nn.SiLU(),
                nn.Linear(self.proj_hidden, self.out_dim),
            )
        else:
            self.proj = nn.Linear(self.in_dim, self.out_dim)

        # Construction-time parameter dtype; ``build_injection`` later moves the
        # module to ``model.torch_dtype`` (typically bf16). The alignment math is
        # always done in float32 regardless (see :meth:`loss`).
        self.dtype = next(self.proj.parameters()).dtype

        logger.info(
            "RepaCoupling: proj_type=%s, in_dim=%d -> proj_hidden=%d -> out_dim=%d, "
            "loss_form=%s, align_views=%s, camera_layout=%s, align_frames=%s, "
            "drop_at_inference=%s",
            self.proj_type,
            self.in_dim,
            self.proj_hidden,
            self.out_dim,
            self.loss_form,
            self.align_views,
            self.camera_layout,
            self.align_frames,
            self.drop_at_inference,
        )

    def loss(
        self,
        tap_hidden: torch.Tensor,
        z_phi: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        grid_size: Optional[Tuple[int, int, int]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """REPA alignment loss between projected hidden states and teacher features.

        Args:
            tap_hidden: Tapped video hidden states ``[B, N, in_dim]`` (has grad).
            z_phi: Frozen teacher features ``[B, N, out_dim]`` (no grad).
            valid_mask: Optional ``[B, N]`` boolean/float mask of valid (non-padded)
                tokens. Padded tokens are excluded from the mean — mirroring the
                baseline video loss, which masks end-of-episode padded frames.
            grid_size: Latent ``(f, h, w)``. Required when
                ``align_views != "both"`` (to select the configured camera
                region) or when ``align_frames != "all"`` (to select the
                frame-0 token block).

        Returns:
            ``(raw_loss, metrics)`` — the *raw* scalar loss (before ``lam``
            scaling) and ``{"align_cos": <mean per-token cosine over valid tokens>}``.
            The cosine is computed in float32 so the signal is stable under bf16.
        """
        # View selection: drop non-selected camera regions from the REPA loss by
        # AND-ing a layout-aware mask into ``valid_mask`` (inert for "both").
        if self.align_views != _BOTH:
            view_mask = self._view_mask(grid_size, tap_hidden)  # [1, N] bool or None
            if view_mask is not None:
                valid_mask = (
                    view_mask
                    if valid_mask is None
                    else (valid_mask.bool().to(view_mask.device) & view_mask)
                )

        # Frame selection: drop non-selected latent frames from the REPA loss by
        # AND-ing a first-frame mask into ``valid_mask`` (inert for "all").
        if self.align_frames != _ALL:
            frame_mask = self._frame_mask(grid_size, tap_hidden)  # [1, N] bool or None
            if frame_mask is not None:
                valid_mask = (
                    frame_mask
                    if valid_mask is None
                    else (valid_mask.bool().to(frame_mask.device) & frame_mask)
                )

        # ``build_injection`` moves the head to ``model.torch_dtype`` (typically
        # bf16). Run the projection in that compute dtype — feeding a float32 input
        # into a bf16 ``Linear`` with autocast disabled raises a dtype error — then
        # compute the alignment in float32 so the small cosine signal is stable.
        # ``z_phi`` is frozen — detach defensively.
        p = self.proj(tap_hidden).float()  # [B, N, out_dim], float32, has grad
        # .to(p.device): defensive cross-device guard — a teacher may return z_Φ on a different device
        # than the tap (e.g. cache-read z_Φ during the in-training eval, whose sample stays on CPU).
        z = z_phi.detach().float().to(p.device)  # [B, N, out_dim], float32, no grad

        cos = F.cosine_similarity(p, z, dim=-1)  # [B, N], float32
        cos_mean = self._masked_mean(cos, valid_mask)

        if self.loss_form == _NEG_COS:
            raw = -cos_mean
        else:  # _L2: MSE between L2-normalized projection and teacher features
            p_n = F.normalize(p, dim=-1)
            z_n = F.normalize(z, dim=-1)
            per_tok = F.mse_loss(p_n, z_n, reduction="none").mean(dim=-1)  # [B, N]
            raw = self._masked_mean(per_tok, valid_mask)

        metrics: Dict[str, float] = {"align_cos": float(cos_mean.detach())}
        return raw, metrics

    def _view_mask(
        self, grid_size: Optional[Tuple[int, int, int]], ref: torch.Tensor
    ) -> Optional[torch.Tensor]:
        """Return a ``[1, f*h*w]`` mask for the selected camera region."""
        if grid_size is None:
            logger.warning(
                "RepaCoupling align_views=%s but grid_size is None — cannot mask; "
                "aligning all camera regions this step.",
                self.align_views,
            )
            return None
        f, h, w = (int(x) for x in grid_size)
        keep = torch.zeros((h, w), dtype=torch.bool, device=ref.device)

        if self.camera_layout == _HORIZONTAL:
            if w % 2 != 0:
                raise ValueError(
                    "A 2-camera horizontal REPA mask requires an even latent "
                    f"grid width, got h={h}, w={w}."
                )
            half_w = w // 2
            if self.align_views == _LEFT:
                keep[:, :half_w] = True
            else:
                keep[:, half_w:] = True
        elif self.camera_layout == _VERTICAL:
            if h % 2 != 0:
                raise ValueError(
                    "A 2-camera vertical REPA mask requires an even latent "
                    f"grid height, got h={h}, w={w}."
                )
            half_h = h // 2
            if self.align_views == _TOP:
                keep[:half_h] = True
            else:
                keep[half_h:] = True
        else:
            if h % 3 != 0 or w % 2 != 0:
                raise ValueError(
                    "A RoboTwin REPA mask requires the 2:1 main/wrist vertical "
                    f"layout and an even width, got h={h}, w={w}."
                )
            top_h = 2 * h // 3
            half_w = w // 2
            if self.align_views == _MAIN:
                keep[:top_h] = True
            elif self.align_views == _LEFT_WRIST:
                keep[top_h:, :half_w] = True
            elif self.align_views == _RIGHT_WRIST:
                keep[top_h:, half_w:] = True
            else:
                keep[top_h:] = True

        return keep.view(1, h, w).expand(f, h, w).reshape(1, f * h * w)

    def _frame_mask(
        self, grid_size: Optional[Tuple[int, int, int]], ref: torch.Tensor
    ) -> Optional[torch.Tensor]:
        """``[1, f*h*w]`` mask keeping the requested temporal partition.

        Tokens are ``(f h w)``-flattened, so frame 0 is the leading ``h*w`` block.
        Returns ``None`` (no masking) if ``grid_size`` is missing or there is a single
        latent frame (mask would be all-True).
        """
        if grid_size is None:
            if self.align_frames == _FUTURE:
                raise ValueError(
                    "RepaCoupling align_frames='future' requires grid_size; "
                    "falling back to all frames would invalidate the control."
                )
            logger.warning(
                "RepaCoupling align_frames=%s but grid_size is None — cannot mask; "
                "aligning all frames this step.",
                self.align_frames,
            )
            return None
        f, h, w = (int(x) for x in grid_size)
        if f < 2:
            if self.align_frames == _FUTURE:
                raise ValueError(
                    "RepaCoupling align_frames='future' requires at least two latent frames."
                )
            return None
        frame_idx = torch.arange(f, device=ref.device)
        keep_f = frame_idx == 0 if self.align_frames == _FIRST else frame_idx > 0
        return keep_f.view(f, 1, 1).expand(f, h, w).reshape(1, f * h * w)

    @staticmethod
    def _masked_mean(
        x: torch.Tensor, valid_mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """Mean over ``[B, N]`` tokens, restricted to valid tokens when masked."""
        if valid_mask is None:
            return x.mean()
        m = valid_mask.to(dtype=x.dtype, device=x.device)
        denom = m.sum().clamp(min=1.0)
        return (x * m).sum() / denom
