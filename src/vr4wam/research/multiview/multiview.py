# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Multi-view encoder — per-view VAE + an explicit camera RoPE axis.

The baseline
gives the video expert a **pixel-concatenated** multi-cam frame and one continuous
3D RoPE, so the two cameras are (a) globally coupled at the Wan-VAE bottleneck
attention and (b) only *implicitly* distinguished by "which half of the width."
This module adds two orthogonal, **parameter-free** options on top of that (2×2 combinations):

* ``encoding`` — ``concat`` (baseline: one franken-image through the VAE) vs ``perview``
  (split the concat back into single views, VAE **each independently**, then
  concatenate the per-view latents back to the *same* grid shape). Per-view cuts
  the VAE's global cross-view attention coupling; the latent shape, token count,
  ``post_dit``/loss/decode/mask/teacher-mapping are all unchanged.
* ``camera_rope`` — off (the baseline's continuous ``(f,h,w)`` RoPE, bit-identical) vs on
  (add an explicit **binary camera axis** on top of the full ``(f,h,w)`` RoPE).

**The camera axis** repurposes the ``camera_rope_pairs`` *lowest-frequency* pairs
of the split-axis RoPE band (the w-band for a horizontal concat). Those pairs
rotate by <0.2° across a 14-wide latent — for this fixed short grid they carry
essentially no positional information, so borrowing them is ~free. They are
replaced by a fixed rotation that encodes the camera index: camera 0 → 0°,
camera 1 → ``camera_rope_deg`` (default 90°) — a clean orthogonal "which camera"
signal, disentangled from spatial position. ``f``/``h`` and the high-frequency
``w`` pairs (which do the real width discrimination) are untouched.

Everything here is **parameter-free** (per-view VAE and the fixed camera rotation
add no weights), so the optimizer/checkpoint seams are inert and a multi-view checkpoint
is structurally identical to a baseline checkpoint.
"""

from __future__ import annotations

import math
from typing import Callable, List, Optional

import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf

from vr4wam.utils.logging_config import get_logger

logger = get_logger(__name__)

_VALID_LAYOUTS = ("horizontal", "vertical")
_VALID_ENCODINGS = ("concat", "perview")


class MultiView(nn.Module):
    """Per-view VAE encode + explicit camera RoPE axis for the video expert.

    Args:
        num_views: number of cameras concatenated in ``sample['video']`` (>=2).
        layout: how the dataset concatenated the cameras — ``'horizontal'``
            (split/merge + camera axis along W) or ``'vertical'`` (along H). Must
            match ``data.train.concat_multi_camera``.
        encoding: ``'concat'`` (baseline, one franken-image through the VAE) or
            ``'perview'`` (VAE each view independently, then concat latents).
        camera_rope: add the explicit binary camera RoPE axis (default False).
        camera_rope_pairs: how many lowest-frequency split-axis RoPE pairs to
            repurpose for the camera axis (default 2).
        camera_rope_deg: camera-1 rotation angle in degrees (default 90).
    """

    def __init__(
        self,
        num_views: int,
        layout: str = "horizontal",
        encoding: str = "perview",
        camera_rope: bool = False,
        camera_rope_pairs: int = 2,
        camera_rope_deg: float = 90.0,
    ) -> None:
        super().__init__()
        num_views = int(num_views)
        if num_views < 2:
            raise ValueError(f"MultiView requires num_views>=2, got {num_views}.")
        layout = str(layout)
        if layout not in _VALID_LAYOUTS:
            raise ValueError(f"`layout` must be one of {_VALID_LAYOUTS}, got {layout!r}.")
        encoding = str(encoding)
        if encoding not in _VALID_ENCODINGS:
            raise ValueError(f"`encoding` must be one of {_VALID_ENCODINGS}, got {encoding!r}.")
        camera_rope_pairs = int(camera_rope_pairs)
        if camera_rope and camera_rope_pairs < 1:
            raise ValueError(f"`camera_rope_pairs` must be >=1 when camera_rope is on, got {camera_rope_pairs}.")

        self.num_views = num_views
        self.layout = layout
        self.encoding = encoding
        self.camera_rope = bool(camera_rope)
        self.camera_rope_pairs = camera_rope_pairs
        self.camera_rope_deg = float(camera_rope_deg)
        # horizontal concat -> split/merge + camera axis along W (dim -1); vertical -> H (dim -2).
        self.split_dim = -1 if layout == "horizontal" else -2

    # ---- encoding: per-view VAE (or baseline pass-through) --------------------

    def encode_and_merge(
        self, x: torch.Tensor, encode_fn: Callable[[torch.Tensor], torch.Tensor]
    ) -> torch.Tensor:
        """Encode ``x`` to a latent.

        ``encoding='concat'`` (baseline): pass ``x`` straight through ``encode_fn`` — a
        no-op wrapper, bit-identical to the baseline VAE call.
        ``encoding='perview'``: split the concatenated multi-cam tensor along the
        concat axis, encode each single view independently, then concatenate the
        per-view latents back along the same axis (same shape as the concat latent).
        """
        if self.encoding != "perview":
            return encode_fn(x)
        axis_len = int(x.shape[self.split_dim])
        if axis_len % self.num_views != 0:
            raise ValueError(
                f"MultiView split axis (dim {self.split_dim}, len {axis_len}) is not "
                f"divisible by num_views={self.num_views}; check `layout` vs the dataset concat."
            )
        views = torch.chunk(x, self.num_views, dim=self.split_dim)
        if len(views) != self.num_views:
            raise ValueError(f"Expected {self.num_views} views after split, got {len(views)}.")
        latents: List[torch.Tensor] = [encode_fn(v.contiguous()) for v in views]
        return torch.cat(latents, dim=self.split_dim)

    def decode_and_merge(self, latents: torch.Tensor, decode_fn: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        """Decode a latent to a video tensor — the inverse of :meth:`encode_and_merge`.

        ``encoding='concat'`` (baseline): pass ``latents`` straight through ``decode_fn`` (a no-op wrapper).
        ``encoding='perview'``: split the latent along the concat axis, decode each view's latent
        independently, then concatenate the decoded video tensors. This keeps decode symmetric with the
        per-view encode; without it, a per-view-encoded latent decoded jointly breaks the VAE round-trip
        (the joint decoder sees a seam it wasn't trained on → low eval ``ssim_dg``). Video-only — the
        action path never decodes.
        """
        if self.encoding != "perview":
            return decode_fn(latents)
        axis_len = int(latents.shape[self.split_dim])
        if axis_len % self.num_views != 0:
            raise ValueError(
                f"latent split axis (dim {self.split_dim}, len {axis_len}) is not divisible by "
                f"num_views={self.num_views}."
            )
        views = torch.chunk(latents, self.num_views, dim=self.split_dim)
        decoded: List[torch.Tensor] = [decode_fn(v.contiguous()) for v in views]
        return torch.cat(decoded, dim=self.split_dim)

    # ---- RoPE: optional explicit camera axis ---------------------------------

    def build_freqs(self, dit_freqs, f: int, h: int, w: int, device: torch.device) -> torch.Tensor:
        """Build the 3D-RoPE freqs, optionally with an explicit camera axis.

        ``dit_freqs`` is the video expert's precomputed ``(f_freqs, h_freqs, w_freqs)``
        tuple (``WanVideoDiT.freqs``). Returns ``[f*h*w, 1, dim]`` in ``(f h w)``
        flattened token order — the same layout/dtype the baseline ``pre_dit``
        produces, so it drops straight into ``rope_apply``.

        With ``camera_rope=False`` this reproduces the baseline construction
        **exactly**. With it on, the ``camera_rope_pairs`` lowest-frequency pairs of
        the split-axis band are replaced by a fixed camera rotation (camera v →
        ``v * camera_rope_deg``), keeping all other bands identical.
        """
        f, h, w = int(f), int(h), int(w)
        fdev = dit_freqs[0].device  # precomputed on CPU; moved to `device` at the end
        fi = torch.arange(f, device=fdev).view(f, 1, 1).expand(f, h, w)
        hi = torch.arange(h, device=fdev).view(1, h, 1).expand(f, h, w)
        wi = torch.arange(w, device=fdev).view(1, 1, w).expand(f, h, w)

        f_part = dit_freqs[0][fi]  # [f,h,w, f_band]
        h_part = dit_freqs[1][hi]  # [f,h,w, h_band]
        w_part = dit_freqs[2][wi]  # [f,h,w, w_band]

        if not self.camera_rope:
            freqs = torch.cat([f_part, h_part, w_part], dim=-1)
            return freqs.reshape(f * h * w, 1, -1).to(device)

        # explicit camera axis: repurpose the n_c lowest-freq pairs of the split-axis band.
        n_c = self.camera_rope_pairs
        if self.layout == "horizontal":
            split_len, split_idx, split_part = w, wi, w_part
        else:  # vertical
            split_len, split_idx, split_part = h, hi, h_part
        if split_len % self.num_views != 0:
            raise ValueError(f"RoPE split axis (len {split_len}) not divisible by num_views {self.num_views}.")
        if n_c >= split_part.shape[-1]:
            raise ValueError(
                f"camera_rope_pairs={n_c} must be < the split band width {split_part.shape[-1]}."
            )
        per_view = split_len // self.num_views
        view_id = torch.div(split_idx, per_view, rounding_mode="floor")  # [f,h,w] in {0..nv-1}
        angle = math.radians(self.camera_rope_deg)
        angles = (view_id.to(torch.float64) * angle).unsqueeze(-1).expand(f, h, w, n_c)
        c_part = torch.polar(torch.ones_like(angles), angles)  # complex, [f,h,w, n_c]

        if self.layout == "horizontal":
            # keep f, h full; w loses its n_c lowest-freq pairs; camera at the very end.
            freqs = torch.cat([f_part, h_part, w_part[..., : -n_c], c_part], dim=-1)
        else:
            # vertical: h loses its n_c lowest-freq pairs; camera sits between h and w.
            freqs = torch.cat([f_part, h_part[..., : -n_c], c_part, w_part], dim=-1)
        return freqs.reshape(f * h * w, 1, -1).to(device)

    # ---- reserved content-tag hook (currently a no-op) -----------------------

    def apply_view_tag(self, x_tokens: torch.Tensor, f: int, h: int, w: int) -> torch.Tensor:
        """No-op. Reserved seam for a future content-space view tag (learned embedding)."""
        return x_tokens

    # ---- optimizer / checkpoint interface (parameter-free -> all inert) -------

    def trainable_parameters(self):
        """The multi-view encoder is parameter-free (per-view VAE + fixed camera rotation add no weights)."""
        return iter(())

    def set_train_mode(self) -> None:
        self.train()

    def trainable_state_dict(self) -> dict:
        return {}

    def load_trainable_state_dict(self, state: dict) -> None:
        if state:
            logger.warning("MultiView is parameter-free but checkpoint carries %s; ignoring.", list(state))

    def extra_repr(self) -> str:
        cam = f", camera_rope(pairs={self.camera_rope_pairs}, deg={self.camera_rope_deg})" if self.camera_rope else ""
        return f"num_views={self.num_views}, layout={self.layout!r}, encoding={self.encoding!r}{cam}"


# ---- build / attach (mirrors research.injection.maybe_attach_injection) -------


def _validate_multiview_layout(mv_cfg, full_cfg) -> None:
    """Best-effort: fail fast if the multiview config disagrees with the dataset concat.

    The multi-view encoder relies on the dataset STILL concatenating the cameras (``perview`` splits it
    back; ``concat`` uses it as-is, and the camera axis reads which half a token is
    in). If ``num_views`` / ``layout`` disagree with
    ``data.train.concat_multi_camera`` / ``processor.num_output_cameras`` the split /
    camera-id land on the wrong tokens.
    """

    def _sel(path: str):
        if isinstance(full_cfg, DictConfig):
            return OmegaConf.select(full_cfg, path)
        node = full_cfg
        for part in path.split("."):
            if node is None:
                return None
            node = node.get(part) if isinstance(node, dict) else getattr(node, part, None)
        return node

    layout = str(mv_cfg.get("layout", "horizontal"))
    num_views = int(mv_cfg.get("num_views"))
    concat = _sel("data.train.concat_multi_camera")
    n_out = _sel("data.train.processor.num_output_cameras")

    if concat is not None:
        concat = str(concat)
        if concat not in _VALID_LAYOUTS:
            raise ValueError(
                f"Multiview is not supported for concat_multi_camera={concat!r} "
                "(only 'horizontal'/'vertical'); RoboTwin's non-uniform concat needs a custom split."
            )
        if concat != layout:
            raise ValueError(f"multiview layout={layout!r} != dataset concat_multi_camera={concat!r}.")
    if n_out is not None and int(n_out) != num_views:
        raise ValueError(f"multiview num_views={num_views} != dataset num_output_cameras={int(n_out)}.")


def build_multiview(mv_cfg, model) -> MultiView:
    """Construct a :class:`MultiView` from a config block, placed on the model's device/dtype."""
    mv = MultiView(
        num_views=int(mv_cfg.get("num_views")),
        layout=str(mv_cfg.get("layout", "horizontal")),
        encoding=str(mv_cfg.get("encoding", "perview")),
        camera_rope=bool(mv_cfg.get("camera_rope", False)),
        camera_rope_pairs=int(mv_cfg.get("camera_rope_pairs", 2)),
        camera_rope_deg=float(mv_cfg.get("camera_rope_deg", 90.0)),
    )
    return mv.to(device=model.device, dtype=model.torch_dtype)


def maybe_attach_multiview(model, cfg) -> None:
    """Attach a multiview encoder to ``model`` iff configured; else no-op.

    Reads ``cfg.get('multiview')``. If it is a mapping with a truthy ``name``, sets
    ``model.multiview = build_multiview(...)``. Otherwise leaves ``model.multiview``
    as-is (``None`` => the bit-identical baseline).
    """
    if isinstance(cfg, DictConfig):
        mv_cfg = OmegaConf.select(cfg, "multiview")
    elif isinstance(cfg, dict):
        mv_cfg = cfg.get("multiview")
    else:
        mv_cfg = getattr(cfg, "multiview", None)

    if mv_cfg is None:
        return
    if not isinstance(mv_cfg, (DictConfig, dict)):
        logger.warning(
            "`multiview` config is present but not a mapping (%s); skipping multiview.", type(mv_cfg)
        )
        return

    name = mv_cfg.get("name")
    if not name:
        logger.info("`multiview` config has no truthy `name`; running the baseline (multiview off).")
        return

    # Every accepted model must thread the same multiview object through all train
    # and inference video pre-DiT calls. Keep this explicit to prevent a silent
    # encode-only half-wire on new variants.
    model_cls = type(model).__name__
    if model_cls != "VR4WAM" and not bool(
        getattr(model, "supports_multiview", False)
    ):
        raise ValueError(
            f"Multiview is not fully wired for model {model_cls!r}. "
            "Wire every train/inference pre_dit call and declare `supports_multiview=True` "
            "before enabling it."
        )

    _validate_multiview_layout(mv_cfg, cfg)
    model.multiview = build_multiview(mv_cfg, model)
    mv = model.multiview
    logger.info(
        "Attached multiview '%s' (num_views=%d, layout=%s, encoding=%s, camera_rope=%s) to model.",
        name, mv.num_views, mv.layout, mv.encoding,
        f"on(pairs={mv.camera_rope_pairs},deg={mv.camera_rope_deg})" if mv.camera_rope else "off",
    )
