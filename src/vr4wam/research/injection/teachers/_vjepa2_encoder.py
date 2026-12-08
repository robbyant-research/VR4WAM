# Adapted from V-JEPA 2 (https://github.com/facebookresearch/vjepa2), MIT, Copyright (c) Meta Platforms, Inc. and affiliates.
# Modified for VR4WAM; see THIRD_PARTY_NOTICES.md.
"""Vendored V-JEPA 2 video ViT encoder (Meta, MIT) — the ``vjepa2`` teacher backbone.

Vendored from ``facebookresearch/vjepa2`` @ ``main`` (fetched 2026-07-06; MIT license,
headers retained). Sources:

* ``src/models/vision_transformer.py``  (``VisionTransformer`` + the ``vit_*`` builders)
* ``src/models/utils/modules.py``       (``Block`` / ``RoPEAttention`` / ``MLP`` /
  ``rotate_queries_or_keys``)
* ``src/models/utils/patch_embed.py``   (``PatchEmbed3D``)
* ``src/hub/backbones.py``              (builder kwargs + ``_clean_backbone_key``)

Why vendored (mirrors the D4RT decision, ``_d4rt_encoder.py``): the upstream repo is a
flat ``src.*`` package — un-installable next to this repo's own ``src/`` layout — and
V-JEPA-2 is NOT in the pinned ``transformers==4.49.0`` (``VJEPA2Model`` needs >= 4.53,
and the base env / Docker image stay pinned). MIT allows vendoring; DINOv3 (non-Apache)
could not take this route.

Trimmed to exactly what the frozen teacher path exercises — every dropped piece is
listed so a future reader can diff against upstream:

* **RoPE-only** (``use_rope=True``): ALL released V-JEPA-2 video encoders are built by
  the hub with ``use_rope=True`` (``_make_vjepa2_model``), so the sincos ``pos_embed``
  machinery (``pos_embs.py``, ``interpolate_pos_encoding``) is dropped. The released
  ``.pt`` still *carries* a stray ``pos_embed`` key — upstream loads with
  ``strict=False`` ("state_dict has pos_embed but we use RoPE"); here
  :func:`clean_target_encoder_state_dict` drops it at extraction/load time instead.
* **Video-only** (``num_frames > 1`` ⟹ ``PatchEmbed3D``): the 2D image path
  (``PatchEmbed``) is dropped.
* **GELU MLP only**: the hub passes ``use_SiLU=False / wide_SiLU=True`` — note the
  capital-S spelling, which ``VisionTransformer(**kwargs)`` silently swallows, so the
  effective config is the lowercase defaults ``use_silu=False`` ⟹ a plain GELU
  ``MLP`` for every released V-JEPA-2 encoder (HF config: ``hidden_act: gelu``).
  ``SwiGLUFFN`` is therefore dropped.
* **No masking / no action tokens**: ``apply_masks`` + ``ACRoPEAttention`` (the
  action-conditioned predictor's attention) are predictor-side; the frozen teacher
  encodes full clips.
* **No timm**: upstream's ``DropPath`` imports ``timm`` (not a repo dependency). The
  encoders are built (and run frozen) with ``drop_path_rate=0.0`` ⟹ ``nn.Identity``;
  a non-zero rate raises instead of silently importing timm.
* **No deprecated SDPA context**: upstream wraps SDPA in the no-arg
  ``torch.backends.cuda.sdp_kernel()`` context (deprecated in torch>=2.3). The no-arg
  form enables all backends — the default — so the plain
  ``F.scaled_dot_product_attention`` call is numerically identical (and CPU-testable).

Kept **verbatim** where weight-semantics live: :func:`rotate_queries_or_keys`
(including upstream's documented frequency-duplication quirk — "fixing" it would break
compatibility with the pretrained weights), the ``Block``/``RoPEAttention``/``MLP``
parameter names (state-dict keys), the final ``self.norm`` LayerNorm (the post-LN REPA
target; cf. the VGGT pre-norm trap),
and ``_rescale_blocks`` / trunc-normal init (pre-load init fidelity).
"""

from __future__ import annotations

import math
from functools import partial
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "VJEPA2_VIT_ARCHS",
    "VJEPA2VisionTransformer",
    "build_vjepa2_vit",
    "clean_target_encoder_state_dict",
]

# arch name -> (embed_dim, depth, num_heads, mlp_ratio), per the upstream builders
# vit_large / vit_huge / vit_giant_xformers (hub ARCH_NAME_MAP: "vit_giant" -> the
# xformers variant: 1408 wide / 40 deep / 22 heads / mlp 48/11 -> hidden 6144).
VJEPA2_VIT_ARCHS: Dict[str, Tuple[int, int, int, float]] = {
    "vit_large": (1024, 24, 16, 4.0),
    "vit_huge": (1280, 32, 16, 4.0),
    "vit_giant": (1408, 40, 22, 48.0 / 11.0),
}


def rotate_queries_or_keys(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Upstream ``modules.rotate_queries_or_keys`` — VERBATIM (weight compatibility).

    Applies 1D-RoPE rotations for one axis segment of the head dim. ``pos`` is either
    the flat position ids ``[N]`` (broadcast over batch/heads) or ``[B, heads, N]``.
    """
    B, num_heads, N, D = x.size()
    assert D % 2 == 0, (
        "Embedding dimension must be a multiple of 2 for block matrix rotation"
    )

    # -- compute angle for each position
    omega = torch.arange(D // 2, dtype=x.dtype, device=x.device)
    omega /= D / 2.0
    omega = 1.0 / 10000**omega  # (D/2,)
    freq = torch.einsum("..., f -> ... f", pos, omega)  # (..., N, D/2), outer product

    # -- build rotation matrix and apply
    emb_sin = freq.sin()  # (..., N, D/2)
    emb_cos = freq.cos()  # (..., N, D/2)
    # -- NOTE (upstream): this expansion has a subtle bug where frequencies are
    # -- duplicated across the vector pair; fixing it would break compatibility with
    # -- the pretrained model (upstream PR #15), so it is kept bug-for-bug.
    emb_sin = emb_sin.squeeze(-1).repeat(1, 1, 1, 2)
    emb_cos = emb_cos.squeeze(-1).repeat(1, 1, 1, 2)

    # --
    y = x.unflatten(-1, (-1, 2))
    y1, y2 = y.unbind(dim=-1)
    y = torch.stack((-y2, y1), dim=-1)
    y = y.flatten(-2)
    return (x * emb_cos) + (y * emb_sin)


class MLP(nn.Module):
    """Upstream ``modules.MLP`` (fc1/act/fc2 naming = state-dict keys)."""

    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        drop=0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class RoPEAttention(nn.Module):
    """Upstream ``modules.RoPEAttention`` — 3D-RoPE self-attention.

    The head dim splits into ~equal (depth, height, width) segments
    (``d_dim = h_dim = w_dim = 2*((head_dim//3)//2)``); each is rotated by its axis
    position, any remainder stays unrotated. Positions come from the *runtime*
    ``T/H_patches/W_patches`` (variable clip length / grid), falling back to the
    construction-time square ``grid_size`` when absent.
    """

    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        grid_size=14,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop_prob = proj_drop
        self.proj_drop = nn.Dropout(proj_drop)
        # --
        self.d_dim = int(2 * ((head_dim // 3) // 2))
        self.h_dim = int(2 * ((head_dim // 3) // 2))
        self.w_dim = int(2 * ((head_dim // 3) // 2))
        self.grid_size = grid_size

    def separate_positions(self, ids, H_patches=None, W_patches=None):
        if H_patches is None or W_patches is None:
            tokens_per_frame = int(self.grid_size * self.grid_size)
            tokens_per_row = self.grid_size
        else:
            tokens_per_frame = int(H_patches * W_patches)
            tokens_per_row = W_patches
        frame_ids = ids // tokens_per_frame
        within_frame = ids - tokens_per_frame * frame_ids
        height_ids = within_frame // tokens_per_row
        width_ids = within_frame - tokens_per_row * height_ids
        return frame_ids, height_ids, width_ids

    def forward(self, x, T=None, H_patches=None, W_patches=None):
        B, N, C = x.size()
        grid_depth = int(N // (self.grid_size * self.grid_size))

        qkv = self.qkv(x).unflatten(-1, (3, self.num_heads, -1)).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, num_heads, N, D]

        if T is None or H_patches is None or W_patches is None:
            pos_ids = torch.arange(
                int(grid_depth * self.grid_size * self.grid_size), device=x.device
            )
        else:
            pos_ids = torch.arange(int(T * H_patches * W_patches), device=x.device)
        d_pos, h_pos, w_pos = self.separate_positions(pos_ids, H_patches, W_patches)

        s = 0
        # Rotate depth
        qd = rotate_queries_or_keys(q[..., s : s + self.d_dim], pos=d_pos)
        kd = rotate_queries_or_keys(k[..., s : s + self.d_dim], pos=d_pos)
        s += self.d_dim
        # Rotate height dim
        qh = rotate_queries_or_keys(q[..., s : s + self.h_dim], pos=h_pos)
        kh = rotate_queries_or_keys(k[..., s : s + self.h_dim], pos=h_pos)
        s += self.h_dim
        # Rotate width dim
        qw = rotate_queries_or_keys(q[..., s : s + self.w_dim], pos=w_pos)
        kw = rotate_queries_or_keys(k[..., s : s + self.w_dim], pos=w_pos)
        s += self.w_dim

        # Combine rotated dimension
        if s < self.head_dim:
            qr = q[..., s:]
            kr = k[..., s:]
            q = torch.cat([qd, qh, qw, qr], dim=-1)
            k = torch.cat([kd, kh, kw, kr], dim=-1)
        else:
            q = torch.cat([qd, qh, qw], dim=-1)
            k = torch.cat([kd, kh, kw], dim=-1)

        # Upstream wraps this in the (deprecated, no-arg = all-backends = default)
        # torch.backends.cuda.sdp_kernel() context; the plain call is identical.
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.proj_drop_prob)

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):
    """Upstream ``modules.Block`` (RoPE branch; pre-LN residual transformer block)."""

    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        grid_size=16,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = RoPEAttention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            grid_size=grid_size,
            proj_drop=drop,
        )
        self.drop_path = nn.Identity()  # drop_path_rate=0.0 always (frozen teacher)
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )

    def forward(self, x, T=None, H_patches=None, W_patches=None):
        x = x + self.drop_path(
            self.attn(self.norm1(x), T=T, H_patches=H_patches, W_patches=W_patches)
        )
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class PatchEmbed3D(nn.Module):
    """Upstream ``patch_embed.PatchEmbed3D`` — tubelet Conv3d tokenizer."""

    def __init__(self, patch_size=16, tubelet_size=2, in_chans=3, embed_dim=768):
        super().__init__()
        self.patch_size = patch_size
        self.tubelet_size = tubelet_size
        self.proj = nn.Conv3d(
            in_channels=in_chans,
            out_channels=embed_dim,
            kernel_size=(tubelet_size, patch_size, patch_size),
            stride=(tubelet_size, patch_size, patch_size),
        )

    def forward(self, x):
        # [B, C, T, H, W] -> [B, (T//tub * H/p * W/p), embed_dim]
        return self.proj(x).flatten(2).transpose(1, 2)


class VJEPA2VisionTransformer(nn.Module):
    """Upstream ``VisionTransformer``, trimmed to the frozen video+RoPE teacher path.

    ``forward(x)`` takes a clip ``[B, 3, T, H, W]`` and returns the **post-final-norm**
    dense tokens ``[B, (T//tubelet)*(H//patch)*(W//patch), embed_dim]`` in
    ``(t h w)`` flattened order — no CLS / register / mask tokens. ``T`` may differ
    from the construction-time ``num_frames`` (RoPE positions are computed at
    runtime), which is how a 64-frame-pretrained encoder eats the 9-frame LIBERO clip.
    """

    def __init__(
        self,
        img_size=(256, 256),
        patch_size=16,
        num_frames=64,
        tubelet_size=2,
        in_chans=3,
        embed_dim=1408,
        depth=40,
        num_heads=22,
        mlp_ratio=48.0 / 11.0,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        init_std=0.02,
    ):
        super().__init__()
        if num_frames <= 1:
            raise ValueError(
                "vendored V-JEPA-2 encoder is video-only (num_frames > 1)."
            )
        if drop_path_rate != 0.0:
            raise ValueError(
                "drop_path_rate>0 needs upstream's timm DropPath; the frozen teacher uses 0."
            )
        # Upstream's rotate_queries_or_keys expansion (`squeeze(-1).repeat(...)`) implicitly
        # assumes >= 2 RoPE frequency pairs per axis segment; a single-pair segment
        # (0 < d_dim < 4, i.e. head_dim in [6, 12)) gets its frequency dim squeezed away
        # and mis-broadcasts. Real V-JEPA-2 head dims (64) never hit this — guard tiny configs.
        head_dim = embed_dim // num_heads
        d_dim = int(2 * ((head_dim // 3) // 2))
        if 0 < d_dim < 4:
            raise ValueError(
                f"head_dim={head_dim} gives a single RoPE frequency pair per axis "
                "(upstream's expansion mis-broadcasts there); use head_dim >= 12 or < 6."
            )
        self.num_features = self.embed_dim = embed_dim
        self.num_heads = num_heads
        if isinstance(img_size, int):
            img_size = (img_size, img_size)
        self.img_height, self.img_width = img_size
        self.patch_size = patch_size
        self.num_frames = num_frames
        self.tubelet_size = tubelet_size

        self.patch_embed = PatchEmbed3D(
            patch_size=patch_size,
            tubelet_size=tubelet_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
        )
        self.num_patches = (
            (num_frames // tubelet_size)
            * (img_size[0] // patch_size)
            * (img_size[1] // patch_size)
        )
        self.pos_embed = None  # RoPE: no absolute positional embedding

        self.blocks = nn.ModuleList(
            [
                Block(
                    grid_size=img_size[0] // patch_size,
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop_rate,
                    act_layer=nn.GELU,
                    attn_drop=attn_drop_rate,
                    norm_layer=norm_layer,
                )
                for _ in range(depth)
            ]
        )
        self.norm = norm_layer(embed_dim)  # the post-LN REPA target normalization

        self.init_std = init_std
        self.apply(self._init_weights)
        self._rescale_blocks()

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=self.init_std)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv3d):
            nn.init.trunc_normal_(m.weight, std=self.init_std)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def _rescale_blocks(self):
        def rescale(param, layer_id):
            param.div_(math.sqrt(2.0 * layer_id))

        for layer_id, layer in enumerate(self.blocks):
            rescale(layer.attn.proj.weight.data, layer_id + 1)
            rescale(layer.mlp.fc2.weight.data, layer_id + 1)

    def get_num_layers(self):
        return len(self.blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(
                f"expected a video clip [B, C, T, H, W]; got {tuple(x.shape)}."
            )
        _, _, T, H, W = x.shape
        T = T // self.tubelet_size
        H_patches = H // self.patch_size
        W_patches = W // self.patch_size

        x = self.patch_embed(x)
        for blk in self.blocks:
            x = blk(x, T=T, H_patches=H_patches, W_patches=W_patches)
        return self.norm(x)


def build_vjepa2_vit(
    arch: str = "vit_giant",
    img_size: int = 256,
    num_frames: int = 64,
    patch_size: int = 16,
    tubelet_size: int = 2,
) -> VJEPA2VisionTransformer:
    """Build a V-JEPA-2 encoder by upstream arch name (hub ``_make_vjepa2_model`` kwargs)."""
    if arch not in VJEPA2_VIT_ARCHS:
        raise ValueError(
            f"unknown V-JEPA-2 arch {arch!r}; expected one of {sorted(VJEPA2_VIT_ARCHS)}."
        )
    embed_dim, depth, num_heads, mlp_ratio = VJEPA2_VIT_ARCHS[arch]
    return VJEPA2VisionTransformer(
        img_size=(img_size, img_size),
        patch_size=patch_size,
        num_frames=num_frames,
        tubelet_size=tubelet_size,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        mlp_ratio=mlp_ratio,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
    )


def clean_target_encoder_state_dict(sd: dict) -> dict:
    """Upstream ``_clean_backbone_key`` + drop the RoPE-unused ``pos_embed``.

    The released pretrain ``.pt``'s ``state_dict['target_encoder']`` (the EMA encoder —
    the key the official hub loads; NOT ``'encoder'``) carries ``module.``/``backbone.``
    wrapper prefixes and a stray sincos ``pos_embed`` buffer that the RoPE encoders do
    not own (upstream loads with ``strict=False`` for exactly this reason). Cleaning
    here lets the teacher load ``strict``-ly enough to catch real key mismatches.
    """
    out = {}
    for key, val in sd.items():
        key = key.replace("module.", "").replace("backbone.", "")
        if key == "pos_embed":
            continue
        out[key] = val
    return out
