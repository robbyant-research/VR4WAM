# Adapted from V-JEPA 2 (https://github.com/facebookresearch/vjepa2), MIT, Copyright (c) Meta Platforms, Inc. and affiliates.
# Modified for VR4WAM; see THIRD_PARTY_NOTICES.md.
"""Vendored V-JEPA 2.1 video ViT encoder for the ``vjepa21`` teacher.

This is the frozen, video-only inference subset of Meta's MIT-licensed V-JEPA
2.1 implementation at commit ``204698b45b3712590f06245fbfba32d3be539812``.
The retained weight-bearing pieces come from:

* ``app/vjepa_2_1/models/vision_transformer.py``
* ``app/vjepa_2_1/models/utils/modules.py``
* ``app/vjepa_2_1/models/utils/patch_embed.py``
* ``src/hub/backbones.py``

The project cannot import the upstream checkout directly because its top-level
``src`` package conflicts with VR4WAM's own source layout. This module keeps the
released ViT-g/16 target-encoder semantics while removing predictor, masking,
image inference, register-token, causal-attention, and nonzero drop-path paths.
Parameter names remain identical to the official target encoder.
"""

from __future__ import annotations

import math
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from vr4wam.research.injection.teachers._vjepa2_encoder import MLP, PatchEmbed3D

__all__ = [
    "VJEPA21_VIT_ARCHS",
    "VJEPA21VisionTransformer",
    "build_vjepa21_vit",
    "clean_vjepa21_target_encoder_state_dict",
]


VJEPA21_VIT_ARCHS: dict[str, tuple[int, int, int, float]] = {
    "vit_giant": (1408, 40, 22, 48.0 / 11.0),
}

_LAYER_NORM = partial(nn.LayerNorm, eps=1e-6)


def rotate_queries_or_keys(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Apply the corrected V-JEPA 2.1 one-axis RoPE rotation."""

    _, _, _, dim = x.size()
    if dim % 2:
        raise ValueError("RoPE dimension must be divisible by two.")
    omega = torch.arange(dim // 2, dtype=x.dtype, device=x.device)
    omega /= dim / 2.0
    omega = 1.0 / 10000**omega
    freq = torch.einsum("..., f -> ... f", pos, omega)
    emb_sin = freq.sin().repeat_interleave(2, dim=-1)
    emb_cos = freq.cos().repeat_interleave(2, dim=-1)

    pairs = x.unflatten(-1, (-1, 2))
    first, second = pairs.unbind(dim=-1)
    rotated = torch.stack((-second, first), dim=-1).flatten(-2)
    return (x * emb_cos) + (rotated * emb_sin)


class VJEPA21RoPEAttention(nn.Module):
    """V-JEPA 2.1 3D-RoPE attention for dense video tokens."""

    def __init__(
        self,
        dim: int,
        *,
        num_heads: int,
        qkv_bias: bool,
        qk_scale: float | None,
        attn_drop: float,
        proj_drop: float,
        grid_size: int,
        patch_size: int,
    ) -> None:
        super().__init__()
        if patch_size not in (14, 16):
            raise ValueError("V-JEPA 2.1 RoPE supports patch_size 14 or 16.")
        self.num_heads = int(num_heads)
        self.head_dim = head_dim = int(dim) // self.num_heads
        self.scale = qk_scale or head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop_prob = float(proj_drop)
        self.proj_drop = nn.Dropout(proj_drop)
        self.d_dim = int(2 * ((head_dim // 3) // 2))
        self.h_dim = int(2 * ((head_dim // 3) // 2))
        self.w_dim = int(2 * ((head_dim // 3) // 2))
        self.grid_size = int(grid_size)
        self.pretrained_grid_size = (
            252 // patch_size if patch_size == 14 else 256 // patch_size
        )

    @staticmethod
    def _positions(
        ids: torch.Tensor,
        *,
        height: int,
        width: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tokens_per_frame = height * width
        frame = ids // tokens_per_frame
        within_frame = ids - tokens_per_frame * frame
        row = within_frame // width
        col = within_frame - width * row
        return frame.float(), row.float(), col.float()

    def forward(
        self,
        x: torch.Tensor,
        *,
        temporal: int,
        height: int,
        width: int,
    ) -> torch.Tensor:
        batch, tokens, channels = x.shape
        expected = temporal * height * width
        if tokens != expected:
            raise ValueError(
                f"token count {tokens} != temporal*height*width {expected}."
            )
        if height <= 1 or width <= 1:
            raise ValueError(
                "V-JEPA 2.1 interpolated RoPE needs at least a 2x2 patch grid."
            )

        qkv = self.qkv(x).unflatten(-1, (3, self.num_heads, -1)).permute(2, 0, 3, 1, 4)
        query, key, value = qkv[0], qkv[1], qkv[2]
        ids = torch.arange(expected, device=x.device)
        d_pos, h_pos, w_pos = self._positions(ids, height=height, width=width)
        h_pos = h_pos * (self.pretrained_grid_size - 1) / (height - 1)
        w_pos = w_pos * (self.pretrained_grid_size - 1) / (width - 1)

        offset = 0
        qd = rotate_queries_or_keys(query[..., offset : offset + self.d_dim], d_pos)
        kd = rotate_queries_or_keys(key[..., offset : offset + self.d_dim], d_pos)
        offset += self.d_dim
        qh = rotate_queries_or_keys(query[..., offset : offset + self.h_dim], h_pos)
        kh = rotate_queries_or_keys(key[..., offset : offset + self.h_dim], h_pos)
        offset += self.h_dim
        qw = rotate_queries_or_keys(query[..., offset : offset + self.w_dim], w_pos)
        kw = rotate_queries_or_keys(key[..., offset : offset + self.w_dim], w_pos)
        offset += self.w_dim

        query_parts = [qd, qh, qw]
        key_parts = [kd, kh, kw]
        if offset < self.head_dim:
            query_parts.append(query[..., offset:])
            key_parts.append(key[..., offset:])
        query = torch.cat(query_parts, dim=-1)
        key = torch.cat(key_parts, dim=-1)

        x = F.scaled_dot_product_attention(
            query,
            key,
            value,
            dropout_p=self.proj_drop_prob,
            is_causal=False,
        )
        x = x.transpose(1, 2).reshape(batch, tokens, channels)
        return self.proj_drop(self.proj(x))


class VJEPA21Block(nn.Module):
    """Pre-LN transformer block with V-JEPA 2.1 RoPE semantics."""

    def __init__(
        self,
        dim: int,
        *,
        num_heads: int,
        mlp_ratio: float,
        qkv_bias: bool,
        qk_scale: float | None,
        drop: float,
        attn_drop: float,
        norm_layer,
        grid_size: int,
        patch_size: int,
    ) -> None:
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = VJEPA21RoPEAttention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
            grid_size=grid_size,
            patch_size=patch_size,
        )
        self.drop_path = nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = MLP(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=nn.GELU,
            drop=drop,
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        temporal: int,
        height: int,
        width: int,
    ) -> torch.Tensor:
        x = x + self.drop_path(
            self.attn(
                self.norm1(x),
                temporal=temporal,
                height=height,
                width=width,
            )
        )
        return x + self.drop_path(self.mlp(self.norm2(x)))


_HIERARCHICAL_LAYERS = {
    12: (2, 5, 8, 11),
    24: (5, 11, 17, 23),
    40: (9, 19, 29, 39),
    48: (11, 23, 37, 47),
}


class VJEPA21VisionTransformer(nn.Module):
    """Frozen V-JEPA 2.1 video encoder returning final normalized dense tokens."""

    def __init__(
        self,
        img_size=(384, 384),
        patch_size: int = 16,
        num_frames: int = 64,
        tubelet_size: int = 2,
        in_chans: int = 3,
        embed_dim: int = 1408,
        depth: int = 40,
        num_heads: int = 22,
        mlp_ratio: float = 48.0 / 11.0,
        qkv_bias: bool = True,
        qk_scale: float | None = None,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        norm_layer=_LAYER_NORM,
        init_std: float = 0.02,
        n_output_distillation: int = 4,
    ) -> None:
        super().__init__()
        if num_frames <= 1:
            raise ValueError("V-JEPA 2.1 teacher requires num_frames > 1.")
        if drop_path_rate != 0.0:
            raise ValueError("The frozen V-JEPA 2.1 teacher requires drop_path_rate=0.")
        if depth not in _HIERARCHICAL_LAYERS:
            raise ValueError(f"Unsupported V-JEPA 2.1 depth {depth}.")
        if n_output_distillation not in (1, 4):
            raise ValueError("n_output_distillation must be 1 or 4.")
        if isinstance(img_size, int):
            img_size = (img_size, img_size)

        self.num_features = self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.img_height, self.img_width = (int(img_size[0]), int(img_size[1]))
        self.patch_size = int(patch_size)
        self.num_frames = int(num_frames)
        self.tubelet_size = int(tubelet_size)
        self.patch_embed = PatchEmbed3D(
            patch_size=patch_size,
            tubelet_size=tubelet_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
        )
        self.patch_embed_img = PatchEmbed3D(
            patch_size=patch_size,
            tubelet_size=1,
            in_chans=in_chans,
            embed_dim=embed_dim,
        )
        self.num_patches = (
            (num_frames // tubelet_size)
            * (self.img_height // patch_size)
            * (self.img_width // patch_size)
        )
        self.blocks = nn.ModuleList(
            [
                VJEPA21Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    norm_layer=norm_layer,
                    grid_size=self.img_height // patch_size,
                    patch_size=patch_size,
                )
                for _ in range(depth)
            ]
        )
        self.init_std = float(init_std)
        self.apply(self._init_weights)
        self._rescale_blocks()

        self.hierarchical_layers = _HIERARCHICAL_LAYERS[depth]
        self.out_layers_distillation = (
            self.hierarchical_layers
            if n_output_distillation == 4
            else (self.hierarchical_layers[-1],)
        )
        self.norms_block = nn.ModuleList(
            [norm_layer(embed_dim) for _ in self.hierarchical_layers]
        )
        self.img_mod_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.video_mod_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.normal_(self.img_mod_embed, std=1e-6)
        nn.init.normal_(self.video_mod_embed, std=1e-6)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)
        elif isinstance(module, (nn.Linear, nn.Conv3d)):
            nn.init.trunc_normal_(module.weight, std=self.init_std)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def _rescale_blocks(self) -> None:
        for layer_id, block in enumerate(self.blocks, start=1):
            block.attn.proj.weight.data.div_(math.sqrt(2.0 * layer_id))
            block.mlp.fc2.weight.data.div_(math.sqrt(2.0 * layer_id))

    def get_num_layers(self) -> int:
        return len(self.blocks)

    def forward(
        self, x: torch.Tensor, *, return_hierarchical: bool = False
    ) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(f"expected [B,C,T,H,W], got {tuple(x.shape)}.")
        _, _, frames, height, width = x.shape
        temporal = frames // self.tubelet_size
        height_patches = height // self.patch_size
        width_patches = width // self.patch_size
        x = self.patch_embed(x)
        x = x + self.video_mod_embed

        hierarchical: list[torch.Tensor] = []
        for layer_idx, block in enumerate(self.blocks):
            x = block(
                x,
                temporal=temporal,
                height=height_patches,
                width=width_patches,
            )
            if layer_idx in self.out_layers_distillation:
                norm_idx = self.hierarchical_layers.index(layer_idx)
                hierarchical.append(self.norms_block[norm_idx](x))
        if return_hierarchical:
            return torch.cat(hierarchical, dim=2)
        return self.norms_block[-1](x)


def build_vjepa21_vit(
    arch: str = "vit_giant",
    *,
    img_size: int = 384,
    num_frames: int = 64,
    patch_size: int = 16,
    tubelet_size: int = 2,
) -> VJEPA21VisionTransformer:
    """Build the official same-capacity V-JEPA 2.1 ViT-g/16 encoder."""

    if arch not in VJEPA21_VIT_ARCHS:
        raise ValueError(
            f"unknown V-JEPA 2.1 arch {arch!r}; expected {sorted(VJEPA21_VIT_ARCHS)}."
        )
    embed_dim, depth, num_heads, mlp_ratio = VJEPA21_VIT_ARCHS[arch]
    return VJEPA21VisionTransformer(
        img_size=(img_size, img_size),
        patch_size=patch_size,
        num_frames=num_frames,
        tubelet_size=tubelet_size,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        mlp_ratio=mlp_ratio,
        qkv_bias=True,
        norm_layer=_LAYER_NORM,
        n_output_distillation=4,
    )


def clean_vjepa21_target_encoder_state_dict(sd: dict) -> dict:
    """Apply the official wrapper-prefix cleanup without dropping 2.1 weights."""

    cleaned = {}
    for original_key, value in sd.items():
        key = original_key.replace("module.", "").replace("backbone.", "")
        if key in cleaned:
            raise ValueError(
                f"V-JEPA 2.1 checkpoint key collision after cleanup: {key}."
            )
        cleaned[key] = value
    return cleaned
