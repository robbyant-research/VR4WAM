# Adapted from Open-d4rt (https://github.com/Lijiaxin0111/Open-d4rt), Apache-2.0.
# Modified for VR4WAM; see THIRD_PARTY_NOTICES.md.
"""Vendored D4RT video **encoder** (OpenD4RT) — Apache-2.0, attributed.

A verbatim copy of the *frozen encoder half* of OpenD4RT
(`github.com/Lijiaxin0111/Open-d4rt`, Apache-2.0): ``VideoPatchTransformerEncoder``
+ ``SelfAttentionBlock`` + the sinusoidal position embedding, plus the
aspect-ratio projector, wrapped in a thin :class:`D4RTEncoderBundle` whose
submodule names (``encoder.*`` / ``aspect_ratio_proj.*``) **match the released
``opend4rt.ckpt`` keys** so the checkpoint's encoder subset loads directly with
``load_state_dict(..., strict=False)`` (the decoder / query / heads keys are
ignored). REPA taps only the encoder, so the decoder / query-embedder / heads are
intentionally NOT vendored — the ``(D4RT, predict)`` geometry path that needs them
is a documented reserved hook in :mod:`...teachers.d4rt`.

Why vendor (not import ``references/Open-d4rt``): the repo rule forbids importing
``references/`` code into ``src/`` (references are read-only clones, not deps —
see ``references/README.md``). The encoder is self-contained (only needs the
sinusoidal PE) and small (~150 LoC), so vendoring keeps the base env / Docker
image untouched (no new dependency) and the teacher self-contained. Mirrors how
the VGGT teacher isolates its (pip) backbone — here we can vendor because the code
is tiny + permissively licensed.

Source (copied verbatim, structure preserved so ckpt keys map 1:1):
``references/Open-d4rt/src/model/encoder.py`` (the two classes + normalizer),
``references/Open-d4rt/src/model/utils.py`` (``sinusoidal_position_embedding``),
``references/Open-d4rt/src/model/d4rt.py`` (the ``aspect_ratio_proj`` MLP +
``encode_video`` minus ``memory_proj`` — we tap the pre-``memory_proj`` encoder
output, the normalized 1408-d "global scene representation").
"""

from __future__ import annotations

import math
from typing import Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Vendored verbatim from Open-d4rt/src/model/utils.py                          #
# --------------------------------------------------------------------------- #
def sinusoidal_position_embedding(length: int, dim: int, device: torch.device) -> torch.Tensor:
    if dim % 2 != 0:
        raise ValueError("sinusoidal_position_embedding requires even dim")
    position = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim)
    )
    pe = torch.zeros(length, dim, device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


# --------------------------------------------------------------------------- #
# Vendored verbatim from Open-d4rt/src/model/encoder.py                        #
# --------------------------------------------------------------------------- #
def _normalize_attention_pattern(pattern: Optional[str]) -> str:
    raw = (pattern or "global").strip().lower()
    aliases = {
        "interleaved_local_framewise_and_global": "interleaved_local_global",
        "interleaved_local_framewise_global": "interleaved_local_global",
        "interleaved_local_and_global": "interleaved_local_global",
        "global": "global",
        "full_global": "global",
    }
    return aliases.get(raw, raw)


class SelfAttentionBlock(nn.Module):
    """Pre-norm transformer block with self-attention + MLP (verbatim)."""

    def __init__(self, hidden_dim: int, num_heads: int, mlp_ratio: float, dropout: float = 0.1) -> None:
        super().__init__()
        ff_dim = int(math.ceil(hidden_dim * mlp_ratio))
        self.norm_attn = nn.LayerNorm(hidden_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_ff = nn.LayerNorm(hidden_dim)
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        q = self.norm_attn(tokens)
        attn_out, _ = self.attn(q, q, q, need_weights=False)
        x = tokens + attn_out
        x = x + self.ff(self.norm_ff(x))
        return x


class VideoPatchTransformerEncoder(nn.Module):
    """Patchify video then encode tokens with interleaved local/global attention (verbatim)."""

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int,
        patch_size_t_h_w: tuple[int, int, int],
        num_layers: int,
        num_heads: int,
        mlp_ratio: float,
        max_tokens: int = 4096,
        attention_pattern: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_tokens = max_tokens
        self.attention_pattern = _normalize_attention_pattern(attention_pattern)
        self.patch_embed = nn.Conv3d(
            in_channels=in_channels,
            out_channels=hidden_dim,
            kernel_size=patch_size_t_h_w,
            stride=patch_size_t_h_w,
        )

        self.blocks = nn.ModuleList(
            [
                SelfAttentionBlock(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=0.1,
                )
                for _ in range(num_layers)
            ]
        )
        self.block_modes = self._build_block_modes(num_layers)
        self.final_norm = nn.LayerNorm(hidden_dim)

    def _build_block_modes(self, num_layers: int) -> list[Literal["local", "global"]]:
        if self.attention_pattern == "interleaved_local_global":
            return ["local" if (i % 2 == 0) else "global" for i in range(num_layers)]
        return ["global"] * num_layers

    def _token_cap(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T', H', W']
        b, c, tp, hp, wp = x.shape
        token_count = tp * hp * wp
        if token_count <= self.max_tokens:
            return x
        scale = math.sqrt(self.max_tokens / float(token_count))
        out_h = max(1, int(round(hp * scale)))
        out_w = max(1, int(round(wp * scale)))
        return F.adaptive_avg_pool3d(x, output_size=(tp, out_h, out_w))

    def forward(self, video_b_t_c_h_w: torch.Tensor, extra_tokens: Optional[torch.Tensor] = None) -> torch.Tensor:
        if video_b_t_c_h_w.ndim != 5:
            raise ValueError(f"Expected video tensor with ndim=5, got {video_b_t_c_h_w.shape}")
        x = video_b_t_c_h_w.permute(0, 2, 1, 3, 4)  # [B, C, T, H, W]
        x = self.patch_embed(x)
        x = self._token_cap(x)

        b, c, tp, hp, wp = x.shape
        video_tokens = x.flatten(2).transpose(1, 2)  # [B, N, C]
        token_count = video_tokens.shape[1]
        pos = sinusoidal_position_embedding(token_count, self.hidden_dim, video_tokens.device)
        video_tokens = video_tokens + pos.unsqueeze(0)
        if extra_tokens is not None:
            if extra_tokens.ndim != 3:
                raise ValueError(f"Expected extra_tokens [B, N_extra, C], got {extra_tokens.shape}")
            if extra_tokens.shape[0] != b or extra_tokens.shape[2] != self.hidden_dim:
                raise ValueError(
                    f"extra_tokens must match batch and hidden dim: expected [B={b}, *, C={self.hidden_dim}], got {extra_tokens.shape}"
                )

        spatial_tokens = hp * wp
        for mode, block in zip(self.block_modes, self.blocks):
            if mode == "local":
                local = video_tokens.reshape(b, tp, spatial_tokens, c).reshape(b * tp, spatial_tokens, c)
                local = block(local)
                video_tokens = local.reshape(b, tp, spatial_tokens, c).reshape(b, tp * spatial_tokens, c)
                continue

            if extra_tokens is None:
                video_tokens = block(video_tokens)
                continue

            merged = torch.cat([video_tokens, extra_tokens], dim=1)
            merged = block(merged)
            video_tokens = merged[:, :token_count]
            extra_tokens = merged[:, token_count:]

        if extra_tokens is None:
            encoded = video_tokens
        else:
            encoded = torch.cat([video_tokens, extra_tokens], dim=1)
        return self.final_norm(encoded)


# --------------------------------------------------------------------------- #
# Bundle: encoder + aspect-ratio projector (ckpt-key-matched container)        #
# --------------------------------------------------------------------------- #
class D4RTEncoderBundle(nn.Module):
    """Encoder + aspect-ratio projector, named to match ``opend4rt.ckpt`` keys.

    Holds exactly the two D4RT submodules a REPA teacher needs — ``encoder`` and
    (optionally) ``aspect_ratio_proj`` — under the SAME attribute names the full
    ``D4RTModel`` uses, so ``self.load_state_dict(model_weights, strict=False)``
    pulls the ``encoder.*`` / ``aspect_ratio_proj.*`` tensors straight out of the
    released full-model checkpoint and ignores the decoder / heads / query /
    ``memory_proj`` keys. :meth:`encode_video` mirrors ``D4RTModel.encode_video``
    **minus** ``memory_proj`` — we tap the pre-projection encoder output (the
    normalized 1408-d feature; ``memory_proj`` is a bare decoder-side Linear).
    """

    def __init__(
        self,
        *,
        in_channels: int,
        hidden_dim: int,
        patch_size_t_h_w: tuple[int, int, int],
        num_layers: int,
        num_heads: int,
        mlp_ratio: float,
        max_tokens: int,
        attention_pattern: str,
        use_aspect_ratio_token: bool,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.use_aspect_ratio_token = bool(use_aspect_ratio_token)
        self.encoder = VideoPatchTransformerEncoder(
            in_channels=in_channels,
            hidden_dim=hidden_dim,
            patch_size_t_h_w=patch_size_t_h_w,
            num_layers=num_layers,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            max_tokens=max_tokens,
            attention_pattern=attention_pattern,
        )
        # Mirror D4RTModel.aspect_ratio_proj (Linear -> GELU -> Linear). Built only
        # when the checkpoint carries it; otherwise the teacher disables the token.
        self.aspect_ratio_proj = (
            nn.Sequential(
                nn.Linear(1, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            if self.use_aspect_ratio_token
            else None
        )

    def _project_aspect_ratio_token(
        self, video: torch.Tensor, aspect_ratio: Optional[torch.Tensor]
    ) -> Optional[torch.Tensor]:
        if self.aspect_ratio_proj is None:
            return None
        if aspect_ratio is None:
            aspect_ratio = torch.ones((video.shape[0], 1), dtype=video.dtype, device=video.device)
        else:
            aspect_ratio = aspect_ratio.to(device=video.device, dtype=video.dtype)
            if aspect_ratio.ndim == 1:
                aspect_ratio = aspect_ratio.unsqueeze(-1)
        return self.aspect_ratio_proj(aspect_ratio).unsqueeze(1)  # [B, 1, hidden]

    def encode_video(
        self, video: torch.Tensor, aspect_ratio: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """``[B, T, C, H, W]`` -> encoder tokens ``[B, N(+1), hidden]`` (post ``final_norm``).

        The optional aspect-ratio token (if built) is appended during the global
        attention blocks and trails the ``N`` video tokens in the output.
        """
        if video.ndim != 5:
            raise ValueError(f"Expected video [B,T,C,H,W], got {tuple(video.shape)}")
        extra = self._project_aspect_ratio_token(video=video, aspect_ratio=aspect_ratio)
        return self.encoder(video, extra_tokens=extra)
