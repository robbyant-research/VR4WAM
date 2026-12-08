# Copyright (c) 2026 The FastWAM Authors.
# Modified from Fast-WAM (https://github.com/yuantianyuan01/FastWAM) for VR4WAM.
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Flow-matching expert for future VFM feature states.

Unlike the historical MoT conditioning expert, this module owns a state input
projection, a timestep pathway, and a velocity head.  It therefore represents
an actual generative state stream: noisy future VFM tokens enter the expert and
the output has the same width as the frozen teacher target.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from vr4wam.models.wan22.helpers.gradient import gradient_checkpoint_forward
from vr4wam.models.wan22.wan_video_dit import (
    GateModule,
    SelfAttention,
    modulate,
    sinusoidal_embedding_1d,
)
from vr4wam.utils.logging_config import get_logger

logger = get_logger(__name__)


class VFMFlowBlock(nn.Module):
    """Text-free DiT block compatible with the shared MoT attention contract."""

    def __init__(
        self,
        hidden_dim: int,
        attn_head_dim: int,
        num_heads: int,
        ffn_dim: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.attn_head_dim = int(attn_head_dim)
        self.num_heads = int(num_heads)
        self.ffn_dim = int(ffn_dim)

        self.self_attn = SelfAttention(
            self.hidden_dim,
            self.attn_head_dim,
            self.num_heads,
            eps,
        )
        self.norm1 = nn.LayerNorm(self.hidden_dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(self.hidden_dim, eps=eps, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(self.hidden_dim, self.ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(self.ffn_dim, self.hidden_dim),
        )
        self.modulation = nn.Parameter(
            torch.randn(1, 6, self.hidden_dim) / self.hidden_dim**0.5
        )
        self.gate = GateModule()

    def forward(
        self,
        x: torch.Tensor,
        t_mod: torch.Tensor,
        freqs: torch.Tensor,
        self_attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        has_token_timestep = t_mod.ndim == 4
        chunk_dim = 2 if has_token_timestep else 1
        modulation = self.modulation.to(dtype=t_mod.dtype, device=t_mod.device)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            modulation + t_mod
        ).chunk(6, dim=chunk_dim)
        if has_token_timestep:
            shift_msa = shift_msa.squeeze(2)
            scale_msa = scale_msa.squeeze(2)
            gate_msa = gate_msa.squeeze(2)
            shift_mlp = shift_mlp.squeeze(2)
            scale_mlp = scale_mlp.squeeze(2)
            gate_mlp = gate_mlp.squeeze(2)

        attn_input = modulate(self.norm1(x), shift_msa, scale_msa)
        x = self.gate(
            x,
            gate_msa,
            self.self_attn(attn_input, freqs, self_attn_mask=self_attn_mask),
        )
        mlp_input = modulate(self.norm2(x), shift_mlp, scale_mlp)
        return self.gate(x, gate_mlp, self.ffn(mlp_input))


class VFMFlowExpert(nn.Module):
    """A roughly 1B-parameter DiT that denoises future VFM feature tokens.

    The default 30-layer ``1408/5632`` shape contains about 1.01B parameters
    including the DINOv3 input/output projections.  Its mixed-attention head
    layout remains ``24 x 128``, matching Wan2.2 and ActionDiT while allowing a
    distinct residual width.
    """

    BACKBONE_COPY_PREFIXES = ("time_embedding.", "time_projection.", "blocks.")
    block_type = VFMFlowBlock
    BACKBONE_META_KEYS = (
        "hidden_dim",
        "ffn_dim",
        "num_layers",
        "num_heads",
        "attn_head_dim",
        "freq_dim",
        "eps",
    )

    def __init__(
        self,
        state_dim: int = 1024,
        hidden_dim: int = 1408,
        ffn_dim: int = 5632,
        num_heads: int = 24,
        attn_head_dim: int = 128,
        num_layers: int = 30,
        freq_dim: int = 256,
        eps: float = 1e-6,
        use_gradient_checkpointing: bool = True,
        enforce_1b: bool = True,
    ) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.hidden_dim = int(hidden_dim)
        self.ffn_dim = int(ffn_dim)
        self.num_heads = int(num_heads)
        self.attn_head_dim = int(attn_head_dim)
        self.num_layers = int(num_layers)
        self.freq_dim = int(freq_dim)
        self.eps = float(eps)
        self.use_gradient_checkpointing = bool(use_gradient_checkpointing)
        self.mot_layer_indices = None

        if self.state_dim <= 0:
            raise ValueError(f"`state_dim` must be positive, got {self.state_dim}.")
        if self.num_heads <= 0 or self.attn_head_dim <= 0:
            raise ValueError("`num_heads` and `attn_head_dim` must be positive.")
        if self.attn_head_dim % 2 != 0:
            raise ValueError("`attn_head_dim` must be even for RoPE.")

        self.state_encoder = nn.Linear(self.state_dim, self.hidden_dim)
        self.time_embedding = nn.Sequential(
            nn.Linear(self.freq_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.time_projection = nn.Sequential(
            nn.SiLU(), nn.Linear(self.hidden_dim, self.hidden_dim * 6)
        )
        self.blocks = nn.ModuleList(
            [
                self.block_type(
                    hidden_dim=self.hidden_dim,
                    attn_head_dim=self.attn_head_dim,
                    num_heads=self.num_heads,
                    ffn_dim=self.ffn_dim,
                    eps=self.eps,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.head = nn.Linear(self.hidden_dim, self.state_dim)

        params = self.parameter_count
        if enforce_1b and not 0.95e9 <= params <= 1.10e9:
            raise ValueError(
                "The configured VFMFlowExpert is outside the declared 1B band "
                f"[0.95B, 1.10B]: got {params / 1e9:.3f}B. "
                "Set `enforce_1b=false` only for CPU tests or an explicit ablation."
            )

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def pre_dit(
        self,
        state_tokens: torch.Tensor,
        timestep: torch.Tensor,
        freqs: torch.Tensor,
        clean_prefix_tokens: int = 0,
    ) -> dict[str, Any]:
        if state_tokens.ndim != 3 or int(state_tokens.shape[-1]) != self.state_dim:
            raise ValueError(
                f"`state_tokens` must be [B,N,{self.state_dim}], got "
                f"{tuple(state_tokens.shape)}."
            )
        if timestep.ndim != 1:
            raise ValueError(
                f"`timestep` must be [B] or [1], got {tuple(timestep.shape)}."
            )
        batch_size, seq_len, _ = state_tokens.shape
        if timestep.shape[0] not in (1, batch_size):
            raise ValueError(
                f"`timestep` length must be 1 or batch size {batch_size}, got "
                f"{timestep.shape[0]}."
            )
        if timestep.shape[0] == 1 and batch_size > 1:
            if self.training:
                raise ValueError(
                    "During training, VFM state timestep length must match batch size."
                )
            timestep = timestep.expand(batch_size)
        if freqs.ndim != 3 or int(freqs.shape[0]) != int(seq_len):
            raise ValueError(
                "`freqs` must be [N,1,rope_dim] and match the state sequence; "
                f"got {tuple(freqs.shape)} for N={seq_len}."
            )
        clean_prefix_tokens = int(clean_prefix_tokens)
        if not 0 <= clean_prefix_tokens <= int(seq_len):
            raise ValueError(
                "`clean_prefix_tokens` must lie inside the state sequence, got "
                f"{clean_prefix_tokens} for N={seq_len}."
            )

        weight = self.state_encoder.weight
        state = state_tokens.to(device=weight.device, dtype=weight.dtype)
        tokens = self.state_encoder(state)
        timestep = timestep.to(device=tokens.device, dtype=tokens.dtype)
        if clean_prefix_tokens:
            token_timesteps = timestep[:, None].expand(batch_size, seq_len).clone()
            token_timesteps[:, :clean_prefix_tokens] = 0
            t = self.time_embedding(
                sinusoidal_embedding_1d(self.freq_dim, token_timesteps.reshape(-1))
            ).reshape(batch_size, seq_len, self.hidden_dim)
            t_mod = self.time_projection(t).unflatten(2, (6, self.hidden_dim))
        else:
            t = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep))
            t_mod = self.time_projection(t).unflatten(1, (6, self.hidden_dim))
        return {
            "tokens": tokens,
            "freqs": freqs.to(device=tokens.device),
            "t": t,
            "t_mod": t_mod,
            "context": None,
            "context_mask": None,
            "meta": {"batch_size": int(batch_size), "seq_len": int(seq_len)},
        }

    def post_dit(self, tokens: torch.Tensor, pre_state: dict[str, Any]) -> torch.Tensor:
        del pre_state
        return self.head(tokens)

    def forward(
        self,
        state_tokens: torch.Tensor,
        timestep: torch.Tensor,
        freqs: torch.Tensor,
        self_attn_mask: torch.Tensor | None = None,
        clean_prefix_tokens: int = 0,
    ) -> torch.Tensor:
        pre_state = self.pre_dit(
            state_tokens,
            timestep,
            freqs,
            clean_prefix_tokens=clean_prefix_tokens,
        )
        x = pre_state["tokens"]
        for block in self.blocks:
            if self.use_gradient_checkpointing:
                x = gradient_checkpoint_forward(
                    block,
                    self.use_gradient_checkpointing,
                    x,
                    pre_state["t_mod"],
                    pre_state["freqs"],
                    self_attn_mask=self_attn_mask,
                )
            else:
                x = block(
                    x,
                    pre_state["t_mod"],
                    pre_state["freqs"],
                    self_attn_mask=self_attn_mask,
                )
        return self.post_dit(x, pre_state)

    def load_backbone(self, path: str) -> None:
        """Load the interpolated Wan backbone while skipping text-only weights."""
        checkpoint = Path(path)
        if not checkpoint.is_absolute():
            checkpoint = Path(__file__).resolve().parents[4] / checkpoint
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"VFM flow-expert backbone payload not found: {checkpoint}"
            )

        payload = torch.load(str(checkpoint), map_location="cpu")
        if not isinstance(payload, dict):
            raise TypeError(f"Invalid backbone payload from {checkpoint}.")
        meta = payload.get("meta")
        backbone = payload.get("backbone_state_dict")
        if not isinstance(meta, dict) or not isinstance(backbone, dict):
            raise TypeError(
                f"Backbone payload {checkpoint} needs `meta` and `backbone_state_dict`."
            )
        expected_meta = {
            "hidden_dim": self.hidden_dim,
            "ffn_dim": self.ffn_dim,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "attn_head_dim": self.attn_head_dim,
            "freq_dim": self.freq_dim,
            "eps": self.eps,
        }
        for key in self.BACKBONE_META_KEYS:
            if key not in meta:
                raise ValueError(f"`meta.{key}` missing in {checkpoint}.")
            got = meta[key]
            want = expected_meta[key]
            if key == "eps":
                matches = abs(float(got) - float(want)) <= 1e-12
            else:
                matches = int(got) == int(want)
            if not matches:
                raise ValueError(
                    f"`meta.{key}` mismatch in {checkpoint}: expected {want}, got {got}."
                )

        own_state = self.state_dict()
        expected_keys = {
            key for key in own_state if key.startswith(self.BACKBONE_COPY_PREFIXES)
        }
        missing = sorted(expected_keys - set(backbone))
        if missing:
            raise ValueError(
                f"Backbone payload {checkpoint} is missing {len(missing)} expert "
                f"keys (first: {missing[:5]})."
            )
        merged = dict(own_state)
        for key in expected_keys:
            value = backbone[key]
            target = merged[key]
            if not isinstance(value, torch.Tensor) or tuple(value.shape) != tuple(
                target.shape
            ):
                raise ValueError(
                    f"Backbone key `{key}` has shape "
                    f"{tuple(getattr(value, 'shape', ()))}, expected {tuple(target.shape)}."
                )
            merged[key] = value.to(dtype=target.dtype)
        self.load_state_dict(merged, strict=True)
        logger.info(
            "Loaded VFM flow-expert backbone from %s (copied=%d, params=%.3fB).",
            checkpoint,
            len(expected_keys),
            self.parameter_count / 1e9,
        )
