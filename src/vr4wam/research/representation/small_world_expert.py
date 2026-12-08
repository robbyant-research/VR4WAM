# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Compact, context-conditioned world expert using the existing MoT DiT blocks."""

from __future__ import annotations

from torch import nn

from vr4wam.models.wan22.helpers.gradient import gradient_checkpoint_forward
from vr4wam.models.wan22.vfm_flow_expert import VFMFlowExpert
from vr4wam.models.wan22.wan_video_dit import DiTBlock


class SmallWorldExpert(VFMFlowExpert):
    """Keep the state/FM interface and common text/proprio context at smaller width."""

    block_type = DiTBlock

    def __init__(self, *, text_dim: int, **kwargs):
        super().__init__(**kwargs)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, self.hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )

    def pre_dit(
        self,
        state_tokens,
        timestep,
        freqs,
        clean_prefix_tokens=0,
        *,
        context,
        context_mask,
    ):
        pre = super().pre_dit(state_tokens, timestep, freqs, clean_prefix_tokens)
        if context.ndim != 3 or context.shape[0] != state_tokens.shape[0]:
            raise ValueError("Small world context must be [B,L,D] with matching batch.")
        if context_mask.ndim != 2 or context_mask.shape != context.shape[:2]:
            raise ValueError("Small world context mask must match [B,L].")
        pre["context"] = self.text_embedding(context.to(pre["tokens"]))
        pre["context_mask"] = (
            context_mask.to(device=pre["tokens"].device)
            .unsqueeze(1)
            .expand(-1, state_tokens.shape[1], -1)
        )
        return pre

    def forward(
        self,
        state_tokens,
        timestep,
        freqs,
        self_attn_mask=None,
        clean_prefix_tokens=0,
        *,
        context,
        context_mask,
    ):
        pre = self.pre_dit(
            state_tokens,
            timestep,
            freqs,
            clean_prefix_tokens,
            context=context,
            context_mask=context_mask,
        )
        x = pre["tokens"]
        for block in self.blocks:
            x = gradient_checkpoint_forward(
                block,
                self.use_gradient_checkpointing,
                x,
                pre["context"],
                pre["t_mod"],
                pre["freqs"],
                context_mask=pre["context_mask"],
                self_attn_mask=self_attn_mask,
            )
        return self.post_dit(x, pre)
