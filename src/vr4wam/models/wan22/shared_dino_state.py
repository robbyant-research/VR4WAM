# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Adapters for predicting DINO state with the existing Video Expert."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .wan_video_dit import Head


class SharedDINOStateAdapter(nn.Module):
    """Fuse a DINO state canvas into video tokens and predict future velocity.

    The adapter owns no Transformer blocks. Both VAE and DINO state therefore
    use the same Video Expert attention/FFN parameters; only the state input and
    output mappings are modality-specific.
    """

    def __init__(
        self,
        *,
        state_dim: int,
        hidden_dim: int,
        eps: float = 1e-6,
        zero_init_input: bool = True,
    ) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.hidden_dim = int(hidden_dim)
        if self.state_dim <= 0 or self.hidden_dim <= 0:
            raise ValueError("`state_dim` and `hidden_dim` must be positive.")

        self.state_encoder = nn.Linear(self.state_dim, self.hidden_dim)
        self.velocity_head = Head(
            self.hidden_dim,
            self.state_dim,
            patch_size=(1, 1, 1),
            eps=float(eps),
        )
        if zero_init_input:
            nn.init.zeros_(self.state_encoder.weight)
            nn.init.zeros_(self.state_encoder.bias)

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    @staticmethod
    def _future_slice(video_pre: dict[str, Any]) -> slice:
        tokens = video_pre["tokens"]
        tokens_per_frame = int(video_pre["meta"]["tokens_per_frame"])
        if tokens.ndim != 3 or not 0 < tokens_per_frame < int(tokens.shape[1]):
            raise ValueError(
                "Shared DINO state requires current and future video tokens; "
                f"got tokens={tuple(tokens.shape)}, tokens_per_frame={tokens_per_frame}."
            )
        return slice(tokens_per_frame, int(tokens.shape[1]))

    def inject(
        self,
        video_pre: dict[str, Any],
        state_tokens: torch.Tensor,
        *,
        active_token_count: int | None = None,
    ) -> dict[str, Any]:
        """Fuse the aligned ``[clean current | noisy future]`` DINO canvas."""
        encoded = self.encode_state(state_tokens)
        video_tokens = video_pre["tokens"]
        expected = tuple(int(value) for value in video_tokens.shape[:2])
        if tuple(encoded.shape[:2]) != expected:
            raise ValueError(
                "DINO/video state canvases must match: "
                f"state={tuple(encoded.shape[:2])}, video={expected}."
            )
        if active_token_count is not None:
            active_token_count = int(active_token_count)
            if not 0 < active_token_count <= int(encoded.shape[1]):
                raise ValueError(
                    "`active_token_count` must select a non-empty DINO prefix, got "
                    f"{active_token_count} for N={encoded.shape[1]}."
                )
            encoded = encoded.clone()
            encoded[:, active_token_count:] = 0

        result = dict(video_pre)
        result["tokens"] = video_tokens + encoded
        return result

    def encode_state(self, state_tokens: torch.Tensor) -> torch.Tensor:
        """Map a DINO canvas into the shared VideoDiT hidden width."""
        if state_tokens.ndim != 3 or int(state_tokens.shape[-1]) != self.state_dim:
            raise ValueError(
                f"`state_tokens` must be [B,N,{self.state_dim}], got "
                f"{tuple(state_tokens.shape)}."
            )
        return self.state_encoder(
            state_tokens.to(
                device=self.state_encoder.weight.device,
                dtype=self.state_encoder.weight.dtype,
            )
        )

    def predict_velocity(
        self,
        video_tokens: torch.Tensor,
        video_pre: dict[str, Any],
    ) -> torch.Tensor:
        """Decode future DINO velocity from the shared final hidden state."""
        if tuple(video_tokens.shape[:2]) != tuple(video_pre["tokens"].shape[:2]):
            raise ValueError(
                "Final Video Expert tokens do not match their pre-state: "
                f"tokens={tuple(video_tokens.shape)}, "
                f"pre={tuple(video_pre['tokens'].shape)}."
            )
        future = self._future_slice(video_pre)
        future_tokens = video_tokens[:, future]
        future_t = video_pre["t"][:, future]
        return self.velocity_head(future_tokens, future_t)
