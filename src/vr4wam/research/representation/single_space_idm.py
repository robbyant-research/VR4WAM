# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Train-only inverse-dynamics objective for the single-space S-VAE pipeline."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.vit_mae.configuration_vit_mae import ViTMAEConfig
from transformers.models.vit_mae.modeling_vit_mae import ViTMAELayer

from vr4wam.research.representation.semantic_vae import (
    SemanticFeatureVAE,
    SemanticVAEOutput,
)
from vr4wam.research.single_space_profiles import (
    SINGLE_SPACE_CHUNK_IDM_DEFAULT_HEAD_TYPE,
    validate_single_space_chunk_idm_head_type,
)


def _fixed_2d_sincos(*, height: int, width: int, hidden_dim: int) -> torch.Tensor:
    if min(int(height), int(width), int(hidden_dim)) <= 0 or int(hidden_dim) % 4:
        raise ValueError(
            "2D sin/cos encoding requires positive H/W and D divisible by 4."
        )
    axis_dim = int(hidden_dim) // 2
    frequencies = torch.arange(axis_dim // 2, dtype=torch.float32)
    frequencies = torch.pow(10000.0, -frequencies / max(axis_dim // 2, 1))

    def encode_axis(length: int) -> torch.Tensor:
        phases = (
            torch.arange(int(length), dtype=torch.float32)[:, None]
            * frequencies[None]
        )
        return torch.cat([phases.sin(), phases.cos()], dim=1)

    y = encode_axis(height)[:, None, :].expand(height, width, axis_dim)
    x = encode_axis(width)[None, :, :].expand(height, width, axis_dim)
    return torch.cat([y, x], dim=2).reshape(height * width, hidden_dim)


class _CrossAttentionReadoutBlock(nn.Module):
    """Update each action query from state memory without query self-attention."""

    def __init__(self, *, hidden_dim: int, num_heads: int) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(hidden_dim)
        self.memory_norm = nn.LayerNorm(hidden_dim)
        self.cross_attention = nn.MultiheadAttention(
            hidden_dim,
            num_heads,
            dropout=0.0,
            batch_first=True,
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.GELU(),
            nn.Linear(4 * hidden_dim, hidden_dim),
        )

    def forward(self, queries: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        normalized_memory = self.memory_norm(memory)
        attended, _ = self.cross_attention(
            self.query_norm(queries),
            normalized_memory,
            normalized_memory,
            need_weights=False,
        )
        queries = queries + attended
        return queries + self.ffn(self.ffn_norm(queries))


class ChunkInverseDynamicsHead(nn.Module):
    """Predict a low-level action chunk from three native-grid state slots."""

    def __init__(
        self,
        *,
        latent_dim: int,
        action_dim: int,
        grid_size: tuple[int, int],
        num_views: int = 2,
        num_transitions: int = 2,
        actions_per_transition: int = 16,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 8,
        head_type: str = SINGLE_SPACE_CHUNK_IDM_DEFAULT_HEAD_TYPE,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim)
        self.grid_size = (int(grid_size[0]), int(grid_size[1]))
        self.num_views = int(num_views)
        self.num_transitions = int(num_transitions)
        self.actions_per_transition = int(actions_per_transition)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.head_type = validate_single_space_chunk_idm_head_type(head_type)
        if min(
            self.latent_dim,
            self.action_dim,
            *self.grid_size,
            self.num_views,
            self.num_transitions,
            self.actions_per_transition,
            self.hidden_dim,
            self.num_layers,
            self.num_heads,
        ) <= 0:
            raise ValueError("Chunk-IDM dimensions must be positive.")
        if self.hidden_dim % self.num_heads:
            raise ValueError("Chunk-IDM hidden_dim must be divisible by num_heads.")
        if self.hidden_dim % 4:
            raise ValueError("Chunk-IDM hidden_dim must be divisible by 4.")

        self.input_projection = nn.Linear(3 * self.latent_dim, self.hidden_dim)
        self.camera_embedding = nn.Embedding(self.num_views, self.hidden_dim)
        self.transition_embedding = nn.Embedding(
            self.num_transitions, self.hidden_dim
        )
        position = _fixed_2d_sincos(
            height=self.grid_size[0],
            width=self.grid_size[1],
            hidden_dim=self.hidden_dim,
        )
        self.register_buffer("position_embedding", position, persistent=False)
        self.action_queries = nn.Parameter(
            torch.empty(1, self.actions_per_transition, self.hidden_dim)
        )
        nn.init.normal_(self.action_queries, std=0.02)
        self.decoder = None
        self.joint_blocks = nn.ModuleList()
        self.joint_norm = None
        self.cross_blocks = nn.ModuleList()
        self.cross_norm = None
        if self.head_type == "decoder":
            layer = nn.TransformerDecoderLayer(
                d_model=self.hidden_dim,
                nhead=self.num_heads,
                dim_feedforward=4 * self.hidden_dim,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.decoder = nn.TransformerDecoder(
                layer,
                num_layers=self.num_layers,
                norm=nn.LayerNorm(self.hidden_dim),
            )
        elif self.head_type == "joint_token":
            config = ViTMAEConfig(
                hidden_size=self.hidden_dim,
                num_hidden_layers=self.num_layers,
                num_attention_heads=self.num_heads,
                intermediate_size=4 * self.hidden_dim,
                hidden_dropout_prob=0.0,
                attention_probs_dropout_prob=0.0,
                _attn_implementation="eager",
            )
            self.joint_blocks = nn.ModuleList(
                ViTMAELayer(config) for _ in range(self.num_layers)
            )
            self.joint_norm = nn.LayerNorm(self.hidden_dim)
        elif self.head_type == "cross_only":
            self.cross_blocks = nn.ModuleList(
                _CrossAttentionReadoutBlock(
                    hidden_dim=self.hidden_dim,
                    num_heads=self.num_heads,
                )
                for _ in range(self.num_layers)
            )
            self.cross_norm = nn.LayerNorm(self.hidden_dim)
        else:  # validate_single_space_chunk_idm_head_type is fail-closed.
            raise AssertionError(f"Unhandled chunk-IDM head type {self.head_type!r}.")
        self.output_projection = nn.Linear(self.hidden_dim, self.action_dim)

    @property
    def action_horizon(self) -> int:
        return self.num_transitions * self.actions_per_transition

    def architecture(self) -> dict[str, int | list[int] | str]:
        return {
            "type": "native_grid_chunk_inverse_dynamics",
            "latent_dim": self.latent_dim,
            "action_dim": self.action_dim,
            "grid_size": list(self.grid_size),
            "num_views": self.num_views,
            "num_transitions": self.num_transitions,
            "actions_per_transition": self.actions_per_transition,
            "action_horizon": self.action_horizon,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "topology": self.head_type,
            "state_readout": "current_future_delta_native_grid",
        }

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        expected_tokens = self.grid_size[0] * self.grid_size[1]
        expected_shape = (
            int(states.shape[0]) if states.ndim == 5 else -1,
            self.num_transitions + 1,
            self.num_views,
            expected_tokens,
            self.latent_dim,
        )
        if states.ndim != 5 or tuple(states.shape[1:]) != expected_shape[1:]:
            raise ValueError(
                "Chunk-IDM states must be [B,T+1,V,N,D], got "
                f"{tuple(states.shape)}; expected tail {expected_shape[1:]}."
            )
        batch_size = int(states.shape[0])
        current = states[:, :-1]
        future = states[:, 1:]
        transition = torch.cat([current, future, future - current], dim=-1)
        memory = self.input_projection(transition)
        position = self.position_embedding.to(dtype=memory.dtype)
        memory = memory + position[None, None, None]
        camera_ids = torch.arange(self.num_views, device=memory.device)
        memory = memory + self.camera_embedding(camera_ids)[None, None, :, None]
        transition_ids = torch.arange(self.num_transitions, device=memory.device)
        transition_embedding = self.transition_embedding(transition_ids)
        memory = memory + transition_embedding[None, :, None, None]
        memory = memory.reshape(
            batch_size * self.num_transitions,
            self.num_views * expected_tokens,
            self.hidden_dim,
        )
        queries = self.action_queries.expand(
            batch_size * self.num_transitions, -1, -1
        )
        queries = queries + transition_embedding.repeat(batch_size, 1).reshape(
            batch_size * self.num_transitions, 1, self.hidden_dim
        )
        if self.head_type == "decoder":
            if self.decoder is None:
                raise RuntimeError("Decoder chunk-IDM head is not initialized.")
            decoded = self.decoder(tgt=queries, memory=memory)
        elif self.head_type == "joint_token":
            if self.joint_norm is None:
                raise RuntimeError("Joint-token chunk-IDM head is not initialized.")
            hidden = torch.cat([memory, queries], dim=1)
            hidden = SemanticFeatureVAE._run_blocks(hidden, self.joint_blocks)
            decoded = self.joint_norm(hidden[:, -self.actions_per_transition :])
        elif self.head_type == "cross_only":
            if self.cross_norm is None:
                raise RuntimeError("Cross-only chunk-IDM head is not initialized.")
            decoded = queries
            for block in self.cross_blocks:
                decoded = block(decoded, memory)
            decoded = self.cross_norm(decoded)
        else:  # validate_single_space_chunk_idm_head_type is fail-closed.
            raise AssertionError(f"Unhandled chunk-IDM head type {self.head_type!r}.")
        return self.output_projection(decoded).reshape(
            batch_size, self.action_horizon, self.action_dim
        )


@dataclass(frozen=True)
class SingleSpaceIDMTaskOutput:
    visual: SemanticVAEOutput
    predicted_action: torch.Tensor | None
    idm_parameter_dependency: torch.Tensor


@dataclass(frozen=True)
class SingleSpaceIDMStage1Loss:
    total: torch.Tensor
    visual: dict[str, torch.Tensor]
    idm: torch.Tensor


class SingleSpaceIDMTask(nn.Module):
    """One training graph containing the existing codec and a disposable IDM head."""

    def __init__(
        self,
        codec: SemanticFeatureVAE,
        inverse_dynamics: ChunkInverseDynamicsHead,
    ) -> None:
        super().__init__()
        self.codec = codec
        self.inverse_dynamics = inverse_dynamics
        if codec.latent_dim != inverse_dynamics.latent_dim:
            raise ValueError("S-VAE and chunk-IDM latent dimensions differ.")

    def predict_action(self, window_tokens: torch.Tensor) -> torch.Tensor:
        if window_tokens.ndim != 4:
            raise ValueError(
                "IDM window tokens must be [B,slots*views,N,D], got "
                f"{tuple(window_tokens.shape)}."
            )
        batch_size, rows, token_count, width = (
            int(value) for value in window_tokens.shape
        )
        expected_rows = (
            self.inverse_dynamics.num_transitions + 1
        ) * self.inverse_dynamics.num_views
        if rows != expected_rows or width != self.codec.input_dim:
            raise ValueError(
                "IDM window token contract mismatch: "
                f"rows={rows}, width={width}; expected "
                f"rows={expected_rows}, width={self.codec.input_dim}."
            )
        _, mean, _ = self.codec.encode(
            window_tokens.reshape(batch_size * rows, token_count, width),
            sample_posterior=False,
        )
        states = mean.reshape(
            batch_size,
            self.inverse_dynamics.num_transitions + 1,
            self.inverse_dynamics.num_views,
            token_count,
            self.codec.latent_dim,
        )
        return self.inverse_dynamics(states)

    def _parameter_dependency(self) -> torch.Tensor:
        """Keep every disposable-head parameter in every DDP backward graph."""

        dependency = None
        for parameter in self.inverse_dynamics.parameters():
            term = parameter.reshape(-1)[0] * 0.0
            dependency = term if dependency is None else dependency + term
        if dependency is None:
            raise RuntimeError("Chunk-IDM head unexpectedly has no parameters.")
        return dependency

    def forward(
        self,
        row_tokens: torch.Tensor,
        *,
        idm_window_tokens: torch.Tensor | None,
        sample_posterior: bool,
    ) -> SingleSpaceIDMTaskOutput:
        visual = self.codec(
            row_tokens,
            sample_posterior=sample_posterior,
        )
        predicted_action = None
        if idm_window_tokens is not None and int(idm_window_tokens.shape[0]) > 0:
            predicted_action = self.predict_action(idm_window_tokens)
        return SingleSpaceIDMTaskOutput(
            visual=visual,
            predicted_action=predicted_action,
            idm_parameter_dependency=self._parameter_dependency(),
        )


def chunk_inverse_dynamics_per_window(
    predicted_action: torch.Tensor,
    target_action: torch.Tensor,
    action_is_pad: torch.Tensor,
    action_dim_is_pad: torch.Tensor,
) -> torch.Tensor:
    """Return one masked Smooth-L1 value for each action chunk."""
    if tuple(predicted_action.shape) != tuple(target_action.shape):
        raise ValueError(
            "Chunk-IDM prediction/target mismatch: "
            f"{tuple(predicted_action.shape)} vs {tuple(target_action.shape)}."
        )
    batch_size, horizon, action_dim = (
        int(value) for value in target_action.shape
    )
    if tuple(action_is_pad.shape) != (batch_size, horizon):
        raise ValueError("Chunk-IDM action_is_pad shape is invalid.")
    if tuple(action_dim_is_pad.shape) != (batch_size, action_dim):
        raise ValueError("Chunk-IDM action_dim_is_pad shape is invalid.")
    valid = (~action_is_pad)[:, :, None] & (~action_dim_is_pad)[:, None, :]
    elementwise = F.smooth_l1_loss(
        predicted_action.float(),
        target_action.float(),
        reduction="none",
    )
    valid_float = valid.to(dtype=elementwise.dtype)
    return (elementwise * valid_float).sum(dim=(1, 2)) / valid_float.sum(
        dim=(1, 2)
    ).clamp_min(1.0)


def row_anchored_chunk_inverse_dynamics_loss(
    predicted_action: torch.Tensor,
    target_action: torch.Tensor,
    action_is_pad: torch.Tensor,
    action_dim_is_pad: torch.Tensor,
    *,
    row_batch_size: int,
    rows_per_window: int,
) -> torch.Tensor:
    """Match one IDM objective per window without changing visual row sampling."""
    row_batch_size = int(row_batch_size)
    rows_per_window = int(rows_per_window)
    if row_batch_size <= 0 or rows_per_window <= 0:
        raise ValueError("Row batch size and rows per window must be positive.")
    per_window = chunk_inverse_dynamics_per_window(
        predicted_action,
        target_action,
        action_is_pad,
        action_dim_is_pad,
    )
    return float(rows_per_window) * per_window.sum() / float(row_batch_size)


def single_space_idm_stage1_loss(
    output: SingleSpaceIDMTaskOutput,
    target_tokens: torch.Tensor,
    target_action: torch.Tensor,
    action_is_pad: torch.Tensor,
    action_dim_is_pad: torch.Tensor,
    *,
    row_batch_size: int,
    rows_per_window: int,
    kl_weight: float,
    kl_scale: float,
    idm_weight: float,
    idm_scale: float,
) -> SingleSpaceIDMStage1Loss:
    """Compute the chunk-IDM objective of S-VAE training, including its DDP dependency."""

    scalar_values = {
        "kl_weight": float(kl_weight),
        "kl_scale": float(kl_scale),
        "idm_weight": float(idm_weight),
        "idm_scale": float(idm_scale),
    }
    if any(not math.isfinite(value) or value < 0.0 for value in scalar_values.values()):
        raise ValueError(f"S-VAE loss scales must be finite and non-negative: {scalar_values}.")
    visual = SemanticFeatureVAE.reconstruction_losses(
        output.visual,
        target_tokens,
        cosine_weight=1.0,
        spectral_weight=0.01,
    )
    total = visual["reconstruction"] + (
        scalar_values["kl_weight"] * scalar_values["kl_scale"] * visual["kl"]
    )
    idm = visual["reconstruction"].new_zeros(())
    if output.predicted_action is not None:
        idm = row_anchored_chunk_inverse_dynamics_loss(
            output.predicted_action,
            target_action,
            action_is_pad,
            action_dim_is_pad,
            row_batch_size=row_batch_size,
            rows_per_window=rows_per_window,
        )
        total = total + (
            scalar_values["idm_weight"] * scalar_values["idm_scale"] * idm
        )
    total = total + output.idm_parameter_dependency
    return SingleSpaceIDMStage1Loss(total=total, visual=visual, idm=idm)
