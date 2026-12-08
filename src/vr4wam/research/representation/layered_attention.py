# Copyright (c) 2026 The FastWAM Authors.
# Modified from Fast-WAM (https://github.com/yuantianyuan01/FastWAM) for VR4WAM.
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Per-layer world attention masks for opt-in composition Joint Attention depth.

The loops below mirror ``_run_dense_mot_subset``, ``MoT.forward`` (dense
experts, no fusion payload) and ``MoT.prefill_video_cache`` call for call,
reusing the MoT's own helpers. The only difference is that layer ``i`` reads
``layer_masks[i]`` instead of one shared mask. Callers keep the original path
when no table exists, so released and existing composition runs never enter
this module.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch


def joint_attention_layer_masks(
    *,
    isolated: torch.Tensor,
    joint: torch.Tensor,
    num_layers: int,
    joint_last_k: int,
) -> tuple[torch.Tensor, ...]:
    """First ``L-k`` layers isolate spaces; the last ``k`` attend jointly."""
    num_layers, joint_last_k = int(num_layers), int(joint_last_k)
    if not 0 <= joint_last_k <= num_layers:
        raise ValueError(
            f"joint_last_k must lie in [0, {num_layers}], got {joint_last_k}."
        )
    if isolated.shape != joint.shape:
        raise ValueError("Isolated and joint world masks must share one token grid.")
    # Two tensors shared by reference: distinct masks are built only once.
    return (isolated,) * (num_layers - joint_last_k) + (joint,) * joint_last_k


def _validate_layer_masks(layer_masks, *, num_layers: int, seq_len: int):
    masks = tuple(layer_masks)
    if len(masks) != num_layers:
        raise ValueError(
            f"Layered attention needs {num_layers} masks, got {len(masks)}."
        )
    for mask in masks:
        if mask.ndim != 2 or tuple(mask.shape) != (seq_len, seq_len):
            raise ValueError(
                "Layered attention mask must match all selected tokens: "
                f"got {tuple(mask.shape)}, expected ({seq_len}, {seq_len})."
            )
    return masks


def run_dense_layers(
    mot,
    *,
    expert_names: Sequence[str],
    embeds_all: dict[str, torch.Tensor],
    freqs_all: dict[str, torch.Tensor],
    context_all: dict[str, dict[str, torch.Tensor] | None],
    t_mod_all: dict[str, torch.Tensor],
    layer_masks: Sequence[torch.Tensor],
    tap_layers: list[int] | None = None,
    taps_out: dict[int, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Dense MoT experts with one [S,S] attention mask per layer."""
    expert_names = tuple(expert_names)
    if not expert_names:
        raise ValueError("`expert_names` must be non-empty.")
    missing = [name for name in expert_names if name not in mot.mixtures]
    if missing:
        raise ValueError(f"Unknown MoT experts in subset: {missing}.")
    if mot._mot_layer_maps:
        raise ValueError("Layered attention requires dense MoT experts.")
    seq_lens = [int(embeds_all[name].shape[1]) for name in expert_names]
    masks = _validate_layer_masks(
        layer_masks, num_layers=mot.num_layers, seq_len=sum(seq_lens)
    )

    tokens_all = {name: embeds_all[name] for name in expert_names}
    for layer_idx in range(mot.num_layers):
        q_chunks: list[torch.Tensor] = []
        k_chunks: list[torch.Tensor] = []
        v_chunks: list[torch.Tensor] = []
        cached: dict[str, dict[str, Any]] = {}
        for name in expert_names:
            expert = mot.mixtures[name]
            block = expert.blocks[layer_idx]
            (
                q,
                k,
                v,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_gradient_checkpointing,
            ) = mot._build_expert_attention_io(
                expert=expert,
                block=block,
                x=tokens_all[name],
                freqs=freqs_all[name],
                t_mod=t_mod_all[name],
            )
            q_chunks.append(q)
            k_chunks.append(k)
            v_chunks.append(v)
            cached[name] = {
                "block": block,
                "residual_x": residual_x,
                "gate_msa": gate_msa,
                "shift_mlp": shift_mlp,
                "scale_mlp": scale_mlp,
                "gate_mlp": gate_mlp,
                "use_gradient_checkpointing": use_gradient_checkpointing,
            }

        mixed = mot._mixed_attention(
            q_cat=torch.cat(q_chunks, dim=1),
            k_cat=torch.cat(k_chunks, dim=1),
            v_cat=torch.cat(v_chunks, dim=1),
            attention_mask=masks[layer_idx],
        )
        start = 0
        for name, seq_len in zip(expert_names, seq_lens):
            end = start + seq_len
            state = cached[name]
            tokens_all[name] = mot._apply_post_with_optional_checkpoint(
                block=state["block"],
                residual_x=state["residual_x"],
                gate_msa=state["gate_msa"],
                shift_mlp=state["shift_mlp"],
                scale_mlp=state["scale_mlp"],
                gate_mlp=state["gate_mlp"],
                use_gradient_checkpointing=state["use_gradient_checkpointing"],
                mixed_slice=mixed[:, start:end, :],
                context_payload=context_all.get(name),
            )
            start = end
        if tap_layers is not None and taps_out is not None and layer_idx in tap_layers:
            taps_out[int(layer_idx)] = tokens_all["video"]
    return tokens_all


def prefill_video_cache_layered(
    mot,
    *,
    video_tokens: torch.Tensor,
    video_freqs: torch.Tensor,
    video_t_mod: torch.Tensor,
    video_context_payload: dict | None,
    layer_masks: Sequence[torch.Tensor],
) -> list[dict[str, torch.Tensor]]:
    """``MoT.prefill_video_cache`` with the matching per-layer world mask."""
    if "video" not in mot.mixtures:
        raise ValueError("MoT requires `video` expert for layered prefill.")
    masks = _validate_layer_masks(
        layer_masks, num_layers=mot.num_layers, seq_len=int(video_tokens.shape[1])
    )
    expert = mot.mixtures["video"]
    x = video_tokens
    kv_cache: list[dict[str, torch.Tensor]] = []
    for layer_idx in range(mot.num_layers):
        block = expert.blocks[layer_idx]
        (
            q,
            k,
            v,
            residual_x,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
            use_gradient_checkpointing,
        ) = mot._build_expert_attention_io(
            expert=expert,
            block=block,
            x=x,
            freqs=video_freqs,
            t_mod=video_t_mod,
        )
        mixed = mot._mixed_attention(
            q_cat=q,
            k_cat=k,
            v_cat=v,
            attention_mask=masks[layer_idx],
        )
        x = mot._apply_post_with_optional_checkpoint(
            block=block,
            residual_x=residual_x,
            gate_msa=gate_msa,
            shift_mlp=shift_mlp,
            scale_mlp=scale_mlp,
            gate_mlp=gate_mlp,
            use_gradient_checkpointing=use_gradient_checkpointing,
            mixed_slice=mixed,
            context_payload=video_context_payload,
        )
        kv_cache.append({"k": k, "v": v})
    return kv_cache
