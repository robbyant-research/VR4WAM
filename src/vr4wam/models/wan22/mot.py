# Copyright (c) 2026 The FastWAM Authors.
# Modified from Fast-WAM (https://github.com/yuantianyuan01/FastWAM) for VR4WAM.
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from .wan_video_dit import flash_attention, modulate, rope_apply
from vr4wam.utils.logging_config import get_logger

logger = get_logger(__name__)


class MoT(nn.Module):
    def __init__(
        self,
        mixtures: Dict[str, nn.Module],
        mot_checkpoint_mixed_attn: bool = True,
    ):
        super().__init__()
        if not mixtures:
            raise ValueError("`mixtures` cannot be empty.")
        if "video" not in mixtures or "action" not in mixtures:
            raise ValueError("`mixtures` must include both 'video' and 'action' experts.")

        self.mixtures = nn.ModuleDict(mixtures)
        self.expert_order = list(self.mixtures.keys())
        self.mot_checkpoint_mixed_attn = mot_checkpoint_mixed_attn
        if mot_checkpoint_mixed_attn:
            logger.info("Using gradient checkpointing for mixture attention. This will save memory but use more computation.")

        first_expert = self.mixtures[self.expert_order[0]]
        self.num_layers = len(first_expert.blocks)
        self.num_heads = first_expert.num_heads
        self.attn_head_dim = first_expert.attn_head_dim

        # --- Partial-depth action-expert seam (inert when no expert is mapped = baseline): ---
        # per-expert partial layer maps.
        # An expert exposing `mot_layer_indices` (e.g. the half-depth ActionDiT) joins the joint
        # attention ONLY at those layer indices: its block j runs at layer mot_layer_indices[j].
        # Experts without the attribute keep the released dense 1:1 pairing AND the released
        # equal-num-layers contract, byte-for-byte.
        if getattr(first_expert, "mot_layer_indices", None) is not None:
            raise ValueError(
                f"Reference expert '{self.expert_order[0]}' must not define `mot_layer_indices` "
                "(MoT depth is taken from the first expert)."
            )
        self._mot_layer_maps: Dict[str, Dict[int, int]] = {}
        for name in self.expert_order[1:]:
            expert = self.mixtures[name]
            layer_indices = getattr(expert, "mot_layer_indices", None)
            if layer_indices is None:
                if len(expert.blocks) != self.num_layers:
                    raise ValueError(
                        f"All experts must have same number of layers; got {self.num_layers} and {len(expert.blocks)}"
                    )
            else:
                indices = [int(i) for i in layer_indices]
                if len(indices) != len(expert.blocks):
                    raise ValueError(
                        f"Expert '{name}': `mot_layer_indices` length {len(indices)} != num blocks {len(expert.blocks)}"
                    )
                if any(b <= a for a, b in zip(indices, indices[1:])):
                    raise ValueError(
                        f"Expert '{name}': `mot_layer_indices` must be strictly increasing, got {indices}"
                    )
                if indices[0] < 0 or indices[-1] >= self.num_layers:
                    raise ValueError(
                        f"Expert '{name}': `mot_layer_indices` must lie in [0, {self.num_layers - 1}], got {indices}"
                    )
                self._mot_layer_maps[name] = {layer_idx: block_pos for block_pos, layer_idx in enumerate(indices)}
            if expert.num_heads != self.num_heads:
                raise ValueError(
                    f"All experts must have same num_heads; got {self.num_heads} and {expert.num_heads}"
                )
            if expert.attn_head_dim != self.attn_head_dim:
                raise ValueError(
                    "All experts must have same attn_head_dim; "
                    f"got {self.attn_head_dim} and {expert.attn_head_dim}"
                )

        logger.info(f"Initialized MoT with experts: {self.expert_order}, num_layers={self.num_layers}")
        for name, layer_map in self._mot_layer_maps.items():
            logger.info(
                f"  Expert '{name}': PARTIAL layer map — {len(layer_map)} blocks joined at layers {sorted(layer_map)}"
            )
        for name in self.expert_order:
            expert = self.mixtures[name]
            logger.info(f"  Expert '{name}': num_params={sum(p.numel() for p in expert.parameters()) / 1e9:.2f} B")

    def register_expert(self, name: str, expert: nn.Module) -> None:
        """MoT-expert seam (additive — never called on the baseline): register a
        conditioning expert into the joint attention post-construction.

        The research layer (``build_injection`` for the ``mot`` coupling) uses
        this to seat a frozen-teacher stream's expert body (mixture key e.g.
        ``"vfm"``) next to the released video/action pair. Registration puts the
        expert's parameters on ``self.mixtures`` (→ the trainer's ``model.dit``
        optimizer collection and the checkpoint ``mot`` blob, automatically).
        Validation mirrors ``__init__``'s per-expert contract checks — kept
        duplicated on purpose so the released constructor is not refactored.
        After registration, ``forward`` REQUIRES the new expert's entries in
        ``embeds_all``/``freqs_all``/``t_mod_all`` (missing keys raise), so a
        registered expert can never be silently dropped from the joint pass.
        """
        name = str(name)
        if name in self.mixtures:
            raise ValueError(f"MoT expert '{name}' is already registered.")
        layer_indices = getattr(expert, "mot_layer_indices", None)
        if layer_indices is None:
            if len(expert.blocks) != self.num_layers:
                raise ValueError(
                    f"All experts must have same number of layers; got {self.num_layers} and {len(expert.blocks)}"
                )
        else:
            indices = [int(i) for i in layer_indices]
            if len(indices) != len(expert.blocks):
                raise ValueError(
                    f"Expert '{name}': `mot_layer_indices` length {len(indices)} != num blocks {len(expert.blocks)}"
                )
            if any(b <= a for a, b in zip(indices, indices[1:])):
                raise ValueError(
                    f"Expert '{name}': `mot_layer_indices` must be strictly increasing, got {indices}"
                )
            if indices[0] < 0 or indices[-1] >= self.num_layers:
                raise ValueError(
                    f"Expert '{name}': `mot_layer_indices` must lie in [0, {self.num_layers - 1}], got {indices}"
                )
            self._mot_layer_maps[name] = {layer_idx: block_pos for block_pos, layer_idx in enumerate(indices)}
        if expert.num_heads != self.num_heads:
            raise ValueError(
                f"All experts must have same num_heads; got {self.num_heads} and {expert.num_heads}"
            )
        if expert.attn_head_dim != self.attn_head_dim:
            raise ValueError(
                "All experts must have same attn_head_dim; "
                f"got {self.attn_head_dim} and {expert.attn_head_dim}"
            )
        self.mixtures[name] = expert
        self.expert_order = list(self.mixtures.keys())
        logger.info(
            f"Registered MoT expert '{name}' (num_params="
            f"{sum(p.numel() for p in expert.parameters()) / 1e9:.2f} B); "
            f"expert_order={self.expert_order}"
        )

    @staticmethod
    def _split_modulation(block, t_mod: torch.Tensor):
        has_seq = len(t_mod.shape) == 4
        chunk_dim = 2 if has_seq else 1

        base_mod = block.modulation.to(dtype=t_mod.dtype, device=t_mod.device)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (base_mod + t_mod).chunk(6, dim=chunk_dim)
        if has_seq:
            # means t_mod has separate modulation for each token, otherwise same modulation for all tokens in the block
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                shift_msa.squeeze(2),
                scale_msa.squeeze(2),
                gate_msa.squeeze(2),
                shift_mlp.squeeze(2),
                scale_mlp.squeeze(2),
                gate_mlp.squeeze(2),
            )
        return shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp

    def _mixed_attention(
        self,
        q_cat: torch.Tensor,
        k_cat: torch.Tensor,
        v_cat: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        attn_mask = attention_mask.to(device=q_cat.device)

        def _forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return flash_attention(q=q, k=k, v=v, num_heads=self.num_heads, ctx_mask=attn_mask)

        if self.mot_checkpoint_mixed_attn and self.training:
            return torch.utils.checkpoint.checkpoint(
                _forward,
                q_cat,
                k_cat,
                v_cat,
                use_reentrant=False,
            )
        return _forward(q_cat, k_cat, v_cat)

    @staticmethod
    def _apply_expert_post_block(
        block,
        residual_x: torch.Tensor,
        mixed_attn_out: torch.Tensor,
        gate_msa: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        context_payload: Optional[dict],
        fusion_payload=None,
        fusion_layer_idx: Optional[int] = None,
    ) -> torch.Tensor:
        x = block.gate(residual_x, gate_msa, block.self_attn.o(mixed_attn_out))

        if context_payload is not None:
            context = context_payload.get("context")
            if context is not None:
                context_mask = context_payload.get("mask")
                if context_mask is not None and context_mask.dim() == 3:
                    context_mask = context_mask.unsqueeze(1)
                x = x + block.cross_attn(block.norm3(x), context, ctx_mask=context_mask)

        # --- fusion seam (inert when fusion_payload is None = baseline/REPA): input couplings
        # (research layer) read the frozen teacher's z_Φ here via a gated cross-attention
        # with a zero-initialized gate — after the text cross-attn residual, before FFN.
        # The payload is an opaque research-layer handle (an input coupling); this seam
        # only calls its applies_to/apply hooks and never inspects it.
        if fusion_payload is not None and fusion_payload.applies_to(int(fusion_layer_idx)):
            x = fusion_payload.apply(int(fusion_layer_idx), x)

        mlp_input = modulate(block.norm2(x), shift_mlp, scale_mlp)
        x = block.gate(x, gate_mlp, block.ffn(mlp_input))
        return x

    def _build_expert_attention_io(
        self,
        expert,
        block,
        x: torch.Tensor,
        freqs: torch.Tensor,
        t_mod: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        bool,
    ]:
        """Build per-expert attention tensors and post-block states.

        Args:
            expert: Expert module that owns this `block`; only used to read
                `use_gradient_checkpointing`.
            block: Transformer block for current layer (`expert.blocks[layer_idx]`).
            x: Current expert tokens, shape [B, S, D].
            freqs: RoPE frequencies aligned with token sequence, shape [S, 1, rope_dim].
            t_mod: Time modulation tensor for this expert/layer.

        Returns:
            q: Query after q-proj, RMSNorm, and RoPE, shape [B, S, H*Dh].
            k: Key after k-proj, RMSNorm, and RoPE, shape [B, S, H*Dh].
            v: Value after v-proj, shape [B, S, H*Dh].
            residual_x: Original input `x` for residual path in post block.
            gate_msa: Gating tensor for self-attention residual branch.
            shift_mlp: Shift tensor for MLP modulation.
            scale_mlp: Scale tensor for MLP modulation.
            gate_mlp: Gating tensor for MLP residual branch.
            use_gradient_checkpointing: Whether this expert enables checkpointing.
        """
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self._split_modulation(block, t_mod)
        attn_input = modulate(block.norm1(x), shift_msa, scale_msa)

        q = block.self_attn.norm_q(block.self_attn.q(attn_input))
        k = block.self_attn.norm_k(block.self_attn.k(attn_input))
        v = block.self_attn.v(attn_input)

        q = rope_apply(q, freqs, block.num_heads)
        k = rope_apply(k, freqs, block.num_heads)

        use_gradient_checkpointing = bool(getattr(expert, "use_gradient_checkpointing", False))
        return (
            q,
            k,
            v,
            x,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
            use_gradient_checkpointing,
        )

    def _apply_post_with_optional_checkpoint(
        self,
        block,
        residual_x: torch.Tensor,
        gate_msa: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        use_gradient_checkpointing: bool,
        mixed_slice: torch.Tensor,
        context_payload: Optional[dict],
        fusion_payload=None,
        fusion_layer_idx: Optional[int] = None,
    ) -> torch.Tensor:
        """Apply post-attention computations, with optional checkpointing.

        Args:
            block: Transformer block for current layer.
            residual_x: Residual input tokens before attention update, shape [B, S, D].
            gate_msa: Gating tensor used after mixed self-attention.
            shift_mlp: Shift tensor for MLP input modulation.
            scale_mlp: Scale tensor for MLP input modulation.
            gate_mlp: Gating tensor used after MLP.
            use_gradient_checkpointing: If True and training, checkpoint this post block.
            mixed_slice: Mixed-attention output for this expert, shape [B, S, H*Dh].
            context_payload: Optional dict for cross-attention.
                - `context`: encoder states [B, L, D]
                - `mask`: attention mask [B, S, L] or [B, 1, S, L]
            fusion_payload: Optional fusion seam handle (input couplings; None = baseline/REPA).
                Captured by closure like `context_payload` — safe under the non-reentrant
                checkpoint (its K/V tensors were computed OUTSIDE the checkpointed region,
                once per forward).
            fusion_layer_idx: Video-expert layer index for the fusion gate/routing.

        Returns:
            Updated expert tokens after self-attn residual, optional cross-attn, and MLP.
        """
        def _post_fn(
            _mixed_slice: torch.Tensor,
            _x: torch.Tensor,
            _gate_msa: torch.Tensor,
            _shift_mlp: torch.Tensor,
            _scale_mlp: torch.Tensor,
            _gate_mlp: torch.Tensor,
            _block=block,
            _context_payload=context_payload,
            _fusion_payload=fusion_payload,
            _fusion_layer_idx=fusion_layer_idx,
        ) -> torch.Tensor:
            return self._apply_expert_post_block(
                block=_block,
                residual_x=_x,
                mixed_attn_out=_mixed_slice,
                gate_msa=_gate_msa,
                shift_mlp=_shift_mlp,
                scale_mlp=_scale_mlp,
                gate_mlp=_gate_mlp,
                context_payload=_context_payload,
                fusion_payload=_fusion_payload,
                fusion_layer_idx=_fusion_layer_idx,
            )

        if use_gradient_checkpointing and self.training:
            return torch.utils.checkpoint.checkpoint(
                _post_fn,
                mixed_slice,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_reentrant=False,
            )
        return _post_fn(
            mixed_slice,
            residual_x,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        )

    def prefill_video_cache(
        self,
        video_tokens: torch.Tensor,
        video_freqs: torch.Tensor,
        video_t_mod: torch.Tensor,
        video_context_payload: Optional[dict],
        video_attention_mask: torch.Tensor,
        fusion_payload=None,
        tap_layers: Optional[list] = None,
        taps_out: Optional[dict] = None,
    ) -> list[dict[str, torch.Tensor]]:
        """Prefill video branch once and cache per-layer K/V for action denoising.

        Args:
            video_tokens: Video tokens before layer 0, shape [B, Sv, D].
            video_freqs: Video RoPE frequencies, shape [Sv, 1, rope_dim].
            video_t_mod: Video time modulation tensor.
            video_context_payload: Optional dict for video cross-attention.
                - `context`: encoder states [B, L, D]
                - `mask`: attention mask [B, Sv, L] or [B, 1, Sv, L]
            video_attention_mask: Video self-attention mask, shape [Sv, Sv].
            fusion_payload: Optional fusion seam handle (input couplings, e.g. the
                current observation's z_Φ K/V; None = baseline/REPA, byte-identical path).
                Applied per layer in the post block, so the cached K/V of layers
                after a fused layer see the fused residual stream — exactly matching
                the training-time joint forward's semantics.
            tap_layers/taps_out: Optional research taps on post-layer video state.
                Both default to None, preserving every released inference call.

        Returns:
            Layer-wise cache list with length `num_layers`.
            Each entry contains:
                - `k`: video key tensor [B, Sv, H*Dh]
                - `v`: video value tensor [B, Sv, H*Dh]
        """
        if "video" not in self.mixtures:
            raise ValueError("MoT requires `video` expert for `prefill_video_cache`.")
        if video_attention_mask.ndim != 2:
            raise ValueError(
                f"`video_attention_mask` must be 2D [S,S], got shape {tuple(video_attention_mask.shape)}"
            )
        if video_attention_mask.shape[0] != video_attention_mask.shape[1]:
            raise ValueError(
                f"`video_attention_mask` must be square, got shape {tuple(video_attention_mask.shape)}"
            )
        if video_attention_mask.shape[0] != video_tokens.shape[1]:
            raise ValueError(
                "`video_attention_mask` seq length mismatch: "
                f"mask={video_attention_mask.shape[0]} vs tokens={video_tokens.shape[1]}"
            )

        expert = self.mixtures["video"]
        x = video_tokens
        kv_cache: list[dict[str, torch.Tensor]] = []
        for layer_idx in range(self.num_layers):
            block = expert.blocks[layer_idx]
            # Build video Q/K/V from current layer input tokens.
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
            ) = self._build_expert_attention_io(
                expert=expert,
                block=block,
                x=x,
                freqs=video_freqs,
                t_mod=video_t_mod,
            )
            # Video prefill uses only video self-attention mask.
            mixed = self._mixed_attention(
                q_cat=q,
                k_cat=k,
                v_cat=v,
                attention_mask=video_attention_mask,
            )
            # Update video tokens for the next layer and persist current layer K/V.
            x = self._apply_post_with_optional_checkpoint(
                block=block,
                residual_x=residual_x,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                use_gradient_checkpointing=use_gradient_checkpointing,
                mixed_slice=mixed,
                context_payload=video_context_payload,
                fusion_payload=fusion_payload,
                fusion_layer_idx=layer_idx,
            )
            kv_cache.append({"k": k, "v": v})
            if tap_layers is not None and taps_out is not None and layer_idx in tap_layers:
                taps_out[int(layer_idx)] = x
        return kv_cache

    def forward_action_with_state_bridge(
        self,
        action_tokens: torch.Tensor,
        action_freqs: torch.Tensor,
        action_t_mod: torch.Tensor,
        action_context_payload: Optional[dict],
        state_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        state_seq_len: int,
        state_weight: float = 1.0,
    ) -> torch.Tensor:
        """Decode action with separate self- and world-state attention softmaxes.

        The world-action model concatenates state and action K/V under one mixed-attention
        normalization. This additive research path keeps the same projections and
        layer-wise state cache, but normalizes action self-attention and state
        cross-attention separately before combining them with variance-preserving
        scaling. The state bundle is the only visual route into the action decoder.
        """
        if "action" not in self.mixtures:
            raise ValueError("MoT requires `action` expert for the state bridge.")
        if len(state_kv_cache) != self.num_layers:
            raise ValueError(
                f"`state_kv_cache` must contain {self.num_layers} layers, "
                f"got {len(state_kv_cache)}."
            )
        if attention_mask.ndim != 2 or attention_mask.shape[0] != attention_mask.shape[1]:
            raise ValueError(
                "`attention_mask` must be square [state+action, state+action], "
                f"got {tuple(attention_mask.shape)}."
            )
        state_seq_len = int(state_seq_len)
        action_seq_len = int(action_tokens.shape[1])
        if attention_mask.shape[0] != state_seq_len + action_seq_len:
            raise ValueError(
                "State-bridge mask length mismatch: "
                f"mask={attention_mask.shape[0]} vs state+action="
                f"{state_seq_len + action_seq_len}."
            )
        state_weight = float(state_weight)
        if state_weight <= 0.0:
            raise ValueError(f"`state_weight` must be positive, got {state_weight}.")

        action_rows = attention_mask[state_seq_len:, :]
        state_mask = action_rows[:, :state_seq_len]
        action_mask = action_rows[:, state_seq_len:]
        if not action_mask.any(dim=1).all():
            raise ValueError("Every action query must read at least one action token.")

        expert = self.mixtures["action"]
        action_layer_indices = getattr(expert, "mot_layer_indices", None)
        mix_scale = (1.0 + state_weight**2) ** -0.5
        x = action_tokens
        for block_pos, block in enumerate(expert.blocks):
            layer_idx = (
                block_pos
                if action_layer_indices is None
                else int(action_layer_indices[block_pos])
            )
            (
                q_action,
                k_action,
                v_action,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_gradient_checkpointing,
            ) = self._build_expert_attention_io(
                expert=expert,
                block=block,
                x=x,
                freqs=action_freqs,
                t_mod=action_t_mod,
            )
            layer_state = state_kv_cache[layer_idx]
            if "k" not in layer_state or "v" not in layer_state:
                raise ValueError(
                    f"`state_kv_cache[{layer_idx}]` must contain `k` and `v`."
                )
            k_state = layer_state["k"]
            v_state = layer_state["v"]
            if k_state.shape[1] != state_seq_len or v_state.shape[1] != state_seq_len:
                raise ValueError(
                    f"`state_kv_cache[{layer_idx}]` seq len mismatch, "
                    f"expected {state_seq_len}."
                )

            self_attn = self._mixed_attention(
                q_cat=q_action,
                k_cat=k_action,
                v_cat=v_action,
                attention_mask=action_mask,
            )
            if bool(state_mask.any()):
                state_attn = self._mixed_attention(
                    q_cat=q_action,
                    k_cat=k_state,
                    v_cat=v_state,
                    attention_mask=state_mask,
                )
            else:
                state_attn = torch.zeros_like(self_attn)
            mixed = (self_attn + state_weight * state_attn) * mix_scale
            x = self._apply_post_with_optional_checkpoint(
                block=block,
                residual_x=residual_x,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                use_gradient_checkpointing=use_gradient_checkpointing,
                mixed_slice=mixed,
                context_payload=action_context_payload,
            )
        return x

    def prefill_video_cache_with_expert(
        self,
        video_tokens: torch.Tensor,
        video_freqs: torch.Tensor,
        video_t_mod: torch.Tensor,
        video_context_payload: Optional[dict],
        joint_attention_mask: torch.Tensor,
        expert_stream: dict,
        fusion_payload=None,
    ) -> list[dict[str, torch.Tensor]]:
        """MoT-expert seam (additive — the baseline and fusion call ``prefill_video_cache``):
        prefill the video branch JOINTLY with a registered conditioning expert.

        The [video | expert] joint pass is exactly the training joint forward
        restricted to those two streams: in training neither the video rows nor
        the expert rows may attend the action columns (the released mask keeps
        video→action False, and the conditioning expert's z→action is False by
        the same prefill-cache discipline), so dropping the action stream here
        reproduces their training-time attention byte-for-byte — the same
        argument that justifies the released video-only prefill.

        Args:
            video_tokens / video_freqs / video_t_mod / video_context_payload:
                as in :meth:`prefill_video_cache`.
            joint_attention_mask: 2D ``[Sv+Nz, Sv+Nz]`` mask with rows/cols
                ordered ``[video | expert]`` (the caller sub-selects it from the
                full ``[video | action | expert]`` mask).
            expert_stream: the conditioning stream —
                ``{"name": <mixture key>, "tokens": [B, Nz, D],
                "freqs": [Nz, 1, rope], "t_mod": [B, 6, D]}``.
            fusion_payload: optional Seam-5 handle (video expert only), as in
                :meth:`prefill_video_cache`.

        Returns:
            Layer-wise cache list of length ``num_layers``; each entry holds the
            video ``k``/``v`` AND the expert ``expert_k``/``expert_v`` (consumed
            by :meth:`forward_action_with_video_cache` with ``expert_seq_len>0``).
        """
        if "video" not in self.mixtures:
            raise ValueError("MoT requires `video` expert for `prefill_video_cache_with_expert`.")
        name = str(expert_stream.get("name"))
        if name not in self.mixtures:
            raise ValueError(f"Expert stream '{name}' is not a registered MoT expert.")
        if name in self._mot_layer_maps:
            raise ValueError(
                f"Expert stream '{name}' has a partial `mot_layer_indices` map; "
                "conditioning-expert prefill supports dense experts only."
            )
        expert_tokens = expert_stream["tokens"]
        expert_freqs = expert_stream["freqs"]
        expert_t_mod = expert_stream["t_mod"]

        video_seq_len = int(video_tokens.shape[1])
        expert_seq_len = int(expert_tokens.shape[1])
        total_seq_len = video_seq_len + expert_seq_len
        if joint_attention_mask.ndim != 2 or joint_attention_mask.shape[0] != joint_attention_mask.shape[1]:
            raise ValueError(
                f"`joint_attention_mask` must be 2D square, got shape {tuple(joint_attention_mask.shape)}"
            )
        if joint_attention_mask.shape[0] != total_seq_len:
            raise ValueError(
                "`joint_attention_mask` seq length mismatch: "
                f"mask={joint_attention_mask.shape[0]} vs video+expert={total_seq_len}"
            )

        video_expert = self.mixtures["video"]
        cond_expert = self.mixtures[name]
        x_video = video_tokens
        x_expert = expert_tokens
        kv_cache: list[dict[str, torch.Tensor]] = []
        for layer_idx in range(self.num_layers):
            video_block = video_expert.blocks[layer_idx]
            expert_block = cond_expert.blocks[layer_idx]
            (
                q_v,
                k_v,
                v_v,
                residual_v,
                gate_msa_v,
                shift_mlp_v,
                scale_mlp_v,
                gate_mlp_v,
                ckpt_v,
            ) = self._build_expert_attention_io(
                expert=video_expert,
                block=video_block,
                x=x_video,
                freqs=video_freqs,
                t_mod=video_t_mod,
            )
            (
                q_z,
                k_z,
                v_z,
                residual_z,
                gate_msa_z,
                shift_mlp_z,
                scale_mlp_z,
                gate_mlp_z,
                ckpt_z,
            ) = self._build_expert_attention_io(
                expert=cond_expert,
                block=expert_block,
                x=x_expert,
                freqs=expert_freqs,
                t_mod=expert_t_mod,
            )
            mixed = self._mixed_attention(
                q_cat=torch.cat([q_v, q_z], dim=1),
                k_cat=torch.cat([k_v, k_z], dim=1),
                v_cat=torch.cat([v_v, v_z], dim=1),
                attention_mask=joint_attention_mask,
            )
            x_video = self._apply_post_with_optional_checkpoint(
                block=video_block,
                residual_x=residual_v,
                gate_msa=gate_msa_v,
                shift_mlp=shift_mlp_v,
                scale_mlp=scale_mlp_v,
                gate_mlp=gate_mlp_v,
                use_gradient_checkpointing=ckpt_v,
                mixed_slice=mixed[:, :video_seq_len, :],
                context_payload=video_context_payload,
                fusion_payload=fusion_payload,
                fusion_layer_idx=layer_idx,
            )
            x_expert = self._apply_post_with_optional_checkpoint(
                block=expert_block,
                residual_x=residual_z,
                gate_msa=gate_msa_z,
                shift_mlp=shift_mlp_z,
                scale_mlp=scale_mlp_z,
                gate_mlp=gate_mlp_z,
                use_gradient_checkpointing=ckpt_z,
                mixed_slice=mixed[:, video_seq_len:, :],
                context_payload=None,
            )
            kv_cache.append({"k": k_v, "v": v_v, "expert_k": k_z, "expert_v": v_z})
        return kv_cache

    def forward_action_with_video_cache(
        self,
        action_tokens: torch.Tensor,
        action_freqs: torch.Tensor,
        action_t_mod: torch.Tensor,
        action_context_payload: Optional[dict],
        video_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        video_seq_len: int,
        expert_seq_len: int = 0,
    ) -> torch.Tensor:
        """Run action branch with cached video K/V instead of recomputing video tokens.

        Args:
            action_tokens: Action tokens before layer 0, shape [B, Sa, D].
            action_freqs: Action RoPE frequencies, shape [Sa, 1, rope_dim].
            action_t_mod: Action time modulation tensor.
            action_context_payload: Optional dict for action cross-attention.
                - `context`: encoder states [B, L, D]
                - `mask`: attention mask [B, Sa, L] or [B, 1, Sa, L]
            video_kv_cache: Layer-wise cached video K/V from `prefill_video_cache`.
            attention_mask: Joint [video+action] mask, shape [Sv+Sa, Sv+Sa].
            video_seq_len: Video token count `Sv` in the joint sequence prefix.
            expert_seq_len: MoT-expert seam (0 = baseline, byte-identical).
                When a conditioning expert was prefilled
                (`prefill_video_cache_with_expert`), its token count `Nz`: the
                joint mask is then `[video | action | expert]`-ordered
                ([Sv+Sa+Nz]²) and each cache entry also carries
                `expert_k`/`expert_v`, appended to the K/V the action queries
                attend (the mask's action→expert block decides visibility).

        Returns:
            Updated action tokens after all layers, shape [B, Sa, D].
        """
        if "action" not in self.mixtures:
            raise ValueError("MoT requires `action` expert for `forward_action_with_video_cache`.")
        if len(video_kv_cache) != self.num_layers:
            raise ValueError(
                f"`video_kv_cache` must contain {self.num_layers} layers, got {len(video_kv_cache)}."
            )
        if attention_mask.ndim != 2:
            raise ValueError(f"`attention_mask` must be 2D [S,S], got shape {tuple(attention_mask.shape)}")
        if attention_mask.shape[0] != attention_mask.shape[1]:
            raise ValueError(f"`attention_mask` must be square, got shape {tuple(attention_mask.shape)}")

        action_seq_len = int(action_tokens.shape[1])
        expert_seq_len = int(expert_seq_len)
        if expert_seq_len < 0:
            raise ValueError(f"`expert_seq_len` must be >= 0, got {expert_seq_len}")
        total_seq_len = int(video_seq_len) + action_seq_len + expert_seq_len
        if attention_mask.shape[0] != total_seq_len:
            raise ValueError(
                "`attention_mask` seq length mismatch: "
                f"mask={attention_mask.shape[0]} vs expected_total={total_seq_len}"
            )
        # Use the action query rows from the joint [video+action(+expert)] mask.
        action_rows_end = int(video_seq_len) + action_seq_len
        action_attention_mask = attention_mask[video_seq_len:action_rows_end, :total_seq_len]

        expert = self.mixtures["action"]
        # Partial-depth action-expert seam: a mapped action expert reads the video K/V of ITS OWN
        # joint layers (block j ↔ video layer mot_layer_indices[j]); unmapped (baseline) iterates blocks densely,
        # which is byte-for-byte the released loop (len(blocks) == num_layers == cache length).
        action_layer_indices = getattr(expert, "mot_layer_indices", None)
        x = action_tokens
        for block_pos in range(len(expert.blocks)):
            layer_idx = block_pos if action_layer_indices is None else int(action_layer_indices[block_pos])
            block = expert.blocks[block_pos]
            # Action query/key/value are still step-dependent and must be recomputed each step.
            (
                q_action,
                k_action,
                v_action,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_gradient_checkpointing,
            ) = self._build_expert_attention_io(
                expert=expert,
                block=block,
                x=x,
                freqs=action_freqs,
                t_mod=action_t_mod,
            )
            layer_cache = video_kv_cache[layer_idx]
            if "k" not in layer_cache or "v" not in layer_cache:
                raise ValueError(
                    f"`video_kv_cache[{layer_idx}]` must contain `k` and `v`."
                )

            k_video = layer_cache["k"]
            v_video = layer_cache["v"]
            if k_video.shape[1] != video_seq_len or v_video.shape[1] != video_seq_len:
                raise ValueError(
                    f"`video_kv_cache[{layer_idx}]` seq len mismatch, expected {video_seq_len}."
                )

            # Mixed attention: action queries attend to cached video K/V plus current action K/V.
            k_cat = torch.cat([k_video, k_action], dim=1)
            v_cat = torch.cat([v_video, v_action], dim=1)
            # MoT-expert seam (inert when expert_seq_len == 0 = baseline): append the
            # prefilled conditioning expert's K/V AFTER action — matching the
            # [video | action | expert] column order of the joint mask.
            if expert_seq_len > 0:
                if "expert_k" not in layer_cache or "expert_v" not in layer_cache:
                    raise ValueError(
                        f"`video_kv_cache[{layer_idx}]` lacks `expert_k`/`expert_v`; "
                        "prefill with `prefill_video_cache_with_expert` when `expert_seq_len > 0`."
                    )
                k_expert = layer_cache["expert_k"]
                v_expert = layer_cache["expert_v"]
                if k_expert.shape[1] != expert_seq_len or v_expert.shape[1] != expert_seq_len:
                    raise ValueError(
                        f"`video_kv_cache[{layer_idx}]` expert seq len mismatch, expected {expert_seq_len}."
                    )
                k_cat = torch.cat([k_cat, k_expert], dim=1)
                v_cat = torch.cat([v_cat, v_expert], dim=1)
            mixed = self._mixed_attention(
                q_cat=q_action,
                k_cat=k_cat,
                v_cat=v_cat,
                attention_mask=action_attention_mask,
            )
            x = self._apply_post_with_optional_checkpoint(
                block=block,
                residual_x=residual_x,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                use_gradient_checkpointing=use_gradient_checkpointing,
                mixed_slice=mixed,
                context_payload=action_context_payload,
            )
        return x

    def forward(
        self,
        embeds_all: Dict[str, torch.Tensor],
        attention_mask: torch.Tensor,
        freqs_all: Dict[str, torch.Tensor],
        context_all: Dict[str, Optional[dict]],
        t_mod_all: Dict[str, torch.Tensor],
        tap_layers: Optional[list] = None,
        taps_out: Optional[dict] = None,
        fusion_payload=None,
    ):
        missing = [k for k in self.expert_order if k not in embeds_all]
        if missing:
            raise ValueError(f"Missing expert tokens for {missing}")
        missing = [k for k in self.expert_order if k not in freqs_all]
        if missing:
            raise ValueError(f"Missing expert freqs for {missing}")
        missing = [k for k in self.expert_order if k not in t_mod_all]
        if missing:
            raise ValueError(f"Missing expert t_mod for {missing}")

        if attention_mask.ndim != 2:
            raise ValueError(f"`attention_mask` must be 2D [S, S], got shape {tuple(attention_mask.shape)}")
        if attention_mask.shape[0] != attention_mask.shape[1]:
            raise ValueError(f"`attention_mask` must be square, got shape {tuple(attention_mask.shape)}")

        tokens_all = {k: v for k, v in embeds_all.items()}

        # Partial-depth action-expert seam: token spans of each expert inside the FULL joint mask
        # (fixed across layers); only used to sub-select the mask at layers where a mapped expert
        # is absent. Empty maps = baseline
        # (this block is skipped and the loop below is the released dense path, byte-for-byte).
        expert_token_offsets: Dict[str, int] = {}
        if self._mot_layer_maps:
            offset = 0
            for name in self.expert_order:
                expert_token_offsets[name] = offset
                offset += int(tokens_all[name].shape[1])
            if attention_mask.shape[0] != offset:
                raise ValueError(
                    "Attention mask seq length mismatch: "
                    f"mask={attention_mask.shape[0]} vs tokens={offset}"
                )

        for layer_idx in range(self.num_layers):
            q_chunks = []
            k_chunks = []
            v_chunks = []
            cached = {}
            seq_lens = []

            if self._mot_layer_maps:
                active_names = [
                    name
                    for name in self.expert_order
                    if name not in self._mot_layer_maps or layer_idx in self._mot_layer_maps[name]
                ]
            else:
                active_names = self.expert_order

            for name in active_names:
                expert = self.mixtures[name]
                layer_map = self._mot_layer_maps.get(name)
                block = expert.blocks[layer_idx if layer_map is None else layer_map[layer_idx]]
                x = tokens_all[name]
                freqs = freqs_all[name]
                t_mod = t_mod_all[name]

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
                ) = self._build_expert_attention_io(
                    expert=expert,
                    block=block,
                    x=x,
                    freqs=freqs,
                    t_mod=t_mod,
                )

                q_chunks.append(q)
                k_chunks.append(k)
                v_chunks.append(v)
                seq_lens.append(x.shape[1])
                cached[name] = {
                    "block": block,
                    "residual_x": residual_x,
                    "gate_msa": gate_msa,
                    "shift_mlp": shift_mlp,
                    "scale_mlp": scale_mlp,
                    "gate_mlp": gate_mlp,
                    "use_gradient_checkpointing": use_gradient_checkpointing,
                }

            # 3. concat all tokens for mixed attention
            q_cat = torch.cat(q_chunks, dim=1)
            k_cat = torch.cat(k_chunks, dim=1)
            v_cat = torch.cat(v_chunks, dim=1)

            # Partial-depth action-expert seam: at a layer where a mapped expert is absent, sub-select the active
            # experts' spans from the FULL joint mask (e.g. a video-only layer under the half-depth
            # action expert uses the video↔video block — exactly what `prefill_video_cache` uses).
            # All experts active (every layer of the baseline) => the released mask object, untouched.
            if len(active_names) == len(self.expert_order):
                attention_mask_layer = attention_mask
            else:
                active_idx = torch.cat(
                    [
                        torch.arange(
                            expert_token_offsets[name],
                            expert_token_offsets[name] + int(tokens_all[name].shape[1]),
                            device=attention_mask.device,
                        )
                        for name in active_names
                    ]
                )
                attention_mask_layer = attention_mask.index_select(0, active_idx).index_select(1, active_idx)

            total_seq = q_cat.shape[1]
            if attention_mask_layer.shape[0] != total_seq:
                raise ValueError(
                    "Attention mask seq length mismatch: "
                    f"mask={attention_mask_layer.shape[0]} vs tokens={total_seq}"
                )

            mixed = self._mixed_attention(q_cat=q_cat, k_cat=k_cat, v_cat=v_cat, attention_mask=attention_mask_layer)

            start = 0
            for name, seq_len in zip(active_names, seq_lens):
                # 4. split mixed attention output and apply post-attention blocks for each expert
                end = start + seq_len
                mixed_slice = mixed[:, start:end, :]
                cached_expert = cached[name]
                block = cached_expert["block"]
                context_payload = context_all.get(name)

                updated_tokens = self._apply_post_with_optional_checkpoint(
                    block=block,
                    residual_x=cached_expert["residual_x"],
                    gate_msa=cached_expert["gate_msa"],
                    shift_mlp=cached_expert["shift_mlp"],
                    scale_mlp=cached_expert["scale_mlp"],
                    gate_mlp=cached_expert["gate_mlp"],
                    use_gradient_checkpointing=cached_expert["use_gradient_checkpointing"],
                    mixed_slice=mixed_slice,
                    context_payload=context_payload,
                    # fusion seam: input couplings condition ONLY the video expert
                    # (None for every other expert AND when no fusion is attached).
                    fusion_payload=fusion_payload if name == "video" else None,
                    fusion_layer_idx=layer_idx,
                )

                tokens_all[name] = updated_tokens
                start = end

            # --- REPA tap seam (inert when tap_layers is None) ---
            if tap_layers is not None and taps_out is not None and layer_idx in tap_layers:
                taps_out[int(layer_idx)] = tokens_all["video"]

        return tokens_all
