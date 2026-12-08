# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Late fusion with independent primary and compact predictive state experts.

The primary space keeps the main world expert (native Wan, or a 32-D VFM state through the
composition adapter); the auxiliary space B gets the compact World-B expert, fed either a
32-D VFM state or patchified native Wan latents. WAN + DINOv3-4L builds exactly as before.
"""

from __future__ import annotations

import json
import math

import torch

from vr4wam.models.wan22.vr4wam_composition import VR4WAMComposition
from vr4wam.models.wan22.vr4wam_future_state import _run_dense_mot_subset
from vr4wam.research.representation.small_world_expert import SmallWorldExpert

_EXPERT = "auxiliary_world"


class VR4WAMSmallWorldComposition(VR4WAMComposition):
    """Two isolated predictive worlds; one action expert jointly reads their K/V."""

    model_variant = "small_world_composition"

    @classmethod
    def from_wan22_pretrained(
        cls, *, small_world_hidden_dim=512, small_world_ffn_dim=2048,
        small_world_lr_multiplier=1.0, **kwargs
    ):
        model = super().from_wan22_pretrained(**kwargs)
        model._configure_small_world(
            small_world_hidden_dim, small_world_ffn_dim, small_world_lr_multiplier
        )
        return model

    def _configure_small_world(self, hidden_dim, ffn_dim, lr_multiplier=1.0):
        if (
            isinstance(lr_multiplier, bool)
            or not isinstance(lr_multiplier, (int, float))
            or not math.isfinite(lr_multiplier)
            or lr_multiplier <= 0
        ):
            raise ValueError("Small world LR multiplier must be finite and positive.")
        if self.method != "late_fusion" or len(self.space_names) != 2:
            raise ValueError("Small world requires a two-space Late Fusion composition.")
        if _EXPERT in self.mot.mixtures:
            raise RuntimeError("Small world expert is already configured.")
        if (
            type(hidden_dim) is not int
            or hidden_dim < 1
            or type(ffn_dim) is not int
            or ffn_dim < 1
        ):
            raise ValueError(
                "Small world hidden and FFN widths must be positive integers."
            )
        video = self.video_expert
        # World-B reads 32-D VFM states, or native Wan latents as patch tokens.
        wan_world = self.space_names[1] == "wan_vae"
        config = {
            "state_dim": int(self._wan_patch_dim) if wan_world else 32,
            "hidden_dim": hidden_dim,
            "ffn_dim": ffn_dim,
            "num_layers": len(video.blocks),
            "num_heads": video.num_heads,
            "attn_head_dim": video.attn_head_dim,
            "freq_dim": video.freq_dim,
            "text_dim": self.text_dim,
            "eps": video.blocks[0].norm1.eps,
            "use_gradient_checkpointing": video.use_gradient_checkpointing,
            "enforce_1b": False,
        }
        expert = SmallWorldExpert(**config).to(
            device=self.device, dtype=self.torch_dtype
        )
        # No unused full-width adapter is optimized or saved in this treatment
        # (a native Wan World-B never had one).
        if not wan_world:
            del video.composition_adapters["1"]
        self.mot.register_expert(_EXPERT, expert)
        self._small_world_config = {
            key: value
            for key, value in config.items()
            if key not in {"use_gradient_checkpointing", "enforce_1b"}
        }
        self.small_world_lr_multiplier = float(lr_multiplier)
        self._validate_composition()

    def apply_train_scope_overrides(self, train_scope: str) -> None:
        super().apply_train_scope_overrides(train_scope)
        # A native Wan World-B enters through the small expert, so with a VFM primary the
        # main world's Wan patch embedding and head produce nothing and stay frozen.
        if self.space_names[0] != "wan_vae":
            self.video_expert.patch_embedding.requires_grad_(False).eval()
            self.video_expert.head.requires_grad_(False).eval()

    def optimizer_parameter_groups(self, parameters, *, base_lr):
        # Preserve the historical single-group optimizer/scheduler at ratio one.
        if self.small_world_lr_multiplier == 1.0:
            return parameters
        parameters = list(parameters)
        auxiliary_ids = {
            id(p) for p in self.small_world_expert.parameters() if p.requires_grad
        }
        seen = {id(p) for p in parameters}
        if len(seen) != len(parameters) or not auxiliary_ids.issubset(seen):
            raise ValueError("Small world optimizer ownership is incomplete or duplicated.")
        main = [p for p in parameters if id(p) not in auxiliary_ids]
        auxiliary = [p for p in parameters if id(p) in auxiliary_ids]
        if not main or not auxiliary:
            raise ValueError("Small world LR split requires both trainable groups.")
        return [
            {"params": main, "lr": base_lr},
            {"params": auxiliary, "lr": base_lr * self.small_world_lr_multiplier},
        ]

    @property
    def composition_expert_names(self):
        if hasattr(self, "_small_world_config"):
            return ("video", "action", _EXPERT)
        return super().composition_expert_names

    @property
    def small_world_expert(self):
        return self.mot.mixtures[_EXPERT]

    def _world_b_tokens(self, state):
        """World-B input/target tokens: VFM states as-is, native Wan latents patchified."""
        return self._wan_target_tokens(state) if self.space_names[1] == "wan_vae" else state

    def _world_pre(self, states, *, timestep, grid_size, context, context_mask):
        if self.space_names[0] == "wan_vae":
            video = self._video_pre(
                latents=states[0],
                timestep=timestep,
                context=context,
                context_mask=context_mask,
            )
        else:
            video = self._dino_only_pre(
                dino_tokens=states[0],
                timestep=timestep,
                dino_freqs=self._grid_freqs(grid_size, self.device),
                grid_size=grid_size,
                context=context,
                context_mask=context_mask,
            )
        if tuple(video["meta"]["grid_size"]) != tuple(grid_size):
            raise ValueError("Small world and primary grids must match.")
        hw = int(video["meta"]["tokens_per_frame"])
        world_b = self._world_b_tokens(states[1])
        if world_b.shape[:2] != video["tokens"].shape[:2]:
            raise ValueError(
                "Small world state must include every current/future slot."
            )
        auxiliary = self.small_world_expert.pre_dit(
            world_b,
            timestep,
            video["freqs"],
            clean_prefix_tokens=hw,
            context=context,
            context_mask=context_mask,
        )
        auxiliary["meta"] = dict(video["meta"])
        auxiliary["video_attention_mask"] = video["video_attention_mask"]
        video["auxiliary_world_pre"] = auxiliary
        return video, [video, auxiliary]

    @staticmethod
    def _expert_payloads(pre, action_pre=None):
        ordered = {"video": pre}
        if action_pre is not None:
            ordered["action"] = action_pre
        ordered[_EXPERT] = pre["auxiliary_world_pre"]
        return (
            {name: value["tokens"] for name, value in ordered.items()},
            {name: value["freqs"] for name, value in ordered.items()},
            {
                name: {"context": value["context"], "mask": value["context_mask"]}
                for name, value in ordered.items()
            },
            {name: value["t_mod"] for name, value in ordered.items()},
        )

    @staticmethod
    def _expert_mask(pre, action_pre=None):
        world_mask = pre["video_attention_mask"]
        n = world_mask.shape[0]
        if action_pre is None:
            return torch.block_diag(world_mask, world_mask)
        a = action_pre["tokens"].shape[1]
        # MoT registration order: [Wan | action | small world].
        mask = world_mask.new_zeros((2 * n + a, 2 * n + a))
        mask[:n, :n] = world_mask
        mask[n + a :, n + a :] = world_mask
        mask[n : n + a, :] = True
        return mask

    def _state_pass_losses(self, pre, local, targets, timestep, image_is_pad):
        embeds, freqs, contexts, mods = self._expert_payloads(pre)
        world = _run_dense_mot_subset(
            self.mot,
            expert_names=("video", _EXPERT),
            embeds_all=embeds,
            freqs_all=freqs,
            context_all=contexts,
            t_mod_all=mods,
            attention_mask=self._expert_mask(pre),
        )
        hw = pre["meta"]["tokens_per_frame"]
        if self.space_names[0] == "wan_vae":
            video = self.video_expert.post_dit(world["video"], local[0])
            video_loss = self._compute_video_loss_per_sample(
                video[:, :, 1:],
                targets[0][:, :, 1:],
                image_is_pad,
                include_initial_video_step=False,
            )
        else:
            prediction = self.video_expert.composition_adapters["0"].predict_velocity(
                world["video"], local[0]
            )
            video_loss = self._vfm_loss_per_sample(
                prediction, targets[0][:, hw:], image_is_pad, hw
            )
        state = self.small_world_expert.post_dit(world[_EXPERT], local[1])
        state_loss = self._vfm_loss_per_sample(
            state[:, hw:], self._world_b_tokens(targets[1])[:, hw:], image_is_pad, hw
        )
        weight = self.train_video_scheduler.training_weight(timestep)
        return [(loss * weight).mean() for loss in (video_loss, state_loss)]

    def _action_pass_outputs(self, pre, action_pre):
        embeds, freqs, contexts, mods = self._expert_payloads(pre, action_pre)
        outputs = self.mot(
            embeds_all=embeds,
            freqs_all=freqs,
            context_all=contexts,
            t_mod_all=mods,
            attention_mask=self._expert_mask(pre, action_pre),
        )
        return outputs, None

    def _prefill_action_world(self, pre, action_pre):
        video_cache, _, n = super()._prefill_action_world(pre, action_pre)
        auxiliary = pre["auxiliary_world_pre"]
        expert = self.small_world_expert
        x = auxiliary["tokens"]
        cache = []
        for layer, block in enumerate(expert.blocks):
            q, k, v, residual, msa, shift, scale, mlp, checkpoint = (
                self.mot._build_expert_attention_io(
                    expert=expert,
                    block=block,
                    x=x,
                    freqs=auxiliary["freqs"],
                    t_mod=auxiliary["t_mod"],
                )
            )
            mixed = self.mot._mixed_attention(
                q_cat=q,
                k_cat=k,
                v_cat=v,
                attention_mask=auxiliary["video_attention_mask"],
            )
            x = self.mot._apply_post_with_optional_checkpoint(
                block=block,
                residual_x=residual,
                gate_msa=msa,
                shift_mlp=shift,
                scale_mlp=scale,
                gate_mlp=mlp,
                use_gradient_checkpointing=checkpoint,
                mixed_slice=mixed,
                context_payload={
                    "context": auxiliary["context"],
                    "mask": auxiliary["context_mask"],
                },
            )
            cache.append(
                {
                    "k": torch.cat([video_cache[layer]["k"], k], dim=1),
                    "v": torch.cat([video_cache[layer]["v"], v], dim=1),
                }
            )
        # Cached action sees [Wan | small world | action], without recomputing worlds.
        a = action_pre["tokens"].shape[1]
        mask = pre["video_attention_mask"].new_zeros((2 * n + a, 2 * n + a))
        mask[: 2 * n, : 2 * n] = self._expert_mask(pre)
        mask[2 * n :, :] = True
        return cache, mask, 2 * n

    def training_state_identity(self, data_cfg, dataset):
        """Settings a resumed run must share with the saved training state."""
        from collections.abc import Mapping

        from vr4wam.utils import video_latent_cache

        contract = self._extra_checkpoint_payload()["composition"]
        contract["small_world"] = dict(self._small_world_config)
        contract["losses"] = {
            "primary_weight": self.primary_weight,
            "auxiliary_weight": self.auxiliary_weight,
            "action_weight": self.loss_lambda_action,
        }
        # LR belongs to resumable training identity, not weight-only inference.
        if self.small_world_lr_multiplier != 1.0:
            contract["small_world_lr_multiplier"] = self.small_world_lr_multiplier
        if isinstance(getattr(dataset, "c2r_protocol", None), Mapping):
            # RoboTwin C2R keeps dataset_dirs null and resolves its roots from its
            # clean manifest; record those roots as the single-space cache does.
            from vr4wam.research.representation.single_space_state_cache import (
                single_space_dataset_contract,
            )

            contract["dataset"] = single_space_dataset_contract(data_cfg, dataset)
        else:
            contract["dataset"] = video_latent_cache.build_dataset_index_contract(data_cfg, dataset)
        return json.loads(json.dumps(contract))
