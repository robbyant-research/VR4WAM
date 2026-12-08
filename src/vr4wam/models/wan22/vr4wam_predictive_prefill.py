# Copyright (c) 2026 The FastWAM Authors.
# Modified from Fast-WAM (https://github.com/yuantianyuan01/FastWAM) for VR4WAM.
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""VR4WAM variant with a route-matched predictive action prefill.

The released uncond policy prefills only the clean observation frame. This
additive variant keeps the normal random-timestep VideoPass for the video
flow-matching objective, but computes the action objective from a predictive
state: the observation latent is clean, future latent slots start as Gaussian
noise, and the action expert reads every resulting video token.

By default the predictive state is the original fixed-high-noise pass of the world-action model.
An ablation may first apply a short, stop-gradient prefix of one canonical
video-denoising trajectory. Training and inference use the same prefix length;
the final state is then encoded once by the differentiable ActionCondPass.

By default, REPA taps are collected from the action-conditioning pass. Research
ablations may instead select the random-timestep VideoPass or a separate
video-only endpoint pass while leaving the action path unchanged.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import torch
import torch.nn.functional as F

from .vr4wam import VR4WAM


class VR4WAMPredictivePrefill(VR4WAM):
    """VR4WAM with a separate fixed-noise action-conditioning pass."""

    model_variant = "predictive_prefill"
    supports_predictive_state_readout = True
    supports_multiview = True
    fusion_condition_modes = frozenset({"full", "off"})
    inference_readout_modes = frozenset(
        {
            "full",
            "no_future",
            "no_current",
            "no_video",
            "shuffle_future_v",
            "zero_future_v",
        }
    )
    inference_value_modes = frozenset({"shuffle_future_v", "zero_future_v"})
    predictive_value_shuffle_seed = 20260716
    # This class owns a non-base training_loss but explicitly threads
    # tap_layers/taps_out into MoT and applies the resulting injection loss.
    supports_injection_training_loss = True
    supports_video_denoising_taps = True
    supports_video_endpoint_taps = True

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.action_condition_sigma = 1.0
        self.action_condition_denoise_steps = 0
        self.action_condition_schedule_steps = 50

    @classmethod
    def from_wan22_pretrained(
        cls,
        action_condition_sigma: float = 1.0,
        action_condition_denoise_steps: int = 0,
        action_condition_schedule_steps: int = 50,
        **kwargs,
    ):
        model = super().from_wan22_pretrained(**kwargs)
        sigma = float(action_condition_sigma)
        if not 0.0 < sigma <= 1.0:
            raise ValueError(
                "`action_condition_sigma` must lie in (0, 1], "
                f"got {action_condition_sigma}."
            )
        denoise_steps = int(action_condition_denoise_steps)
        schedule_steps = int(action_condition_schedule_steps)
        if schedule_steps <= 0:
            raise ValueError(
                "`action_condition_schedule_steps` must be positive, "
                f"got {action_condition_schedule_steps}."
            )
        if not 0 <= denoise_steps <= schedule_steps:
            raise ValueError(
                "`action_condition_denoise_steps` must lie in "
                f"[0, {schedule_steps}], got {action_condition_denoise_steps}."
            )
        if denoise_steps > 0 and sigma != 1.0:
            raise ValueError(
                "A denoising prefix must start from pure noise; set "
                "`action_condition_sigma=1.0` when "
                "`action_condition_denoise_steps>0`."
            )
        model.action_condition_sigma = sigma
        model.action_condition_denoise_steps = denoise_steps
        model.action_condition_schedule_steps = schedule_steps
        return model

    def _validate_predictive_extensions(self) -> None:
        if self.action_condition_schedule_steps <= 0:
            raise ValueError(
                "`action_condition_schedule_steps` must be positive, got "
                f"{self.action_condition_schedule_steps}."
            )
        if not (
            0
            <= self.action_condition_denoise_steps
            <= self.action_condition_schedule_steps
        ):
            raise ValueError(
                "`action_condition_denoise_steps` must lie in "
                f"[0, {self.action_condition_schedule_steps}], got "
                f"{self.action_condition_denoise_steps}."
            )
        if (
            self.action_condition_denoise_steps > 0
            and self.action_condition_sigma != 1.0
        ):
            raise ValueError(
                "A denoising prefix must start from pure noise; set "
                "`action_condition_sigma=1.0`."
            )
        if set(self.mot.mixtures) != {"video", "action"}:
            raise ValueError(
                "predictive_prefill currently supports only the released video/action "
                "MoT pair; conditioning experts are a separate protocol axis."
            )
        if self.injection is not None and getattr(
            self.injection.coupling, "is_expert_coupling", False
        ):
            raise ValueError(
                "predictive_prefill supports loss-type REPA and Fusion through the "
                "predictive world-state pass; a third MoT expert remains a separate "
                "protocol axis."
            )

    def _fusion_payload_for_condition_mode(
        self,
        input_image: torch.Tensor,
        *,
        past_video: Optional[torch.Tensor],
        mode: str,
    ):
        """Build the matched Fusion payload and optionally block its state update."""
        mode = str(mode).strip().lower()
        if mode not in self.fusion_condition_modes:
            allowed = ", ".join(sorted(self.fusion_condition_modes))
            raise ValueError(
                f"Unsupported fusion condition mode '{mode}'; expected one of [{allowed}]."
            )
        input_coupling = self.injection is not None and getattr(
            self.injection.coupling, "is_input_coupling", False
        )
        if mode != "full" and not input_coupling:
            raise ValueError(
                "fusion_condition_mode='off' requires an attached input coupling."
            )
        payload = self._fusion_payload_for_image(
            input_image, past_video=past_video
        )
        return None if mode == "off" else payload

    @torch.no_grad()
    def _build_mot_attention_mask(
        self,
        video_seq_len: int,
        action_seq_len: int,
        video_tokens_per_frame: int,
        device: torch.device,
        vfm_seq_len: int = 0,
    ) -> torch.Tensor:
        if vfm_seq_len != 0:
            raise ValueError(
                "predictive_prefill does not support a third MoT expert in the first-round protocol."
            )
        total_seq_len = video_seq_len + action_seq_len
        mask = torch.zeros(
            (total_seq_len, total_seq_len), dtype=torch.bool, device=device
        )
        mask[:video_seq_len, :video_seq_len] = (
            self.video_expert.build_video_to_video_mask(
                video_seq_len=video_seq_len,
                video_tokens_per_frame=video_tokens_per_frame,
                device=device,
            )
        )
        mask[video_seq_len:, video_seq_len:] = True
        # The defining route change: action reads current and predictive future slots.
        mask[video_seq_len:, :video_seq_len] = True
        return mask

    @classmethod
    def _apply_inference_readout_mode(
        cls,
        attention_mask: torch.Tensor,
        *,
        mode: str,
        video_seq_len: int,
        action_seq_len: int,
        video_tokens_per_frame: int,
    ) -> torch.Tensor:
        """Apply an eval-only action-to-video route intervention.

        Video prefill remains unchanged. Only action query rows are edited, so
        ``no_future`` removes the predictive-state readout while retaining the
        direct current-frame route. Value-only interventions retain the original
        mask. ``full`` returns the original tensor to keep the deployed path
        bit-identical.
        """
        mode = str(mode).strip().lower()
        if mode not in cls.inference_readout_modes:
            allowed = ", ".join(sorted(cls.inference_readout_modes))
            raise ValueError(
                f"Unsupported predictive readout mode '{mode}'; expected one of [{allowed}]."
            )
        if mode == "full" or mode in cls.inference_value_modes:
            return attention_mask

        video_seq_len = int(video_seq_len)
        action_seq_len = int(action_seq_len)
        video_tokens_per_frame = int(video_tokens_per_frame)
        expected = video_seq_len + action_seq_len
        if attention_mask.ndim != 2 or tuple(attention_mask.shape) != (
            expected,
            expected,
        ):
            raise ValueError(
                "Predictive readout intervention requires a square "
                f"[video+action] mask, got {tuple(attention_mask.shape)} "
                f"for video={video_seq_len}, action={action_seq_len}."
            )
        if not 0 < video_tokens_per_frame <= video_seq_len:
            raise ValueError(
                "`video_tokens_per_frame` must lie in [1, video_seq_len], got "
                f"{video_tokens_per_frame} for video_seq_len={video_seq_len}."
            )

        intervened = attention_mask.clone()
        action_rows = slice(video_seq_len, expected)
        if mode == "no_future":
            intervened[action_rows, video_tokens_per_frame:video_seq_len] = False
        elif mode == "no_current":
            intervened[action_rows, :video_tokens_per_frame] = False
        else:  # no_video
            intervened[action_rows, :video_seq_len] = False
        return intervened

    @classmethod
    def _apply_inference_value_intervention(
        cls,
        video_kv_cache: list[dict[str, torch.Tensor]],
        *,
        mode: str,
        video_tokens_per_frame: int,
        future_value_group_tokens: int | None = None,
        future_value_groups: Sequence[torch.Tensor] | None = None,
    ) -> list[dict[str, torch.Tensor]]:
        """Change future values while preserving keys, masks, and token count."""
        mode = str(mode).strip().lower()
        if mode not in cls.inference_readout_modes:
            allowed = ", ".join(sorted(cls.inference_readout_modes))
            raise ValueError(
                f"Unsupported predictive readout mode '{mode}'; expected one of [{allowed}]."
            )
        if mode not in cls.inference_value_modes:
            return video_kv_cache
        if not video_kv_cache:
            raise ValueError(
                "Predictive value intervention requires a nonempty K/V cache."
            )

        first_value = video_kv_cache[0].get("v")
        if first_value is None or first_value.ndim < 2:
            raise ValueError(
                "Every predictive cache entry must contain a sequence-shaped `v` tensor."
            )
        video_seq_len = int(first_value.shape[1])
        video_tokens_per_frame = int(video_tokens_per_frame)
        if not 0 < video_tokens_per_frame < video_seq_len:
            raise ValueError(
                "Predictive value intervention requires both current and future tokens, "
                f"got tokens_per_frame={video_tokens_per_frame}, video_seq_len={video_seq_len}."
            )

        future_len = video_seq_len - video_tokens_per_frame
        if future_value_groups is not None and future_value_group_tokens is not None:
            raise ValueError(
                "Specify either explicit future-value groups or a contiguous group "
                "size, not both."
            )
        groups: list[torch.Tensor] = []
        if future_value_groups is not None:
            for group_index, group in enumerate(future_value_groups):
                indices = torch.as_tensor(group, dtype=torch.long, device="cpu")
                if indices.ndim != 1 or indices.numel() == 0:
                    raise ValueError(
                        "Every explicit future-value group must be a non-empty 1D "
                        f"index tensor; group {group_index} has shape {tuple(indices.shape)}."
                    )
                groups.append(indices)
            if not groups:
                raise ValueError("Explicit future-value groups cannot be empty.")
            flattened = torch.cat(groups)
            expected = torch.arange(video_tokens_per_frame, video_seq_len)
            if flattened.numel() != future_len or not torch.equal(
                flattened.sort().values, expected
            ):
                raise ValueError(
                    "Explicit future-value groups must partition every future token "
                    "exactly once."
                )
        else:
            group_tokens = (
                future_len
                if future_value_group_tokens is None
                else int(future_value_group_tokens)
            )
            if group_tokens <= 0 or future_len % group_tokens != 0:
                raise ValueError(
                    "Future value groups must divide the future-token sequence: "
                    f"future_len={future_len}, group_tokens={group_tokens}."
                )
            groups = [
                torch.arange(start, start + group_tokens)
                for start in range(
                    video_tokens_per_frame,
                    video_seq_len,
                    group_tokens,
                )
            ]
        permutations = None
        if mode == "shuffle_future_v":
            if any(group.numel() < 2 for group in groups):
                raise ValueError(
                    "`shuffle_future_v` requires at least two tokens per group."
                )
            generator = torch.Generator(device="cpu").manual_seed(
                cls.predictive_value_shuffle_seed
            )
            permutations = []
            for group in groups:
                identity = torch.arange(group.numel())
                permutation = None
                for _ in range(64):
                    candidate = torch.randperm(group.numel(), generator=generator)
                    if not torch.any(candidate == identity):
                        permutation = candidate
                        break
                if permutation is None:
                    permutation = torch.roll(identity, shifts=1)
                permutations.append(permutation)

        intervened_cache: list[dict[str, torch.Tensor]] = []
        for layer_idx, layer_cache in enumerate(video_kv_cache):
            if "k" not in layer_cache or "v" not in layer_cache:
                raise ValueError(
                    f"`video_kv_cache[{layer_idx}]` must contain `k` and `v`."
                )
            value = layer_cache["v"]
            if int(value.shape[1]) != video_seq_len:
                raise ValueError(
                    f"`video_kv_cache[{layer_idx}]` sequence length mismatch: "
                    f"expected {video_seq_len}, got {value.shape[1]}."
                )
            new_value = value.clone()
            future_slice = slice(video_tokens_per_frame, video_seq_len)
            if mode == "shuffle_future_v":
                assert permutations is not None
                for group, permutation in zip(groups, permutations):
                    indices = group.to(device=value.device)
                    shuffled = value.index_select(1, indices).index_select(
                        1, permutation.to(device=value.device)
                    )
                    new_value.index_copy_(1, indices, shuffled)
            else:
                new_value[:, future_slice] = 0
            new_layer_cache = dict(layer_cache)
            new_layer_cache["v"] = new_value
            intervened_cache.append(new_layer_cache)
        return intervened_cache

    def _action_condition_timestep(
        self, batch_size: int, *, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        value = self.action_condition_sigma * float(
            self.train_video_scheduler.num_train_timesteps
        )
        return torch.full((batch_size,), value, dtype=dtype, device=device)

    @staticmethod
    def _predictive_latents(
        reference_latents: torch.Tensor,
        first_frame_latents: torch.Tensor,
    ) -> torch.Tensor:
        latents = torch.randn_like(reference_latents)
        latents[:, :, 0:1] = first_frame_latents
        return latents

    def _rollout_action_condition_state(
        self,
        *,
        predictive_latents: torch.Tensor,
        first_frame_latents: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run a fixed-schedule video prefix and return its state and endpoint.

        The prefix is deliberately detached. It creates the same action-visible
        state during training and inference without backpropagating through a
        multi-step sampler. The final ActionCondPass remains differentiable.
        """
        batch_size = int(predictive_latents.shape[0])
        denoise_steps = int(self.action_condition_denoise_steps)
        if denoise_steps == 0:
            return predictive_latents, self._action_condition_timestep(
                batch_size,
                dtype=predictive_latents.dtype,
                device=predictive_latents.device,
            )

        timesteps, deltas = self.infer_video_scheduler.build_inference_schedule(
            num_inference_steps=int(self.action_condition_schedule_steps),
            device=predictive_latents.device,
            dtype=predictive_latents.dtype,
        )
        latents = predictive_latents
        with torch.no_grad():
            for step_index in range(denoise_steps):
                timestep = timesteps[step_index].expand(batch_size)
                pred_video = self.video_expert(
                    x=latents,
                    timestep=timestep,
                    context=context,
                    context_mask=context_mask,
                    action=None,
                    fuse_vae_embedding_in_latents=True,
                    multiview=self.multiview,
                )
                latents = self.infer_video_scheduler.step(
                    pred_video,
                    deltas[step_index],
                    latents,
                )
                latents[:, :, 0:1] = first_frame_latents

        if denoise_steps < int(self.action_condition_schedule_steps):
            endpoint = timesteps[denoise_steps]
        else:
            endpoint = timesteps.new_zeros(())
        return latents.detach(), endpoint.expand(batch_size)

    def _action_loss(
        self,
        pred_action: torch.Tensor,
        target_action: torch.Tensor,
        action_is_pad: Optional[torch.Tensor],
        action_dim_is_pad: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if getattr(self, "proprio_interface", None) is not None:
            if action_dim_is_pad is None or action_dim_is_pad.shape != pred_action.shape[::2]:
                raise ValueError("Unified action loss requires the per-sample dimension mask")
            valid = ~action_dim_is_pad.to(device=pred_action.device, dtype=torch.bool)[:, None, :]
            valid = valid.expand_as(pred_action)
            if action_is_pad is not None:
                valid = valid & ~action_is_pad.to(device=pred_action.device, dtype=torch.bool)[:, :, None]
            error = F.mse_loss(pred_action.float(), target_action.float(), reduction="none")
            return error.masked_fill(~valid, 0).sum((1, 2)) / valid.sum((1, 2)).clamp(min=1)
        interface = getattr(self, "action_interface", None)
        if interface is not None:
            pred_action = pred_action[..., :interface["active_dim"]]
            target_action = target_action[..., :interface["active_dim"]]
        token_loss = F.mse_loss(
            pred_action.float(), target_action.float(), reduction="none"
        ).mean(dim=2)
        if action_is_pad is None:
            return token_loss.mean(dim=1)
        valid = (~action_is_pad).to(device=token_loss.device, dtype=token_loss.dtype)
        return (token_loss * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)

    def _step_action(self, prediction, delta, sample, timestep, next_timestep):
        interface = getattr(self, "action_interface", None)
        if interface is None:
            return self.infer_action_scheduler.step(prediction, delta, sample)
        from vr4wam.research.libero_finetune import step_padded_action

        return step_padded_action(
            self.infer_action_scheduler, prediction, delta, sample,
            timestep, next_timestep, interface["active_dim"],
        )

    def _forward_action_condition_pass(
        self,
        *,
        video_pre: dict,
        action_pre: dict,
        tap_layers: Optional[list],
        taps_out: Optional[dict],
        fusion_payload=None,
    ) -> torch.Tensor:
        """Run the world-action model's joint-softmax ActionCondPass and return action tokens."""
        embeds_all, freqs_all, context_all, t_mod_all, vfm_seq_len = (
            self._assemble_mot_inputs(video_pre, action_pre, expert_tokens=None)
        )
        attention_mask = self._build_mot_attention_mask(
            video_seq_len=int(video_pre["tokens"].shape[1]),
            action_seq_len=int(action_pre["tokens"].shape[1]),
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
            vfm_seq_len=vfm_seq_len,
        )
        tokens_out = self.mot(
            embeds_all=embeds_all,
            attention_mask=attention_mask,
            freqs_all=freqs_all,
            context_all=context_all,
            t_mod_all=t_mod_all,
            tap_layers=tap_layers,
            taps_out=taps_out,
            fusion_payload=fusion_payload,
        )
        return tokens_out["action"]

    def training_loss(self, sample, tiled: bool = False):
        self._validate_predictive_extensions()
        inputs = self.build_inputs(sample, tiled=tiled)
        input_latents = inputs["input_latents"]
        first_frame_latents = inputs["first_frame_latents"]
        if first_frame_latents is None:
            raise ValueError(
                "predictive_prefill requires clean first-frame conditioning "
                "(`fuse_vae_embedding_in_latents=true`)."
            )

        batch_size = int(input_latents.shape[0])
        context = inputs["context"]
        context_mask = inputs["context_mask"]
        action = inputs["action"]

        # VideoPass: preserve the normal random-timestep video objective.
        noise_video = torch.randn_like(input_latents)
        timestep_video = self.train_video_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=input_latents.dtype,
        )
        video_latents = self.train_video_scheduler.add_noise(
            input_latents, noise_video, timestep_video
        )
        video_latents[:, :, 0:1] = first_frame_latents
        target_video = self.train_video_scheduler.training_target(
            input_latents, noise_video, timestep_video
        )
        tap_source = (
            getattr(self.injection, "tap_source", "model_default")
            if self.injection is not None
            else "model_default"
        )
        video_taps_out = None
        video_injection_meta = None
        if tap_source == "video_denoising":
            video_taps_out = {}
            pred_video, video_injection_meta = self.video_expert(
                x=video_latents,
                timestep=timestep_video,
                context=context,
                context_mask=context_mask,
                action=action,
                fuse_vae_embedding_in_latents=True,
                multiview=self.multiview,
                tap_layers=self.injection.tap_layers,
                taps_out=video_taps_out,
                return_meta=True,
            )
        else:
            pred_video = self.video_expert(
                x=video_latents,
                timestep=timestep_video,
                context=context,
                context_mask=context_mask,
                action=action,
                fuse_vae_embedding_in_latents=True,
                multiview=self.multiview,
            )
        pred_video = pred_video[:, :, 1:]
        target_video = target_video[:, :, 1:]
        loss_video_per_sample = self._compute_video_loss_per_sample(
            pred_video=pred_video,
            target_video=target_video,
            image_is_pad=inputs["image_is_pad"],
            include_initial_video_step=False,
        )
        video_weight = self.train_video_scheduler.training_weight(timestep_video).to(
            loss_video_per_sample.device, dtype=loss_video_per_sample.dtype
        )
        loss_video = (loss_video_per_sample * video_weight).mean()

        # ActionCondPass: clean current + a train/inference-matched predictive state.
        action_condition_latents = self._predictive_latents(
            input_latents, first_frame_latents
        )
        action_condition_latents, timestep_video_action = (
            self._rollout_action_condition_state(
                predictive_latents=action_condition_latents,
                first_frame_latents=first_frame_latents,
                context=context,
                context_mask=context_mask,
            )
        )
        endpoint_taps_out = None
        endpoint_injection_meta = None
        if tap_source == "video_endpoint":
            endpoint_taps_out = {}
            endpoint_prediction, endpoint_injection_meta = self.video_expert(
                x=action_condition_latents,
                timestep=timestep_video_action,
                context=context,
                context_mask=context_mask,
                action=None,
                fuse_vae_embedding_in_latents=True,
                multiview=self.multiview,
                tap_layers=self.injection.tap_layers,
                taps_out=endpoint_taps_out,
                return_meta=True,
            )
            del endpoint_prediction
        noise_action = torch.randn_like(action)
        timestep_action = self.train_action_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=action.dtype,
        )
        noisy_action = self.train_action_scheduler.add_noise(
            action, noise_action, timestep_action
        )
        target_action = self.train_action_scheduler.training_target(
            action, noise_action, timestep_action
        )

        video_pre = self.video_expert.pre_dit(
            x=action_condition_latents,
            timestep=timestep_video_action,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=True,
            multiview=self.multiview,
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=noisy_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )
        collect_action_taps = (
            self.injection is not None and tap_source == "model_default"
        )
        taps_out = {} if collect_action_taps else None
        tap_layers = self.injection.tap_layers if collect_action_taps else None
        fusion_payload = (
            self.injection.build_fusion_payload(sample, video_pre["meta"])
            if self.injection is not None
            else None
        )
        action_tokens = self._forward_action_condition_pass(
            video_pre=video_pre,
            action_pre=action_pre,
            tap_layers=tap_layers,
            taps_out=taps_out,
            fusion_payload=fusion_payload,
        )
        pred_action = self.action_expert.post_dit(action_tokens, action_pre)
        loss_action_per_sample = self._action_loss(
            pred_action, target_action, inputs["action_is_pad"], sample.get("action_dim_is_pad")
        )
        action_weight = self.train_action_scheduler.training_weight(timestep_action).to(
            loss_action_per_sample.device, dtype=loss_action_per_sample.dtype
        )
        loss_action = (loss_action_per_sample * action_weight).mean()

        loss_total = (
            self.loss_lambda_video * loss_video + self.loss_lambda_action * loss_action
        )
        loss_dict = {
            "loss_video": self.loss_lambda_video * float(loss_video.detach().item()),
            "loss_action": self.loss_lambda_action * float(loss_action.detach().item()),
            "action_condition_sigma": float(self.action_condition_sigma),
            "action_condition_denoise_steps": int(
                self.action_condition_denoise_steps
            ),
            "action_condition_final_sigma": float(
                timestep_video_action[0].detach().float().item()
                / float(self.train_video_scheduler.num_train_timesteps)
            ),
        }
        if self.injection is not None:
            if tap_source == "video_denoising":
                injection_taps = video_taps_out
                injection_meta = video_injection_meta
            elif tap_source == "video_endpoint":
                injection_taps = endpoint_taps_out
                injection_meta = endpoint_injection_meta
            else:
                injection_taps = taps_out
                injection_meta = video_pre["meta"]
            inj_loss, inj_metrics = self.injection(
                injection_taps, injection_meta, sample
            )
            loss_total = loss_total + inj_loss
            loss_dict.update(inj_metrics)
        return loss_total, loss_dict

    def _prepare_inference_context(
        self,
        *,
        prompt: Optional[str],
        context: Optional[torch.Tensor],
        context_mask: Optional[torch.Tensor],
        proprio: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        use_prompt = prompt is not None
        use_context = context is not None or context_mask is not None
        if use_prompt and use_context:
            raise ValueError(
                "`prompt` and `context/context_mask` are mutually exclusive."
            )
        if not use_prompt and not use_context:
            raise ValueError(
                "Either `prompt` or both `context/context_mask` must be provided."
            )
        if use_prompt:
            context, context_mask = self.encode_prompt(prompt)
        else:
            if context is None or context_mask is None:
                raise ValueError(
                    "`context` and `context_mask` must be provided together."
                )
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    "`context/context_mask` must be [B,L,D]/[B,L], got "
                    f"{tuple(context.shape)} and {tuple(context_mask.shape)}"
                )
            context = context.to(
                device=self.device, dtype=self.torch_dtype, non_blocking=True
            )
            context_mask = context_mask.to(
                device=self.device, dtype=torch.bool, non_blocking=True
            )
        return self._append_proprio_to_context(
            context=context,
            context_mask=context_mask,
            proprio=proprio,
        )

    @torch.no_grad()
    def infer_joint(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        num_video_frames: int,
        action_horizon: int,
        action: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        test_action_with_infer_action: bool = True,
        predictive_readout_mode: str = "full",
        fusion_condition_mode: str = "full",
        active_action_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, Any]:
        """Keep trainer video previews while reporting the deployed action route.

        The inherited joint rollout is still useful for video PSNR/SSIM, but its
        action is produced while iteratively denoising video. The deployed policy
        instead uses the configured predictive-state prefix. Run the parent
        rollout without its incompatible action-only helper, then replace the
        preview action with this variant's matching cached-action result.
        """
        unified = getattr(self, "proprio_interface", None) is not None
        if unified and (active_action_mask is None or tuple(active_action_mask.shape) != (self.action_expert.action_dim,)):
            raise ValueError("OpenWAM80 inference requires its active action dimension mask")
        joint_out = super().infer_joint(
            prompt=prompt,
            input_image=input_image,
            num_video_frames=num_video_frames,
            action_horizon=action_horizon,
            action=action,
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            negative_prompt=negative_prompt,
            text_cfg_scale=text_cfg_scale,
            num_inference_steps=num_inference_steps,
            sigma_shift=sigma_shift,
            seed=seed,
            rand_device=rand_device,
            tiled=tiled,
            test_action_with_infer_action=False,
        )
        if test_action_with_infer_action or unified:
            joint_out["action"] = self.infer_action(
                prompt=prompt,
                input_image=input_image,
                action_horizon=action_horizon,
                num_video_frames=num_video_frames,
                proprio=proprio,
                context=context,
                context_mask=context_mask,
                negative_prompt=negative_prompt,
                text_cfg_scale=text_cfg_scale,
                num_inference_steps=num_inference_steps,
                sigma_shift=sigma_shift,
                seed=seed,
                rand_device=rand_device,
                tiled=tiled,
                predictive_readout_mode=predictive_readout_mode,
                fusion_condition_mode=fusion_condition_mode,
                **({"active_action_mask": active_action_mask} if unified else {}),
            )["action"]
        return joint_out

    @torch.no_grad()
    def infer_action(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        action_horizon: int,
        num_video_frames: int,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        past_video: Optional[torch.Tensor] = None,
        predictive_video_seed: Optional[int] = None,
        predictive_readout_mode: str = "full",
        fusion_condition_mode: str = "full",
        active_action_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, Any]:
        del negative_prompt, text_cfg_scale
        self.eval()
        self._validate_predictive_extensions()
        if getattr(self, "proprio_interface", None) is not None:
            if active_action_mask is None or tuple(active_action_mask.shape) != (self.action_expert.action_dim,):
                raise ValueError("Unified inference requires the embodiment action mask")
        input_coupling = self.injection is not None and getattr(
            self.injection.coupling, "is_input_coupling", False
        )
        if past_video is not None and not input_coupling:
            raise ValueError(
                "`past_video` is only consumed by an attached per-clip input coupling."
            )
        if str(getattr(self.video_expert, "video_attention_mask_mode", "")) != (
            "first_frame_causal"
        ):
            raise ValueError(
                "predictive_prefill requires "
                "`video_attention_mask_mode='first_frame_causal'`."
            )
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if (
            input_image.ndim != 4
            or input_image.shape[0] != 1
            or input_image.shape[1] != 3
        ):
            raise ValueError(
                "`input_image` must have shape [1,3,H,W] or [3,H,W], got "
                f"{tuple(input_image.shape)}"
            )
        _, _, height, width = input_image.shape
        checked_h, checked_w, checked_t = self._check_resize_height_width(
            height, width, num_video_frames
        )
        if (checked_h, checked_w) != (height, width):
            raise ValueError(
                "`input_image` must be resized to multiples of 16, got "
                f"HxW=({height},{width})."
            )
        if checked_t != num_video_frames:
            raise ValueError(
                f"`num_video_frames` must satisfy T % 4 == 1, got {num_video_frames}."
            )

        if proprio is not None:
            if self.proprio_dim is None:
                raise ValueError(
                    "`proprio` was provided but `proprio_dim=None` disables its encoder."
                )
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            if proprio.ndim != 2 or proprio.shape != (1, self.proprio_dim):
                raise ValueError(
                    f"`proprio` must be [D] or [1,D] with D={self.proprio_dim}, "
                    f"got {tuple(proprio.shape)}."
                )
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

        latent_t = (num_video_frames - 1) // self.vae.temporal_downsample_factor + 1
        latent_h = height // self.vae.upsampling_factor
        latent_w = width // self.vae.upsampling_factor
        if predictive_video_seed is None and seed is not None:
            predictive_video_seed = (int(seed) + 104729) % (2**63 - 1)
        video_generator = (
            None
            if predictive_video_seed is None
            else torch.Generator(device=rand_device).manual_seed(
                int(predictive_video_seed)
            )
        )
        action_generator = (
            None
            if seed is None
            else torch.Generator(device=rand_device).manual_seed(int(seed))
        )
        predictive_latents = torch.randn(
            (1, self.vae.model.z_dim, latent_t, latent_h, latent_w),
            generator=video_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)
        latents_action = torch.randn(
            (1, action_horizon, self.action_expert.action_dim),
            generator=action_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)

        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        first_frame_latents = self._encode_input_image_latents_tensor(
            input_image=input_image, tiled=tiled
        )
        predictive_latents[:, :, 0:1] = first_frame_latents
        context, context_mask = self._prepare_inference_context(
            prompt=prompt,
            context=context,
            context_mask=context_mask,
            proprio=proprio,
        )

        predictive_latents, timestep_video = self._rollout_action_condition_state(
            predictive_latents=predictive_latents,
            first_frame_latents=first_frame_latents,
            context=context,
            context_mask=context_mask,
        )
        video_pre = self.video_expert.pre_dit(
            x=predictive_latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=True,
            multiview=self.multiview,
        )
        video_seq_len = int(video_pre["tokens"].shape[1])
        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_seq_len,
            action_seq_len=int(latents_action.shape[1]),
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
        )
        video_tokens_per_frame = int(video_pre["meta"]["tokens_per_frame"])
        attention_mask = self._apply_inference_readout_mode(
            attention_mask,
            mode=predictive_readout_mode,
            video_seq_len=video_seq_len,
            action_seq_len=int(latents_action.shape[1]),
            video_tokens_per_frame=video_tokens_per_frame,
        )
        fusion_payload = self._fusion_payload_for_condition_mode(
            input_image,
            past_video=past_video,
            mode=fusion_condition_mode,
        )
        video_kv_cache = self.mot.prefill_video_cache(
            video_tokens=video_pre["tokens"],
            video_freqs=video_pre["freqs"],
            video_t_mod=video_pre["t_mod"],
            video_context_payload={
                "context": video_pre["context"],
                "mask": video_pre["context_mask"],
            },
            video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
            fusion_payload=fusion_payload,
        )
        video_kv_cache = self._apply_inference_value_intervention(
            video_kv_cache,
            mode=predictive_readout_mode,
            video_tokens_per_frame=video_tokens_per_frame,
        )

        infer_timesteps, infer_deltas = (
            self.infer_action_scheduler.build_inference_schedule(
                num_inference_steps=num_inference_steps,
                device=self.device,
                dtype=latents_action.dtype,
                shift_override=sigma_shift,
            )
        )
        for step_index, (step_t, step_delta) in enumerate(zip(infer_timesteps, infer_deltas)):
            pred_action = self._predict_action_noise_with_cache(
                latents_action=latents_action,
                timestep_action=step_t.unsqueeze(0).to(
                    dtype=latents_action.dtype, device=self.device
                ),
                context=context,
                context_mask=context_mask,
                video_kv_cache=video_kv_cache,
                attention_mask=attention_mask,
                video_seq_len=video_seq_len,
            )
            previous_latents = latents_action
            next_t = infer_timesteps[step_index + 1] if step_index + 1 < len(infer_timesteps) else step_t.new_zeros(())
            latents_action = self._step_action(
                pred_action, step_delta, latents_action, step_t,
                next_t,
            )
            if getattr(self, "proprio_interface", None) is not None:
                # Missing clean slots stay on the analytic forward-noise path.
                inactive = ~active_action_mask.to(device=latents_action.device, dtype=torch.bool)
                ratio = (next_t.float() / step_t.float().clamp_min(self.infer_action_scheduler.eps)).to(latents_action)
                latents_action[..., inactive] = previous_latents[..., inactive] * ratio
        return {
            "action": latents_action[0].detach().to(device="cpu", dtype=torch.float32)
        }
