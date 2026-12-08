# Copyright (c) 2026 The FastWAM Authors.
# Modified from Fast-WAM (https://github.com/yuantianyuan01/FastWAM) for VR4WAM.
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Two-space composition of the world-action model: alignment, early fusion or joint/isolated streams."""

from __future__ import annotations

import copy
import logging
import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from vr4wam.research.injection.couplings.repa import RepaCoupling
from vr4wam.research.representation import layered_attention

from .vr4wam import VR4WAM
from .vr4wam_future_state import VR4WAMFutureState, _run_dense_mot_subset
from .vr4wam_predictive_prefill import VR4WAMPredictivePrefill
from .shared_dino_state import SharedDINOStateAdapter

logger = logging.getLogger(__name__)


class VR4WAMComposition(VR4WAMFutureState):
    """A shared VideoDiT/ActionDiT with frozen, independently noised spaces.

    Methods (``variant_config.method``) and their names in the paper and in ``configs/coupling/``: ``repa`` (REPA),
    ``dino_forcing`` (Feature Forcing), ``fusion`` (Fusion), ``multi_stream`` (Joint Attention). Multi-expert is
    ``late_fusion`` of ``research/representation/small_world_composition.py``.

    The first space is primary. REPA only inputs/predicts that space; the other
    methods input and predict every space. Predictive streams only observe the
    primary Wan space and predict auxiliary future slots without their encoder.
    All methods use a random-t StatePass and a pure-noise-future ActionCondPass,
    with no video denoising at deployment.
    Late fusion isolates world streams; the shared action expert reads them all.
    Feature Forcing follows DINO Forcing (arXiv 2610.11751): it keeps REPA's head but feeds its own
    stop-grad future prediction back through a bias-free slot in both passes.
    """

    model_variant = "composition"
    supports_injection_training_loss = False
    supports_rgb_rollout_preview = False
    supports_predictive_state_readout = False
    supports_multiview = False
    inference_readout_modes = frozenset({"full"})
    fusion_condition_modes = frozenset({"full"})
    requires_fp32_observation_input = True
    # Opt-in Joint Attention depth: None keeps every world layer joint.
    joint_attention_last_k: int | None = None
    # Per-sample slot modes of each world pass (as in DINO Forcing, arXiv 2610.11751, section 5.1);
    # the remaining 85% condition on the stop-grad look-ahead prediction.
    dino_forcing_zero_slot_prob = 0.1
    dino_forcing_truth_slot_prob = 0.05
    dino_forcing_slot_norm = "none"

    def __init__(self, *args, **kwargs) -> None:
        # Inherit stateless future-state helpers, not its legacy adapter surface.
        VR4WAMPredictivePrefill.__init__(self, *args, **kwargs)
        self.method: str | None = None
        self.space_names: tuple[str, ...] = ()
        # Same-space REPA control: the head aligns to the primary's own state.
        self.repa_self_target = False
        # Grid validation is per frozen space, not a single inherited profile.
        self.state_profile_name = None
        self._single_space_projected_cache_profile = None
        self._frozen_spaces: list[Any] = []
        self._space_specs: list[dict[str, Any]] = []

    @classmethod
    def from_wan22_pretrained(
        cls,
        *,
        method: str,
        spaces: Sequence[Mapping[str, Any]],
        primary_weight: float = 1.0,
        auxiliary_weight: float = 1.0,
        repa_tap_layer: int = 29,
        repa_projector_hidden: int = 2048,
        joint_attention_last_k: int | None = None,
        repa_self_target: bool = False,
        dino_forcing_slot_norm: str = "none",
        **kwargs,
    ) -> VR4WAMComposition:
        if kwargs.get("action_condition_denoise_steps", 0) != 0:
            raise ValueError(
                "Composition supports action_condition_denoise_steps=0 only (no future-frame imagination)."
            )
        if kwargs.get("action_condition_sigma", 1.0) != 1.0:
            raise ValueError("Composition requires pure-noise future at sigma=1.")
        if float(kwargs.get("loss_lambda_video", 1.0)) != 1.0:
            raise ValueError(
                "Use primary_weight; composition requires loss_lambda_video=1."
            )
        if float(kwargs.get("loss_lambda_action", 1.0)) != 1.0:
            raise ValueError("Composition requires loss_lambda_action=1.")
        if joint_attention_last_k is not None and method != "multi_stream":
            raise ValueError(
                "joint_attention_last_k is defined only for multi_stream."
            )
        model = VR4WAMPredictivePrefill.from_wan22_pretrained.__func__(cls, **kwargs)
        model._configure_composition(
            method=method,
            spaces=spaces,
            primary_weight=primary_weight,
            auxiliary_weight=auxiliary_weight,
            repa_tap_layer=repa_tap_layer,
            repa_projector_hidden=repa_projector_hidden,
            joint_attention_last_k=joint_attention_last_k,
            repa_self_target=repa_self_target,
            dino_forcing_slot_norm=dino_forcing_slot_norm,
        )
        return model

    @staticmethod
    def _make_frozen_space(spec: Mapping[str, Any]):
        from vr4wam.research.representation.composition_space import (
            FrozenCompositionSpace,
        )

        return FrozenCompositionSpace(
            profile_name=spec["name"],
            encoder_artifact=spec["encoder_artifact"],
            cache_dir=spec.get("cache_dir"),
            dataset_contract_cache_dir=spec.get("dataset_contract_cache_dir"),
            target_mode=spec.get("target_mode", "cache"),
            projection_kind=spec.get("projection_kind", "semantic_vae"),
        )

    def _configure_composition(
        self,
        *,
        method,
        spaces,
        primary_weight,
        auxiliary_weight,
        repa_tap_layer,
        repa_projector_hidden,
        joint_attention_last_k=None,
        repa_self_target=False,
        dino_forcing_slot_norm="none",
    ) -> None:
        if self.method is not None:
            raise RuntimeError("Composition is already configured.")
        if method not in {"repa", "fusion", "multi_stream", "late_fusion", "dino_forcing"}:
            raise ValueError(f"Unknown composition method: {method!r}.")
        spaces = list(spaces) if isinstance(spaces, Sequence) and not isinstance(spaces, (str, bytes)) else spaces
        if (
            method in {"repa", "dino_forcing"}
            and isinstance(spaces, list)
            and len(spaces) == 2
            and isinstance(spaces[0], Mapping)
            and isinstance(spaces[1], Mapping)
            and spaces[1].get("name") == f"{spaces[0].get('name')}_self"
        ):
            # A space paired with its own alias: REPA / Feature Forcing align the primary to its own state.
            spaces, repa_self_target = spaces[:1], True
        if dino_forcing_slot_norm not in {"none", "layernorm"}:
            raise ValueError(f"Unknown dino_forcing_slot_norm: {dino_forcing_slot_norm!r}.")
        if dino_forcing_slot_norm != "none" and method != "dino_forcing":
            raise ValueError("dino_forcing_slot_norm is defined only for dino_forcing.")
        if dino_forcing_slot_norm != "none":  # instance attribute only when on; off keeps the class default
            self.dino_forcing_slot_norm = dino_forcing_slot_norm
        num_layers = len(self.video_expert.blocks)
        if joint_attention_last_k is not None:
            if method != "multi_stream":
                raise ValueError(
                    "joint_attention_last_k is defined only for multi_stream."
                )
            if (
                type(joint_attention_last_k) is not int
                or not 0 <= joint_attention_last_k <= num_layers
            ):
                raise ValueError(
                    f"joint_attention_last_k must be an integer in [0, {num_layers}]."
                )
        if not isinstance(spaces, Sequence) or isinstance(spaces, (str, bytes)):
            raise TypeError("spaces must be an ordered sequence of mappings.")
        if not spaces:
            raise ValueError("Composition requires at least one primary space.")
        for spec in spaces:
            if not isinstance(spec, Mapping) or not isinstance(spec.get("name"), str):
                raise TypeError("Every space requires a string name.")
            extra = set(spec) - {
                "name",
                "encoder_artifact",
                "cache_dir",
                "dataset_contract_cache_dir",
                "target_mode",
                "projection_kind",
            }
            if extra:
                raise ValueError(
                    f"Unsupported composition space options: {sorted(extra)}."
                )
            if spec["name"] == "wan_vae":
                if set(spec) != {"name"}:
                    raise ValueError("wan_vae uses its native pretrained patch/head.")
            elif not spec.get("encoder_artifact"):
                raise ValueError("Every encoder space requires a frozen encoder_artifact (its PCA or S-VAE).")
            if "target_mode" in spec:
                from vr4wam.research.single_space_profiles import get_single_space_profile

                if spec["target_mode"] != "online" or get_single_space_profile(spec["name"]).teacher_name is None:
                    raise ValueError(
                        f"Online composition targets need a space with a frozen encoder: {spec['name']!r}."
                    )
            if bool(spec.get("cache_dir")) != bool(
                spec.get("dataset_contract_cache_dir")
            ):
                raise ValueError("A state cache requires its dataset-index contract.")
        names = tuple(spec["name"] for spec in spaces)
        if len(set(names)) != len(names):
            raise ValueError("Composition space names must be unique and ordered.")
        if not isinstance(repa_self_target, bool):
            raise TypeError("repa_self_target must be a bool.")
        if repa_self_target and (
            method not in {"repa", "dino_forcing"} or len(names) != 1 or names[0] == "wan_vae"
        ):
            raise ValueError("A same-space REPA / Feature Forcing control needs exactly one encoder space.")
        for index, name in enumerate(names):
            if name.endswith("_self") and (index != 1 or names[0] != name[: -len("_self")]):
                raise ValueError(f"The alias {name!r} must follow its own space as the second space.")
        for name, value in (
            ("primary_weight", primary_weight),
            ("auxiliary_weight", auxiliary_weight),
        ):
            if not math.isfinite(float(value)) or float(value) <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if int(repa_projector_hidden) <= 0:
            raise ValueError("repa_projector_hidden must be positive.")
        if (
            method == "repa"
            and (len(names) > 1 or repa_self_target)
            and not 0 <= int(repa_tap_layer) < len(self.video_expert.blocks)
        ):
            raise ValueError("REPA tap is outside the VideoDiT layers.")
        if method == "dino_forcing" and not repa_self_target and len(names) != 2:
            raise ValueError("Feature Forcing (dino_forcing) couples exactly two spaces.")
            # The look-ahead pass reads the final world output, i.e. the last tap.
            if int(repa_tap_layer) != num_layers - 1:
                raise ValueError("DINO Forcing predicts from the last VideoDiT layer.")

        self.method = method
        self.space_names = names
        self.repa_self_target = repa_self_target
        self.primary_weight = float(primary_weight)
        self.auxiliary_weight = float(auxiliary_weight)
        self.repa_tap_layer = int(repa_tap_layer)
        self.repa_projector_hidden = int(repa_projector_hidden)
        # k == L is ordinary Multi-stream: keep its exact path and checkpoint contract.
        self.joint_attention_last_k = (
            None
            if joint_attention_last_k in (None, num_layers)
            else joint_attention_last_k
        )
        self._space_specs = copy.deepcopy([dict(spec) for spec in spaces])
        # S-VAE construction initializes CPU weights before loading the artifact.
        # That irrelevant draw must not perturb the trainable heads' initialization.
        with torch.random.fork_rng(devices=[]):
            self._frozen_spaces = [
                None
                if spec["name"] == "wan_vae"
                else self._make_frozen_space(spec)
                for spec in spaces
            ]
        if any(
            space is not None and space.state_dim != 32 for space in self._frozen_spaces
        ):
            raise ValueError("All composition VFM spaces must use a frozen 32D interface.")
        self._validate_composition()

        # All input-consuming methods share the same initialization order.
        adapters = nn.ModuleDict(
            {
                str(index): SharedDINOStateAdapter(
                    state_dim=32,
                    hidden_dim=self.video_expert.hidden_dim,
                    zero_init_input=False,
                )
                for index in self.input_space_indices
                if names[index] != "wan_vae"
            }
        )
        repa_heads = nn.ModuleList()
        if method in {"repa", "dino_forcing"}:
            for name in names[:1] if repa_self_target else names[1:]:
                out_dim = self._wan_patch_dim if name == "wan_vae" else 32
                repa_heads.append(
                    RepaCoupling(
                        in_dim=self.video_expert.hidden_dim,
                        out_dim=out_dim,
                        proj_hidden=self.repa_projector_hidden,
                        loss_form="neg_cos",
                        align_frames="future",
                    )
                )
        self.video_expert.add_module(
            "composition_adapters",
            adapters.to(device=self.device, dtype=self.torch_dtype),
        )
        self.video_expert.add_module(
            "composition_repa_heads",
            repa_heads.to(device=self.device, dtype=self.torch_dtype),
        )
        if method == "dino_forcing":
            # Drawn after the REPA head, so shared modules match the REPA control.
            # Bias-free: an all-zero slot leaves the primary tokens bit-identical.
            # The slot reads the REPA head's output space: 32D VFM or a Wan patch.
            slot = nn.Linear(
                self._wan_patch_dim if names[-1] == "wan_vae" else 32,
                self.video_expert.hidden_dim,
                bias=False,
            )
            self.video_expert.add_module(
                "composition_forcing_slot",
                slot.to(device=self.device, dtype=self.torch_dtype),
            )
            self.dino_forcing_inference_passes = {"look_ahead": 0, "conditioned": 0}
        self.vae.requires_grad_(False).eval()
        self.apply_train_scope_overrides("all")

    @property
    def input_space_indices(self) -> tuple[int, ...]:
        if self.method in {"repa", "dino_forcing"}:
            return (0,)
        return tuple(range(len(self.space_names)))

    @property
    def separate_streams(self) -> bool:
        return self.method in {"multi_stream", "late_fusion"}

    @property
    def composition_expert_names(self) -> tuple[str, ...]:
        return ("video", "action")

    @property
    def shared_adapter(self) -> SharedDINOStateAdapter:
        return self.video_expert.composition_adapters["0"]

    @property
    def state_dim(self) -> int:
        return 32

    @property
    def _wan_patch_dim(self) -> int:
        return int(self.vae.model.z_dim) * math.prod(self.video_expert.patch_size)

    def _validate_composition(self) -> None:
        if self.method is None:
            raise RuntimeError("Composition must be configured before use.")
        if self.injection is not None or self.multiview is not None:
            raise ValueError(
                "Composition does not support outside injection/multiview."
            )
        if (
            self.action_condition_denoise_steps != 0
            or self.action_condition_sigma != 1.0
        ):
            raise ValueError("Composition requires action_condition_denoise_steps=0 and action_condition_sigma=1.")
        if self.loss_lambda_video != 1.0:
            raise ValueError(
                "Use primary_weight; composition requires loss_lambda_video=1."
            )
        if tuple(self.mot.mixtures) != self.composition_expert_names or self.mot._mot_layer_maps:
            raise ValueError("Composition requires dense video/action MoT experts.")
        if (
            not self.video_expert.seperated_timestep
            or self.video_expert.action_conditioned
        ):
            raise ValueError(
                "Composition requires separated times and no action-to-world input."
            )
        if int(self.video_expert.patch_size[0]) != 1:
            raise ValueError(
                "Composition requires one latent frame per temporal patch."
            )

    def apply_train_scope_overrides(self, train_scope: str) -> None:
        del train_scope
        self.vae.requires_grad_(False).eval()
        if "wan_vae" not in [self.space_names[i] for i in self.input_space_indices]:
            self.video_expert.patch_embedding.requires_grad_(False).eval()
            self.video_expert.head.requires_grad_(False).eval()

    def optimizer_parameter_groups(self, parameters, *, base_lr):
        del base_lr
        return parameters

    @staticmethod
    def _restore_current(state, clean, tokens_per_frame):
        state = state.clone()
        if state.ndim == 5:
            state[:, :, :1] = clean[:, :, :1]
        else:
            state[:, :tokens_per_frame] = clean[:, :tokens_per_frame]
        return state

    def prepare_training_dataset(self, dataset, data_cfg) -> None:
        """Check that every cached space was built for this training dataset."""
        specs = [spec for spec in self._space_specs if spec.get("cache_dir")]
        if not specs:
            return
        from vr4wam.research.injection.teachers.single_space_repa import (
            load_video_latent_dataset_contract,
        )
        from vr4wam.utils.video_latent_cache import build_dataset_index_contract

        enable_index = getattr(dataset, "enable_video_latent_cache_index", None)
        if not callable(enable_index):
            raise TypeError("Cached composition targets require actual dataset indices.")
        actual = build_dataset_index_contract(data_cfg, dataset)
        for spec in specs:
            if load_video_latent_dataset_contract(spec["dataset_contract_cache_dir"]) != actual:
                raise ValueError(
                    "Composition target cache differs from the training dataset."
                )
        for spec, helper in zip(self._space_specs, self._frozen_spaces):
            if spec.get("cache_dir"):
                helper.prepare_cache()
        enable_index()

    def _training_states(self, sample, *, tiled):
        if "wan_vae" in self.space_names:
            video_sample = sample
            if self.video_latent_cache is None:
                from vr4wam.utils.video_latent_cache import CACHE_INDEX_KEY

                # PCA targets still need the row index, but an online VAE must
                # not interpret that index as an attached Wan-latent cache.
                video_sample = {key: value for key, value in sample.items() if key != CACHE_INDEX_KEY}
            inputs = VR4WAM.build_inputs(self, video_sample, tiled=tiled)
            inputs["video_meta"] = self._grid_meta(inputs["input_latents"])
        else:
            inputs = self._build_dino_only_inputs(sample, tiled=tiled)
        meta = inputs["video_meta"]
        expected = (meta["batch_size"], math.prod(meta["grid_size"]), 32)
        states = []
        for name, helper in zip(self.space_names, self._frozen_spaces):
            if name == "wan_vae":
                state = inputs["input_latents"]
            else:
                state = helper.targets(
                    sample, meta, device=self.device, dtype=self.torch_dtype
                )
                if tuple(state.shape) != expected:
                    raise ValueError(
                        f"{name} state shape {tuple(state.shape)} != {expected}."
                    )
            states.append(state.detach())
        return inputs, states

    def _world_pre(self, states, *, timestep, grid_size, context, context_mask):
        """Pack input streams while retaining local pre-states for output heads."""
        indices = self.input_space_indices
        wan_index = next((i for i in indices if self.space_names[i] == "wan_vae"), None)
        if wan_index is not None:
            template = self._video_pre(
                latents=states[wan_index],
                timestep=timestep,
                context=context,
                context_mask=context_mask,
            )
        else:
            template = self._dino_only_pre(
                dino_tokens=states[0],
                timestep=timestep,
                dino_freqs=self._grid_freqs(grid_size, self.device),
                grid_size=grid_size,
                context=context,
                context_mask=context_mask,
            )
        if tuple(template["meta"]["grid_size"]) != tuple(grid_size):
            raise ValueError("Native and VFM composition grids must match.")
        local = []
        for index in indices:
            pre = dict(template)
            if self.space_names[index] != "wan_vae":
                if wan_index is None and index == 0:
                    pre["tokens"] = template["tokens"]
                else:
                    pre["tokens"] = self.video_expert.composition_adapters[
                        str(index)
                    ].encode_state(states[index])
            if pre["tokens"].shape != template["tokens"].shape:
                raise ValueError("Input stream shape differs from its token grid.")
            local.append(pre)
        packed = dict(template)
        if self.separate_streams:
            for key in ("tokens", "t", "t_mod", "context_mask"):
                packed[key] = torch.cat([pre[key] for pre in local], dim=1)
            packed["freqs"] = torch.cat([pre["freqs"] for pre in local], dim=0)
        else:
            tokens = local[0]["tokens"]
            for pre in local[1:]:
                tokens = tokens + pre["tokens"]
            packed["tokens"] = tokens
        n = int(template["tokens"].shape[1])
        count = int(packed["tokens"].shape[1])
        positions = torch.arange(count, device=self.device)
        hw = int(template["meta"]["tokens_per_frame"])
        current = positions.remainder(n) < hw
        packed["video_attention_mask"] = (~current[:, None]) | current[None, :]
        if self.method == "late_fusion":
            # Keep both cameras within each space; only cross-space edges close.
            space = positions.div(n, rounding_mode="floor")
            packed["video_attention_mask"] &= space[:, None] == space[None, :]
        if self.joint_attention_last_k is not None:
            # Opt-in JA depth: the first L-k world layers close cross-space edges
            # exactly as Late Fusion; the last k keep the joint Multi-stream mask.
            space = positions.div(n, rounding_mode="floor")
            joint = packed["video_attention_mask"]
            packed["video_layer_attention_masks"] = (
                layered_attention.joint_attention_layer_masks(
                    isolated=joint & (space[:, None] == space[None, :]),
                    joint=joint,
                    num_layers=len(self.video_expert.blocks),
                    joint_last_k=self.joint_attention_last_k,
                )
            )
        return packed, local

    def _state_losses(self, hidden, local, targets, timestep, image_is_pad):
        losses = []
        stream_start = 0
        for offset, index in enumerate(self.input_space_indices):
            pre = local[offset]
            n = int(pre["tokens"].shape[1])
            stream_hidden = (
                hidden[:, stream_start : stream_start + n]
                if self.separate_streams
                else hidden
            )
            stream_start += n
            if self.space_names[index] == "wan_vae":
                prediction = self.video_expert.post_dit(stream_hidden, pre)
                per_sample = self._compute_video_loss_per_sample(
                    prediction[:, :, 1:],
                    targets[index][:, :, 1:],
                    image_is_pad,
                    include_initial_video_step=False,
                )
            else:
                adapter = self.video_expert.composition_adapters[str(index)]
                hw = pre["meta"]["tokens_per_frame"]
                prediction = adapter.predict_velocity(stream_hidden, pre)
                target = targets[index][:, hw:]
                per_sample = self._vfm_loss_per_sample(
                    prediction, target, image_is_pad, hw
                )
            weight = self.train_video_scheduler.training_weight(timestep)
            losses.append((per_sample * weight).mean())
        return losses

    def _wan_target_tokens(self, latents):
        b, c, f, h, w = latents.shape
        _, ph, pw = self.video_expert.patch_size
        return (
            latents.reshape(b, c, f, h // ph, ph, w // pw, pw)
            .permute(0, 2, 3, 5, 1, 4, 6)
            .reshape(b, f * (h // ph) * (w // pw), -1)
        )

    def _repa_losses(self, hidden, states, grid_size, image_is_pad):
        valid = None
        if image_is_pad is not None:
            b = int(image_is_pad.shape[0])
            factor = int(self.vae.temporal_downsample_factor)
            tail = image_is_pad[:, 1:].reshape(b, -1, factor).all(dim=-1)
            frame_pad = torch.cat([image_is_pad[:, :1], tail], dim=1)
            valid = (~frame_pad).repeat_interleave(grid_size[1] * grid_size[2], dim=1)
        losses = []
        for index, head in enumerate(self.video_expert.composition_repa_heads, start=1):
            if self.repa_self_target:
                index = 0
            target = states[index]
            if self.space_names[index] == "wan_vae":
                target = self._wan_target_tokens(target)
            loss, _ = head.loss(hidden, target, valid_mask=valid, grid_size=grid_size)
            losses.append(loss)
        return losses

    def _state_pass_losses(self, pre, local, targets, timestep, image_is_pad):
        embeds, freqs, contexts, mods = self._payloads(pre)
        table = pre.get("video_layer_attention_masks")
        if table is None:
            world = _run_dense_mot_subset(
                self.mot,
                expert_names=("video",),
                embeds_all=embeds,
                freqs_all=freqs,
                context_all=contexts,
                t_mod_all=mods,
                attention_mask=pre["video_attention_mask"],
            )
        else:
            world = layered_attention.run_dense_layers(
                self.mot,
                expert_names=("video",),
                embeds_all=embeds,
                freqs_all=freqs,
                context_all=contexts,
                t_mod_all=mods,
                layer_masks=table,
            )
        return self._state_losses(world["video"], local, targets, timestep, image_is_pad)

    def _layered_video_action_masks(self, pre, action_pre, table):
        """One [world|action] mask per distinct world mask, reused across layers."""
        built = {}
        for world in table:
            if id(world) not in built:
                built[id(world)] = self._video_action_mask(
                    {**pre, "video_attention_mask": world},
                    action_pre,
                    action_reads_future=True,
                )
        return tuple(built[id(world)] for world in table)

    def _action_pass_outputs(self, pre, action_pre):
        embeds, freqs, contexts, mods = self._payloads(pre, action_pre)
        has_repa = self.method in {"repa", "dino_forcing"} and (
            len(self.space_names) > 1 or self.repa_self_target
        )
        taps = {} if has_repa else None
        table = pre.get("video_layer_attention_masks")
        if table is None:
            outputs = self.mot(
                embeds_all=embeds,
                freqs_all=freqs,
                context_all=contexts,
                t_mod_all=mods,
                attention_mask=self._video_action_mask(
                    pre, action_pre, action_reads_future=True
                ),
                tap_layers=[self.repa_tap_layer] if has_repa else None,
                taps_out=taps,
            )
        else:
            outputs = layered_attention.run_dense_layers(
                self.mot,
                expert_names=tuple(self.mot.expert_order),
                embeds_all=embeds,
                freqs_all=freqs,
                context_all=contexts,
                t_mod_all=mods,
                layer_masks=self._layered_video_action_masks(pre, action_pre, table),
                tap_layers=[self.repa_tap_layer] if has_repa else None,
                taps_out=taps,
            )
        return outputs, taps

    def _prefill_action_world(self, pre, action_pre):
        mask = self._video_action_mask(pre, action_pre, action_reads_future=True)
        table = pre.get("video_layer_attention_masks")
        if table is None:
            cache = self.mot.prefill_video_cache(
                video_tokens=pre["tokens"],
                video_freqs=pre["freqs"],
                video_t_mod=pre["t_mod"],
                video_context_payload={
                    "context": pre["context"], "mask": pre["context_mask"],
                },
                video_attention_mask=pre["video_attention_mask"],
            )
        else:
            # Cached decoding reads only action rows; they must not depend on depth.
            n = int(pre["tokens"].shape[1])
            for layer_mask in self._layered_video_action_masks(pre, action_pre, table):
                if not torch.equal(layer_mask[n:], mask[n:]):
                    raise RuntimeError("Layered world masks changed action visibility.")
            cache = layered_attention.prefill_video_cache_layered(
                self.mot,
                video_tokens=pre["tokens"],
                video_freqs=pre["freqs"],
                video_t_mod=pre["t_mod"],
                video_context_payload={
                    "context": pre["context"], "mask": pre["context_mask"],
                },
                layer_masks=table,
            )
        return cache, mask, int(pre["tokens"].shape[1])

    def _world_hidden(self, pre):
        """World-only pass with the dense mask; returns the last-layer tokens."""
        if pre.get("video_layer_attention_masks") is not None:
            raise ValueError("DINO Forcing uses the dense world mask.")
        embeds, freqs, contexts, mods = self._payloads(pre)
        return _run_dense_mot_subset(
            self.mot,
            expert_names=("video",),
            embeds_all=embeds,
            freqs_all=freqs,
            context_all=contexts,
            t_mod_all=mods,
            attention_mask=pre["video_attention_mask"],
        )["video"]

    def _forcing_look_ahead(self, pre):
        """Pass 1: empty slot and no gradient; returns (hidden, head prediction)."""
        with torch.no_grad():
            hidden = self._world_hidden(pre)
            return hidden, self.video_expert.composition_repa_heads[0].proj(hidden)

    def _forcing_modes(self, batch):
        """Per-sample (zero, ground-truth) slot masks; the rest use predictions."""
        draw = torch.rand(batch, device=self.device)
        zero = draw < self.dino_forcing_zero_slot_prob
        truth = ~zero & (
            draw < self.dino_forcing_zero_slot_prob + self.dino_forcing_truth_slot_prob
        )
        return zero, truth

    @staticmethod
    def _forcing_slot(predicted, truth_states, zero, truth, hw):
        """Future-only slot; the current-frame rows stay zero in every mode."""
        future = predicted[:, hw:]
        if truth_states is not None:
            future = torch.where(
                truth[:, None, None], truth_states[:, hw:].to(future.dtype), future
            )
        future = torch.where(zero[:, None, None], torch.zeros_like(future), future)
        slot = torch.zeros_like(predicted)
        slot[:, hw:] = future
        return slot.detach()

    def _with_forcing_slot(self, pre, slot):
        layer = self.video_expert.composition_forcing_slot
        if self.dino_forcing_slot_norm == "layernorm":
            # Per-token LayerNorm, no affine (nn.LayerNorm default eps), for truth and prediction alike, as in the
            # official self-conditioning path; all-zero rows (current frame, zero mode) stay exactly zero.
            slot = F.layer_norm(slot.float(), slot.shape[-1:], eps=1e-5)
        result = dict(pre)
        result["tokens"] = pre["tokens"] + layer(
            slot.to(device=layer.weight.device, dtype=layer.weight.dtype)
        )
        return result

    def _forcing_valid_tokens(self, grid, image_is_pad, batch):
        """Future, non-padded tokens: the tokens REPA's future-only loss averages."""
        hw = grid[1] * grid[2]
        future = torch.arange(math.prod(grid), device=self.device) >= hw
        valid = future[None].expand(batch, -1)
        if image_is_pad is not None:
            factor = int(self.vae.temporal_downsample_factor)
            tail = image_is_pad[:, 1:].reshape(batch, -1, factor).all(dim=-1)
            frame_pad = torch.cat([image_is_pad[:, :1], tail], dim=1)
            valid = valid & (~frame_pad).repeat_interleave(hw, dim=1).to(self.device)
        return valid

    @torch.no_grad()
    def _forcing_pass_cos(self, predicted, hidden, valid, samples):
        """Mean cosine between the look-ahead and conditioned predictions."""
        refined = self.video_expert.composition_repa_heads[0].proj(hidden.detach())
        cos = F.cosine_similarity(predicted.float(), refined.float(), dim=-1)
        mask = valid & samples[:, None]
        if not bool(mask.any()):
            mask = valid
        mask = mask.to(cos.dtype)
        return float((cos * mask).sum() / mask.sum().clamp(min=1.0))

    def _dino_forcing_training_loss(self, sample, tiled):
        inputs, states = self._training_states(sample, tiled=tiled)
        context, context_mask = inputs["context"], inputs["context_mask"]
        action = inputs["action"]
        image_is_pad = inputs["image_is_pad"]
        grid = tuple(inputs["video_meta"]["grid_size"])
        hw = grid[1] * grid[2]
        batch = int(action.shape[0])
        scheduler = self.train_video_scheduler
        timestep = scheduler.sample_training_t(batch, self.device, self.torch_dtype)
        # Same draws, in the same order, as REPA; the slot modes come last.
        noise = torch.randn_like(states[0])
        noisy = {
            0: self._restore_current(
                scheduler.add_noise(states[0], noise, timestep), states[0], hw
            )
        }
        targets = {0: scheduler.training_target(states[0], noise, timestep)}
        condition = {
            0: self._restore_current(torch.randn_like(states[0]), states[0], hw)
        }
        action_noise = torch.randn_like(action)
        action_t = self.train_action_scheduler.sample_training_t(
            batch, self.device, action.dtype
        )
        noisy_action = self.train_action_scheduler.add_noise(
            action, action_noise, action_t
        )
        target_action = self.train_action_scheduler.training_target(
            action, action_noise, action_t
        )
        modes = {name: self._forcing_modes(batch) for name in ("state", "action_condition")}
        valid = self._forcing_valid_tokens(grid, image_is_pad, batch)
        # Ground-truth slot rows use the REPA target's token layout.
        target = 0 if self.repa_self_target else 1
        slot_truth = (
            self._wan_target_tokens(states[target])
            if self.space_names[target] == "wan_vae"
            else states[target]
        )

        state_pre, local = self._world_pre(
            noisy,
            timestep=timestep,
            grid_size=grid,
            context=context,
            context_mask=context_mask,
        )
        state_look_hidden, state_look = self._forcing_look_ahead(state_pre)
        state_hidden = self._world_hidden(
            self._with_forcing_slot(
                state_pre,
                self._forcing_slot(state_look, slot_truth, *modes["state"], hw),
            )
        )
        state_losses = self._state_losses(
            state_hidden, local, targets, timestep, image_is_pad
        )
        align_state = self._repa_losses(state_hidden, states, grid, image_is_pad)[0]

        endpoint = self._action_condition_timestep(
            batch, dtype=self.torch_dtype, device=self.device
        )
        action_world, _ = self._world_pre(
            condition,
            timestep=endpoint,
            grid_size=grid,
            context=context,
            context_mask=context_mask,
        )
        action_look_hidden, action_look = self._forcing_look_ahead(action_world)
        action_world = self._with_forcing_slot(
            action_world,
            self._forcing_slot(action_look, slot_truth, *modes["action_condition"], hw),
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=noisy_action,
            timestep=action_t,
            context=context,
            context_mask=context_mask,
        )
        outputs, taps = self._action_pass_outputs(action_world, action_pre)
        loss_action = self.loss_lambda_action * self._action_loss_value(
            self.action_expert.post_dit(outputs["action"], action_pre),
            target_action,
            action_t,
            inputs["action_is_pad"],
        )
        action_hidden = taps[self.repa_tap_layer]
        align_action = self._repa_losses(action_hidden, states, grid, image_is_pad)[0]

        primary = self.primary_weight * state_losses[0]
        # Both passes share REPA's total alignment weight.
        align = 0.5 * (align_state + align_action)
        auxiliary = self.auxiliary_weight * align
        loss = primary + auxiliary + loss_action
        with torch.no_grad():
            # Pass 1 has REPA's exact graph (empty slot), hence its exact metric.
            look_align_state = self._repa_losses(
                state_look_hidden, states, grid, image_is_pad
            )[0]
            look_align_action = self._repa_losses(
                action_look_hidden, states, grid, image_is_pad
            )[0]
        metrics = {
            "loss_video": float(primary.detach()),
            "loss_action": float(loss_action.detach()),
            "loss_primary": float(primary.detach()),
            "loss_auxiliary": float(auxiliary.detach()),
            "action_condition_sigma": 1.0,
            "action_condition_denoise_steps": 0,
            f"loss_space/{self.space_names[0]}": float(state_losses[0].detach()),
            # Same key and definition as the REPA control: the action-conditioning
            # pass's negative future cosine at the head layer.
            ("loss_space/repa_self_target" if self.repa_self_target
             else f"loss_space/{self.space_names[1]}"): float(align_action.detach()),
            "dino_forcing/align_mean": float(align.detach()),
            "dino_forcing/align_state": float(align_state.detach()),
            "dino_forcing/align_action_condition": float(align_action.detach()),
            "dino_forcing/look_ahead_align_state": float(look_align_state),
            "dino_forcing/look_ahead_align_action_condition": float(look_align_action),
        }
        for name, look, hidden in (
            ("state", state_look, state_hidden),
            ("action_condition", action_look, action_hidden),
        ):
            zero, truth = modes[name]
            metrics[f"dino_forcing/{name}_pass_cos"] = self._forcing_pass_cos(
                look, hidden, valid, ~(zero | truth)
            )
            metrics[f"dino_forcing/{name}_slot_zero"] = float(zero.float().mean())
            metrics[f"dino_forcing/{name}_slot_truth"] = float(truth.float().mean())
        return loss, metrics

    def training_loss(self, sample, tiled: bool = False):
        self._validate_composition()
        if self.method == "dino_forcing":
            return self._dino_forcing_training_loss(sample, tiled)
        inputs, states = self._training_states(sample, tiled=tiled)
        context, context_mask = inputs["context"], inputs["context_mask"]
        action = inputs["action"]
        grid = tuple(inputs["video_meta"]["grid_size"])
        hw = grid[1] * grid[2]
        batch = int(action.shape[0])
        timestep = self.train_video_scheduler.sample_training_t(
            batch, self.device, self.torch_dtype
        )
        noisy, targets, condition = {}, {}, {}
        # All random draws precede method-specific packing and masking.
        for index in self.input_space_indices:
            noise = torch.randn_like(states[index])
            noised_state = self.train_video_scheduler.add_noise(
                states[index], noise, timestep
            )
            noisy[index] = self._restore_current(noised_state, states[index], hw)
            targets[index] = self.train_video_scheduler.training_target(
                states[index], noise, timestep
            )
        for index in self.input_space_indices:
            noise = torch.randn_like(states[index])
            condition[index] = self._restore_current(noise, states[index], hw)
        action_noise = torch.randn_like(action)
        action_t = self.train_action_scheduler.sample_training_t(
            batch, self.device, action.dtype
        )
        noisy_action = self.train_action_scheduler.add_noise(
            action, action_noise, action_t
        )
        target_action = self.train_action_scheduler.training_target(
            action, action_noise, action_t
        )

        state_pre, local = self._world_pre(
            noisy,
            timestep=timestep,
            grid_size=grid,
            context=context,
            context_mask=context_mask,
        )
        state_losses = self._state_pass_losses(
            state_pre, local, targets, timestep, inputs["image_is_pad"]
        )
        endpoint = self._action_condition_timestep(
            batch, dtype=self.torch_dtype, device=self.device
        )
        action_world, _ = self._world_pre(
            condition,
            timestep=endpoint,
            grid_size=grid,
            context=context,
            context_mask=context_mask,
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=noisy_action,
            timestep=action_t,
            context=context,
            context_mask=context_mask,
        )
        has_repa = self.method == "repa" and (len(self.space_names) > 1 or self.repa_self_target)
        outputs, taps = self._action_pass_outputs(action_world, action_pre)
        loss_action = self.loss_lambda_action * self._action_loss_value(
            self.action_expert.post_dit(outputs["action"], action_pre),
            target_action,
            action_t,
            inputs["action_is_pad"],
        )
        auxiliaries = (
            self._repa_losses(
                taps[self.repa_tap_layer], states, grid, inputs["image_is_pad"]
            )
            if has_repa
            else state_losses[1:]
        )
        primary = self.primary_weight * state_losses[0]
        auxiliary = (
            self.auxiliary_weight * torch.stack(auxiliaries).mean()
            if auxiliaries
            else primary.new_zeros(())
        )
        loss = primary + auxiliary + loss_action
        metrics = {
            "loss_video": float(
                (primary + (auxiliary if self.method != "repa" else 0)).detach()
            ),
            "loss_action": float(loss_action.detach()),
            "loss_primary": float(primary.detach()),
            "loss_auxiliary": float(auxiliary.detach()),
            "action_condition_sigma": 1.0,
            "action_condition_denoise_steps": 0,
        }
        for name, value in zip(self.space_names, [state_losses[0], *auxiliaries]):
            metrics[f"loss_space/{name}"] = float(value.detach())
        if self.repa_self_target:
            metrics["loss_space/repa_self_target"] = float(auxiliaries[0].detach())
        return loss, metrics

    @torch.no_grad()
    def infer_action(
        self,
        prompt,
        input_image,
        action_horizon,
        num_video_frames,
        proprio=None,
        context=None,
        context_mask=None,
        negative_prompt=None,
        text_cfg_scale=1.0,
        num_inference_steps=20,
        sigma_shift=None,
        seed=None,
        rand_device="cpu",
        tiled=False,
        past_video=None,
        predictive_video_seed=None,
        predictive_readout_mode="full",
        fusion_condition_mode="full",
    ):
        self.eval()
        self._validate_composition()
        if (
            past_video is not None
            or predictive_readout_mode != "full"
            or fusion_condition_mode != "full"
        ):
            raise ValueError(
                "Composition does not support past-video or interventions."
            )
        if negative_prompt not in (None, "") or text_cfg_scale != 1.0:
            raise ValueError(
                "Composition action inference does not implement text CFG."
            )
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or tuple(input_image.shape[:2]) != (1, 3):
            raise ValueError("input_image must be [3,H,W] or [1,3,H,W].")
        height, width = input_image.shape[-2:]
        if self._check_resize_height_width(height, width, num_video_frames) != (
            height,
            width,
            num_video_frames,
        ):
            raise ValueError("Input size must be multiples of 16, and video T=4n+1.")
        if num_video_frames <= 1:
            raise ValueError("Composition requires current and future video slots.")
        if action_horizon <= 0 or action_horizon % (num_video_frames - 1):
            raise ValueError(
                "Action horizon must be a positive multiple of video transitions."
            )
        meta, latent_shape = self._dino_grid_contract(
            batch_size=1, num_frames=num_video_frames, height=height, width=width
        )
        grid = meta["grid_size"]
        hw, n = grid[1] * grid[2], math.prod(grid)
        if proprio is not None:
            if self.proprio_encoder is None:
                raise ValueError("proprio was provided but its encoder is disabled.")
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            if tuple(proprio.shape) != (1, self.proprio_dim):
                raise ValueError("proprio must be [D] or [1,D] with D=proprio_dim.")
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)
        context, context_mask = self._prepare_inference_context(
            prompt=prompt, context=context, context_mask=context_mask, proprio=proprio
        )
        if int(context.shape[0]) != 1:
            raise ValueError("Composition inference requires one observation/context.")
        world_seed = predictive_video_seed
        if world_seed is None and seed is not None:
            world_seed = (int(seed) + 104729) % (2**63 - 1)
        world_rng = (
            None
            if world_seed is None
            else torch.Generator(device=rand_device).manual_seed(world_seed)
        )
        action_rng = (
            None
            if seed is None
            else torch.Generator(device=rand_device).manual_seed(seed)
        )
        states = {}
        for index in self.input_space_indices:
            if self.space_names[index] == "wan_vae":
                current = self._encode_input_image_latents_tensor(
                    input_image=input_image.to(
                        device=self.device, dtype=self.torch_dtype
                    ),
                    tiled=tiled,
                )
                shape = latent_shape
            else:
                current = self._frozen_spaces[index].current(
                    input_image,
                    (1, grid[1], grid[2]),
                    device=self.device,
                    dtype=self.torch_dtype,
                )
                if tuple(current.shape) != (1, hw, 32):
                    raise ValueError(
                        "Current VFM state must contain exactly one frame."
                    )
                shape = (1, n, 32)
            noise = torch.randn(
                shape, generator=world_rng, device=rand_device, dtype=torch.float32
            ).to(device=self.device, dtype=self.torch_dtype)
            states[index] = (
                noise if current is None else self._restore_current(noise, current, hw)
            )
        action = torch.randn(
            (1, action_horizon, self.action_expert.action_dim),
            generator=action_rng,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)
        endpoint = self._action_condition_timestep(
            1, dtype=self.torch_dtype, device=self.device
        )
        pre, _ = self._world_pre(
            states,
            timestep=endpoint,
            grid_size=grid,
            context=context,
            context_mask=context_mask,
        )
        if self.method == "dino_forcing":
            # One look-ahead per replan; the slot never reads a DINO encoder or cache.
            _, look = self._forcing_look_ahead(pre)
            off = torch.zeros(1, dtype=torch.bool, device=self.device)
            pre = self._with_forcing_slot(pre, self._forcing_slot(look, None, off, off, hw))
            self.dino_forcing_inference_passes["look_ahead"] += 1
        action_pre = self.action_expert.pre_dit(
            action_tokens=action,
            timestep=endpoint,
            context=context,
            context_mask=context_mask,
        )
        cache, mask, world_seq_len = self._prefill_action_world(pre, action_pre)
        if self.method == "dino_forcing":
            passes = self.dino_forcing_inference_passes
            passes["conditioned"] += 1
            if passes["conditioned"] == 1 or passes["conditioned"] % 1000 == 0:
                logger.info(
                    "DINO Forcing inference passes: look_ahead=%d conditioned=%d",
                    passes["look_ahead"],
                    passes["conditioned"],
                )
        times, deltas = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=action.dtype,
            shift_override=sigma_shift,
        )
        for step_index, (time, delta) in enumerate(zip(times, deltas)):
            prediction = self._predict_action_noise_with_cache(
                action,
                time.unsqueeze(0),
                context,
                context_mask,
                cache,
                mask,
                world_seq_len,
            )
            action = self._step_action(
                prediction, delta, action, time,
                times[step_index + 1] if step_index + 1 < len(times) else time.new_zeros(()),
            )
        return {"action": action[0].detach().to(device="cpu", dtype=torch.float32)}

    def infer_joint(self, *args, **kwargs):
        raise ValueError(
            "Composition is action-only; use infer_action, not RGB/joint decoding."
        )

    def _space_records(self) -> list[dict[str, Any]]:
        records = []
        for name, helper in zip(self.space_names, self._frozen_spaces):
            if name == "wan_vae":
                records.append(
                    {"name": name, "interface": "native", "dim": int(self.vae.model.z_dim)}
                )
            else:
                records.append(
                    {
                        "name": name,
                        "interface": helper.projection_kind,
                        "dim": int(helper.state_dim),
                    }
                )
        return records

    def _composition_payload(self) -> dict:
        """The coupling a checkpoint was trained with: method, spaces, and the settings
        that change the computation without leaving a trace in the weights."""
        contract: dict[str, Any] = {
            "method": self.method,
            "spaces": self._space_records(),
        }
        if self.repa_self_target:
            contract["repa_self_target"] = True
        if self.joint_attention_last_k is not None:
            contract["joint_attention_last_k"] = self.joint_attention_last_k
        if self.method == "dino_forcing" and self.dino_forcing_slot_norm != "none":
            contract["slot_norm"] = self.dino_forcing_slot_norm
        return {"composition": contract}

    def _extra_checkpoint_payload(self) -> dict:
        self._validate_composition()
        return self._composition_payload()

    @staticmethod
    def _comparable_composition(contract: Mapping[str, Any]) -> dict[str, Any]:
        """Fields compared on load. Also reads checkpoints written by earlier versions,
        whose spaces carried more fields and whose slot norm sat under ``dino_forcing``."""
        dino_forcing = contract.get("dino_forcing")
        old_slot_norm = (
            dino_forcing.get("slot_norm", "none")
            if isinstance(dino_forcing, Mapping)
            else "none"
        )
        return {
            "method": contract.get("method"),
            "spaces": [
                space.get("name") if isinstance(space, Mapping) else None
                for space in contract.get("spaces") or ()
            ],
            "repa_self_target": bool(contract.get("repa_self_target", False)),
            "joint_attention_last_k": contract.get("joint_attention_last_k"),
            "slot_norm": contract.get("slot_norm", old_slot_norm),
        }

    def _validate_checkpoint_payload_before_load(self, payload, path):
        self._validate_composition()
        recorded = payload.get("composition")
        if not isinstance(recorded, Mapping):
            raise ValueError(f"Checkpoint {path} has no composition record.")
        expected = self._composition_payload()["composition"]
        saved = self._comparable_composition(recorded)
        current = self._comparable_composition(expected)
        if saved != current:
            raise ValueError(
                f"Checkpoint {path} was trained with another coupling: "
                f"checkpoint={saved}, configured={current}."
            )
        for saved_space, current_space in zip(recorded["spaces"], expected["spaces"]):
            for key in ("interface", "dim"):
                if key in saved_space and saved_space[key] != current_space[key]:
                    raise ValueError(
                        f"Checkpoint {path} space {current_space['name']!r} has "
                        f"{key}={saved_space[key]!r}, the configured model {current_space[key]!r}."
                    )
        expected_state = self.mot.state_dict()
        actual = payload.get("mot", {})
        if set(actual) != set(expected_state) or any(
            not isinstance(actual[key], torch.Tensor)
            or actual[key].shape != value.shape
            for key, value in expected_state.items()
            if key in actual
        ):
            raise ValueError(
                f"Composition checkpoint has missing or incompatible MoT/heads: {path}."
            )
        if ("proprio_encoder" in payload) != (self.proprio_encoder is not None):
            raise ValueError(
                "Composition checkpoint proprio encoder contract mismatch."
            )

    def load_checkpoint(self, path, optimizer=None, *, reset_proprio=False):
        # Bypass the single-space future-state loader: the checks above cover composition.
        return VR4WAM.load_checkpoint(
            self, path, optimizer=optimizer, reset_proprio=reset_proprio
        )
