# Copyright (c) 2026 The FastWAM Authors.
# Modified from Fast-WAM (https://github.com/yuantianyuan01/FastWAM) for VR4WAM.
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Generative DINO-state WAM variants.

The earlier VAE+DINO implementation keeps its 2x2 set of variants (1F/2F x
shared/dual). The strict DINO-only path (``state_protocol='wam1'``) replaces VAE
patch tokens with a clean-current/noisy-future DINO canvas, predicts DINO velocity,
and exposes only that world state to ActionDiT.

Research seams remain additive and do not change the baseline behavior.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from vr4wam.checkpoint_io import resolve_artifact_path
from vr4wam.research.injection.registry import get_teacher
from vr4wam.research.injection.teachers.native_tokenizer import NativeTokenizerTeacher
from vr4wam.research.representation.agibot_raw_state import AgiBotRawStateNormalization
from vr4wam.research.representation.semantic_vae import FrozenSemanticVAEEncoder
from vr4wam.research.representation.single_space import (
    encode_profile_current,
    encode_profile_targets,
    get_single_space_profile,
    project_pca_to_policy_canvas,
)
from vr4wam.research.representation.single_space_state_cache import (
    PROJECTED_STATE_KEY,
    check_projection_artifact,
    single_space_projection_kind,
)
from vr4wam.research.single_space_profiles import validate_profile_teacher_config
from vr4wam.utils.logging_config import get_logger

from .vr4wam import VR4WAM
from .vr4wam_predictive_prefill import VR4WAMPredictivePrefill
from .feature_vae import (
    FeatureVAE,
    FeatureVAEEncoder,
    FeatureVAEOutput,
    LinearFeatureVAE,
    LinearFeatureVAEEncoder,
)
from .shared_dino_state import SharedDINOStateAdapter
from .state_projection import FrozenPCAProjection, LearnedLinearProjection
from .vfm_flow_expert import VFMFlowExpert
from .wan_video_dit import rope_apply, sinusoidal_embedding_1d

logger = get_logger(__name__)

_VFM_EXPERT_NAME = "vfm_state"
_SHARED_ADAPTER_NAME = "dino_state_adapter"
_STATE_PROJECTION_NAME = "state_projection"
_CURRENT_STATE_PROJECTION_NAME = "current_state_projection"
_STATE_TEACHER_NAME = "state_teacher"
_PROTOCOLS = frozenset({"fastwam", "wam1"})
_TOPOLOGIES = frozenset({"shared", "dual"})
_STATE_SPACES = frozenset({"vae_dino", "dino"})
_PROJECTION_MODES = frozenset(
    {"identity", "pca", "learned", "feature_vae", "semantic_vae"}
)
_ACTION_DINO_MODES = frozenset({"full", "current", "off"})
_DINO_FUTURE_TARGET_MODES = frozenset({"correct", "batch_roll"})
_FEATURE_VAE_GRADIENT_ROUTES = frozenset(
    {"frozen_dino", "action_only", "action_flow_codec", "action_flow_current"}
)
_AGIBOT_RAW_PROFILES = frozenset({
    "agibot_dinov3_4l", "agibot_vjepa21", "agibot_siglip_4l", "agibot_vggt_temporal",
})


def _run_dense_mot_subset(
    mot,
    *,
    expert_names: tuple[str, ...],
    embeds_all: dict[str, torch.Tensor],
    freqs_all: dict[str, torch.Tensor],
    context_all: dict[str, dict[str, torch.Tensor] | None],
    t_mod_all: dict[str, torch.Tensor],
    attention_mask: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Run a dense subset of registered experts without an Action stream."""
    if not expert_names:
        raise ValueError("`expert_names` must be non-empty.")
    missing = [name for name in expert_names if name not in mot.mixtures]
    if missing:
        raise ValueError(f"Unknown MoT experts in subset: {missing}.")
    partial = [name for name in expert_names if name in mot._mot_layer_maps]
    if partial:
        raise ValueError(
            "Future-state world passes require dense experts; partial maps found "
            f"for {partial}."
        )

    seq_lens = [int(embeds_all[name].shape[1]) for name in expert_names]
    total_seq_len = sum(seq_lens)
    if attention_mask.ndim != 2 or tuple(attention_mask.shape) != (
        total_seq_len,
        total_seq_len,
    ):
        raise ValueError(
            "World-pass attention mask must match all selected tokens: "
            f"got {tuple(attention_mask.shape)}, expected "
            f"({total_seq_len}, {total_seq_len})."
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
            attention_mask=attention_mask,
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
                mixed_slice=mixed[:, start:end],
                context_payload=context_all.get(name),
            )
            start = end
    return tokens_all


class VR4WAMFutureState(VR4WAMPredictivePrefill):
    """Implementation surface for the earlier VAE+DINO states and the DINO-only state path."""

    model_variant = "future_state_v2_wam1_shared"
    supports_rgb_rollout_preview = False
    rollout_preview_unavailable_reason = (
        "future-state treatments are evaluated through their action-only route"
    )
    supports_predictive_state_readout = True
    inference_readout_modes = frozenset(
        {
            "full",
            "matched_future_swap",
            "shuffle_future_v",
            "temporal_slot_swap",
            "zero_future_v",
        }
    )
    matched_future_seed_offset = 32452843
    supports_injection_training_loss = False
    supports_video_denoising_taps = False
    supports_video_endpoint_taps = False
    requires_fp32_observation_input = True

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.state_protocol = "wam1"
        self.state_topology = "shared"
        self.state_space = "vae_dino"
        self.loss_lambda_vfm = 1.0
        self.enable_dino_state_loss = True
        self.action_condition_dino_mode = "full"
        self.dino_future_target_mode = "correct"
        self.state_projection_mode = "identity"
        self._state_projection_checkpoint_placeholder = False
        self.state_teacher_trainable = False
        self._state_teacher: list[Any] = []
        self.feature_vae_reconstruction_weight = 0.0
        self.feature_vae_beta = 0.0
        self.feature_vae_gradient_route = "frozen_dino"
        self.feature_vae_native_grid = False
        self.feature_vae_frozen = False
        self.feature_vae_encoder_only = False
        self.feature_vae_current_ft = False
        self.feature_vae_sample_posterior = False
        self.feature_vae_codec_type = "convnext"
        self.state_teacher_lr_multiplier = 1.0
        self.current_encoder_lr_multiplier = 1.0
        self.state_profile_name: str | None = None
        self._single_space_projected_cache_profile: str | None = None

    def apply_train_scope_overrides(self, train_scope: str) -> None:
        """Keep modules absent from strict DINO-only outside optimization."""
        del train_scope
        if self.state_space != "dino":
            return
        self.video_expert.patch_embedding.eval()
        self.video_expert.patch_embedding.requires_grad_(False)
        self.video_expert.head.eval()
        self.video_expert.head.requires_grad_(False)
        if self.state_teacher_trainable:
            # Hugging Face DINOv2 activates gradient checkpointing only in train
            # mode. Its released configs have zero dropout/drop-path, so this
            # changes gradient/memory ownership without adding target noise.
            self.state_teacher.train()
            self.state_teacher.requires_grad_(True)
        if self.feature_vae_frozen:
            projection = self.state_projection
            if not isinstance(projection, FeatureVAE):
                raise TypeError("A frozen Feature-VAE route requires FeatureVAE.")
            projection.eval()
            projection.requires_grad_(False)
        if self.state_projection_mode == "semantic_vae":
            projection = self.state_projection
            if not isinstance(projection, FrozenSemanticVAEEncoder):
                raise TypeError(
                    "A semantic-VAE route requires FrozenSemanticVAEEncoder."
                )
            projection.eval()
            projection.requires_grad_(False)
        if self.feature_vae_current_ft:
            current_projection = self.current_state_projection
            if not isinstance(current_projection, FeatureVAEEncoder):
                raise TypeError(
                    "CurrentFT requires an encoder-only current-state projection."
                )
            current_projection.train()
            current_projection.requires_grad_(True)

    def optimizer_parameter_groups(
        self,
        parameters: list[torch.nn.Parameter],
        *,
        base_lr: float,
    ) -> list[torch.nn.Parameter] | list[dict[str, Any]]:
        """Apply the feature-VAE DINO learning-rate multiplier when requested."""
        if self.state_projection_mode != "feature_vae":
            return parameters
        special_module = None
        multiplier = 1.0
        label = ""
        if self.feature_vae_current_ft:
            special_module = self.current_state_projection
            multiplier = self.current_encoder_lr_multiplier
            label = "online current encoder"
        elif self.state_teacher_trainable:
            special_module = self.state_teacher
            multiplier = self.state_teacher_lr_multiplier
            label = "DINOv2 teacher"
        if special_module is None or multiplier == 1.0:
            return parameters
        special_ids = {id(parameter) for parameter in special_module.parameters()}
        special_parameters = [
            parameter for parameter in parameters if id(parameter) in special_ids
        ]
        other_parameters = [
            parameter for parameter in parameters if id(parameter) not in special_ids
        ]
        if not special_parameters or not other_parameters:
            raise RuntimeError(
                "Feature-VAE optimizer grouping could not separate the "
                f"{label} from the WAM parameters."
            )
        return [
            {"params": other_parameters, "lr": float(base_lr)},
            {
                "params": special_parameters,
                "lr": float(base_lr) * multiplier,
            },
        ]

    @property
    def shared_adapter(self) -> SharedDINOStateAdapter:
        adapter = getattr(self.video_expert, _SHARED_ADAPTER_NAME, None)
        if not isinstance(adapter, SharedDINOStateAdapter):
            raise TypeError("The shared DINO state adapter is not attached.")
        return adapter

    @property
    def vfm_expert(self) -> VFMFlowExpert:
        if _VFM_EXPERT_NAME not in self.mot.mixtures:
            raise RuntimeError("The VFM flow expert is not registered.")
        expert = self.mot.mixtures[_VFM_EXPERT_NAME]
        if not isinstance(expert, VFMFlowExpert):
            raise TypeError("The VFM flow expert is not registered.")
        return expert

    @property
    def state_dim(self) -> int:
        if self.state_topology == "shared":
            return int(self.shared_adapter.state_dim)
        return int(self.vfm_expert.state_dim)

    @property
    def state_projection(
        self,
    ) -> (
        FrozenPCAProjection
        | LearnedLinearProjection
        | FeatureVAE
        | FrozenSemanticVAEEncoder
        | None
    ):
        state_module = (
            self.shared_adapter if self.state_topology == "shared" else self.vfm_expert
        )
        projection = getattr(state_module, _STATE_PROJECTION_NAME, None)
        if projection is None:
            return None
        if not isinstance(
            projection,
            (
                FrozenPCAProjection,
                LearnedLinearProjection,
                FeatureVAE,
                FrozenSemanticVAEEncoder,
            ),
        ):
            raise TypeError("The future-state projection has an invalid type.")
        return projection

    @property
    def current_state_projection(
        self,
    ) -> FeatureVAEEncoder | None:
        state_module = (
            self.shared_adapter if self.state_topology == "shared" else self.vfm_expert
        )
        projection = getattr(state_module, _CURRENT_STATE_PROJECTION_NAME, None)
        if projection is None:
            return None
        if not isinstance(projection, FeatureVAEEncoder):
            raise TypeError("The current-state projection has an invalid type.")
        return projection

    @property
    def raw_state_dim(self) -> int:
        projection = self.state_projection
        return self.state_dim if projection is None else projection.input_dim

    def set_state_projection(
        self,
        projection: (
            FrozenPCAProjection
            | LearnedLinearProjection
            | FeatureVAE
            | FrozenSemanticVAEEncoder
        ),
    ) -> None:
        if not isinstance(
            projection,
            (
                FrozenPCAProjection,
                LearnedLinearProjection,
                FeatureVAE,
                FrozenSemanticVAEEncoder,
            ),
        ):
            raise TypeError("Future-state projection has an unsupported type.")
        if projection.output_dim != self.state_dim:
            raise ValueError(
                "Projection output width must match the modeled future-state width: "
                f"{projection.output_dim} != {self.state_dim}."
            )
        state_module = (
            self.shared_adapter if self.state_topology == "shared" else self.vfm_expert
        )
        if hasattr(state_module, _STATE_PROJECTION_NAME):
            raise RuntimeError("Future-state projection is already attached.")
        state_module.add_module(_STATE_PROJECTION_NAME, projection)
        if isinstance(projection, FrozenPCAProjection):
            self.state_projection_mode = "pca"
        elif isinstance(projection, FeatureVAE):
            self.state_projection_mode = "feature_vae"
        elif isinstance(projection, FrozenSemanticVAEEncoder):
            self.state_projection_mode = "semantic_vae"
        elif isinstance(projection, LearnedLinearProjection):
            self.state_projection_mode = "learned"

    def set_current_state_projection(self, projection: FeatureVAEEncoder) -> None:
        if not isinstance(projection, FeatureVAEEncoder):
            raise TypeError("Current-state projection must be FeatureVAEEncoder.")
        if projection.output_dim != self.state_dim:
            raise ValueError(
                "Current projection output width must match the modeled state: "
                f"{projection.output_dim} != {self.state_dim}."
            )
        state_module = (
            self.shared_adapter if self.state_topology == "shared" else self.vfm_expert
        )
        if hasattr(state_module, _CURRENT_STATE_PROJECTION_NAME):
            raise RuntimeError("Current-state projection is already attached.")
        state_module.add_module(_CURRENT_STATE_PROJECTION_NAME, projection)

    @property
    def state_teacher(self):
        teacher = self._attached_state_teacher()
        if teacher is None:
            raise RuntimeError(
                "Vision-state training and inference require a teacher. Configure "
                "`variant_config.state_teacher_config` or call `set_state_teacher()`."
            )
        return teacher

    def _attached_state_teacher(self):
        """Return the teacher when attached, without requiring one during assembly."""
        registered = getattr(self.video_expert, _STATE_TEACHER_NAME, None)
        if registered is not None:
            return registered
        return self._state_teacher[0] if self._state_teacher else None

    def set_state_teacher(self, teacher) -> None:
        teacher_dim = int(getattr(teacher, "out_dim", -1))
        if teacher_dim != self.raw_state_dim:
            raise ValueError(
                "State teacher width must match the raw future-state input: "
                f"{teacher_dim} != {self.raw_state_dim}."
            )
        trainable = bool(getattr(teacher, "trainable", False))
        teacher.to(device=self.device)
        if trainable:
            if getattr(teacher, "cache_mode", "off") != "off":
                raise ValueError(
                    "A trainable state teacher cannot use a feature cache."
                )
            if hasattr(self.video_expert, _STATE_TEACHER_NAME):
                raise RuntimeError("A trainable state teacher is already attached.")
            # The online backbone must exist before optimizer construction so its
            # parameters are included in model.dit.parameters().
            if hasattr(teacher, "_target_device"):
                teacher._target_device = self.device
            load = getattr(teacher, "load", None)
            if not callable(load):
                raise TypeError("A trainable state teacher must provide load().")
            load()
            teacher.eval()
            teacher.requires_grad_(True)
            self.video_expert.add_module(_STATE_TEACHER_NAME, teacher)
            self.state_teacher_trainable = True
            self._state_teacher = []
            return

        teacher.eval()
        teacher.requires_grad_(False)
        # Keep the frozen teacher outside the model/optimizer/checkpoint module tree.
        self.state_teacher_trainable = False
        self._state_teacher = [teacher]

    def set_single_space_projected_cache_profile(self, profile_name: str) -> None:
        """Record that training samples carry projected states of ``profile_name``."""
        profile_name = str(profile_name)
        if self.state_profile_name != profile_name:
            raise ValueError(
                "Projected state cache/model profile mismatch: "
                f"{profile_name!r} != {self.state_profile_name!r}."
            )
        self._single_space_projected_cache_profile = profile_name

    def _state_space_record(self) -> dict[str, Any] | None:
        """The frozen state space of this model, written into checkpoints and checked on load."""
        native_teacher = self._native_tokenizer()
        if native_teacher is not None:
            return {
                "profile": native_teacher.profile.name,
                "interface": "native",
                "dim": int(self.state_dim),
            }
        if self.state_profile_name is None:
            return None
        projection = self.state_projection
        if isinstance(projection, (FrozenSemanticVAEEncoder, FrozenPCAProjection)):
            interface = single_space_projection_kind(projection)
        elif self.state_projection_mode == "identity":
            interface = "raw"
        else:
            interface = str(self.state_projection_mode)
        return {
            "profile": self.state_profile_name,
            "interface": interface,
            "dim": int(self.state_dim),
        }

    def _validate_checkpoint_payload_before_load(
        self,
        payload: Mapping[str, Any],
        path: str | Path,
    ) -> None:
        """Refuse a checkpoint trained with another state space (older ones record none)."""

        recorded = payload.get("state_space")
        expected = self._state_space_record()
        if recorded is not None and recorded != expected:
            raise ValueError(
                f"Checkpoint {path} was trained with the state space {recorded}; "
                f"the configured model uses {expected}."
            )

    def _extra_checkpoint_payload(self) -> dict[str, Any]:
        record = self._state_space_record()
        return {} if record is None else {"state_space": record}

    def _require_single_space_projected_cache_profile(self) -> None:
        if self.state_profile_name is None:
            raise RuntimeError(
                "Projected single-space targets require a named model profile."
            )
        if self._single_space_projected_cache_profile != self.state_profile_name:
            raise RuntimeError(
                "Projected single-space targets were supplied without a matching "
                "cache: model="
                f"{self.state_profile_name!r}, cache="
                f"{self._single_space_projected_cache_profile!r}."
            )

    @classmethod
    def from_wan22_pretrained(
        cls,
        state_protocol: str = "wam1",
        state_topology: str = "shared",
        state_space: str = "vae_dino",
        loss_lambda_vfm: float = 1.0,
        enable_dino_state_loss: bool = True,
        action_condition_dino_mode: str = "full",
        dino_future_target_mode: str = "correct",
        shared_adapter_config: dict[str, Any] | None = None,
        vfm_expert_config: dict[str, Any] | None = None,
        vfm_expert_backbone_path: str | None = None,
        state_projection_config: dict[str, Any] | None = None,
        state_teacher_config: dict[str, Any] | None = None,
        state_profile_name: str | None = None,
        raw_state_normalization_config: dict[str, Any] | None = None,
        **kwargs,
    ):
        if raw_state_normalization_config is not None and (
            state_profile_name not in _AGIBOT_RAW_PROFILES
            or dict(state_projection_config or {}).get("mode", "identity") != "identity"
        ):
            raise ValueError("Raw normalization requires the AgiBot identity state path.")
        skip_backbone_init = bool(kwargs.get("skip_dit_load_from_pretrain", False))
        model = super().from_wan22_pretrained(**kwargs)
        protocol = str(state_protocol).strip().lower()
        topology = str(state_topology).strip().lower()
        state_space = str(state_space).strip().lower()
        action_dino_mode = str(action_condition_dino_mode).strip().lower()
        future_target_mode = str(dino_future_target_mode).strip().lower()
        if protocol not in _PROTOCOLS:
            raise ValueError(
                f"Unknown `state_protocol` {state_protocol!r}; expected "
                f"{sorted(_PROTOCOLS)}."
            )
        if topology not in _TOPOLOGIES:
            raise ValueError(
                f"Unknown `state_topology` {state_topology!r}; expected "
                f"{sorted(_TOPOLOGIES)}."
            )
        if state_space not in _STATE_SPACES:
            raise ValueError(
                f"Unknown `state_space` {state_space!r}; expected "
                f"{sorted(_STATE_SPACES)}."
            )
        if state_space == "dino" and (protocol != "wam1" or topology != "shared"):
            raise ValueError(
                "Strict DINO-only is defined only for state_protocol='wam1' with the "
                "shared Wan world backbone. The 'fastwam' protocol and dual-expert "
                "variants are not part of this state-space comparison."
            )
        if action_dino_mode not in _ACTION_DINO_MODES:
            raise ValueError(
                "Unknown `action_condition_dino_mode` "
                f"{action_condition_dino_mode!r}; expected "
                f"{sorted(_ACTION_DINO_MODES)}."
            )
        if future_target_mode not in _DINO_FUTURE_TARGET_MODES:
            raise ValueError(
                "Unknown `dino_future_target_mode` "
                f"{dino_future_target_mode!r}; expected "
                f"{sorted(_DINO_FUTURE_TARGET_MODES)}."
            )
        dino_loss_enabled = bool(enable_dino_state_loss)
        if dino_loss_enabled and float(loss_lambda_vfm) <= 0.0:
            raise ValueError(
                "`loss_lambda_vfm` must be positive when DINO state loss is enabled."
            )
        if not dino_loss_enabled and float(loss_lambda_vfm) != 0.0:
            raise ValueError(
                "`loss_lambda_vfm` must be zero when DINO state loss is disabled."
            )
        if state_space == "dino" and action_dino_mode != "full":
            raise ValueError(
                "Strict DINO-only fixes action_condition_dino_mode='full'."
            )
        if not dino_loss_enabled and future_target_mode != "correct":
            raise ValueError(
                "A disabled DINO state objective cannot use a deranged DINO target."
            )
        uses_attribution_control = (
            not dino_loss_enabled
            or action_dino_mode != "full"
            or future_target_mode != "correct"
        )
        if uses_attribution_control and (protocol != "wam1" or topology != "shared"):
            raise ValueError(
                "Future-state attribution controls are defined only for "
                "state_protocol='wam1' with state_topology='shared'."
            )

        model.state_protocol = protocol
        model.state_topology = topology
        model.state_space = state_space
        model.loss_lambda_vfm = float(loss_lambda_vfm)
        model.enable_dino_state_loss = dino_loss_enabled
        model.action_condition_dino_mode = action_dino_mode
        model.dino_future_target_mode = future_target_mode
        model.state_profile_name = (
            None
            if state_profile_name in {None, ""}
            else get_single_space_profile(str(state_profile_name)).name
        )
        # v2 distinguishes the clean-current DINO canvas from the historical
        # future-only implementation and prevents cross-loading its checkpoints.
        model.model_variant = (
            f"future_state_v2_{protocol}_{topology}"
            if state_space == "vae_dino"
            else "future_state_v3_wam1_shared_dino"
        )
        if not dino_loss_enabled:
            model.model_variant += "_no_dino_objective"
        if action_dino_mode != "full":
            model.model_variant += f"_action_dino_{action_dino_mode}"
        if future_target_mode != "correct":
            model.model_variant += f"_dino_target_{future_target_mode}"
        if model.state_profile_name is not None:
            model.model_variant += f"_{model.state_profile_name}"

        if topology == "shared":
            adapter_cfg = dict(shared_adapter_config or {})
            adapter_cfg.setdefault("state_dim", 1024)
            adapter_cfg.setdefault("hidden_dim", int(model.video_expert.hidden_dim))
            adapter_cfg.setdefault("eps", 1e-6)
            adapter_cfg.setdefault("zero_init_input", True)
            if int(adapter_cfg["hidden_dim"]) != int(model.video_expert.hidden_dim):
                raise ValueError(
                    "Shared DINO adapter width must equal Video Expert hidden width: "
                    f"{adapter_cfg['hidden_dim']} != {model.video_expert.hidden_dim}."
                )
            adapter = SharedDINOStateAdapter(**adapter_cfg).to(
                device=model.device, dtype=model.torch_dtype
            )
            if hasattr(model.video_expert, _SHARED_ADAPTER_NAME):
                raise RuntimeError("Video Expert already has a DINO state adapter.")
            model.video_expert.add_module(_SHARED_ADAPTER_NAME, adapter)
            model.model_paths["future_state_adapter"] = "RANDOM_INIT"
        else:
            expert_cfg = dict(vfm_expert_config or {})
            expert_cfg.setdefault("state_dim", 1024)
            expert_cfg.setdefault("hidden_dim", 1408)
            expert_cfg.setdefault("ffn_dim", 5632)
            expert_cfg.setdefault("num_heads", int(model.mot.num_heads))
            expert_cfg.setdefault("attn_head_dim", int(model.mot.attn_head_dim))
            expert_cfg.setdefault("num_layers", int(model.mot.num_layers))
            expert_cfg.setdefault("freq_dim", 256)
            expert_cfg.setdefault("eps", 1e-6)
            expert_cfg.setdefault("use_gradient_checkpointing", True)
            expert_cfg.setdefault("enforce_1b", True)
            expert = VFMFlowExpert(**expert_cfg)
            if skip_backbone_init:
                logger.info(
                    "Skipping VFM expert backbone initialization; terminal checkpoint "
                    "must provide every expert weight."
                )
            elif vfm_expert_backbone_path:
                expert.load_backbone(vfm_expert_backbone_path)
            else:
                logger.warning(
                    "VFMFlowExpert has no interpolated Wan backbone and remains random; "
                    "this is intended only for implementation smoke tests."
                )
            expert = expert.to(device=model.device, dtype=model.torch_dtype)
            model.mot.register_expert(_VFM_EXPERT_NAME, expert)
            model.model_paths["vfm_flow_expert_backbone"] = (
                "SKIPPED_PRETRAIN"
                if skip_backbone_init
                else (vfm_expert_backbone_path or "RANDOM_INIT")
            )

        if state_space == "dino":
            model.video_expert.patch_embedding.requires_grad_(False)
            model.video_expert.head.requires_grad_(False)

        projection_cfg = dict(state_projection_config or {})
        projection_mode = str(projection_cfg.pop("mode", "identity")).lower()
        if projection_mode not in _PROJECTION_MODES:
            raise ValueError(
                f"Unknown state projection mode {projection_mode!r}; expected "
                f"{sorted(_PROJECTION_MODES)}."
            )
        projection_input_dim = int(projection_cfg.pop("input_dim", model.state_dim))
        projection_output_dim = int(projection_cfg.pop("output_dim", model.state_dim))
        projection_path = projection_cfg.pop("artifact_path", None)
        if projection_mode == "identity":
            if projection_cfg:
                raise ValueError(
                    f"Unknown identity projection fields: {sorted(projection_cfg)}."
                )
            if projection_path not in {None, ""}:
                raise ValueError("Identity state projection cannot load an artifact.")
            if (projection_input_dim, projection_output_dim) != (
                model.state_dim,
                model.state_dim,
            ):
                raise ValueError(
                    "Identity state projection requires input_dim=output_dim="
                    f"state_dim={model.state_dim}, got "
                    f"({projection_input_dim},{projection_output_dim})."
                )
            model.state_projection_mode = "identity"
            model.model_paths["future_state_projection"] = "IDENTITY"
            if raw_state_normalization_config is not None:
                norm_cfg = dict(raw_state_normalization_config)
                if set(norm_cfg) != {"artifact_path"}:
                    raise ValueError("Raw normalization takes only its artifact_path.")
                normalizer = AgiBotRawStateNormalization.from_artifact(
                    norm_cfg["artifact_path"],
                    profile_name=model.state_profile_name,
                )
                model.shared_adapter.add_module(
                    "raw_state_normalization", normalizer.to(device=model.device)
                )
                model.model_paths["raw_state_normalization"] = str(norm_cfg["artifact_path"])
                model.model_variant += f"_raw{model.state_dim}"
        elif projection_mode == "pca":
            if projection_cfg:
                raise ValueError(
                    f"Unknown PCA projection fields: {sorted(projection_cfg)}."
                )
            if projection_output_dim != model.state_dim:
                raise ValueError(
                    "PCA output_dim must match the state adapter/expert width: "
                    f"{projection_output_dim} != {model.state_dim}."
                )
            # A config naming encoder.pt also finds the released encoder.safetensors.
            artifact = resolve_artifact_path(projection_path)
            if artifact is not None:
                projection = FrozenPCAProjection.from_artifact(artifact)
                projection_source = artifact
            elif skip_backbone_init:
                logger.warning(
                    "PCA artifact is unavailable while constructing a checkpoint-only "
                    "model; shape-only buffers must be replaced by load_checkpoint()."
                )
                projection = FrozenPCAProjection.checkpoint_placeholder(
                    input_dim=projection_input_dim,
                    output_dim=projection_output_dim,
                )
                projection_source = "CHECKPOINT_PLACEHOLDER"
            else:
                raise FileNotFoundError(
                    "PCA state projection requires an existing artifact_path for "
                    f"training, got {projection_path!r}."
                )
            if (projection.input_dim, projection.output_dim) != (
                projection_input_dim,
                projection_output_dim,
            ):
                raise ValueError(
                    "PCA artifact dimensions do not match config: "
                    f"artifact=({projection.input_dim},{projection.output_dim}), "
                    f"config=({projection_input_dim},{projection_output_dim})."
                )
            model.set_state_projection(projection.to(device=model.device))
            if model.state_profile_name is not None:
                if projection_source != "CHECKPOINT_PLACEHOLDER":
                    check_projection_artifact(
                        projection,
                        profile=get_single_space_profile(model.state_profile_name),
                    )
                model.feature_vae_native_grid = True
            model._state_projection_checkpoint_placeholder = (
                projection_source == "CHECKPOINT_PLACEHOLDER"
            )
            model.model_variant += f"_pca{projection_output_dim}"
            model.model_paths["future_state_projection"] = projection_source
        elif projection_mode == "learned":
            if projection_cfg:
                raise ValueError(
                    f"Unknown learned projection fields: {sorted(projection_cfg)}."
                )
            if projection_path not in {None, ""}:
                raise ValueError(
                    "Learned state projection is jointly initialized and cannot "
                    "load an artifact_path."
                )
            if projection_output_dim != model.state_dim:
                raise ValueError(
                    "Learned projection output_dim must match the state adapter "
                    f"width: {projection_output_dim} != {model.state_dim}."
                )
            projection = LearnedLinearProjection(
                input_dim=projection_input_dim,
                output_dim=projection_output_dim,
            ).to(device=model.device, dtype=model.torch_dtype)
            model.set_state_projection(projection)
            model.model_variant += f"_learned{projection_output_dim}"
            model.model_paths["future_state_projection"] = "RANDOM_INIT"
        elif projection_mode == "feature_vae":
            if projection_output_dim != model.state_dim:
                raise ValueError(
                    "Feature-VAE latent width must match the state adapter width: "
                    f"{projection_output_dim} != {model.state_dim}."
                )
            hidden_dim = int(projection_cfg.pop("hidden_dim", 384))
            depth = int(projection_cfg.pop("depth", 18))
            kernel_size = int(projection_cfg.pop("kernel_size", 7))
            logvar_min = float(projection_cfg.pop("logvar_min", -30.0))
            logvar_max = float(projection_cfg.pop("logvar_max", 20.0))
            reconstruction_weight = float(
                projection_cfg.pop("reconstruction_weight", 1.0)
            )
            beta = float(projection_cfg.pop("beta", 0.01))
            gradient_route = str(
                projection_cfg.pop("gradient_route", "action_only")
            ).lower()
            teacher_lr_multiplier = float(
                projection_cfg.pop("teacher_lr_multiplier", 0.1)
            )
            native_grid = bool(projection_cfg.pop("native_grid", False))
            freeze_codec = bool(projection_cfg.pop("freeze_codec", False))
            encoder_only = bool(projection_cfg.pop("encoder_only", False))
            current_encoder_finetune = bool(
                projection_cfg.pop("current_encoder_finetune", False)
            )
            sample_posterior = bool(projection_cfg.pop("sample_posterior", False))
            codec_type = str(projection_cfg.pop("codec_type", "convnext")).lower()
            current_encoder_lr_multiplier = float(
                projection_cfg.pop("current_encoder_lr_multiplier", 0.1)
            )
            num_views = int(projection_cfg.pop("num_views", 1))
            view_layout = str(projection_cfg.pop("view_layout", "horizontal")).lower()
            if projection_cfg:
                raise ValueError(
                    f"Unknown feature-VAE projection fields: {sorted(projection_cfg)}."
                )
            if reconstruction_weight < 0.0 or beta < 0.0:
                raise ValueError(
                    "Feature-VAE reconstruction_weight and beta must be non-negative."
                )
            artifact = None if projection_path in {None, ""} else str(projection_path)
            if codec_type not in {"convnext", "linear"}:
                raise ValueError(
                    f"Unknown feature-VAE codec_type {codec_type!r}; expected "
                    "'convnext' or 'linear'."
                )
            if artifact is None and reconstruction_weight <= 0.0:
                raise ValueError(
                    "A jointly initialized Feature-VAE requires a positive "
                    "reconstruction_weight."
                )
            if freeze_codec and artifact is None:
                raise ValueError("freeze_codec=true requires an artifact_path.")
            if freeze_codec and (reconstruction_weight != 0.0 or beta != 0.0):
                raise ValueError(
                    "A frozen pretrained Feature-VAE must disable reconstruction "
                    "and KL losses."
                )
            if encoder_only and artifact is None:
                raise ValueError("encoder_only=true requires an artifact_path.")
            if encoder_only and not freeze_codec:
                raise ValueError(
                    "The future target encoder must remain frozen in encoder-only mode."
                )
            if encoder_only and (reconstruction_weight != 0.0 or beta != 0.0):
                raise ValueError(
                    "Encoder-only mode cannot use reconstruction or KL losses."
                )
            if sample_posterior and not encoder_only:
                raise ValueError(
                    "Posterior-sampled state is defined only for encoder-only mode."
                )
            if current_encoder_finetune and not encoder_only:
                raise ValueError(
                    "current_encoder_finetune=true requires encoder_only=true."
                )
            if current_encoder_finetune and gradient_route != "frozen_dino":
                raise ValueError(
                    "CurrentFT keeps DINO and the future target space frozen; "
                    "use gradient_route='frozen_dino'."
                )
            if not 0.0 < current_encoder_lr_multiplier <= 1.0:
                raise ValueError("current_encoder_lr_multiplier must lie in (0,1].")
            if gradient_route not in _FEATURE_VAE_GRADIENT_ROUTES:
                raise ValueError(
                    f"Unknown feature-VAE gradient_route {gradient_route!r}; "
                    f"expected {sorted(_FEATURE_VAE_GRADIENT_ROUTES)}."
                )
            if not 0.0 < teacher_lr_multiplier <= 1.0:
                raise ValueError("Feature-VAE teacher_lr_multiplier must lie in (0,1].")
            if codec_type == "linear":
                expected_architecture = {
                    "input_dim": projection_input_dim,
                    "latent_dim": projection_output_dim,
                    "logvar_min": logvar_min,
                    "logvar_max": logvar_max,
                    "num_views": num_views,
                    "view_layout": view_layout,
                }
            else:
                expected_architecture = {
                    "input_dim": projection_input_dim,
                    "latent_dim": projection_output_dim,
                    "hidden_dim": hidden_dim,
                    "depth": depth,
                    "kernel_size": kernel_size,
                    "logvar_min": logvar_min,
                    "logvar_max": logvar_max,
                    "num_views": num_views,
                    "view_layout": view_layout,
                }
            if artifact is None:
                if codec_type == "linear":
                    projection = LinearFeatureVAE(
                        input_dim=projection_input_dim,
                        latent_dim=projection_output_dim,
                        logvar_min=logvar_min,
                        logvar_max=logvar_max,
                        num_views=num_views,
                        view_layout=view_layout,
                    )
                    projection_source = "RANDOM_INIT_LINEAR_FEATURE_VAE"
                else:
                    projection = FeatureVAE(
                        input_dim=projection_input_dim,
                        latent_dim=projection_output_dim,
                        hidden_dim=hidden_dim,
                        depth=depth,
                        kernel_size=kernel_size,
                        logvar_min=logvar_min,
                        logvar_max=logvar_max,
                        num_views=num_views,
                        view_layout=view_layout,
                    )
                    projection_source = "RANDOM_INIT_FEATURE_VAE"
            elif Path(artifact).is_file():
                if codec_type == "linear":
                    projection = (
                        LinearFeatureVAEEncoder.from_artifact(artifact)
                        if encoder_only
                        else LinearFeatureVAE.from_artifact(artifact)
                    )
                else:
                    projection = (
                        FeatureVAEEncoder.from_artifact(artifact)
                        if encoder_only
                        else FeatureVAE.from_artifact(artifact)
                    )
                projection_source = artifact
            elif skip_backbone_init and encoder_only:
                encoder_cls = (
                    LinearFeatureVAEEncoder
                    if codec_type == "linear"
                    else FeatureVAEEncoder
                )
                projection = encoder_cls(**expected_architecture)
                projection.eval().requires_grad_(False)
                projection_source = "CHECKPOINT_PLACEHOLDER"
            else:
                raise FileNotFoundError(
                    "Feature-VAE state projection requires an existing artifact_path "
                    f"for training, got {projection_path!r}."
                )
            if artifact is not None:
                actual_architecture = {
                    key: getattr(projection, key) for key in expected_architecture
                }
                if actual_architecture != expected_architecture:
                    raise ValueError(
                        "Feature-VAE artifact architecture does not match config: "
                        f"artifact={actual_architecture}, config={expected_architecture}."
                    )
            projection = projection.to(device=model.device, dtype=model.torch_dtype)
            model.set_state_projection(projection)
            model._state_projection_checkpoint_placeholder = (
                projection_source == "CHECKPOINT_PLACEHOLDER"
            )
            if current_encoder_finetune:
                if codec_type != "convnext":
                    raise ValueError(
                        "Current encoder finetuning is defined only for ConvNeXt "
                        "feature encoders."
                    )
                current_projection = (
                    FeatureVAEEncoder.from_artifact(artifact)
                    if Path(artifact).is_file()
                    else FeatureVAEEncoder(**expected_architecture)
                ).to(device=model.device, dtype=model.torch_dtype)
                current_projection.train().requires_grad_(True)
                model.set_current_state_projection(current_projection)
            model.feature_vae_reconstruction_weight = reconstruction_weight
            model.feature_vae_beta = beta
            model.feature_vae_gradient_route = gradient_route
            model.feature_vae_native_grid = native_grid
            model.feature_vae_frozen = freeze_codec
            model.feature_vae_encoder_only = encoder_only
            model.feature_vae_current_ft = current_encoder_finetune
            model.feature_vae_sample_posterior = sample_posterior
            model.feature_vae_codec_type = codec_type
            model.state_teacher_lr_multiplier = teacher_lr_multiplier
            model.current_encoder_lr_multiplier = current_encoder_lr_multiplier
            codec_label = (
                "featureencoder"
                if encoder_only
                else ("linearvae" if codec_type == "linear" else "featurevae")
            )
            model.model_variant += (
                f"_{codec_label}{projection_output_dim}_{gradient_route}"
            )
            if current_encoder_finetune:
                model.model_variant += "_currentft"
            if sample_posterior:
                model.model_variant += "_posterior_sample"
            model.model_paths["future_state_projection"] = projection_source
            if current_encoder_finetune:
                model.model_paths["future_state_current_projection"] = artifact
        else:
            if projection_output_dim != model.state_dim:
                raise ValueError(
                    "Semantic-VAE latent width must match the state adapter width: "
                    f"{projection_output_dim} != {model.state_dim}."
                )
            num_layers = int(projection_cfg.pop("num_layers", 3))
            num_heads = int(projection_cfg.pop("num_heads", 12))
            model_dim = int(projection_cfg.pop("model_dim", projection_input_dim))
            intermediate_size = int(projection_cfg.pop("intermediate_size", 3072))
            num_views = int(projection_cfg.pop("num_views", 2))
            view_layout = str(projection_cfg.pop("view_layout", "horizontal")).lower()
            resample_mode = str(projection_cfg.pop("resample_mode", "bilinear")).lower()
            output_view_layout = projection_cfg.pop("output_view_layout", view_layout)
            normalize_after_resample = bool(
                projection_cfg.pop("normalize_after_resample", False)
            )
            codec_variant = str(projection_cfg.pop("codec_variant", "semantic"))
            if projection_cfg:
                raise ValueError(
                    f"Unknown semantic-VAE projection fields: {sorted(projection_cfg)}."
                )
            expected_architecture = {
                "input_dim": projection_input_dim,
                "latent_dim": projection_output_dim,
                "num_layers": num_layers,
                "num_heads": num_heads,
                "intermediate_size": intermediate_size,
                "num_views": num_views,
                "view_layout": view_layout,
            }
            if resample_mode != "bilinear":
                expected_architecture["resample_mode"] = resample_mode
            if model_dim != projection_input_dim:
                expected_architecture["model_dim"] = model_dim
            if output_view_layout != view_layout:
                expected_architecture["output_view_layout"] = output_view_layout
            if normalize_after_resample:
                expected_architecture["normalize_after_resample"] = True
            if codec_variant != "semantic":
                expected_architecture["codec_variant"] = codec_variant
            artifact = None if projection_path in {None, ""} else str(projection_path)
            if artifact is not None and Path(artifact).is_file():
                projection = FrozenSemanticVAEEncoder.from_artifact(artifact)
                if model.state_profile_name is not None:
                    check_projection_artifact(
                        projection,
                        profile=get_single_space_profile(model.state_profile_name),
                    )
                projection_source = artifact
            elif skip_backbone_init:
                logger.warning(
                    "Semantic-VAE artifact is unavailable while constructing a "
                    "checkpoint-only model; checkpoint weights must replace the "
                    "shape-only encoder."
                )
                projection = FrozenSemanticVAEEncoder.checkpoint_placeholder(
                    **expected_architecture
                )
                projection_source = "CHECKPOINT_PLACEHOLDER"
            else:
                raise FileNotFoundError(
                    "Semantic-VAE state projection requires an existing "
                    f"artifact_path, got {projection_path!r}."
                )
            actual_architecture = projection.architecture()
            if actual_architecture != expected_architecture:
                raise ValueError(
                    "Semantic-VAE artifact architecture does not match config: "
                    f"artifact={actual_architecture}, config={expected_architecture}."
                )
            projection = projection.to(device=model.device, dtype=model.torch_dtype)
            projection.eval()
            projection.requires_grad_(False)
            model.set_state_projection(projection)
            model._state_projection_checkpoint_placeholder = (
                projection_source == "CHECKPOINT_PLACEHOLDER"
            )
            model.feature_vae_native_grid = True
            model.model_variant += f"_semanticvae{projection_output_dim}_frozen"
            model.model_paths["future_state_projection"] = projection_source

        if state_teacher_config is not None:
            teacher_cfg = dict(state_teacher_config)
            drop_fields = teacher_cfg.pop("drop_inherited_fields", ())
            if isinstance(drop_fields, str) or not isinstance(
                drop_fields, (list, tuple)
            ):
                raise TypeError(
                    "state_teacher_config.drop_inherited_fields must be a list."
                )
            for field in drop_fields:
                teacher_cfg.pop(str(field), None)
            teacher_name = teacher_cfg.pop("name", None)
            if not teacher_name:
                raise ValueError("`state_teacher_config.name` is required.")
            if model.state_profile_name is not None:
                profile = get_single_space_profile(model.state_profile_name)
                if profile.teacher_name is None:
                    raise ValueError(
                        f"Profile {profile.name!r} uses Wan VAE and must not "
                        "configure a state teacher."
                    )
                if str(teacher_name) != profile.teacher_name:
                    raise ValueError(
                        "state_teacher_config.name disagrees with the single-space "
                        f"profile: {teacher_name!r} != {profile.teacher_name!r}."
                    )
                validate_profile_teacher_config(
                    profile,
                    teacher_name=str(teacher_name),
                    teacher_config=teacher_cfg,
                )
            from vr4wam.research.injection import teachers as _teachers  # noqa: F401

            model.set_state_teacher(get_teacher(str(teacher_name))(**teacher_cfg))
            if model.state_teacher_trainable:
                model.model_variant += f"_trainable_{teacher_name}"
                model.model_paths["future_state_teacher"] = str(
                    getattr(model.state_teacher, "model_id", teacher_name)
                )
        elif model.state_profile_name is not None:
            profile = get_single_space_profile(model.state_profile_name)
            if profile.teacher_name is not None:
                raise ValueError(
                    f"Profile {profile.name!r} requires state_teacher_config for "
                    f"teacher {profile.teacher_name!r}."
                )

        if (
            model.state_projection_mode == "feature_vae"
            and model._attached_state_teacher() is not None
        ):
            expects_trainable_teacher = (
                model.feature_vae_gradient_route != "frozen_dino"
            )
            if model.state_teacher_trainable != expects_trainable_teacher:
                raise ValueError(
                    "Feature-VAE gradient_route and state teacher trainability "
                    "disagree: route="
                    f"{model.feature_vae_gradient_route!r}, "
                    f"teacher_trainable={model.state_teacher_trainable}."
                )

        native_teacher = model._native_tokenizer()
        if native_teacher is not None:
            model.model_variant += f"_native_{native_teacher.profile.name}_v1"
        model._validate_future_state(require_teacher=False)
        extra_params = (
            model.shared_adapter.parameter_count
            if topology == "shared"
            else model.vfm_expert.parameter_count
        )
        logger.info(
            "Initialized FutureStateWAM protocol=%s topology=%s state_space=%s "
            "extra_params=%.3fB.",
            protocol,
            topology,
            state_space,
            extra_params / 1e9,
        )
        return model

    @property
    def raw_state_normalization(self) -> AgiBotRawStateNormalization | None:
        adapter = getattr(self.video_expert, _SHARED_ADAPTER_NAME, None)
        return getattr(adapter, "raw_state_normalization", None)

    def _native_tokenizer(self) -> NativeTokenizerTeacher | None:
        teacher = self._attached_state_teacher()
        return teacher if isinstance(teacher, NativeTokenizerTeacher) else None

    def _validate_future_state(self, *, require_teacher: bool) -> None:
        native_teacher = self._native_tokenizer()
        if native_teacher is not None and (
            self.state_space != "dino"
            or self.state_topology != "shared"
            or self.state_protocol != "wam1"
            or self.state_profile_name is not None
            or self.state_projection_mode != "identity"
            or self.state_dim != native_teacher.out_dim
        ):
            raise ValueError(
                "Native tokenizers require the strict single-space path "
                "(state_protocol='wam1'), native width, "
                "identity projection and no S-VAE profile."
            )
        if self.state_protocol not in _PROTOCOLS:
            raise ValueError(f"Invalid state protocol: {self.state_protocol!r}.")
        if self.state_topology not in _TOPOLOGIES:
            raise ValueError(f"Invalid state topology: {self.state_topology!r}.")
        if self.state_space not in _STATE_SPACES:
            raise ValueError(f"Invalid state space: {self.state_space!r}.")
        if self.action_condition_dino_mode not in _ACTION_DINO_MODES:
            raise ValueError(
                f"Invalid action DINO mode: {self.action_condition_dino_mode!r}."
            )
        if self.dino_future_target_mode not in _DINO_FUTURE_TARGET_MODES:
            raise ValueError(
                f"Invalid DINO future target mode: {self.dino_future_target_mode!r}."
            )
        if self.enable_dino_state_loss:
            if float(self.loss_lambda_vfm) <= 0.0:
                raise ValueError("DINO state loss requires a positive loss_lambda_vfm.")
        elif float(self.loss_lambda_vfm) != 0.0:
            raise ValueError("Disabled DINO state loss requires loss_lambda_vfm=0.")
        if self.state_space == "dino":
            if self.state_protocol != "wam1" or self.state_topology != "shared":
                raise ValueError(
                    "Strict DINO-only requires state_protocol='wam1' and "
                    "state_topology='shared'."
                )
            if float(self.loss_lambda_video) != 0.0:
                raise ValueError(
                    "Strict DINO-only requires loss.lambda_video=0; VAE world loss "
                    "must not be part of the objective."
                )
            if self.action_condition_dino_mode != "full":
                raise ValueError(
                    "Strict DINO-only requires action_condition_dino_mode='full'."
                )
            if (
                not self.enable_dino_state_loss
                and self.dino_future_target_mode != "correct"
            ):
                raise ValueError(
                    "A disabled DINO state objective cannot use a deranged DINO target."
                )
            if any(
                parameter.requires_grad
                for module in (
                    self.video_expert.patch_embedding,
                    self.video_expert.head,
                )
                for parameter in module.parameters()
            ):
                raise ValueError(
                    "Strict DINO-only requires the unused RGB patch/head modules "
                    "to remain frozen."
                )
        elif self.state_teacher_trainable:
            raise ValueError(
                "Joint state-teacher fine-tuning is currently defined only for "
                "the strict DINO-only path."
            )
        if self.state_projection_mode not in _PROJECTION_MODES:
            raise ValueError(
                f"Invalid state projection mode: {self.state_projection_mode!r}."
            )
        projection = self.state_projection
        if self.state_projection_mode == "identity" and projection is not None:
            raise ValueError("Identity state mode unexpectedly has a projection.")
        raw_normalizer = self.raw_state_normalization
        raw_state_requested = raw_normalizer is not None or (
            self.state_profile_name in _AGIBOT_RAW_PROFILES
            and self.state_projection_mode == "identity"
        )
        if raw_state_requested and (
            not isinstance(raw_normalizer, AgiBotRawStateNormalization)
            or self.state_profile_name not in _AGIBOT_RAW_PROFILES
            or self.state_projection_mode != "identity"
            or self.state_dim
            != get_single_space_profile(self.state_profile_name).input_dim
            or raw_normalizer.profile_name != self.state_profile_name
            or self.state_space != "dino"
            or self.state_teacher_trainable
        ):
            raise ValueError(
                "Raw AgiBot requires frozen native-width identity state and "
                "profile-matched train-only normalization."
            )
        if self.state_projection_mode == "pca" and projection is None:
            raise ValueError("PCA state mode has no attached projection.")
        if self.state_projection_mode == "learned" and projection is None:
            raise ValueError("Learned state mode has no attached projection.")
        if self.state_projection_mode == "feature_vae" and projection is None:
            raise ValueError("Feature-VAE state mode has no attached codec.")
        if self.state_projection_mode == "semantic_vae" and projection is None:
            raise ValueError("Semantic-VAE state mode has no attached encoder.")
        if self.state_projection_mode == "pca" and not isinstance(
            projection, FrozenPCAProjection
        ):
            raise TypeError("PCA state mode requires FrozenPCAProjection.")
        if self.state_projection_mode == "pca" and self.state_profile_name is not None:
            profile = get_single_space_profile(self.state_profile_name)
            if projection.input_dim != profile.input_dim:
                raise ValueError(
                    "PCA input width disagrees with the single-space profile: "
                    f"{projection.input_dim} != {profile.input_dim}."
                )
            if not self.feature_vae_native_grid:
                raise ValueError("Single-space PCA requires the native teacher grid.")
        if self.state_projection_mode == "learned" and not isinstance(
            projection, LearnedLinearProjection
        ):
            raise TypeError("Learned state mode requires LearnedLinearProjection.")
        if self.state_projection_mode == "feature_vae" and not isinstance(
            projection, FeatureVAE
        ):
            raise TypeError("Feature-VAE state mode requires FeatureVAE.")
        if self.state_projection_mode == "semantic_vae" and not isinstance(
            projection, FrozenSemanticVAEEncoder
        ):
            raise TypeError(
                "Semantic-VAE state mode requires FrozenSemanticVAEEncoder."
            )
        if self.state_projection_mode == "semantic_vae":
            if self.state_teacher_trainable:
                raise ValueError("Semantic-VAE policy training requires a frozen DINO teacher.")
            if any(parameter.requires_grad for parameter in projection.parameters()):
                raise ValueError(
                    "The semantic-VAE encoder is unexpectedly trainable during policy training."
                )
            if not self.feature_vae_native_grid:
                raise ValueError("Semantic-VAE policy training requires the native DINO grid.")
            attached_teacher = self._attached_state_teacher()
            if self.state_profile_name is not None:
                profile = get_single_space_profile(self.state_profile_name)
                if projection.input_dim != profile.input_dim:
                    raise ValueError(
                        "Semantic-VAE input width disagrees with the single-space "
                        f"profile: {projection.input_dim} != {profile.input_dim}."
                    )
                if projection.num_views != profile.num_views:
                    raise ValueError(
                        "Semantic-VAE view count disagrees with the single-space "
                        f"profile: {projection.num_views} != {profile.num_views}."
                    )
                if projection.view_layout != "horizontal":
                    raise ValueError(
                        "Single-space native feature grids require horizontal camera layout."
                    )
                if projection.resample_mode != "adaptive_avg":
                    raise ValueError(
                        "Single-space S-VAE requires resample_mode='adaptive_avg'."
                    )
                if profile.policy_camera_layout == "robotwin" and (
                    projection.output_view_layout != "robotwin"
                    or not projection.normalize_after_resample
                ):
                    raise ValueError(
                        "AgiBot S-VAE requires robotwin output layout and post-pool normalization."
                    )
            elif attached_teacher is not None:
                native_grid_size = getattr(
                    attached_teacher, "native_canvas_grid_size", None
                )
                if not callable(native_grid_size):
                    raise TypeError(
                        "Semantic-VAE policy training requires the state teacher to "
                        "implement native_canvas_grid_size()."
                    )
                teacher_views = int(getattr(attached_teacher, "num_cameras", 1))
                teacher_multicam = str(getattr(attached_teacher, "multicam", "whole"))
                expected_views = (
                    teacher_views if teacher_multicam == "per_camera" else 1
                )
                if projection.num_views != expected_views:
                    raise ValueError(
                        "Semantic-VAE num_views does not match the DINO teacher: "
                        f"{projection.num_views} != {expected_views}."
                    )
                teacher_layout = str(
                    getattr(attached_teacher, "camera_layout", projection.view_layout)
                )
                if expected_views > 1 and projection.view_layout != teacher_layout:
                    raise ValueError(
                        "Semantic-VAE view_layout does not match the DINO teacher: "
                        f"{projection.view_layout!r} != {teacher_layout!r}."
                    )
        if self.state_projection_mode == "feature_vae":
            if self.feature_vae_encoder_only and not isinstance(
                projection, FeatureVAEEncoder
            ):
                raise TypeError(
                    "Encoder-only feature state requires FeatureVAEEncoder."
                )
            current_projection = self.current_state_projection
            if self.feature_vae_current_ft:
                if not self.feature_vae_encoder_only:
                    raise ValueError("CurrentFT requires encoder-only feature state.")
                if not isinstance(current_projection, FeatureVAEEncoder):
                    raise TypeError(
                        "CurrentFT requires an attached online FeatureVAEEncoder."
                    )
                if not any(
                    parameter.requires_grad
                    for parameter in current_projection.parameters()
                ):
                    raise ValueError("CurrentFT online encoder is unexpectedly frozen.")
                if self.state_teacher_trainable:
                    raise ValueError("CurrentFT keeps the DINO teacher frozen.")
            elif current_projection is not None:
                raise ValueError(
                    "A current-state projection is attached outside CurrentFT."
                )
            if self.feature_vae_gradient_route not in _FEATURE_VAE_GRADIENT_ROUTES:
                raise ValueError(
                    "Invalid feature-VAE gradient route: "
                    f"{self.feature_vae_gradient_route!r}."
                )
            expects_trainable_teacher = self.feature_vae_gradient_route != "frozen_dino"
            attached_teacher = self._attached_state_teacher()
            if (
                attached_teacher is not None
                and self.state_teacher_trainable != expects_trainable_teacher
            ):
                raise ValueError(
                    "Feature-VAE gradient route disagrees with teacher trainability."
                )
            if self.feature_vae_reconstruction_weight < 0.0:
                raise ValueError(
                    "Feature-VAE reconstruction weight must be non-negative."
                )
            if self.feature_vae_beta < 0.0:
                raise ValueError("Feature-VAE beta must be non-negative.")
            if (
                not self.feature_vae_frozen
                and self.feature_vae_reconstruction_weight <= 0.0
            ):
                raise ValueError(
                    "A trainable Feature-VAE requires a positive reconstruction weight."
                )
            if self.feature_vae_encoder_only and (
                self.feature_vae_reconstruction_weight != 0.0
                or self.feature_vae_beta != 0.0
            ):
                raise ValueError(
                    "Encoder-only feature state cannot use reconstruction or KL."
                )
            if self.feature_vae_sample_posterior and not self.feature_vae_encoder_only:
                raise ValueError(
                    "Posterior-sampled state requires an encoder-only feature space."
                )
            if self.feature_vae_native_grid and attached_teacher is not None:
                native_grid_size = getattr(
                    attached_teacher, "native_canvas_grid_size", None
                )
                if not callable(native_grid_size):
                    raise TypeError(
                        "Native-grid feature compression requires the state teacher "
                        "to implement native_canvas_grid_size()."
                    )
                teacher_views = int(getattr(attached_teacher, "num_cameras", 1))
                teacher_multicam = str(getattr(attached_teacher, "multicam", "whole"))
                expected_views = (
                    teacher_views if teacher_multicam == "per_camera" else 1
                )
                if projection.num_views != expected_views:
                    raise ValueError(
                        "Feature-VAE num_views does not match the DINO teacher: "
                        f"{projection.num_views} != {expected_views}."
                    )
                teacher_layout = str(
                    getattr(attached_teacher, "camera_layout", projection.view_layout)
                )
                if expected_views > 1 and projection.view_layout != teacher_layout:
                    raise ValueError(
                        "Feature-VAE view_layout does not match the DINO teacher: "
                        f"{projection.view_layout!r} != {teacher_layout!r}."
                    )
        if projection is not None and projection.output_dim != self.state_dim:
            raise ValueError(
                "Projection output width no longer matches the future-state model: "
                f"{projection.output_dim} != {self.state_dim}."
            )
        if require_teacher and self._state_projection_checkpoint_placeholder:
            raise RuntimeError(
                "The state projection still contains checkpoint-only placeholder "
                "weights. Load a complete terminal checkpoint before training or "
                "inference."
            )
        expected_experts = (
            {"video", "action"}
            if self.state_topology == "shared"
            else {"video", "action", _VFM_EXPERT_NAME}
        )
        if set(self.mot.mixtures) != expected_experts:
            raise ValueError(
                "Future-state expert set does not match topology: "
                f"expected={sorted(expected_experts)}, "
                f"got={sorted(self.mot.mixtures)}."
            )
        if self.injection is not None:
            raise ValueError(
                "FutureStateWAM does not compose with the legacy injection interface."
            )
        uses_attribution_control = (
            not self.enable_dino_state_loss
            or self.action_condition_dino_mode != "full"
            or self.dino_future_target_mode != "correct"
        )
        if uses_attribution_control and (
            self.state_protocol != "wam1" or self.state_topology != "shared"
        ):
            raise ValueError(
                "Future-state attribution controls are defined only for "
                "state_protocol='wam1' with state_topology='shared'."
            )
        if self.state_protocol == "wam1" and (
            float(self.action_condition_sigma) != 1.0
            or int(self.action_condition_denoise_steps) != 0
        ):
            raise ValueError(
                "With state_protocol='wam1', future-state conditioning is fixed at pure noise: "
                "action_condition_sigma=1.0 and action_condition_denoise_steps=0."
            )
        if require_teacher and not (
            self.state_profile_name is not None
            and get_single_space_profile(self.state_profile_name).teacher_name is None
        ):
            _ = self.state_teacher

    def load_checkpoint(self, path, optimizer=None, *, reset_proprio=False):
        payload = super().load_checkpoint(path, optimizer=optimizer, reset_proprio=reset_proprio)
        mot_state = payload.get("mot")
        if not isinstance(mot_state, dict):
            raise TypeError(f"Future-state checkpoint has no MoT state: {path}")
        prefix = (
            f"mixtures.video.{_SHARED_ADAPTER_NAME}."
            if self.state_topology == "shared"
            else f"mixtures.{_VFM_EXPERT_NAME}."
        )
        expected = {key for key in self.mot.state_dict() if key.startswith(prefix)}
        if self.state_teacher_trainable:
            teacher_prefix = f"mixtures.video.{_STATE_TEACHER_NAME}."
            expected.update(
                key
                for key in self.mot.state_dict()
                if key.startswith(teacher_prefix)
            )
        missing = sorted(expected - set(mot_state))
        if missing:
            raise ValueError(
                "Future-state checkpoint is missing topology-specific weights "
                f"({len(missing)} keys; first={missing[:5]}): {path}"
            )
        self._state_projection_checkpoint_placeholder = False
        if self.state_projection_mode in {
            "pca",
            "feature_vae",
            "semantic_vae",
        } and hasattr(self, "model_paths"):
            self.model_paths["future_state_projection"] = f"CHECKPOINT:{path}"
        return payload

    def _dino_grid_contract(
        self,
        *,
        batch_size: int,
        num_frames: int,
        height: int,
        width: int,
    ) -> tuple[dict[str, Any], tuple[int, int, int, int, int]]:
        """Derive the Wan-aligned token grid without encoding RGB through the VAE."""
        temporal_factor = int(self.vae.temporal_downsample_factor)
        spatial_factor = int(self.vae.upsampling_factor)
        if temporal_factor <= 0 or spatial_factor <= 0:
            raise ValueError("Wan VAE grid factors must be positive.")
        if num_frames <= 1 or (num_frames - 1) % temporal_factor != 0:
            raise ValueError(
                "DINO-only video length must map exactly to the Wan latent grid: "
                f"T={num_frames}, temporal_factor={temporal_factor}."
            )
        if height % spatial_factor != 0 or width % spatial_factor != 0:
            raise ValueError(
                "DINO-only video size must map exactly to the Wan latent grid: "
                f"HxW=({height},{width}), spatial_factor={spatial_factor}."
            )

        latent_f = 1 + (num_frames - 1) // temporal_factor
        latent_h = height // spatial_factor
        latent_w = width // spatial_factor
        patch_t, patch_h, patch_w = (int(v) for v in self.video_expert.patch_size)
        if (
            latent_f % patch_t != 0
            or latent_h % patch_h != 0
            or latent_w % patch_w != 0
        ):
            raise ValueError(
                "DINO-only latent grid is not divisible by VideoDiT patch size: "
                f"latent=({latent_f},{latent_h},{latent_w}), "
                f"patch={tuple(self.video_expert.patch_size)}."
            )
        video_meta: dict[str, Any] = {
            "grid_size": (
                latent_f // patch_t,
                latent_h // patch_h,
                latent_w // patch_w,
            ),
            "batch_size": int(batch_size),
        }
        if self.state_profile_name is not None:
            profile = get_single_space_profile(self.state_profile_name)
            if profile.policy_grid is not None and video_meta["grid_size"][1:] != profile.policy_grid:
                raise ValueError("Policy grid differs from the codec normalization grid.")
        latent_shape = (
            int(batch_size),
            int(self.vae.model.z_dim),
            latent_f,
            latent_h,
            latent_w,
        )
        return video_meta, latent_shape

    def _build_dino_only_inputs(self, sample: dict, *, tiled: bool) -> dict[str, Any]:
        """Validate policy data without invoking the Wan VAE encoder."""
        del tiled
        video = sample.get("video")
        if not isinstance(video, torch.Tensor) or video.ndim != 5:
            raise ValueError(
                "Strict DINO-only training requires raw `sample['video']` as "
                f"[B,3,T,H,W], got {type(video).__name__} "
                f"{getattr(video, 'shape', None)}."
            )
        batch_size, channels, num_frames, height, width = (
            int(value) for value in video.shape
        )
        if channels != 3:
            raise ValueError(f"DINO-only video must have 3 channels, got {channels}.")
        video_meta, latent_shape = self._dino_grid_contract(
            batch_size=batch_size,
            num_frames=num_frames,
            height=height,
            width=width,
        )

        if "context" not in sample or "context_mask" not in sample:
            raise ValueError(
                "DINO-only training requires `context` and `context_mask`."
            )
        context = sample["context"]
        context_mask = sample["context_mask"]
        if (
            not isinstance(context, torch.Tensor)
            or not isinstance(context_mask, torch.Tensor)
            or context.ndim != 3
            or context_mask.ndim != 2
            or int(context.shape[0]) != batch_size
            or tuple(context_mask.shape) != tuple(context.shape[:2])
        ):
            raise ValueError(
                "DINO-only context/context_mask must be [B,L,D]/[B,L], got "
                f"{getattr(context, 'shape', None)} and "
                f"{getattr(context_mask, 'shape', None)}."
            )
        context = context.to(
            device=self.device, dtype=self.torch_dtype, non_blocking=True
        )
        context_mask = context_mask.to(
            device=self.device, dtype=torch.bool, non_blocking=True
        )

        if "action" not in sample or not isinstance(sample["action"], torch.Tensor):
            raise ValueError("DINO-only training requires tensor `sample['action']`.")
        action = sample["action"]
        if action.ndim != 3 or int(action.shape[0]) != batch_size:
            raise ValueError(
                "DINO-only action must be [B,T,A], got "
                f"{tuple(action.shape)} for B={batch_size}."
            )
        if int(action.shape[1]) % (num_frames - 1) != 0:
            raise ValueError(
                "DINO-only action horizon must be divisible by video transitions: "
                f"action={action.shape[1]}, transitions={num_frames - 1}."
            )
        action = action.to(
            device=self.device, dtype=self.torch_dtype, non_blocking=True
        )

        action_is_pad = sample.get("action_is_pad")
        if action_is_pad is not None:
            if not isinstance(action_is_pad, torch.Tensor):
                raise ValueError("DINO-only action_is_pad must be a tensor or None.")
            if tuple(action_is_pad.shape) != tuple(action.shape[:2]):
                raise ValueError(
                    "DINO-only action_is_pad must match [B,T_action], got "
                    f"{tuple(action_is_pad.shape)}."
                )
            action_is_pad = action_is_pad.to(
                device=self.device, dtype=torch.bool, non_blocking=True
            )
        image_is_pad = sample.get("image_is_pad")
        if image_is_pad is not None:
            if not isinstance(image_is_pad, torch.Tensor):
                raise ValueError("DINO-only image_is_pad must be a tensor or None.")
            if tuple(image_is_pad.shape) != (batch_size, num_frames):
                raise ValueError(
                    "DINO-only image_is_pad must match raw video [B,T], got "
                    f"{tuple(image_is_pad.shape)}."
                )
            image_is_pad = image_is_pad.to(
                device=self.device, dtype=torch.bool, non_blocking=True
            )

        if self.proprio_encoder is not None:
            proprio = sample.get("proprio")
            if (
                not isinstance(proprio, torch.Tensor)
                or proprio.ndim != 3
                or int(proprio.shape[0]) != batch_size
                or int(proprio.shape[2]) != self.proprio_dim
            ):
                raise ValueError(
                    "DINO-only proprio must be [B,T,D] with D=proprio_dim."
                )
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio[:, 0].to(
                    device=self.device, dtype=self.torch_dtype, non_blocking=True
                ),
            )

        return {
            "context": context,
            "context_mask": context_mask,
            "action": action,
            "action_is_pad": action_is_pad,
            "image_is_pad": image_is_pad,
            "video_meta": video_meta,
            "latent_shape": latent_shape,
        }

    def _grid_meta(self, input_latents: torch.Tensor) -> dict[str, Any]:
        patch_t, patch_h, patch_w = (int(v) for v in self.video_expert.patch_size)
        _, _, latent_f, latent_h, latent_w = input_latents.shape
        if (
            latent_f % patch_t != 0
            or latent_h % patch_h != 0
            or latent_w % patch_w != 0
        ):
            raise ValueError(
                "Video latent shape is not divisible by VideoDiT patch size: "
                f"latents={tuple(input_latents.shape)}, "
                f"patch={tuple(self.video_expert.patch_size)}."
            )
        return {
            "grid_size": (
                latent_f // patch_t,
                latent_h // patch_h,
                latent_w // patch_w,
            ),
            "batch_size": int(input_latents.shape[0]),
        }

    def _grid_freqs(
        self, grid_size: tuple[int, int, int], device: torch.device
    ) -> torch.Tensor:
        f, h, w = (int(v) for v in grid_size)
        if self.multiview is not None:
            return self.multiview.build_freqs(self.video_expert.freqs, f, h, w, device)
        return (
            torch.cat(
                [
                    self.video_expert.freqs[0][:f]
                    .view(f, 1, 1, -1)
                    .expand(f, h, w, -1),
                    self.video_expert.freqs[1][:h]
                    .view(1, h, 1, -1)
                    .expand(f, h, w, -1),
                    self.video_expert.freqs[2][:w]
                    .view(1, 1, w, -1)
                    .expand(f, h, w, -1),
                ],
                dim=-1,
            )
            .reshape(f * h * w, 1, -1)
            .to(device)
        )

    def _dino_only_pre(
        self,
        *,
        dino_tokens: torch.Tensor,
        timestep: torch.Tensor,
        dino_freqs: torch.Tensor,
        grid_size: tuple[int, int, int],
        context: torch.Tensor,
        context_mask: torch.Tensor,
    ) -> dict[str, Any]:
        """Build VideoDiT inputs from DINO state, with no VAE token path."""
        batch_size, sequence_length = (int(v) for v in dino_tokens.shape[:2])
        f, h, w = (int(value) for value in grid_size)
        if tuple(dino_tokens.shape) != (batch_size, f * h * w, self.state_dim):
            raise ValueError(
                "DINO-only state/grid mismatch: "
                f"tokens={tuple(dino_tokens.shape)}, grid={(f, h, w)}."
            )
        if not self.video_expert.seperated_timestep:
            raise ValueError("DINO-only requires VideoDiT separated timestep support.")
        if timestep.ndim == 0:
            timestep = timestep.unsqueeze(0)
        if int(timestep.shape[0]) == 1 and batch_size > 1:
            if self.training:
                raise ValueError(
                    "DINO-only training timestep must contain one value per sample."
                )
            timestep = timestep.expand(batch_size)
        if tuple(timestep.shape) != (batch_size,):
            raise ValueError(
                f"DINO-only timestep must be [B], got {tuple(timestep.shape)}."
            )
        if (
            context.ndim != 3
            or context_mask.ndim != 2
            or int(context.shape[0]) != batch_size
            or tuple(context_mask.shape) != tuple(context.shape[:2])
        ):
            raise ValueError("DINO-only context/context_mask must be [B,L,D]/[B,L].")

        tokens_per_frame = h * w
        token_timesteps = (
            timestep.view(batch_size, 1).expand(batch_size, sequence_length).clone()
        )
        token_timesteps[:, :tokens_per_frame] = 0
        token_t_emb = sinusoidal_embedding_1d(
            self.video_expert.freq_dim, token_timesteps.reshape(-1)
        )
        t = self.video_expert.time_embedding(token_t_emb).reshape(
            batch_size, sequence_length, self.video_expert.hidden_dim
        )
        t_mod = self.video_expert.time_projection(t).unflatten(
            2, (6, self.video_expert.hidden_dim)
        )

        tokens = self.shared_adapter.encode_state(dino_tokens)
        if self.multiview is not None:
            tokens = self.multiview.apply_view_tag(tokens, f, h, w)
        if tuple(dino_freqs.shape[:1]) != (sequence_length,):
            raise ValueError(
                "DINO-only RoPE length does not match the state canvas: "
                f"{tuple(dino_freqs.shape)} vs {sequence_length}."
            )
        embedded_context = self.video_expert.text_embedding(context)
        expanded_context_mask = context_mask.unsqueeze(1).expand(
            -1, sequence_length, -1
        )
        pre = {
            "tokens": tokens,
            "freqs": dino_freqs,
            "t": t,
            "t_mod": t_mod,
            "context": embedded_context,
            "context_mask": expanded_context_mask,
            "meta": {
                "grid_size": (f, h, w),
                "tokens_per_frame": tokens_per_frame,
                "batch_size": batch_size,
            },
        }
        pre["video_attention_mask"] = self.video_expert.build_video_to_video_mask(
            video_seq_len=sequence_length,
            video_tokens_per_frame=tokens_per_frame,
            device=tokens.device,
        )
        return pre

    def _feature_vae_teacher_meta(
        self,
        video_meta: dict[str, Any],
        *,
        num_frames: int | None = None,
    ) -> dict[str, Any]:
        """Select the native teacher grid used before spatial feature compression."""
        projection = self.state_projection
        native_projection = isinstance(
            projection, (FeatureVAE, FrozenSemanticVAEEncoder, FrozenPCAProjection)
        )
        if self.raw_state_normalization is None and (
            not native_projection or not self.feature_vae_native_grid
        ):
            meta = dict(video_meta)
            if num_frames is not None:
                _, h, w = (int(value) for value in meta["grid_size"])
                meta["grid_size"] = (int(num_frames), h, w)
            return meta
        target_frames = (
            int(num_frames)
            if num_frames is not None
            else int(video_meta["grid_size"][0])
        )
        meta = dict(video_meta)
        if self.state_profile_name is not None:
            profile = get_single_space_profile(self.state_profile_name)
            meta["grid_size"] = profile.native_canvas_grid(target_frames)
        else:
            native_grid_size = getattr(
                self.state_teacher, "native_canvas_grid_size", None
            )
            if not callable(native_grid_size):
                raise TypeError(
                    "Native-grid feature compression requires "
                    "state_teacher.native_canvas_grid_size()."
                )
            meta["grid_size"] = tuple(
                int(value) for value in native_grid_size(target_frames)
            )
        return meta

    def _encode_feature_vae_state(
        self,
        projection: FeatureVAE,
        tokens: torch.Tensor,
        *,
        grid_size: tuple[int, int, int],
        posterior_generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Read the configured posterior without shifting matched flow RNG."""
        if not self.feature_vae_sample_posterior:
            return projection.encode(
                tokens,
                grid_size=grid_size,
                sample_posterior=False,
            )
        if posterior_generator is not None:
            return projection.encode(
                tokens,
                grid_size=grid_size,
                sample_posterior=True,
                posterior_generator=posterior_generator,
            )
        rng_devices = [tokens.device] if tokens.is_cuda else []
        with torch.random.fork_rng(devices=rng_devices):
            return projection.encode(
                tokens,
                grid_size=grid_size,
                sample_posterior=True,
            )

    def _state_target(
        self, sample: dict, video_meta: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor, int, dict[str, Any] | None]:
        f, h, w = (int(v) for v in video_meta["grid_size"])
        if f <= 1:
            raise ValueError("Future DINO state requires at least two latent frames.")
        tokens_per_frame = h * w
        teacher_meta = self._feature_vae_teacher_meta(video_meta)
        teacher_f, teacher_h, teacher_w = (
            int(value) for value in teacher_meta["grid_size"]
        )
        teacher_tokens_per_frame = teacher_h * teacher_w
        cached_state = sample.get(PROJECTED_STATE_KEY)
        if cached_state is not None:
            self._require_single_space_projected_cache_profile()
            if not isinstance(cached_state, torch.Tensor):
                raise TypeError(f"sample[{PROJECTED_STATE_KEY!r}] must be a tensor.")
            expected_cache = (
                int(video_meta["batch_size"]),
                f,
                h,
                w,
                self.state_dim,
            )
            if tuple(cached_state.shape) != expected_cache:
                raise ValueError(
                    "Projected single-space cache has the wrong shape: "
                    f"got={tuple(cached_state.shape)}, expected={expected_cache}."
                )
            target = cached_state.to(
                device=self.device,
                dtype=self.torch_dtype,
                non_blocking=True,
            ).reshape(
                int(video_meta["batch_size"]), f * tokens_per_frame, self.state_dim
            )
            freqs = self._grid_freqs((f, h, w), target.device)
            return target.contiguous(), freqs, tokens_per_frame, None
        # The VFM target itself never receives flow gradients. A feature-VAE is
        # still optimized by its own reconstruction/KL terms in the same step.
        with torch.no_grad():
            if self.state_profile_name is None:
                raw_target = self.state_teacher.encode(sample, teacher_meta)
            else:
                profile = get_single_space_profile(self.state_profile_name)
                raw_target = encode_profile_targets(
                    profile,
                    sample,
                    teacher=self._attached_state_teacher(),
                    vae=self.vae,
                    device=self.device,
                )
            raw_target = self._prepare_raw_teacher_state(
                raw_target,
                leading_shape=(
                    int(video_meta["batch_size"]),
                    teacher_f * teacher_tokens_per_frame,
                ),
                source="DINO teacher grid",
                dtype=(
                    torch.float32
                    if isinstance(self.state_projection, FrozenPCAProjection)
                    or self.raw_state_normalization is not None
                    else None
                ),
            )
        feature_vae_aux = None
        projection = self.state_projection
        if self.raw_state_normalization is not None:
            with torch.no_grad():
                target = self.raw_state_normalization(
                    raw_target, target_grid=(f, h, w)
                ).to(dtype=self.torch_dtype)
        elif isinstance(projection, FeatureVAE):
            latents, mean, logvar = self._encode_feature_vae_state(
                projection,
                raw_target.detach(),
                grid_size=(teacher_f, teacher_h, teacher_w),
            )
            target = projection.resample_tokens(
                latents,
                source_grid=(teacher_f, teacher_h, teacher_w),
                target_grid=(f, h, w),
            ).detach()
            feature_vae_aux = {
                "raw_target": raw_target.detach(),
                "latents": latents,
                "mean": mean,
                "logvar": logvar,
                "grid_size": (teacher_f, teacher_h, teacher_w),
                "tokens_per_frame": teacher_tokens_per_frame,
            }
        elif isinstance(projection, FrozenSemanticVAEEncoder):
            with torch.no_grad():
                latents = projection.encode(
                    raw_target.detach(),
                    grid_size=(teacher_f, teacher_h, teacher_w),
                )
                target = projection.resample_tokens(
                    latents,
                    source_grid=(teacher_f, teacher_h, teacher_w),
                    target_grid=(f, h, w),
                ).to(dtype=self.torch_dtype)
        elif isinstance(projection, FrozenPCAProjection):
            with torch.no_grad():
                if self.state_profile_name is None:
                    target = projection(raw_target.detach().float()).to(dtype=self.torch_dtype)
                else:
                    profile = get_single_space_profile(self.state_profile_name)
                    target = project_pca_to_policy_canvas(
                        projection,
                        raw_target.detach(),
                        profile=profile,
                        target_grid=(f, h, w),
                    ).to(dtype=self.torch_dtype)
        elif (
            isinstance(projection, LearnedLinearProjection)
            and not self.state_teacher_trainable
        ):
            # The future state is a stop-gradient target. The clean current state
            # keeps projection gradients so the jointly trained linear bottleneck
            # is optimized through the world/action computation paths without
            # learning to reduce loss by moving its own future target.
            current_raw = raw_target[:, :teacher_tokens_per_frame]
            future_raw = raw_target[:, teacher_tokens_per_frame:]
            current = projection(current_raw)
            with torch.no_grad():
                future = projection(future_raw)
            target = torch.cat([current, future], dim=1).to(dtype=self.torch_dtype)
        else:
            with torch.no_grad():
                target = self._prepare_teacher_state(
                    raw_target,
                    leading_shape=(
                        int(video_meta["batch_size"]),
                        f * tokens_per_frame,
                    ),
                    source="DINO teacher grid",
                )
        expected = (
            int(video_meta["batch_size"]),
            f * tokens_per_frame,
            self.state_dim,
        )
        if tuple(target.shape) != expected:
            raise ValueError(
                "DINO teacher grid does not match the Video Expert grid: "
                f"got={tuple(target.shape)}, expected={expected}."
            )
        target = target.contiguous()
        freqs = self._grid_freqs((f, h, w), target.device)
        return target, freqs, tokens_per_frame, feature_vae_aux

    def _materialize_feature_vae_reconstruction(
        self, feature_vae_aux: dict[str, Any] | None
    ) -> None:
        """Sample the reconstruction latent after all matched flow RNG draws."""
        if feature_vae_aux is None:
            return
        if (
            self.feature_vae_reconstruction_weight == 0.0
            and self.feature_vae_beta == 0.0
        ):
            return
        projection = self.state_projection
        mean = feature_vae_aux.get("mean")
        logvar = feature_vae_aux.get("logvar")
        grid_size = feature_vae_aux.get("grid_size")
        if (
            not isinstance(projection, FeatureVAE)
            or not isinstance(mean, torch.Tensor)
            or not isinstance(logvar, torch.Tensor)
            or not isinstance(grid_size, tuple)
        ):
            raise TypeError("Feature-VAE deferred reconstruction state is incomplete.")
        posterior_std = torch.exp(0.5 * logvar.float()).to(dtype=mean.dtype)
        rng_devices = [mean.device] if mean.is_cuda else []
        # The beta-VAE sample is auxiliary. Forking restores the caller RNG state,
        # so enabling reconstruction cannot shift this or the next step's matched
        # world/action timestep and noise draws.
        with torch.random.fork_rng(devices=rng_devices):
            latents = mean + posterior_std * torch.randn_like(mean)
        feature_vae_aux["output"] = FeatureVAEOutput(
            latents=latents,
            mean=mean,
            logvar=logvar,
            reconstruction=projection.decode(latents, grid_size=grid_size),
        )

    def _project_feature_vae_current(
        self,
        current_raw: torch.Tensor,
        video_meta: dict[str, Any],
        *,
        posterior_generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Project one raw teacher frame onto the WAM state-token grid."""
        projection = self.current_state_projection or self.state_projection
        if not isinstance(projection, FeatureVAE):
            raise TypeError("Feature-VAE current projection requires a FeatureVAE.")
        _, h, w = (int(value) for value in video_meta["grid_size"])
        current_meta = self._feature_vae_teacher_meta(video_meta, num_frames=1)
        _, teacher_h, teacher_w = (int(value) for value in current_meta["grid_size"])
        expected = (
            int(video_meta["batch_size"]),
            teacher_h * teacher_w,
            int(projection.input_dim),
        )
        if tuple(current_raw.shape) != expected:
            raise ValueError(
                "Raw current teacher grid has the wrong shape: "
                f"got={tuple(current_raw.shape)}, expected={expected}."
            )
        current, _, _ = self._encode_feature_vae_state(
            projection,
            current_raw,
            grid_size=(1, teacher_h, teacher_w),
            posterior_generator=posterior_generator,
        )
        return projection.resample_tokens(
            current,
            source_grid=(1, teacher_h, teacher_w),
            target_grid=(1, h, w),
        ).contiguous()

    def _action_current_state(
        self,
        sample: dict,
        video_meta: dict[str, Any],
        *,
        frozen_target: torch.Tensor,
        raw_frozen_target: torch.Tensor | None,
        tokens_per_frame: int,
    ) -> torch.Tensor:
        """Return current state, preserving VFM/codec gradients when enabled."""
        projection = self.state_projection
        if isinstance(projection, FrozenSemanticVAEEncoder):
            return frozen_target[:, :tokens_per_frame].contiguous()
        if isinstance(projection, FeatureVAE):
            if (
                self.feature_vae_encoder_only
                and not self.feature_vae_current_ft
                and not self.state_teacher_trainable
            ):
                # The frozen encoder already produced this exact current state as
                # part of the full target canvas. Re-encoding [B,1] would be
                # redundant for posterior means and, for sampled posteriors,
                # changes the RNG flattening order relative to [B,F].
                return frozen_target[:, :tokens_per_frame].contiguous()
            current_meta = self._feature_vae_teacher_meta(video_meta, num_frames=1)
            _, teacher_h, teacher_w = (
                int(value) for value in current_meta["grid_size"]
            )
            teacher_tokens_per_frame = teacher_h * teacher_w
            if self.state_teacher_trainable:
                encode_trainable = getattr(self.state_teacher, "encode_trainable", None)
                if not callable(encode_trainable):
                    raise TypeError(
                        "A trainable state teacher must implement encode_trainable()."
                    )
                current_raw = encode_trainable(sample, current_meta)
                current_raw = self._prepare_raw_teacher_state(
                    current_raw,
                    leading_shape=(
                        int(video_meta["batch_size"]),
                        teacher_tokens_per_frame,
                    ),
                    source="Trainable current DINO grid",
                )
            else:
                if raw_frozen_target is None:
                    raise RuntimeError(
                        "Frozen-DINO feature-VAE action conditioning requires the "
                        "uncompressed current target."
                    )
                current_raw = raw_frozen_target[:, :teacher_tokens_per_frame]
            return self._project_feature_vae_current(current_raw, video_meta)

        if not self.state_teacher_trainable:
            return frozen_target[:, :tokens_per_frame]

        encode_trainable = getattr(self.state_teacher, "encode_trainable", None)
        if not callable(encode_trainable):
            raise TypeError(
                "A trainable state teacher must implement encode_trainable()."
            )
        _, h, w = (int(value) for value in video_meta["grid_size"])
        current_meta = dict(video_meta)
        current_meta["grid_size"] = (1, h, w)
        current_raw = encode_trainable(sample, current_meta)
        current = self._prepare_teacher_state(
            current_raw,
            leading_shape=(int(video_meta["batch_size"]), tokens_per_frame),
            source="Trainable current DINO grid",
        )
        expected = (
            int(video_meta["batch_size"]),
            tokens_per_frame,
            self.state_dim,
        )
        if tuple(current.shape) != expected:
            raise ValueError(
                "Trainable current DINO grid does not match the state canvas: "
                f"got={tuple(current.shape)}, expected={expected}."
            )
        return current.contiguous()

    def _prepare_teacher_state(
        self,
        tokens: torch.Tensor,
        *,
        leading_shape: tuple[int, int],
        source: str,
    ) -> torch.Tensor:
        projection = self.state_projection
        if isinstance(projection, (FeatureVAE, FrozenSemanticVAEEncoder)):
            raise TypeError(
                "Spatial feature compression requires an explicit grid and cannot "
                "use the generic teacher-state projection path."
            )
        target_dtype = (
            torch.float32
            if isinstance(projection, FrozenPCAProjection)
            else self.torch_dtype
        )
        tokens = self._prepare_raw_teacher_state(
            tokens,
            leading_shape=leading_shape,
            source=source,
            dtype=target_dtype,
        )
        if projection is not None:
            tokens = projection(tokens).to(dtype=self.torch_dtype)
        return tokens.contiguous()

    def _prepare_raw_teacher_state(
        self,
        tokens: torch.Tensor,
        *,
        leading_shape: tuple[int, int],
        source: str,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Validate an uncompressed VFM canvas and place it on the model device."""
        tokens = tokens.to(
            device=self.device,
            dtype=self.torch_dtype if dtype is None else dtype,
            non_blocking=True,
        )
        raw_expected = (*leading_shape, self.raw_state_dim)
        if tuple(tokens.shape) != raw_expected:
            raise ValueError(
                f"{source} has the wrong raw shape: got={tuple(tokens.shape)}, "
                f"expected={raw_expected}."
            )
        return tokens.contiguous()

    def _video_pre(
        self,
        *,
        latents: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
    ) -> dict[str, Any]:
        pre = self.video_expert.pre_dit(
            x=latents,
            timestep=timestep,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=True,
            multiview=self.multiview,
        )
        pre["video_attention_mask"] = self.video_expert.build_video_to_video_mask(
            video_seq_len=int(pre["tokens"].shape[1]),
            video_tokens_per_frame=int(pre["meta"]["tokens_per_frame"]),
            device=pre["tokens"].device,
        )
        return pre

    def _shared_video_pre(
        self,
        *,
        latents: torch.Tensor,
        dino_tokens: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        dino_future_visible: bool = True,
    ) -> dict[str, Any]:
        video_pre = self._video_pre(
            latents=latents,
            timestep=timestep,
            context=context,
            context_mask=context_mask,
        )
        return self.shared_adapter.inject(
            video_pre,
            dino_tokens,
            active_token_count=(
                None
                if dino_future_visible
                else int(video_pre["meta"]["tokens_per_frame"])
            ),
        )

    def _dual_state_pre(
        self,
        *,
        latents: torch.Tensor,
        dino_tokens: torch.Tensor,
        timestep: torch.Tensor,
        dino_freqs: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        video_pre = self._video_pre(
            latents=latents,
            timestep=timestep,
            context=context,
            context_mask=context_mask,
        )
        dino_pre = self.vfm_expert.pre_dit(
            state_tokens=dino_tokens,
            timestep=timestep,
            freqs=dino_freqs,
            clean_prefix_tokens=int(video_pre["meta"]["tokens_per_frame"]),
        )
        return video_pre, dino_pre

    @staticmethod
    def _payloads(
        video_pre: dict[str, Any],
        action_pre: dict[str, Any] | None = None,
        dino_pre: dict[str, Any] | None = None,
    ) -> tuple[dict, dict, dict, dict]:
        embeds = {"video": video_pre["tokens"]}
        freqs = {"video": video_pre["freqs"]}
        contexts: dict[str, dict[str, torch.Tensor] | None] = {
            "video": {
                "context": video_pre["context"],
                "mask": video_pre["context_mask"],
            }
        }
        t_mods = {"video": video_pre["t_mod"]}
        if action_pre is not None:
            embeds["action"] = action_pre["tokens"]
            freqs["action"] = action_pre["freqs"]
            contexts["action"] = {
                "context": action_pre["context"],
                "mask": action_pre["context_mask"],
            }
            t_mods["action"] = action_pre["t_mod"]
        if dino_pre is not None:
            embeds[_VFM_EXPERT_NAME] = dino_pre["tokens"]
            freqs[_VFM_EXPERT_NAME] = dino_pre["freqs"]
            contexts[_VFM_EXPERT_NAME] = None
            t_mods[_VFM_EXPERT_NAME] = dino_pre["t_mod"]
        return embeds, freqs, contexts, t_mods

    @staticmethod
    def _video_action_mask(
        video_pre: dict[str, Any],
        action_pre: dict[str, Any],
        *,
        action_reads_future: bool,
    ) -> torch.Tensor:
        sv = int(video_pre["tokens"].shape[1])
        sa = int(action_pre["tokens"].shape[1])
        tokens_per_frame = int(video_pre["meta"]["tokens_per_frame"])
        mask = torch.zeros(
            (sv + sa, sv + sa), dtype=torch.bool, device=video_pre["tokens"].device
        )
        mask[:sv, :sv] = video_pre["video_attention_mask"]
        mask[sv:, sv:] = True
        mask[sv:, : (sv if action_reads_future else tokens_per_frame)] = True
        return mask

    @staticmethod
    def _dual_world_mask(
        video_pre: dict[str, Any], dino_pre: dict[str, Any]
    ) -> torch.Tensor:
        """Matched first-frame-causal graph for the VAE and DINO canvases."""
        sv = int(video_pre["tokens"].shape[1])
        sz = int(dino_pre["tokens"].shape[1])
        current = int(video_pre["meta"]["tokens_per_frame"])
        if sz != sv:
            raise ValueError(
                "Dual VAE/DINO canvases must have identical token grids: "
                f"video={sv}, dino={sz}."
            )
        mask = torch.zeros(
            (sv + sz, sv + sz), dtype=torch.bool, device=video_pre["tokens"].device
        )
        mask[:sv, :sv] = video_pre["video_attention_mask"]
        mask[sv:, sv:] = video_pre["video_attention_mask"]
        mask[:current, sv : sv + current] = True
        mask[current:sv, sv:] = True
        mask[sv : sv + current, :current] = True
        mask[sv + current :, :sv] = True
        return mask

    @classmethod
    def _dual_action_mask(
        cls,
        video_pre: dict[str, Any],
        action_pre: dict[str, Any],
        dino_pre: dict[str, Any],
        *,
        action_reads_future: bool,
    ) -> torch.Tensor:
        """Full mask in MoT registration order: [video | action | vfm_state]."""
        sv = int(video_pre["tokens"].shape[1])
        sa = int(action_pre["tokens"].shape[1])
        sz = int(dino_pre["tokens"].shape[1])
        current = int(video_pre["meta"]["tokens_per_frame"])
        mask = torch.zeros(
            (sv + sa + sz, sv + sa + sz),
            dtype=torch.bool,
            device=video_pre["tokens"].device,
        )
        action_start = sv
        dino_start = sv + sa
        world_mask = cls._dual_world_mask(video_pre, dino_pre)
        world_indices = torch.cat(
            [
                torch.arange(sv, device=mask.device),
                torch.arange(dino_start, dino_start + sz, device=mask.device),
            ]
        )
        mask[world_indices[:, None], world_indices[None, :]] = world_mask
        mask[action_start:dino_start, action_start:dino_start] = True
        mask[
            action_start:dino_start,
            : (sv if action_reads_future else current),
        ] = True
        if action_reads_future:
            mask[action_start:dino_start, dino_start:] = True
        else:
            mask[
                action_start:dino_start,
                dino_start : dino_start + current,
            ] = True
        return mask

    @torch.no_grad()
    def _build_mot_attention_mask(
        self,
        video_seq_len: int,
        action_seq_len: int,
        video_tokens_per_frame: int,
        device: torch.device,
        vfm_seq_len: int = 0,
    ) -> torch.Tensor:
        """Route inherited VR4WAM inference through the selected protocol."""
        if vfm_seq_len != 0:
            raise ValueError("Future-state inference builds its VFM mask explicitly.")
        builder = (
            VR4WAM._build_mot_attention_mask
            if self.state_protocol == "fastwam"
            else VR4WAMPredictivePrefill._build_mot_attention_mask
        )
        return builder(
            self,
            video_seq_len=video_seq_len,
            action_seq_len=action_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            device=device,
            vfm_seq_len=0,
        )

    def _vfm_loss_per_sample(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        image_is_pad: torch.Tensor | None,
        tokens_per_frame: int,
    ) -> torch.Tensor:
        token_loss = F.mse_loss(pred.float(), target.float(), reduction="none").mean(
            dim=2
        )
        batch_size = int(token_loss.shape[0])
        if int(token_loss.shape[1]) % int(tokens_per_frame) != 0:
            raise ValueError(
                "DINO state token count is not divisible by tokens_per_frame."
            )
        frame_loss = token_loss.view(batch_size, -1, tokens_per_frame).mean(dim=2)
        if image_is_pad is None:
            return frame_loss.mean(dim=1)
        temporal_factor = int(self.vae.temporal_downsample_factor)
        tail = image_is_pad[:, 1:]
        if int(tail.shape[1]) % temporal_factor != 0:
            raise ValueError("Cannot align DINO state loss with image padding.")
        latent_is_pad = tail.view(batch_size, -1, temporal_factor).all(dim=2)
        if latent_is_pad.shape[1] != frame_loss.shape[1]:
            raise ValueError(
                "DINO state loss mask mismatch: "
                f"mask={latent_is_pad.shape[1]}, frames={frame_loss.shape[1]}."
            )
        valid = (~latent_is_pad).to(device=frame_loss.device, dtype=frame_loss.dtype)
        return (frame_loss * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)

    def _feature_vae_loss_values(
        self,
        feature_vae_aux: dict[str, Any] | None,
        *,
        image_is_pad: torch.Tensor | None,
        tokens_per_frame: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute padding-aware reconstruction and KL means over all states."""
        if feature_vae_aux is None:
            zero = next(self.parameters()).new_zeros((), dtype=torch.float32)
            return zero, zero
        output = feature_vae_aux.get("output")
        target = feature_vae_aux.get("raw_target")
        if (
            output is None
            and self.feature_vae_reconstruction_weight == 0.0
            and self.feature_vae_beta == 0.0
        ):
            zero = next(self.parameters()).new_zeros((), dtype=torch.float32)
            return zero, zero
        if not isinstance(output, FeatureVAEOutput) or not isinstance(
            target, torch.Tensor
        ):
            raise TypeError("Feature-VAE auxiliary state is incomplete.")
        reconstruction, kl = FeatureVAE.token_losses(output, target)
        batch_size, token_count = (int(value) for value in reconstruction.shape)
        codec_tokens_per_frame = int(
            feature_vae_aux.get("tokens_per_frame", tokens_per_frame)
        )
        if token_count % codec_tokens_per_frame != 0:
            raise ValueError(
                "Feature-VAE token count is not divisible by tokens_per_frame."
            )
        frame_count = token_count // codec_tokens_per_frame
        reconstruction = reconstruction.view(
            batch_size, frame_count, codec_tokens_per_frame
        ).mean(dim=2)
        kl = kl.view(batch_size, frame_count, codec_tokens_per_frame).mean(dim=2)
        if image_is_pad is None:
            return reconstruction.mean(), kl.mean()
        temporal_factor = int(self.vae.temporal_downsample_factor)
        tail = image_is_pad[:, 1:]
        if int(tail.shape[1]) % temporal_factor != 0:
            raise ValueError("Cannot align feature-VAE loss with image padding.")
        future_is_pad = tail.view(batch_size, -1, temporal_factor).all(dim=2)
        if int(future_is_pad.shape[1]) != frame_count - 1:
            raise ValueError(
                "Feature-VAE padding mask does not match the state grid: "
                f"future_mask={future_is_pad.shape[1]}, frames={frame_count}."
            )
        current_is_pad = torch.zeros(
            batch_size,
            1,
            device=future_is_pad.device,
            dtype=torch.bool,
        )
        valid = (~torch.cat([current_is_pad, future_is_pad], dim=1)).to(
            device=reconstruction.device, dtype=reconstruction.dtype
        )
        denominator = valid.sum().clamp(min=1.0)
        return (
            (reconstruction * valid).sum() / denominator,
            (kl * valid).sum() / denominator,
        )

    @staticmethod
    @torch.no_grad()
    def _feature_vae_health_metrics(
        feature_vae_aux: dict[str, Any] | None,
    ) -> dict[str, float]:
        """Report reconstruction quality and latent-collapse diagnostics."""
        if feature_vae_aux is None:
            return {}
        output = feature_vae_aux.get("output")
        metrics: dict[str, float] = {}
        if output is None:
            mean = feature_vae_aux.get("mean")
            logvar = feature_vae_aux.get("logvar")
            if not isinstance(mean, torch.Tensor) or not isinstance(
                logvar, torch.Tensor
            ):
                raise TypeError("Feature-VAE latent diagnostics are incomplete.")
            mean = mean.float()
            logvar = logvar.float()
        elif isinstance(output, FeatureVAEOutput):
            target = feature_vae_aux.get("raw_target")
            if not isinstance(target, torch.Tensor):
                raise TypeError("Feature-VAE reconstruction target is incomplete.")
            reconstruction_cosine = F.cosine_similarity(
                output.reconstruction.float(), target.float(), dim=-1, eps=1e-8
            ).mean()
            metrics["feature_vae_reconstruction_cosine"] = float(reconstruction_cosine)
            mean = output.mean.float()
            logvar = output.logvar.float()
        else:
            raise TypeError("Feature-VAE auxiliary output has an invalid type.")
        centered = mean.reshape(-1, mean.shape[-1])
        centered = centered - centered.mean(dim=0, keepdim=True)
        variance = centered.square().mean(dim=0)
        variance_sum = variance.sum()
        effective_dims = variance_sum.square() / variance.square().sum().clamp_min(
            1e-12
        )
        posterior_std = torch.exp(0.5 * logvar).mean()
        metrics.update(
            {
                "feature_vae_latent_mean_abs": float(mean.abs().mean()),
                "feature_vae_latent_std": float(mean.std(unbiased=False)),
                "feature_vae_posterior_std": float(posterior_std),
                "feature_vae_effective_dims": float(effective_dims),
            }
        )
        return metrics

    def _compute_world_losses(
        self,
        *,
        world_tokens: dict[str, torch.Tensor],
        video_pre: dict[str, Any],
        dino_pre: dict[str, Any] | None,
        target_video: torch.Tensor,
        target_dino: torch.Tensor,
        timestep_state: torch.Tensor,
        image_is_pad: torch.Tensor | None,
        dino_image_is_pad: torch.Tensor | None,
        tokens_per_frame: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pred_video = self.video_expert.post_dit(world_tokens["video"], video_pre)
        video_per_sample = self._compute_video_loss_per_sample(
            pred_video=pred_video[:, :, 1:],
            target_video=target_video[:, :, 1:],
            image_is_pad=image_is_pad,
            include_initial_video_step=False,
        )
        state_weight = self.train_video_scheduler.training_weight(timestep_state).to(
            device=video_per_sample.device, dtype=video_per_sample.dtype
        )
        loss_video = (video_per_sample * state_weight).mean()
        if not self.enable_dino_state_loss:
            return loss_video, loss_video.new_zeros(())
        if self.state_topology == "shared":
            pred_dino = self.shared_adapter.predict_velocity(
                world_tokens["video"], video_pre
            )
        else:
            if dino_pre is None:
                raise RuntimeError("Dual topology requires a DINO expert pre-state.")
            pred_dino = self.vfm_expert.post_dit(
                world_tokens[_VFM_EXPERT_NAME], dino_pre
            )[:, tokens_per_frame:]
        dino_per_sample = self._vfm_loss_per_sample(
            pred_dino, target_dino, dino_image_is_pad, tokens_per_frame
        )
        return loss_video, (dino_per_sample * state_weight).mean()

    def _action_loss_value(
        self,
        pred_action: torch.Tensor,
        target_action: torch.Tensor,
        timestep_action: torch.Tensor,
        action_is_pad: torch.Tensor | None,
    ) -> torch.Tensor:
        per_sample = self._action_loss(pred_action, target_action, action_is_pad)
        weight = self.train_action_scheduler.training_weight(timestep_action).to(
            device=per_sample.device, dtype=per_sample.dtype
        )
        return (per_sample * weight).mean()

    @staticmethod
    def _batch_roll_future_state(
        clean_state: torch.Tensor,
        *,
        tokens_per_frame: int,
        image_is_pad: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Keep each clean current state and rotate future states across samples."""
        batch_size = int(clean_state.shape[0])
        if batch_size < 2:
            raise ValueError(
                "batch_roll future targets require a local training batch of at least 2."
            )
        if not 0 < int(tokens_per_frame) < int(clean_state.shape[1]):
            raise ValueError(
                "batch_roll future targets require distinct current and future tokens."
            )
        result = clean_state.clone()
        result[:, tokens_per_frame:] = clean_state[:, tokens_per_frame:].roll(
            shifts=1, dims=0
        )
        if image_is_pad is None:
            return result, None
        if image_is_pad.ndim != 2 or int(image_is_pad.shape[0]) != batch_size:
            raise ValueError(
                "batch_roll image padding must be [B,T], got "
                f"{tuple(image_is_pad.shape)}."
            )
        rolled_padding = image_is_pad.clone()
        rolled_padding[:, 1:] = image_is_pad[:, 1:].roll(shifts=1, dims=0)
        return result, rolled_padding

    def _action_condition_dino_canvas(
        self,
        clean_dino: torch.Tensor,
        *,
        tokens_per_frame: int,
        clean_current_dino: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Build the DINO contribution visible to ActionCondPass."""
        # Draw full noise for every variant so matched action-noise streams remain paired.
        condition = torch.randn_like(clean_dino)
        current = (
            clean_dino[:, :tokens_per_frame]
            if clean_current_dino is None
            else clean_current_dino
        )
        expected = (
            int(clean_dino.shape[0]),
            int(tokens_per_frame),
            int(clean_dino.shape[-1]),
        )
        if tuple(current.shape) != expected:
            raise ValueError(
                "Current DINO condition has the wrong shape: "
                f"got={tuple(current.shape)}, expected={expected}."
            )
        condition[:, :tokens_per_frame] = current
        if self.action_condition_dino_mode == "current":
            condition[:, tokens_per_frame:] = 0
        elif self.action_condition_dino_mode == "off":
            condition.zero_()
        return condition

    def _training_dino_only_state(self, sample: dict, *, tiled: bool) -> dict[str, Any]:
        inputs = self._build_dino_only_inputs(sample, tiled=tiled)
        video_meta = inputs["video_meta"]
        clean_dino, dino_freqs, tokens_per_frame, feature_vae_aux = self._state_target(
            sample, video_meta
        )
        clean_current_dino = self._action_current_state(
            sample,
            video_meta,
            frozen_target=clean_dino,
            raw_frozen_target=(
                None if feature_vae_aux is None else feature_vae_aux["raw_target"]
            ),
            tokens_per_frame=tokens_per_frame,
        )
        batch_size = int(video_meta["batch_size"])
        timestep_state = self.train_video_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=clean_dino.dtype,
        )
        modeled_dino = clean_dino
        dino_image_is_pad = inputs["image_is_pad"]
        if self.dino_future_target_mode == "batch_roll":
            if batch_size > 1:
                modeled_dino, dino_image_is_pad = self._batch_roll_future_state(
                    clean_dino,
                    tokens_per_frame=tokens_per_frame,
                    image_is_pad=inputs["image_is_pad"],
                )
            elif self.training:
                raise ValueError(
                    "batch_roll future targets require a local training batch of "
                    "at least 2."
                )

        # The clean current token may carry compressor/action gradients, but the
        # future state remains a fixed flow target. Slicing a concatenation of
        # trainable current and detached future tokens still reports
        # ``requires_grad=True``; detach the future slice explicitly.
        modeled_future_dino = modeled_dino[:, tokens_per_frame:].detach()
        noise_dino = torch.randn_like(modeled_dino)
        noisy_future_dino = self.train_video_scheduler.add_noise(
            modeled_future_dino,
            noise_dino[:, tokens_per_frame:],
            timestep_state,
        )
        if self.feature_vae_current_ft:
            # The online current encoder is optimized only through ActionCondPass.
            # StatePass consumes the same values but cannot update the encoder.
            world_current_dino = clean_current_dino.detach()
        elif self.feature_vae_gradient_route == "action_flow_current":
            world_current_dino = clean_current_dino
        elif self.feature_vae_gradient_route == "action_flow_codec":
            if feature_vae_aux is None:
                raise RuntimeError(
                    "action_flow_codec requires Feature-VAE auxiliary state."
                )
            raw_tokens_per_frame = int(feature_vae_aux["tokens_per_frame"])
            world_current_dino = self._project_feature_vae_current(
                feature_vae_aux["raw_target"][:, :raw_tokens_per_frame],
                video_meta,
            )
        else:
            world_current_dino = modeled_dino[:, :tokens_per_frame]
        noisy_dino = torch.cat(
            [world_current_dino, noisy_future_dino], dim=1
        ).contiguous()
        target_dino = self.train_video_scheduler.training_target(
            modeled_future_dino,
            noise_dino[:, tokens_per_frame:],
            timestep_state,
        )

        # Keep action-noise draws paired with VAE+DINO under a shared training seed.
        # These tensors carry no data and never enter either expert.
        _discarded_video_noise = torch.randn(
            inputs["latent_shape"],
            device=self.device,
            dtype=self.torch_dtype,
        )
        del _discarded_video_noise

        action = inputs["action"]
        timestep_action = self.train_action_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=action.dtype,
        )
        noise_action = torch.randn_like(action)
        noisy_action = self.train_action_scheduler.add_noise(
            action, noise_action, timestep_action
        )
        target_action = self.train_action_scheduler.training_target(
            action, noise_action, timestep_action
        )
        condition_dino = self._action_condition_dino_canvas(
            clean_dino,
            tokens_per_frame=tokens_per_frame,
            clean_current_dino=clean_current_dino,
        )
        _discarded_condition_video = torch.randn(
            inputs["latent_shape"],
            device=self.device,
            dtype=self.torch_dtype,
        )
        del _discarded_condition_video
        # Reconstruction sampling is auxiliary. Keep it after all state/action
        # timestep and noise draws; the helper also restores the global RNG state.
        self._materialize_feature_vae_reconstruction(feature_vae_aux)
        return {
            "inputs": inputs,
            "batch_size": batch_size,
            "context": inputs["context"],
            "context_mask": inputs["context_mask"],
            "noisy_dino": noisy_dino,
            "clean_current_dino": clean_current_dino,
            "target_dino": target_dino,
            "dino_image_is_pad": dino_image_is_pad,
            "dino_freqs": dino_freqs,
            "grid_size": tuple(video_meta["grid_size"]),
            "tokens_per_frame": tokens_per_frame,
            "timestep_state": timestep_state,
            "noisy_action": noisy_action,
            "target_action": target_action,
            "timestep_action": timestep_action,
            "condition_dino": condition_dino,
            "feature_vae_aux": feature_vae_aux,
        }

    def _training_state(self, sample: dict, *, tiled: bool) -> dict[str, Any]:
        if self.state_space == "dino":
            return self._training_dino_only_state(sample, tiled=tiled)
        inputs = self.build_inputs(sample, tiled=tiled)
        input_latents = inputs["input_latents"]
        first_frame = inputs["first_frame_latents"]
        if first_frame is None:
            raise ValueError("FutureStateWAM requires clean first-frame conditioning.")
        batch_size = int(input_latents.shape[0])
        video_meta = self._grid_meta(input_latents)
        clean_dino, dino_freqs, tokens_per_frame, feature_vae_aux = self._state_target(
            sample, video_meta
        )
        if feature_vae_aux is not None:
            raise ValueError(
                "Feature-VAE projection is currently defined only for the strict "
                "DINO-only path."
            )
        modeled_dino = clean_dino
        dino_image_is_pad = inputs["image_is_pad"]
        if self.dino_future_target_mode == "batch_roll":
            modeled_dino, dino_image_is_pad = self._batch_roll_future_state(
                clean_dino,
                tokens_per_frame=tokens_per_frame,
                image_is_pad=inputs["image_is_pad"],
            )

        timestep_state = self.train_video_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=input_latents.dtype,
        )
        noise_dino = torch.randn_like(modeled_dino)
        noisy_dino = modeled_dino.clone()
        noisy_dino[:, tokens_per_frame:] = self.train_video_scheduler.add_noise(
            modeled_dino[:, tokens_per_frame:],
            noise_dino[:, tokens_per_frame:],
            timestep_state,
        )
        target_dino = self.train_video_scheduler.training_target(
            modeled_dino[:, tokens_per_frame:],
            noise_dino[:, tokens_per_frame:],
            timestep_state,
        )

        noise_video = torch.randn_like(input_latents)
        noisy_video = self.train_video_scheduler.add_noise(
            input_latents, noise_video, timestep_state
        )
        noisy_video[:, :, :1] = first_frame
        target_video = self.train_video_scheduler.training_target(
            input_latents, noise_video, timestep_state
        )

        action = inputs["action"]
        timestep_action = self.train_action_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=action.dtype,
        )
        noise_action = torch.randn_like(action)
        noisy_action = self.train_action_scheduler.add_noise(
            action, noise_action, timestep_action
        )
        target_action = self.train_action_scheduler.training_target(
            action, noise_action, timestep_action
        )

        # Draw these in every configuration so paired protocol/topology runs leave
        # the RNG at the same point. The 1F variant intentionally discards both tensors.
        condition_dino = self._action_condition_dino_canvas(
            clean_dino, tokens_per_frame=tokens_per_frame
        )
        condition_video = torch.randn_like(input_latents)
        condition_video[:, :, :1] = first_frame
        return {
            "inputs": inputs,
            "batch_size": batch_size,
            "context": inputs["context"],
            "context_mask": inputs["context_mask"],
            "noisy_video": noisy_video,
            "target_video": target_video,
            "noisy_dino": noisy_dino,
            "clean_current_dino": clean_dino[:, :tokens_per_frame],
            "target_dino": target_dino,
            "dino_image_is_pad": dino_image_is_pad,
            "dino_freqs": dino_freqs,
            "tokens_per_frame": tokens_per_frame,
            "timestep_state": timestep_state,
            "noisy_action": noisy_action,
            "target_action": target_action,
            "timestep_action": timestep_action,
            "condition_video": condition_video,
            "condition_dino": condition_dino,
        }

    def _dino_only_training_outputs(
        self, state: dict[str, Any]
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any], torch.Tensor, dict]:
        context = state["context"]
        context_mask = state["context_mask"]
        world_pre = self._dino_only_pre(
            dino_tokens=state["noisy_dino"],
            timestep=state["timestep_state"],
            dino_freqs=state["dino_freqs"],
            grid_size=state["grid_size"],
            context=context,
            context_mask=context_mask,
        )
        embeds, freqs, contexts, t_mods = self._payloads(world_pre)
        world_tokens = _run_dense_mot_subset(
            self.mot,
            expert_names=("video",),
            embeds_all=embeds,
            freqs_all=freqs,
            context_all=contexts,
            t_mod_all=t_mods,
            attention_mask=world_pre["video_attention_mask"],
        )

        action_pre = self.action_expert.pre_dit(
            action_tokens=state["noisy_action"],
            timestep=state["timestep_action"],
            context=context,
            context_mask=context_mask,
        )
        endpoint = self._action_condition_timestep(
            state["batch_size"],
            dtype=state["condition_dino"].dtype,
            device=self.device,
        )
        condition_pre = self._dino_only_pre(
            dino_tokens=state["condition_dino"],
            timestep=endpoint,
            dino_freqs=state["dino_freqs"],
            grid_size=state["grid_size"],
            context=context,
            context_mask=context_mask,
        )
        embeds, freqs, contexts, t_mods = self._payloads(condition_pre, action_pre)
        action_tokens = self.mot(
            embeds_all=embeds,
            attention_mask=self._video_action_mask(
                condition_pre, action_pre, action_reads_future=True
            ),
            freqs_all=freqs,
            context_all=contexts,
            t_mod_all=t_mods,
        )["action"]
        return world_tokens, world_pre, action_tokens, action_pre

    def _shared_training_outputs(
        self, state: dict[str, Any]
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any], None, torch.Tensor, dict]:
        context = state["context"]
        context_mask = state["context_mask"]
        if self.enable_dino_state_loss:
            world_pre = self._shared_video_pre(
                latents=state["noisy_video"],
                dino_tokens=state["noisy_dino"],
                timestep=state["timestep_state"],
                context=context,
                context_mask=context_mask,
            )
        else:
            world_pre = self._video_pre(
                latents=state["noisy_video"],
                timestep=state["timestep_state"],
                context=context,
                context_mask=context_mask,
            )
        action_pre = self.action_expert.pre_dit(
            action_tokens=state["noisy_action"],
            timestep=state["timestep_action"],
            context=context,
            context_mask=context_mask,
        )
        if self.state_protocol == "vr4wam":
            embeds, freqs, contexts, t_mods = self._payloads(world_pre, action_pre)
            tokens = self.mot(
                embeds_all=embeds,
                attention_mask=self._video_action_mask(
                    world_pre, action_pre, action_reads_future=False
                ),
                freqs_all=freqs,
                context_all=contexts,
                t_mod_all=t_mods,
            )
            return tokens, world_pre, None, tokens["action"], action_pre

        embeds, freqs, contexts, t_mods = self._payloads(world_pre)
        world_tokens = _run_dense_mot_subset(
            self.mot,
            expert_names=("video",),
            embeds_all=embeds,
            freqs_all=freqs,
            context_all=contexts,
            t_mod_all=t_mods,
            attention_mask=world_pre["video_attention_mask"],
        )
        endpoint = self._action_condition_timestep(
            state["batch_size"],
            dtype=state["condition_video"].dtype,
            device=self.device,
        )
        if self.action_condition_dino_mode == "off":
            condition_pre = self._video_pre(
                latents=state["condition_video"],
                timestep=endpoint,
                context=context,
                context_mask=context_mask,
            )
        else:
            condition_pre = self._shared_video_pre(
                latents=state["condition_video"],
                dino_tokens=state["condition_dino"],
                timestep=endpoint,
                context=context,
                context_mask=context_mask,
                dino_future_visible=self.action_condition_dino_mode == "full",
            )
        embeds, freqs, contexts, t_mods = self._payloads(condition_pre, action_pre)
        action_tokens = self.mot(
            embeds_all=embeds,
            attention_mask=self._video_action_mask(
                condition_pre, action_pre, action_reads_future=True
            ),
            freqs_all=freqs,
            context_all=contexts,
            t_mod_all=t_mods,
        )["action"]
        return world_tokens, world_pre, None, action_tokens, action_pre

    def _dual_training_outputs(
        self, state: dict[str, Any]
    ) -> tuple[
        dict[str, torch.Tensor],
        dict[str, Any],
        dict[str, Any],
        torch.Tensor,
        dict,
    ]:
        context = state["context"]
        context_mask = state["context_mask"]
        world_video_pre, world_dino_pre = self._dual_state_pre(
            latents=state["noisy_video"],
            dino_tokens=state["noisy_dino"],
            timestep=state["timestep_state"],
            dino_freqs=state["dino_freqs"],
            context=context,
            context_mask=context_mask,
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=state["noisy_action"],
            timestep=state["timestep_action"],
            context=context,
            context_mask=context_mask,
        )
        if self.state_protocol == "vr4wam":
            embeds, freqs, contexts, t_mods = self._payloads(
                world_video_pre, action_pre, world_dino_pre
            )
            tokens = self.mot(
                embeds_all=embeds,
                attention_mask=self._dual_action_mask(
                    world_video_pre,
                    action_pre,
                    world_dino_pre,
                    action_reads_future=False,
                ),
                freqs_all=freqs,
                context_all=contexts,
                t_mod_all=t_mods,
            )
            return (
                tokens,
                world_video_pre,
                world_dino_pre,
                tokens["action"],
                action_pre,
            )

        embeds, freqs, contexts, t_mods = self._payloads(
            world_video_pre, None, world_dino_pre
        )
        world_tokens = _run_dense_mot_subset(
            self.mot,
            expert_names=("video", _VFM_EXPERT_NAME),
            embeds_all=embeds,
            freqs_all=freqs,
            context_all=contexts,
            t_mod_all=t_mods,
            attention_mask=self._dual_world_mask(world_video_pre, world_dino_pre),
        )
        endpoint = self._action_condition_timestep(
            state["batch_size"],
            dtype=state["condition_video"].dtype,
            device=self.device,
        )
        condition_video_pre, condition_dino_pre = self._dual_state_pre(
            latents=state["condition_video"],
            dino_tokens=state["condition_dino"],
            timestep=endpoint,
            dino_freqs=state["dino_freqs"],
            context=context,
            context_mask=context_mask,
        )
        embeds, freqs, contexts, t_mods = self._payloads(
            condition_video_pre, action_pre, condition_dino_pre
        )
        action_tokens = self.mot(
            embeds_all=embeds,
            attention_mask=self._dual_action_mask(
                condition_video_pre,
                action_pre,
                condition_dino_pre,
                action_reads_future=True,
            ),
            freqs_all=freqs,
            context_all=contexts,
            t_mod_all=t_mods,
        )["action"]
        return (
            world_tokens,
            world_video_pre,
            world_dino_pre,
            action_tokens,
            action_pre,
        )

    def training_loss(
        self,
        sample,
        tiled: bool = False,
        *,
        return_components: bool = False,
    ):
        self._validate_future_state(require_teacher=True)
        state = self._training_state(sample, tiled=tiled)
        if self.state_space == "dino":
            world_tokens, video_pre, action_tokens, action_pre = (
                self._dino_only_training_outputs(state)
            )
            pred_dino = self.shared_adapter.predict_velocity(
                world_tokens["video"], video_pre
            )
            dino_per_sample = self._vfm_loss_per_sample(
                pred_dino,
                state["target_dino"],
                state["dino_image_is_pad"],
                state["tokens_per_frame"],
            )
            state_weight = self.train_video_scheduler.training_weight(
                state["timestep_state"]
            ).to(device=dino_per_sample.device, dtype=dino_per_sample.dtype)
            loss_dino = (dino_per_sample * state_weight).mean()
            loss_video = loss_dino.new_zeros(())
            loss_feature_reconstruction, loss_feature_kl = (
                self._feature_vae_loss_values(
                    state.get("feature_vae_aux"),
                    image_is_pad=state["inputs"]["image_is_pad"],
                    tokens_per_frame=state["tokens_per_frame"],
                )
            )
        elif self.state_topology == "shared":
            world_tokens, video_pre, dino_pre, action_tokens, action_pre = (
                self._shared_training_outputs(state)
            )
            loss_video, loss_dino = self._compute_world_losses(
                world_tokens=world_tokens,
                video_pre=video_pre,
                dino_pre=dino_pre,
                target_video=state["target_video"],
                target_dino=state["target_dino"],
                timestep_state=state["timestep_state"],
                image_is_pad=state["inputs"]["image_is_pad"],
                dino_image_is_pad=state["dino_image_is_pad"],
                tokens_per_frame=state["tokens_per_frame"],
            )
            loss_feature_reconstruction = loss_video.new_zeros(())
            loss_feature_kl = loss_video.new_zeros(())
        else:
            world_tokens, video_pre, dino_pre, action_tokens, action_pre = (
                self._dual_training_outputs(state)
            )
            loss_video, loss_dino = self._compute_world_losses(
                world_tokens=world_tokens,
                video_pre=video_pre,
                dino_pre=dino_pre,
                target_video=state["target_video"],
                target_dino=state["target_dino"],
                timestep_state=state["timestep_state"],
                image_is_pad=state["inputs"]["image_is_pad"],
                dino_image_is_pad=state["dino_image_is_pad"],
                tokens_per_frame=state["tokens_per_frame"],
            )
            loss_feature_reconstruction = loss_video.new_zeros(())
            loss_feature_kl = loss_video.new_zeros(())
        pred_action = self.action_expert.post_dit(action_tokens, action_pre)
        loss_action = self._action_loss_value(
            pred_action,
            state["target_action"],
            state["timestep_action"],
            state["inputs"]["action_is_pad"],
        )

        weighted_video = self.loss_lambda_video * loss_video
        weighted_dino = self.loss_lambda_vfm * loss_dino
        loss_world = weighted_video + weighted_dino
        weighted_action = self.loss_lambda_action * loss_action
        weighted_feature_reconstruction = (
            self.feature_vae_reconstruction_weight * loss_feature_reconstruction
        )
        weighted_feature_kl = self.feature_vae_beta * loss_feature_kl
        loss_total = (
            loss_world
            + weighted_action
            + weighted_feature_reconstruction
            + weighted_feature_kl
        )
        metrics = {
            "loss_video": float(weighted_video.detach()),
            "loss_dino_state": float(weighted_dino.detach()),
            "loss_world": float(loss_world.detach()),
            "loss_action": float(weighted_action.detach()),
            "loss_feature_vae_reconstruction": float(
                weighted_feature_reconstruction.detach()
            ),
            "loss_feature_vae_kl": float(weighted_feature_kl.detach()),
            "state_protocol_fastwam": float(self.state_protocol == "fastwam"),
            "state_topology_shared": float(self.state_topology == "shared"),
            "state_space_dino": float(self.state_space == "dino"),
        }
        metrics.update(self._feature_vae_health_metrics(state.get("feature_vae_aux")))
        if return_components:
            return (
                loss_total,
                metrics,
                {
                    "video": weighted_video,
                    "dino_flow": weighted_dino,
                    "action": weighted_action,
                    "reconstruction": weighted_feature_reconstruction,
                    "kl": weighted_feature_kl,
                },
            )
        return loss_total, metrics

    @torch.no_grad()
    def predict_future_state_endpoint(
        self,
        sample: dict[str, Any],
        *,
        noise_seed: int = 20260822,
        tiled: bool = False,
    ) -> dict[str, torch.Tensor | int]:
        """Predict normalized future state from pure noise with the StatePass."""

        self.eval()
        self._validate_future_state(require_teacher=True)
        if self.state_space != "dino" or self.state_protocol != "wam1":
            raise ValueError(
                "Endpoint state predictability requires the single-state DINO-only path."
            )
        inputs = self._build_dino_only_inputs(sample, tiled=tiled)
        video_meta = inputs["video_meta"]
        clean_state, state_freqs, tokens_per_frame, feature_vae_aux = (
            self._state_target(sample, video_meta)
        )
        clean_current = self._action_current_state(
            sample,
            video_meta,
            frozen_target=clean_state,
            raw_frozen_target=(
                None if feature_vae_aux is None else feature_vae_aux["raw_target"]
            ),
            tokens_per_frame=tokens_per_frame,
        )
        batch_size = int(video_meta["batch_size"])
        state_frames = int(video_meta["grid_size"][0])
        future_slots = state_frames - 1
        if future_slots <= 0:
            raise ValueError("Endpoint state predictability requires future slots.")
        clean_future = clean_state[:, tokens_per_frame:].detach()
        generator = torch.Generator(device="cpu").manual_seed(int(noise_seed))
        noise = torch.randn(
            clean_future.shape,
            generator=generator,
            device="cpu",
            dtype=torch.float32,
        ).to(device=self.device, dtype=clean_future.dtype)
        endpoint = torch.full(
            (batch_size,),
            float(self.train_video_scheduler.num_train_timesteps),
            device=self.device,
            dtype=clean_future.dtype,
        )
        endpoint_state = torch.cat([clean_current, noise], dim=1).contiguous()
        state_pre = self._dino_only_pre(
            dino_tokens=endpoint_state,
            timestep=endpoint,
            dino_freqs=state_freqs,
            grid_size=tuple(video_meta["grid_size"]),
            context=inputs["context"],
            context_mask=inputs["context_mask"],
        )
        embeds, freqs, contexts, t_mods = self._payloads(state_pre)
        state_tokens = _run_dense_mot_subset(
            self.mot,
            expert_names=("video",),
            embeds_all=embeds,
            freqs_all=freqs,
            context_all=contexts,
            t_mod_all=t_mods,
            attention_mask=state_pre["video_attention_mask"],
        )["video"]
        predicted_velocity = self.shared_adapter.predict_velocity(
            state_tokens, state_pre
        )
        predicted_future = noise - predicted_velocity
        if tuple(predicted_future.shape) != tuple(clean_future.shape):
            raise ValueError(
                "Endpoint state prediction shape mismatch: "
                f"prediction={tuple(predicted_future.shape)}, "
                f"target={tuple(clean_future.shape)}."
            )
        repeated_current = clean_current.repeat(1, future_slots, 1)

        image_is_pad = inputs["image_is_pad"]
        if image_is_pad is None:
            future_is_pad = torch.zeros(
                (batch_size, future_slots), device=self.device, dtype=torch.bool
            )
        else:
            temporal_factor = int(self.vae.temporal_downsample_factor)
            tail = image_is_pad[:, 1:]
            if int(tail.shape[1]) != future_slots * temporal_factor:
                raise ValueError(
                    "Endpoint state padding does not match the future slots."
                )
            future_is_pad = tail.view(batch_size, future_slots, temporal_factor).all(
                dim=2
            )

        return {
            "prediction": predicted_future.float().cpu(),
            "target": clean_future.float().cpu(),
            "repeat_current": repeated_current.float().cpu(),
            "noise": noise.float().cpu(),
            "future_is_pad": future_is_pad.cpu(),
            "tokens_per_slot": int(tokens_per_frame),
        }

    @torch.no_grad()
    def _encode_current_dino(
        self,
        input_image: torch.Tensor,
        *,
        grid_size: tuple[int, int],
        posterior_seed: int | None = None,
    ) -> torch.Tensor:
        h, w = (int(value) for value in grid_size)
        meta = {
            "grid_size": (1, h, w),
            "batch_size": int(input_image.shape[0]),
        }
        teacher_meta = self._feature_vae_teacher_meta(meta, num_frames=1)
        _, teacher_h, teacher_w = (int(value) for value in teacher_meta["grid_size"])
        teacher_image = input_image.to(device=self.device, dtype=torch.float32)
        if self.state_profile_name is None:
            encode_current = getattr(self.state_teacher, "encode_current_state", None)
            current = (
                encode_current(teacher_image, teacher_meta)
                if callable(encode_current)
                else self.state_teacher.encode(
                    {"video": teacher_image.unsqueeze(2)},
                    teacher_meta,
                )
            )
        else:
            profile = get_single_space_profile(self.state_profile_name)
            current = encode_profile_current(
                profile,
                teacher_image,
                teacher=self._attached_state_teacher(),
                vae=self.vae,
                device=self.device,
            )
        current = self._prepare_raw_teacher_state(
            current,
            leading_shape=(
                int(input_image.shape[0]),
                teacher_h * teacher_w,
            ),
            source="Current DINO grid",
            dtype=(
                torch.float32
                if isinstance(
                    self.current_state_projection or self.state_projection,
                    FrozenPCAProjection,
                )
                or self.raw_state_normalization is not None
                else None
            ),
        )
        projection = self.current_state_projection or self.state_projection
        if self.raw_state_normalization is not None:
            current = self.raw_state_normalization(
                current, target_grid=(1, h, w)
            ).to(dtype=self.torch_dtype)
        elif isinstance(projection, FeatureVAE):
            posterior_generator = None
            if self.feature_vae_sample_posterior and posterior_seed is not None:
                posterior_generator = torch.Generator(
                    device=current.device
                ).manual_seed(int(posterior_seed))
            current, _, _ = self._encode_feature_vae_state(
                projection,
                current,
                grid_size=(1, teacher_h, teacher_w),
                posterior_generator=posterior_generator,
            )
            current = projection.resample_tokens(
                current,
                source_grid=(1, teacher_h, teacher_w),
                target_grid=(1, h, w),
            )
        elif isinstance(projection, FrozenSemanticVAEEncoder):
            current = projection.encode(
                current,
                grid_size=(1, teacher_h, teacher_w),
            )
            current = projection.resample_tokens(
                current,
                source_grid=(1, teacher_h, teacher_w),
                target_grid=(1, h, w),
            ).to(dtype=self.torch_dtype)
        elif isinstance(projection, FrozenPCAProjection):
            if self.state_profile_name is None:
                current = projection(current.float()).to(dtype=self.torch_dtype)
            else:
                profile = get_single_space_profile(self.state_profile_name)
                current = project_pca_to_policy_canvas(
                    projection,
                    current,
                    profile=profile,
                    target_grid=(1, h, w),
                ).to(dtype=self.torch_dtype)
        elif projection is not None:
            current = projection(current).to(dtype=self.torch_dtype)
        expected = (int(input_image.shape[0]), h * w, self.state_dim)
        if tuple(current.shape) != expected:
            raise ValueError(
                "Current DINO grid does not match the Video Expert frame grid: "
                f"got={tuple(current.shape)}, expected={expected}."
            )
        return current.contiguous()

    def _prepare_policy_inputs(
        self,
        *,
        prompt: str | None,
        input_image: torch.Tensor,
        num_video_frames: int,
        action_horizon: int,
        proprio: torch.Tensor | None,
        context: torch.Tensor | None,
        context_mask: torch.Tensor | None,
        seed: int | None,
        predictive_video_seed: int | None,
        rand_device: str,
        tiled: bool,
    ) -> dict[str, Any]:
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if (
            input_image.ndim != 4
            or input_image.shape[0] != 1
            or input_image.shape[1] != 3
        ):
            raise ValueError(
                "`input_image` must be [3,H,W] or [1,3,H,W], got "
                f"{tuple(input_image.shape)}."
            )
        _, _, height, width = input_image.shape
        effective_video_frames = (
            int(num_video_frames) if self.state_protocol == "wam1" else 1
        )
        checked = self._check_resize_height_width(height, width, effective_video_frames)
        if checked != (height, width, effective_video_frames):
            raise ValueError(
                "Inference image/video dimensions violate the Wan contract."
            )

        if proprio is not None:
            if self.proprio_dim is None:
                raise ValueError(
                    "`proprio` was supplied but proprio conditioning is disabled."
                )
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            if tuple(proprio.shape) != (1, self.proprio_dim):
                raise ValueError(
                    f"`proprio` must be [1,{self.proprio_dim}], got "
                    f"{tuple(proprio.shape)}."
                )
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

        context, context_mask = self._prepare_inference_context(
            prompt=prompt,
            context=context,
            context_mask=context_mask,
            proprio=proprio,
        )
        teacher_image = input_image.to(device=self.device, dtype=torch.float32)
        latent_f = (effective_video_frames - 1) // int(
            self.vae.temporal_downsample_factor
        ) + 1
        latent_h = height // int(self.vae.upsampling_factor)
        latent_w = width // int(self.vae.upsampling_factor)
        if predictive_video_seed is None and seed is not None:
            predictive_video_seed = (int(seed) + 104729) % (2**63 - 1)
        world_generator = (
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
        latent_shape = (1, self.vae.model.z_dim, latent_f, latent_h, latent_w)
        sampled_video_state = torch.randn(
            latent_shape,
            generator=world_generator,
            device=rand_device,
            dtype=torch.float32,
        )
        if self.state_space == "dino":
            # Preserve the paired random stream without constructing VAE tokens.
            # The discarded tensor never enters either expert.
            del sampled_video_state
            full_meta, expected_latent_shape = self._dino_grid_contract(
                batch_size=1,
                num_frames=effective_video_frames,
                height=height,
                width=width,
            )
            if tuple(latent_shape) != tuple(expected_latent_shape):
                raise RuntimeError(
                    "DINO-only inference grid disagrees with the Wan shape contract."
                )
            video_state = None
        else:
            model_image = teacher_image.to(dtype=self.torch_dtype)
            first_frame = self._encode_input_image_latents_tensor(
                model_image, tiled=tiled
            )
            video_state = sampled_video_state.to(
                device=self.device, dtype=self.torch_dtype
            )
            video_state[:, :, :1] = first_frame
            full_meta = self._grid_meta(video_state)
        f, h, w = (int(v) for v in full_meta["grid_size"])
        tokens_per_frame = h * w
        use_dino_condition = (
            self.state_space == "dino" or self.action_condition_dino_mode != "off"
        )
        dino_state = None
        if use_dino_condition:
            posterior_seed = (
                None
                if predictive_video_seed is None
                else (int(predictive_video_seed) + 130363) % (2**63 - 1)
            )
            current_dino = self._encode_current_dino(
                teacher_image,
                grid_size=(h, w),
                posterior_seed=posterior_seed,
            )
            dino_state = torch.randn(
                (1, f * tokens_per_frame, self.state_dim),
                generator=world_generator,
                device=rand_device,
                dtype=torch.float32,
            ).to(device=self.device, dtype=self.torch_dtype)
            dino_state[:, :tokens_per_frame] = current_dino
            if self.action_condition_dino_mode == "current":
                dino_state[:, tokens_per_frame:] = 0
        action_state = torch.randn(
            (1, action_horizon, self.action_expert.action_dim),
            generator=action_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)
        state = {
            "grid_size": (f, h, w),
            "action_state": action_state,
            "context": context,
            "context_mask": context_mask,
        }
        if dino_state is not None:
            state["dino_state"] = dino_state
            state["dino_freqs"] = self._grid_freqs((f, h, w), self.device)
        if video_state is not None:
            state["video_state"] = video_state
        return state

    @staticmethod
    def _future_camera_value_groups(
        grid_size: tuple[int, int, int],
        *,
        num_views: int,
        view_layout: str,
    ) -> tuple[torch.Tensor, ...]:
        """Partition future canvas tokens by latent slot and camera view."""

        if len(grid_size) != 3:
            raise ValueError(f"State grid must be (F,H,W), got {grid_size!r}.")
        frames, height, width = (int(value) for value in grid_size)
        num_views = int(num_views)
        view_layout = str(view_layout).strip().lower()
        if frames < 2 or min(height, width, num_views) <= 0:
            raise ValueError(
                "Camera-grouped future state requires at least two slots and "
                f"positive dimensions, got grid={grid_size}, views={num_views}."
            )
        if view_layout not in {"horizontal", "vertical"}:
            raise ValueError(
                f"Camera-grouped future state has invalid layout {view_layout!r}."
            )

        tokens_per_slot = height * width
        groups: list[torch.Tensor] = []
        if view_layout == "horizontal":
            if width % num_views:
                raise ValueError(
                    f"State width {width} is not divisible by views={num_views}."
                )
            view_width = width // num_views
            for slot in range(1, frames):
                slot_offset = slot * tokens_per_slot
                for view in range(num_views):
                    columns = torch.arange(
                        view * view_width,
                        (view + 1) * view_width,
                    )
                    rows = torch.arange(height).unsqueeze(1) * width
                    groups.append((slot_offset + rows + columns).reshape(-1))
        else:
            if height % num_views:
                raise ValueError(
                    f"State height {height} is not divisible by views={num_views}."
                )
            view_height = height // num_views
            for slot in range(1, frames):
                slot_offset = slot * tokens_per_slot
                for view in range(num_views):
                    start = slot_offset + view * view_height * width
                    groups.append(torch.arange(start, start + view_height * width))
        return tuple(groups)

    @classmethod
    def _apply_future_cache_intervention(
        cls,
        video_kv_cache: list[dict[str, torch.Tensor]],
        *,
        mode: str,
        video_tokens_per_frame: int,
        video_freqs: torch.Tensor | None = None,
        video_num_heads: int | None = None,
        donor_cache: list[dict[str, torch.Tensor]] | None = None,
        future_value_groups: tuple[torch.Tensor, ...] | None = None,
    ) -> list[dict[str, torch.Tensor]]:
        """Apply eval-only interventions to the action-visible future cache.

        The historical zero/shuffle controls intentionally modify only values.
        ``matched_future_swap`` instead inserts coherent K/V pairs from an
        independently sampled future conditioned on the same observation.
        ``temporal_slot_swap`` moves complete future-slot content to the other
        temporal position and re-applies RoPE for the destination position.
        """

        mode = str(mode).strip().lower()
        if mode not in cls.inference_readout_modes:
            allowed = ", ".join(sorted(cls.inference_readout_modes))
            raise ValueError(
                f"Unsupported future-state readout mode {mode!r}; "
                f"expected one of [{allowed}]."
            )
        if mode in {"full", "shuffle_future_v", "zero_future_v"}:
            return cls._apply_inference_value_intervention(
                video_kv_cache,
                mode=mode,
                video_tokens_per_frame=video_tokens_per_frame,
                future_value_groups=future_value_groups,
            )
        if not video_kv_cache:
            raise ValueError("Future-cache intervention requires a nonempty cache.")

        first_key = video_kv_cache[0].get("k")
        first_value = video_kv_cache[0].get("v")
        if first_key is None or first_value is None:
            raise ValueError("Every future cache entry must contain `k` and `v`.")
        if first_key.ndim < 2 or first_value.ndim < 2:
            raise ValueError("Future cache K/V tensors must contain a sequence axis.")
        video_seq_len = int(first_key.shape[1])
        tokens_per_frame = int(video_tokens_per_frame)
        if (
            tokens_per_frame <= 0
            or video_seq_len % tokens_per_frame
            or video_seq_len // tokens_per_frame < 3
        ):
            raise ValueError(
                "Structured future swaps require one current and at least two "
                "equal-size future slots, got "
                f"seq={video_seq_len}, tokens_per_slot={tokens_per_frame}."
            )
        future_slice = slice(tokens_per_frame, video_seq_len)

        if mode == "matched_future_swap":
            if donor_cache is None or len(donor_cache) != len(video_kv_cache):
                raise ValueError(
                    "`matched_future_swap` requires one shape-matched donor cache "
                    "entry per Video Expert layer."
                )
        else:
            if video_freqs is None or int(video_freqs.shape[0]) != video_seq_len:
                raise ValueError(
                    "`temporal_slot_swap` requires RoPE frequencies for every "
                    "video token."
                )
            if video_num_heads is None or int(video_num_heads) <= 0:
                raise ValueError(
                    "`temporal_slot_swap` requires a positive Video Expert head count."
                )

        future_slot_starts = list(
            range(tokens_per_frame, video_seq_len, tokens_per_frame)
        )
        reversed_starts = list(reversed(future_slot_starts))
        intervened: list[dict[str, torch.Tensor]] = []
        for layer_index, layer_cache in enumerate(video_kv_cache):
            key = layer_cache.get("k")
            value = layer_cache.get("v")
            if key is None or value is None:
                raise ValueError(
                    f"`video_kv_cache[{layer_index}]` must contain `k` and `v`."
                )
            if tuple(key.shape) != tuple(first_key.shape) or tuple(
                value.shape
            ) != tuple(first_value.shape):
                raise ValueError(
                    f"`video_kv_cache[{layer_index}]` does not match layer-0 "
                    "K/V shapes."
                )
            new_key = key.clone()
            new_value = value.clone()
            if mode == "matched_future_swap":
                assert donor_cache is not None
                donor_key = donor_cache[layer_index].get("k")
                donor_value = donor_cache[layer_index].get("v")
                if donor_key is None or donor_value is None:
                    raise ValueError(
                        f"`donor_cache[{layer_index}]` must contain `k` and `v`."
                    )
                if tuple(donor_key.shape) != tuple(key.shape) or tuple(
                    donor_value.shape
                ) != tuple(value.shape):
                    raise ValueError(
                        f"`donor_cache[{layer_index}]` does not match the policy cache."
                    )
                new_key[:, future_slice] = donor_key[:, future_slice]
                new_value[:, future_slice] = donor_value[:, future_slice]
            else:
                assert video_freqs is not None and video_num_heads is not None
                for target_start, source_start in zip(
                    future_slot_starts, reversed_starts
                ):
                    target = slice(target_start, target_start + tokens_per_frame)
                    source = slice(source_start, source_start + tokens_per_frame)
                    source_raw_key = rope_apply(
                        key[:, source],
                        video_freqs[source].conj(),
                        int(video_num_heads),
                    )
                    new_key[:, target] = rope_apply(
                        source_raw_key,
                        video_freqs[target],
                        int(video_num_heads),
                    )
                    new_value[:, target] = value[:, source]
            new_layer = dict(layer_cache)
            new_layer["k"] = new_key
            new_layer["v"] = new_value
            intervened.append(new_layer)
        return intervened

    @torch.no_grad()
    def _infer_state_action(
        self,
        *,
        prompt: str | None,
        input_image: torch.Tensor,
        action_horizon: int,
        num_video_frames: int,
        proprio: torch.Tensor | None,
        context: torch.Tensor | None,
        context_mask: torch.Tensor | None,
        num_inference_steps: int,
        sigma_shift: float | None,
        seed: int | None,
        predictive_video_seed: int | None,
        predictive_readout_mode: str,
        rand_device: str,
        tiled: bool,
    ) -> dict[str, Any]:
        state = self._prepare_policy_inputs(
            prompt=prompt,
            input_image=input_image,
            num_video_frames=num_video_frames,
            action_horizon=action_horizon,
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            seed=seed,
            predictive_video_seed=predictive_video_seed,
            rand_device=rand_device,
            tiled=tiled,
        )
        action_reads_future = self.state_protocol == "wam1"
        predictive_readout_mode = str(predictive_readout_mode).strip().lower()
        if predictive_readout_mode not in self.inference_readout_modes:
            allowed = ", ".join(sorted(self.inference_readout_modes))
            raise ValueError(
                "Unsupported future-state readout mode "
                f"{predictive_readout_mode!r}; expected one of [{allowed}]."
            )
        if predictive_readout_mode != "full" and self.state_space != "dino":
            raise ValueError(
                "Future-state value interventions are defined only for the "
                "single-state DINO-only path."
            )
        state_dtype = (
            state["dino_state"].dtype
            if self.state_space == "dino"
            else state["video_state"].dtype
        )
        state_timestep = (
            self._action_condition_timestep(1, dtype=state_dtype, device=self.device)
            if action_reads_future
            else torch.zeros((1,), dtype=state_dtype, device=self.device)
        )
        action_state = state["action_state"]
        action_ts, action_deltas = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=action_state.dtype,
            shift_override=sigma_shift,
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=action_state,
            timestep=action_ts[:1],
            context=state["context"],
            context_mask=state["context_mask"],
        )
        if self.state_space == "dino":
            video_pre = self._dino_only_pre(
                dino_tokens=state["dino_state"],
                timestep=state_timestep,
                dino_freqs=state["dino_freqs"],
                grid_size=state["grid_size"],
                context=state["context"],
                context_mask=state["context_mask"],
            )
            attention_mask = self._video_action_mask(
                video_pre,
                action_pre,
                action_reads_future=True,
            )
            video_seq_len = int(video_pre["tokens"].shape[1])
            expert_seq_len = 0
            cache = self.mot.prefill_video_cache(
                video_tokens=video_pre["tokens"],
                video_freqs=video_pre["freqs"],
                video_t_mod=video_pre["t_mod"],
                video_context_payload={
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                video_attention_mask=video_pre["video_attention_mask"],
            )
        elif self.state_topology == "shared":
            if self.action_condition_dino_mode == "off":
                video_pre = self._video_pre(
                    latents=state["video_state"],
                    timestep=state_timestep,
                    context=state["context"],
                    context_mask=state["context_mask"],
                )
            else:
                video_pre = self._shared_video_pre(
                    latents=state["video_state"],
                    dino_tokens=state["dino_state"],
                    timestep=state_timestep,
                    context=state["context"],
                    context_mask=state["context_mask"],
                    dino_future_visible=self.action_condition_dino_mode == "full",
                )
            attention_mask = self._video_action_mask(
                video_pre,
                action_pre,
                action_reads_future=action_reads_future,
            )
            video_seq_len = int(video_pre["tokens"].shape[1])
            expert_seq_len = 0
            cache = self.mot.prefill_video_cache(
                video_tokens=video_pre["tokens"],
                video_freqs=video_pre["freqs"],
                video_t_mod=video_pre["t_mod"],
                video_context_payload={
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                video_attention_mask=video_pre["video_attention_mask"],
            )
        else:
            video_pre, dino_pre = self._dual_state_pre(
                latents=state["video_state"],
                dino_tokens=state["dino_state"],
                timestep=state_timestep,
                dino_freqs=state["dino_freqs"],
                context=state["context"],
                context_mask=state["context_mask"],
            )
            attention_mask = self._dual_action_mask(
                video_pre,
                action_pre,
                dino_pre,
                action_reads_future=action_reads_future,
            )
            video_seq_len = int(video_pre["tokens"].shape[1])
            action_seq_len = int(action_pre["tokens"].shape[1])
            expert_seq_len = int(dino_pre["tokens"].shape[1])
            dino_start = video_seq_len + action_seq_len
            keep = torch.cat(
                [
                    torch.arange(video_seq_len, device=self.device),
                    torch.arange(
                        dino_start,
                        dino_start + expert_seq_len,
                        device=self.device,
                    ),
                ]
            )
            prefill_mask = attention_mask.index_select(0, keep).index_select(1, keep)
            cache = self.mot.prefill_video_cache_with_expert(
                video_tokens=video_pre["tokens"],
                video_freqs=video_pre["freqs"],
                video_t_mod=video_pre["t_mod"],
                video_context_payload={
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                joint_attention_mask=prefill_mask,
                expert_stream={
                    "name": _VFM_EXPERT_NAME,
                    "tokens": dino_pre["tokens"],
                    "freqs": dino_pre["freqs"],
                    "t_mod": dino_pre["t_mod"],
                },
            )

        tokens_per_frame = int(video_pre["meta"]["tokens_per_frame"])
        donor_cache = None
        if predictive_readout_mode == "matched_future_swap":
            base_world_seed = predictive_video_seed
            if base_world_seed is None and seed is not None:
                base_world_seed = (int(seed) + 104729) % (2**63 - 1)
            if base_world_seed is None:
                base_world_seed = self.predictive_value_shuffle_seed
            donor_seed = (int(base_world_seed) + self.matched_future_seed_offset) % (
                2**63 - 1
            )
            donor_generator = torch.Generator(device=rand_device).manual_seed(
                donor_seed
            )
            donor_state = state["dino_state"].clone()
            donor_state[:, tokens_per_frame:] = torch.randn(
                donor_state[:, tokens_per_frame:].shape,
                generator=donor_generator,
                device=rand_device,
                dtype=torch.float32,
            ).to(device=self.device, dtype=donor_state.dtype)
            donor_pre = self._dino_only_pre(
                dino_tokens=donor_state,
                timestep=state_timestep,
                dino_freqs=state["dino_freqs"],
                grid_size=state["grid_size"],
                context=state["context"],
                context_mask=state["context_mask"],
            )
            donor_cache = self.mot.prefill_video_cache(
                video_tokens=donor_pre["tokens"],
                video_freqs=donor_pre["freqs"],
                video_t_mod=donor_pre["t_mod"],
                video_context_payload={
                    "context": donor_pre["context"],
                    "mask": donor_pre["context_mask"],
                },
                video_attention_mask=donor_pre["video_attention_mask"],
            )
        future_value_groups = None
        if (
            self.state_profile_name is not None
            and predictive_readout_mode == "shuffle_future_v"
        ):
            projection = self.state_projection
            if not isinstance(
                projection, (FrozenSemanticVAEEncoder, FrozenPCAProjection)
            ):
                raise TypeError(
                    "Named single-space readout requires a frozen projection."
                )
            profile = get_single_space_profile(self.state_profile_name)
            future_value_groups = self._future_camera_value_groups(
                tuple(video_pre["meta"]["grid_size"]),
                num_views=profile.num_views,
                view_layout="horizontal",
            )
        cache = self._apply_future_cache_intervention(
            cache,
            mode=predictive_readout_mode,
            video_tokens_per_frame=tokens_per_frame,
            video_freqs=video_pre["freqs"],
            video_num_heads=self.video_expert.blocks[0].num_heads,
            donor_cache=donor_cache,
            future_value_groups=future_value_groups,
        )

        for step_index, (step_t, step_delta) in enumerate(zip(action_ts, action_deltas)):
            pred_action = self._predict_action_noise_with_cache(
                latents_action=action_state,
                timestep_action=step_t.unsqueeze(0),
                context=state["context"],
                context_mask=state["context_mask"],
                video_kv_cache=cache,
                attention_mask=attention_mask,
                video_seq_len=video_seq_len,
                expert_seq_len=expert_seq_len,
            )
            action_state = self._step_action(
                pred_action, step_delta, action_state, step_t,
                action_ts[step_index + 1] if step_index + 1 < len(action_ts) else step_t.new_zeros(()),
            )
        return {
            "action": action_state[0].detach().to(device="cpu", dtype=torch.float32)
        }

    @torch.no_grad()
    def infer_action(
        self,
        prompt: str | None,
        input_image: torch.Tensor,
        action_horizon: int,
        num_video_frames: int | None = None,
        proprio: torch.Tensor | None = None,
        context: torch.Tensor | None = None,
        context_mask: torch.Tensor | None = None,
        negative_prompt: str | None = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: float | None = None,
        seed: int | None = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        past_video: torch.Tensor | None = None,
        predictive_video_seed: int | None = None,
        predictive_readout_mode: str = "full",
    ) -> dict[str, Any]:
        self.eval()
        self._validate_future_state(require_teacher=True)
        if past_video is not None:
            raise ValueError(
                "FutureStateWAM does not consume a past-video teacher window."
            )
        if num_video_frames is None:
            if self.state_protocol == "wam1":
                raise ValueError(
                    "Future-state inference with state_protocol='wam1' requires `num_video_frames`."
                )
            num_video_frames = 1
        del negative_prompt, text_cfg_scale
        return self._infer_state_action(
            prompt=prompt,
            input_image=input_image,
            action_horizon=action_horizon,
            num_video_frames=int(num_video_frames),
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            num_inference_steps=num_inference_steps,
            sigma_shift=sigma_shift,
            seed=seed,
            predictive_video_seed=predictive_video_seed,
            predictive_readout_mode=predictive_readout_mode,
            rand_device=rand_device,
            tiled=tiled,
        )

    @torch.no_grad()
    def infer_joint(self, *args, **kwargs) -> dict[str, Any]:
        del args, kwargs
        raise NotImplementedError(
            "FutureStateWAM's deployment path is action-only; RGB preview "
            "is intentionally disabled for all of its variants."
        )
