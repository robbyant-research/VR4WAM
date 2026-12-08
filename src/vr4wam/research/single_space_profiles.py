# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Dependency-free contracts for the single-space visual profiles."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from vr4wam.research.native_tokenizer_profiles import NATIVE_TOKENIZER_PROFILES

SINGLE_SPACE_LATENT_DIMS = (16, 32)
SINGLE_SPACE_STAGE1_EPOCHS = 200
SINGLE_SPACE_CHUNK_IDM_WARMUP_FRACTION = 0.2
SINGLE_SPACE_CHUNK_IDM_HIDDEN_DIM = 256
SINGLE_SPACE_CHUNK_IDM_NUM_LAYERS = 2
SINGLE_SPACE_CHUNK_IDM_NUM_HEADS = 8
SINGLE_SPACE_CHUNK_IDM_NUM_TRANSITIONS = 2
SINGLE_SPACE_CHUNK_IDM_LATENT_DIM = 32
SINGLE_SPACE_CHUNK_IDM_DEFAULT_HEAD_TYPE = "decoder"
SINGLE_SPACE_CHUNK_IDM_HEAD_TYPES = (
    "decoder",
    "joint_token",
    "cross_only",
)
SINGLE_SPACE_CHUNK_IDM_PROFILES = (
    "dinov3_4l",
    "siglip_4l",
    "vjepa21",
    "vggt_temporal",
    "d4rt",
)
SINGLE_SPACE_PCA32_PROFILES = (
    "dinov3",
    "siglip",
    "vggt_geometry",
    "vggt_temporal",
    "d4rt",
    "vjepa21",
)
SINGLE_SPACE_PCA32_ABLATION_PROFILES = (
    "dinov3_4l",
    "siglip_4l",
    "agibot_dinov3_4l",
    "agibot_vjepa21",
    "agibot_siglip_4l",
    "agibot_vggt_temporal",
    "wan_vae_latent",
    "flux2_ae_latent",
    "agibot_flux2_ae_latent",
    "agibot_wan_vae_latent",
)


def validate_single_space_latent_dim(value: int) -> int:
    latent_dim = int(value)
    if latent_dim not in SINGLE_SPACE_LATENT_DIMS:
        raise ValueError(
            "Single-space latent width must be one of "
            f"{SINGLE_SPACE_LATENT_DIMS}, got {latent_dim}."
        )
    return latent_dim


def validate_single_space_pca_profile(value: str) -> str:
    profile_name = str(value)
    allowed = (*SINGLE_SPACE_PCA32_PROFILES, *SINGLE_SPACE_PCA32_ABLATION_PROFILES)
    if profile_name not in allowed:
        raise ValueError(
            "The PCA32 interface is restricted to the supported VFM profiles and "
            "the defined 32D readout ablations; "
            f"got {profile_name!r}."
        )
    return profile_name


def validate_single_space_idm_weight(value: float) -> float:
    weight = float(value)
    if not math.isfinite(weight) or weight < 0.0:
        raise ValueError("IDM weight must be finite and non-negative.")
    return weight


def validate_single_space_chunk_idm_head_type(value: str) -> str:
    head_type = str(value).strip().lower()
    if head_type not in SINGLE_SPACE_CHUNK_IDM_HEAD_TYPES:
        raise ValueError(
            "Unknown chunk-IDM head type; expected one of "
            f"{SINGLE_SPACE_CHUNK_IDM_HEAD_TYPES}, got {value!r}."
        )
    return head_type


def validate_single_space_chunk_idm_treatment(
    *,
    profile_name: str,
    latent_dim: int,
    weight: float,
) -> float:
    """Restrict the optional chunk-IDM objective to its fixed diagnostic profiles and width."""

    weight = validate_single_space_idm_weight(weight)
    if weight == 0.0:
        return weight
    profile_name = str(profile_name)
    if profile_name not in (*SINGLE_SPACE_CHUNK_IDM_PROFILES, "agibot_dinov3_4l"):
        raise ValueError(
            "Chunk-IDM is restricted to the fixed diagnostic profiles "
            f"{SINGLE_SPACE_CHUNK_IDM_PROFILES}, got {profile_name!r}."
        )
    if int(latent_dim) != SINGLE_SPACE_CHUNK_IDM_LATENT_DIM:
        raise ValueError(
            "Chunk-IDM is frozen at 32 dimensions; pass --latent-dim 32."
        )
    return weight


def single_space_chunk_idm_contract(
    *,
    weight: float,
    action_dim: int,
    action_horizon: int,
    head_type: str = SINGLE_SPACE_CHUNK_IDM_DEFAULT_HEAD_TYPE,
    warmup_fraction: float = SINGLE_SPACE_CHUNK_IDM_WARMUP_FRACTION,
    hidden_dim: int = SINGLE_SPACE_CHUNK_IDM_HIDDEN_DIM,
    num_layers: int = SINGLE_SPACE_CHUNK_IDM_NUM_LAYERS,
    num_heads: int = SINGLE_SPACE_CHUNK_IDM_NUM_HEADS,
    num_views: int = 2,
) -> dict[str, Any]:
    """Build the train-only chunk-IDM contract used during S-VAE training."""

    weight = validate_single_space_idm_weight(weight)
    head_type = validate_single_space_chunk_idm_head_type(head_type)
    warmup_fraction = float(warmup_fraction)
    action_dim = int(action_dim)
    action_horizon = int(action_horizon)
    hidden_dim = int(hidden_dim)
    num_layers = int(num_layers)
    num_heads = int(num_heads)
    if weight <= 0.0:
        raise ValueError("An enabled chunk-IDM contract requires positive weight.")
    if not math.isfinite(warmup_fraction) or not 0.0 <= warmup_fraction <= 1.0:
        raise ValueError("IDM warmup fraction must be finite and in [0, 1].")
    if min(action_dim, action_horizon, hidden_dim, num_layers, num_heads, num_views) <= 0:
        raise ValueError("Chunk-IDM dimensions must be positive.")
    if action_horizon % SINGLE_SPACE_CHUNK_IDM_NUM_TRANSITIONS:
        raise ValueError("Chunk-IDM action horizon must split across two transitions.")
    if hidden_dim % num_heads or hidden_dim % 4:
        raise ValueError(
            "Chunk-IDM hidden dimension must be divisible by num_heads and four."
        )
    return {
        "weight": weight,
        "warmup_fraction": warmup_fraction,
        "head": {
            "type": "native_grid_chunk_inverse_dynamics",
            "topology": head_type,
            "action_dim": action_dim,
            "action_horizon": action_horizon,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "num_heads": num_heads,
            "num_transitions": SINGLE_SPACE_CHUNK_IDM_NUM_TRANSITIONS,
            "actions_per_transition": (
                action_horizon // SINGLE_SPACE_CHUNK_IDM_NUM_TRANSITIONS
            ),
            "state_readout": "current_future_delta_native_grid",
        },
        "sampling": (
            "one_window_anchor_per_six_visual_rows"
            if num_views == 2
            else f"one_window_anchor_per_{3 * num_views}_visual_rows"
        ),
        "target": "normalized_32_step_action_chunk",
        "raw_action_sidecar": True,
    }


@dataclass(frozen=True)
class SingleSpaceProfile:
    """One fixed vision-space target contract."""

    name: str
    input_dim: int
    native_grid: tuple[int, int]
    teacher_name: str | None
    teacher_config: Mapping[str, Any]
    target_contract: str
    policy_grid: tuple[int, int] | None = None
    policy_camera_layout: str = "horizontal"
    # An alias space (same teacher, PCA and contract under another name) reports its base profile's contract.
    contract_name: str | None = None

    @property
    def num_views(self) -> int:
        return int(self.teacher_config.get("num_cameras", 2))

    def native_canvas_grid(self, num_slots: int) -> tuple[int, int, int]:
        height, width = self.native_grid
        return int(num_slots), int(height), self.num_views * int(width)


_COMMON_CAMERAS = {
    "multicam": "per_camera",
    "num_cameras": 2,
    "camera_layout": "horizontal",
    "cache_mode": "off",
}


SINGLE_SPACE_PROFILES: dict[str, SingleSpaceProfile] = {
    "wan_vae": SingleSpaceProfile(
        name="wan_vae",
        input_dim=48,
        native_grid=(14, 14),
        teacher_name=None,
        teacher_config={},
        target_contract="wan22_vae_native_latents",
    ),
    "dinov3": SingleSpaceProfile(
        name="dinov3",
        input_dim=1024,
        native_grid=(14, 14),
        teacher_name="dinov3",
        teacher_config={
            "model_id": "checkpoints/"
            "dinov3_vitl16_pretrain_lvd1689m.pth",
            "out_dim": 1024,
            "input_size": 224,
            "patch_size": 16,
            "arch": "dinov3_vitl16",
            "compute_dtype": "float32",
            "frame_target_mode": "block_mean",
            **_COMMON_CAMERAS,
        },
        target_contract="per_frame_last_block_strict_block_mean",
    ),
    "dinov3_4l": SingleSpaceProfile(
        name="dinov3_4l",
        input_dim=4096,
        native_grid=(14, 14),
        teacher_name="dinov3",
        teacher_config={
            "model_id": "checkpoints/"
            "dinov3_vitl16_pretrain_lvd1689m.pth",
            "out_dim": 4096,
            "input_size": 224,
            "patch_size": 16,
            "arch": "dinov3_vitl16",
            "compute_dtype": "float32",
            "intermediate_layers": [5, 11, 17, 23],
            "frame_target_mode": "block_mean",
            **_COMMON_CAMERAS,
        },
        target_contract="per_frame_four_block_postnorm_concat_strict_block_mean",
    ),
    "siglip": SingleSpaceProfile(
        name="siglip",
        input_dim=1024,
        native_grid=(16, 16),
        teacher_name="siglip",
        teacher_config={
            "model_id": "checkpoints/siglip2-large-patch16-256",
            "out_dim": 1024,
            "input_size": 256,
            "patch_size": 16,
            "frame_target_mode": "block_mean",
            **_COMMON_CAMERAS,
        },
        target_contract="per_frame_last_block_strict_block_mean",
    ),
    "siglip_4l": SingleSpaceProfile(
        name="siglip_4l",
        input_dim=4096,
        native_grid=(16, 16),
        teacher_name="siglip",
        teacher_config={
            "model_id": "checkpoints/siglip2-large-patch16-256",
            "out_dim": 4096,
            "input_size": 256,
            "patch_size": 16,
            "intermediate_layers": [5, 11, 17, 23],
            "frame_target_mode": "block_mean",
            **_COMMON_CAMERAS,
        },
        target_contract="per_frame_four_block_postnorm_concat_strict_block_mean",
    ),
    "vggt_geometry": SingleSpaceProfile(
        name="vggt_geometry",
        input_dim=2048,
        native_grid=(32, 32),
        teacher_name="vggt",
        teacher_config={
            "model_id": "checkpoints/vggt_omega_1b_512.pt",
            "out_dim": 2048,
            "input_size": 512,
            "patch_size": 16,
            "feature_layers": [11],
            "available_feature_layers": [4, 11, 17, 23],
            "feature_stream": "both",
            "temporal_mode": "per_frame",
            "frame_target_mode": "block_mean",
            "compute_dtype": "bfloat16",
            **_COMMON_CAMERAS,
        },
        target_contract="joint_cameras_per_frame_then_strict_block_mean",
    ),
    "vggt_temporal": SingleSpaceProfile(
        name="vggt_temporal",
        input_dim=2048,
        native_grid=(32, 32),
        teacher_name="vggt",
        teacher_config={
            "model_id": "checkpoints/vggt_omega_1b_512.pt",
            "out_dim": 2048,
            "input_size": 512,
            "patch_size": 16,
            "feature_layers": [11],
            "available_feature_layers": [4, 11, 17, 23],
            "feature_stream": "both",
            "temporal_mode": "vae_block",
            "current_repeat_views": 4,
            "compute_dtype": "bfloat16",
            **_COMMON_CAMERAS,
        },
        target_contract="independent_camera_strict_temporal_blocks",
    ),
    # 4-frame strict blocks per camera) on its 518/patch-14 grid, FP16 as its batch protocol.
    "d4rt": SingleSpaceProfile(
        name="d4rt",
        input_dim=1408,
        native_grid=(16, 16),
        teacher_name="d4rt",
        teacher_config={
            "model_id": "checkpoints/d4rt_encoder_48clip.pt",
            "out_dim": 1408,
            "input_size": 256,
            "patch_size": 16,
            "patch_t": 2,
            "temporal_target_mode": "vae_block",
            "current_repeat_frames": 4,
            "compute_dtype": "bfloat16",
            **_COMMON_CAMERAS,
        },
        target_contract="independent_camera_strict_encoder_blocks",
    ),
    "vjepa21": SingleSpaceProfile(
        name="vjepa21",
        input_dim=1408,
        native_grid=(24, 24),
        teacher_name="vjepa21",
        teacher_config={
            "model_id": "checkpoints/"
            "vjepa21_vitg384_target_encoder.pt",
            "out_dim": 1408,
            "input_size": 384,
            "patch_size": 16,
            "patch_t": 2,
            "temporal_target_mode": "vae_block",
            "current_repeat_frames": 4,
            "compute_dtype": "bfloat16",
            **_COMMON_CAMERAS,
        },
        target_contract="vjepa_t03_independent_strict_blocks",
    ),
}


AGIBOT_SINGLE_SPACE_PROFILES = {
    "agibot_vggt_temporal": SingleSpaceProfile(
        name="agibot_vggt_temporal",
        input_dim=2048,
        native_grid=(32, 32),
        teacher_name="vggt_native_views",
        teacher_config={
            "model_id": "checkpoints/vggt_omega_1b_512.pt",
            "out_dim": 2048,
            "input_size": 512,
            "patch_size": 16,
            "feature_layers": [11],
            "available_feature_layers": [4, 11, 17, 23],
            "feature_stream": "both",
            "temporal_mode": "vae_block",
            "current_repeat_views": 4,
            "compute_dtype": "bfloat16",
            "multicam": "per_camera",
            "num_cameras": 3,
            "camera_layout": "robotwin",
            "cache_mode": "off",
        },
        target_contract="independent_camera_strict_temporal_blocks",
        policy_grid=(12, 10),
        policy_camera_layout="robotwin",
    ),
    "agibot_siglip_4l": SingleSpaceProfile(
        name="agibot_siglip_4l",
        input_dim=4096,
        native_grid=(16, 16),
        teacher_name="siglip_native_views",
        teacher_config={
            "model_id": "checkpoints/siglip2-large-patch16-256",
            "out_dim": 4096,
            "input_size": 256,
            "patch_size": 16,
            "intermediate_layers": [5, 11, 17, 23],
            "frame_target_mode": "block_mean",
            "multicam": "per_camera",
            "num_cameras": 3,
            "camera_layout": "robotwin",
            "cache_mode": "off",
        },
        target_contract="per_frame_four_block_postnorm_concat_strict_block_mean",
        policy_grid=(12, 10),
        policy_camera_layout="robotwin",
    ),
    "agibot_dinov3_4l": SingleSpaceProfile(
        name="agibot_dinov3_4l",
        input_dim=4096,
        native_grid=(14, 14),
        teacher_name="dinov3_native_views",
        teacher_config={
            "model_id": "checkpoints/dinov3_vitl16_pretrain_lvd1689m.pth",
            "out_dim": 4096,
            "input_size": 224,
            "patch_size": 16,
            "arch": "dinov3_vitl16",
            "compute_dtype": "float32",
            "intermediate_layers": [5, 11, 17, 23],
            "frame_target_mode": "block_mean",
            "multicam": "per_camera",
            "num_cameras": 3,
            "camera_layout": "robotwin",
            "cache_mode": "off",
        },
        target_contract="per_frame_four_block_postnorm_concat_strict_block_mean",
        policy_grid=(12, 10),
        policy_camera_layout="robotwin",
    ),
    "agibot_vjepa21": SingleSpaceProfile(
        name="agibot_vjepa21",
        input_dim=1408,
        native_grid=(24, 24),
        teacher_name="vjepa21_native_views",
        teacher_config={
            "model_id": "checkpoints/"
            "vjepa21_vitg384_target_encoder.pt",
            "out_dim": 1408,
            "input_size": 384,
            "patch_size": 16,
            "patch_t": 2,
            "temporal_target_mode": "vae_block",
            "current_repeat_frames": 4,
            "compute_dtype": "bfloat16",
            "multicam": "per_camera",
            "num_cameras": 3,
            "camera_layout": "robotwin",
            "cache_mode": "off",
        },
        target_contract="vjepa_t03_independent_strict_blocks",
        policy_grid=(12, 10),
        policy_camera_layout="robotwin",
    ),
}


SHARED_FORWARD_CACHE_PROFILES = ()

AGIBOT_SINGLE_SPACE_PROFILES["agibot_flux2_ae_latent"] = SingleSpaceProfile(
    name="agibot_flux2_ae_latent",
    input_dim=128,
    native_grid=(16, 16),
    teacher_name="tokenizer_latent_native_views",
    teacher_config={
        "profile": "flux2_ae",
        "model_id": "checkpoints/native_tokenizers/flux2_ae/encoder.jit",
        "compute_dtype": "float32",
        "multicam": "per_camera",
        "num_cameras": 3,
        "camera_layout": "robotwin",
        "cache_mode": "off",
    },
    target_contract="flux2_ae_native_latents_framewise_block_mean",
    policy_grid=(12, 10),
    policy_camera_layout="robotwin",
)
AGIBOT_SINGLE_SPACE_PROFILES["agibot_wan_vae_latent"] = SingleSpaceProfile(
    name="agibot_wan_vae_latent",
    input_dim=48,
    native_grid=(14, 14),
    teacher_name="wan_vae_native_views",
    teacher_config={
        "model_id": "checkpoints/wan22_vae/Wan2.2_VAE.pth",
        "input_size": 224,
        "compute_dtype": "bfloat16",
        "multicam": "per_camera",
        "num_cameras": 3,
        "camera_layout": "robotwin",
        "cache_mode": "off",
    },
    target_contract="wan22_vae_native_latents_independent_cameras",
    policy_grid=(12, 10),
    policy_camera_layout="robotwin",
)

AGIBOT_SINGLE_SPACE_PROFILES["agibot_vjepa21_self"] = replace(
    AGIBOT_SINGLE_SPACE_PROFILES["agibot_vjepa21"], name="agibot_vjepa21_self", contract_name="agibot_vjepa21"
)

NATIVE_SINGLE_SPACE_PROFILES = {
    name: SingleSpaceProfile(
        name=name,
        input_dim=spec.channels,
        native_grid=(spec.grid_size, spec.grid_size),
        teacher_name="native_tokenizer",
        teacher_config={"profile": name, "compute_dtype": spec.compute_dtype},
        target_contract=spec.temporal_mode,
    )
    for name, spec in NATIVE_TOKENIZER_PROFILES.items()
}

PCA32_LATENT_SINGLE_SPACE_PROFILES = {
    "wan_vae_latent": replace(SINGLE_SPACE_PROFILES["wan_vae"], name="wan_vae_latent"),
    "flux2_ae_latent": SingleSpaceProfile(
        name="flux2_ae_latent",
        input_dim=128,
        native_grid=(16, 16),
        teacher_name="native_tokenizer_latent",
        teacher_config={
            "profile": "flux2_ae",
            "model_id": "checkpoints/native_tokenizers/flux2_ae/encoder.jit",
            "compute_dtype": "float32",
        },
        target_contract="flux2_ae_native_latents_framewise_block_mean",
    ),
}


ALL_SINGLE_SPACE_PROFILES = {
    **SINGLE_SPACE_PROFILES,
    **AGIBOT_SINGLE_SPACE_PROFILES,
    **NATIVE_SINGLE_SPACE_PROFILES,
    **PCA32_LATENT_SINGLE_SPACE_PROFILES,
}


def get_single_space_profile(name: str) -> SingleSpaceProfile:
    key = str(name).strip().lower()
    try:
        return ALL_SINGLE_SPACE_PROFILES[key]
    except KeyError as error:
        raise ValueError(
            f"Unknown single-space profile {name!r}; expected "
            f"{sorted(ALL_SINGLE_SPACE_PROFILES)}."
        ) from error


def derived_readout_channels(
    main: SingleSpaceProfile, readout: SingleSpaceProfile
) -> list[int]:
    """Channels of ``readout``'s targets inside ``main``'s, for a shared-forward cache build.

    Exact only for layer-concat teachers whose every per-layer step (post-LN, stream
    selection, temporal block mean) acts on that layer's own ``input_dim / layers`` block:
    both profiles must share the teacher, weights, stream and every other teacher setting,
    and the readout's layers must be a subset of the main profile's. Returns the readout's
    blocks in its own layer order.
    """
    if readout.name == main.name:
        raise ValueError("A derived readout must differ from the main profile.")
    main_config, readout_config = dict(main.teacher_config), dict(readout.teacher_config)
    main_layers = [int(x) for x in main_config.pop("feature_layers", ())]
    readout_layers = [int(x) for x in readout_config.pop("feature_layers", ())]
    main_config.pop("out_dim", None)
    readout_config.pop("out_dim", None)
    if (
        main.teacher_name is None
        or readout.teacher_name != main.teacher_name
        or _plain_contract_value(readout_config) != _plain_contract_value(main_config)
        or readout.native_grid != main.native_grid
        or readout.policy_grid != main.policy_grid
        or readout.policy_camera_layout != main.policy_camera_layout
        or readout.target_contract != main.target_contract
        or not main_layers
        or not readout_layers
        or len(set(main_layers)) != len(main_layers)
        or not set(readout_layers) <= set(main_layers)
        or main.input_dim % len(main_layers)
    ):
        raise ValueError(
            f"Profile {readout.name!r} is not a channel subset of {main.name!r}."
        )
    block = main.input_dim // len(main_layers)
    if readout.input_dim != block * len(readout_layers):
        raise ValueError(
            f"Profile {readout.name!r} width {readout.input_dim} is not {len(readout_layers)} x {block}."
        )
    channels: list[int] = []
    for layer in readout_layers:
        start = main_layers.index(layer) * block
        channels.extend(range(start, start + block))
    return channels


def validate_compressor_profile(profile: SingleSpaceProfile) -> None:
    if profile.name in NATIVE_SINGLE_SPACE_PROFILES:
        raise ValueError(
            "Native tokenizers use their released latent directly, without S-VAE "
            "or a projected cache. Select the space's `native` interface instead."
        )


def _plain_contract_value(value: Any) -> Any:
    """Normalize Hydra containers without importing OmegaConf in control-plane code."""
    if isinstance(value, Mapping):
        return {
            str(key): _plain_contract_value(item)
            for key, item in sorted(value.items(), key=lambda item: str(item[0]))
        }
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_plain_contract_value(item) for item in value]
    return value


def validate_profile_teacher_config(
    profile: SingleSpaceProfile,
    *,
    teacher_name: str | None,
    teacher_config: Mapping[str, Any],
) -> None:
    """Check that a configured encoder matches its profile (the weights path may differ)."""
    if profile.teacher_name is None:
        if teacher_name is not None or teacher_config:
            raise ValueError(
                f"Profile {profile.name!r} uses Wan VAE and must not configure a teacher."
            )
        return
    if str(teacher_name) != profile.teacher_name:
        raise ValueError(
            "Single-space teacher name disagrees with the profile: "
            f"{teacher_name!r} != {profile.teacher_name!r}."
        )
    actual = _plain_contract_value(dict(teacher_config))
    expected = _plain_contract_value(dict(profile.teacher_config))
    actual.pop("model_id", None)
    expected.pop("model_id", None)
    if actual != expected:
        keys = sorted(set(actual) | set(expected))
        mismatched = [key for key in keys if actual.get(key) != expected.get(key)]
        details = {
            key: {"actual": actual.get(key), "expected": expected.get(key)}
            for key in mismatched
        }
        raise ValueError(
            f"Encoder settings of profile {profile.name!r} differ from the profile: {details}."
        )


def check_recorded_profile(
    recorded: Any,
    profile: SingleSpaceProfile,
    *,
    what: str,
) -> None:
    """Check a profile recorded in a file (``profile_contract`` form): same name and width."""
    expected_name = profile.contract_name or profile.name
    if not isinstance(recorded, Mapping):
        raise ValueError(f"{what} records no profile; expected {expected_name!r}.")
    if recorded.get("name") != expected_name:
        raise ValueError(
            f"{what} was built for profile {recorded.get('name')!r}, not {expected_name!r}."
        )
    if "input_dim" in recorded and int(recorded["input_dim"]) != int(profile.input_dim):
        raise ValueError(
            f"{what} was built for {recorded['input_dim']}-D features; profile "
            f"{expected_name!r} has {profile.input_dim}-D features."
        )


def profile_contract(profile: SingleSpaceProfile) -> dict[str, Any]:
    contract = {
        "name": profile.contract_name or profile.name,
        "input_dim": profile.input_dim,
        "native_grid_per_view": list(profile.native_grid),
        "num_views": profile.num_views,
        "teacher_name": profile.teacher_name,
        "teacher_config": dict(profile.teacher_config),
        "target_contract": profile.target_contract,
    }
    if profile.policy_grid is not None:
        contract["policy_grid"] = list(profile.policy_grid)
        contract["policy_camera_layout"] = profile.policy_camera_layout
        contract["normalization_grid"] = "post_pool"
    if profile.name in NATIVE_TOKENIZER_PROFILES:
        contract["native_tokenizer"] = NATIVE_TOKENIZER_PROFILES[profile.name].contract()
    return contract
