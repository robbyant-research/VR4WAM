# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Native AE contracts, separate from the learned S-VAE interfaces."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class NativeTokenizerProfile:
    name: str
    model_id: str
    channels: int
    spatial_factor: int
    temporal_mode: str
    scaling: str
    input_size: int = 256
    compute_dtype: str = "bfloat16"

    @property
    def grid_size(self) -> int:
        return self.input_size // self.spatial_factor

    def contract(self) -> dict:
        return {
            **asdict(self),
            "format": "fastwam_native_tokenizer_v1",
            "input_range": [-1, 1],
            "resize": "bilinear_align_corners_false_antialias",
            "cameras": "independent_horizontal_pair",
            "policy_grid": "adaptive_avg_per_view",
            "current": "standalone_encode",
            "jit_execution": "unoptimized",
        }


NATIVE_TOKENIZER_PROFILES = {
    "flux2_ae": NativeTokenizerProfile(
        name="flux2_ae",
        model_id="black-forest-labs/FLUX.2-dev",
        channels=128,
        spatial_factor=16,
        temporal_mode="framewise_block_mean",
        scaling="official_encode_mean_pack2x2_frozen_bn",
        compute_dtype="float32",
    ),
    "cosmos_ci": NativeTokenizerProfile(
        name="cosmos_ci",
        model_id="nvidia/Cosmos-Tokenize1-CI16x16-360p",
        channels=16,
        spatial_factor=16,
        temporal_mode="framewise_block_mean",
        scaling="official_encoder_no_extra_affine",
    ),
    "cosmos_cv": NativeTokenizerProfile(
        name="cosmos_cv",
        model_id="nvidia/Cosmos-Tokenize1-CV4x8x8-360p",
        channels=16,
        spatial_factor=8,
        temporal_mode="causal_video_1_plus_4k",
        scaling="official_encoder_no_extra_affine",
    ),
}


def get_native_tokenizer_profile(name: str) -> NativeTokenizerProfile:
    try:
        return NATIVE_TOKENIZER_PROFILES[str(name)]
    except KeyError as error:
        raise ValueError(f"Unknown native tokenizer profile: {name!r}.") from error
