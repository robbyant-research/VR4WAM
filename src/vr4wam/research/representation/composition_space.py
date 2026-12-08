# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Frozen visual states shared by the two-space coupling (composition) methods."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch

from vr4wam.research.injection.teachers.single_space_repa import (
    load_video_latent_dataset_contract,
)
from vr4wam.research.representation.single_space import (
    build_profile_teacher,
    encode_profile_current,
    encode_profile_targets,
    project_pca_to_policy_canvas,
)
from vr4wam.research.representation.single_space_state_cache import (
    PROJECTED_DTYPE,
    ProjectedStateCache,
    check_projection_artifact,
    load_single_space_projection,
    projected_cache_description,
)
from vr4wam.research.single_space_profiles import get_single_space_profile
from vr4wam.utils.video_latent_cache import CACHE_INDEX_KEY


class FrozenCompositionSpace:
    """Read frozen training targets, loading the online source only for policy use.

    This is intentionally not an nn.Module: the frozen encoder and its PCA/S-VAE are
    not part of the policy checkpoint; every run loads them from their files.
    """

    state_dim = 32
    target_grid = (3, 7, 14)

    def __init__(
        self,
        profile_name: str,
        encoder_artifact: str,
        cache_dir: str | None = None,
        dataset_contract_cache_dir: str | None = None,
        target_mode: str = "cache",
        projection_kind: str = "semantic_vae",
    ) -> None:
        if target_mode not in {"cache", "online"}:
            raise ValueError("Composition target_mode must be cache or online.")
        if target_mode == "online" and (cache_dir or dataset_contract_cache_dir):
            raise ValueError("Online composition targets do not consume a cache.")
        self.target_mode = target_mode
        self.projection_kind = projection_kind
        self.profile = get_single_space_profile(profile_name)
        if self.profile.teacher_name is None:
            raise ValueError("Native Wan VAE does not use FrozenCompositionSpace.")
        self.target_grid = (3, *(self.profile.policy_grid or (7, 14)))
        if projection_kind not in {"pca", "semantic_vae"}:
            raise ValueError("A composition space uses a 32-D PCA or S-VAE interface.")
        with torch.random.fork_rng(devices=[]):
            self.encoder = load_single_space_projection(
                encoder_artifact, mode=projection_kind
            )
        metadata = check_projection_artifact(self.encoder, profile=self.profile)
        if self.encoder.output_dim != self.state_dim:
            raise ValueError("Two-space composition requires a frozen 32D interface.")
        if projection_kind == "semantic_vae" and (
            self.encoder.num_views != self.profile.num_views
            or self.encoder.view_layout != "horizontal"
            or self.encoder.output_view_layout != self.profile.policy_camera_layout
            or self.encoder.resample_mode != "adaptive_avg"
        ):
            raise ValueError(
                "Composition encoder has a different camera/grid contract."
            )
        if projection_kind == "semantic_vae" and self.profile.policy_grid is not None:
            if not self.encoder.normalize_after_resample:
                raise ValueError(
                    "Composition encoder requires post-pool normalization."
                )
            # Match the train-only statistics exported by train_single_space_svae.
            expected_stats = {
                "latent_stat_space": "post_pool_policy_grid",
                "latent_stat_split": "train",
                "latent_stat_weighting": "global_final_tokens",
                "policy_grid": list(self.profile.policy_grid),
                "output_view_layout": self.profile.policy_camera_layout,
                "normalize_after_resample": True,
            }
            for key, value in expected_stats.items():
                if metadata.get(key) != value:
                    raise ValueError(
                        f"Composition encoder post-pool statistics {key} mismatch."
                    )
        objective = metadata.get("stage1_objective")
        if projection_kind == "semantic_vae" and objective is not None and objective != "visual_reconstruction_plus_kl":
            raise ValueError("Composition requires the visual-only S-VAE artifact.")
        if projection_kind == "pca" and not self.encoder._has_output_calibration:
            raise ValueError("Composition PCA requires training-set output calibration.")
        self.encoder = self.encoder.to(dtype=PROJECTED_DTYPE)
        if bool(cache_dir) != bool(dataset_contract_cache_dir):
            raise ValueError(
                "Target cache and dataset-index contract are required together."
            )
        self.cache_dir = cache_dir
        self.dataset_contract_cache_dir = dataset_contract_cache_dir
        self._cache: ProjectedStateCache | None = None
        self._teacher = None
        self._teacher_device: torch.device | None = None
        # Set by attach_sampled_state_cache: training samples then carry this space's
        # cached state under this key; validation and inference samples never do.
        self.sampled_state_key: str | None = None

    def prepare_cache(self) -> None:
        if not self.cache_dir or not self.dataset_contract_cache_dir:
            raise RuntimeError("Training composition states require a projected cache.")
        dataset = load_video_latent_dataset_contract(self.dataset_contract_cache_dir)
        expected = projected_cache_description(
            profile=self.profile,
            dataset_contract=dataset,
            latent_dim=self.state_dim,
            target_grid=self.target_grid,
            projection_kind=self.projection_kind,
        )
        cache = ProjectedStateCache(Path(self.cache_dir), expected=expected)
        if len(cache) != int(dataset["dataset_length"]):
            raise ValueError(
                "Composition target cache does not cover the active dataset."
            )
        if any(
            shard["shape"] != [*self.target_grid, self.state_dim]
            for shard in cache.shards
        ):
            raise ValueError("Composition cache shard shape differs from its grid.")
        self._cache = cache

    @torch.no_grad()
    def targets(self, sample: dict, video_meta: dict, *, device, dtype) -> torch.Tensor:
        if tuple(video_meta["grid_size"]) != self.target_grid:
            raise ValueError(
                f"Composition targets require the profile grid {self.target_grid}."
            )
        batch_size = int(video_meta["batch_size"])
        if self.sampled_state_key is not None and f"{self.sampled_state_key}/outside_prefix" in sample:
            raise KeyError(
                "A window outside the sampled cache prefix reached training; this run's sampler, "
                "budget or dataset differs from the cache."
            )
        if self.sampled_state_key is not None and self.sampled_state_key in sample:
            if self.target_mode != "online":
                raise ValueError("Sampled states replace online training encoding only.")
            states = sample[self.sampled_state_key]
            expected = (batch_size, self.target_grid[0] * self.target_grid[1] * self.target_grid[2],
                        self.state_dim)
            if not isinstance(states, torch.Tensor) or tuple(states.shape) != expected:
                raise ValueError(f"Sampled composition states must be {expected}.")
            # Rows were stored as the online path returns them (projected dtype).
            return states.to(device=device, dtype=PROJECTED_DTYPE).to(dtype=dtype).contiguous()
        if self.target_mode == "online":
            device = torch.device(device)
            # Lazy teacher initialization must not consume the policy's noise RNG.
            with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                self._load_teacher(device)
            raw = encode_profile_targets(
                self.profile, sample, teacher=self._teacher, device=device
            )
            states = self._project(raw, self.target_grid, device=device)
            if states.shape != (batch_size, 3 * self.target_grid[1] * self.target_grid[2], 32):
                raise ValueError("Online composition target shape differs from its profile.")
            return states.to(dtype=PROJECTED_DTYPE).to(dtype=dtype).contiguous()
        indices = sample.get(CACHE_INDEX_KEY)
        if isinstance(indices, torch.Tensor):
            indices = indices.detach().cpu().reshape(-1).tolist()
        elif not isinstance(indices, Sequence) or isinstance(indices, (str, bytes)):
            indices = [] if indices is None else [indices]
        if len(indices) != batch_size:
            raise ValueError(
                "Composition targets require one actual dataset index per sample."
            )
        if self._cache is None:
            self.prepare_cache()
        states = torch.stack([self._cache.get_row(int(index)) for index in indices])
        return states.reshape(batch_size, -1, self.state_dim).to(
            device=device, dtype=dtype, non_blocking=True
        )

    def _load_teacher(self, device: torch.device) -> None:
        if self._teacher is not None:
            if self._teacher_device != device:
                raise ValueError("Use one FrozenCompositionSpace per policy device.")
            return
        teacher = build_profile_teacher(self.profile, device=device)
        load = getattr(teacher, "load", None)
        if callable(load):
            load()
        teacher.eval().requires_grad_(False)
        self._teacher = teacher
        self._teacher_device = device

    def _project(self, raw, grid, *, device):
        self.encoder.to(device=device, dtype=PROJECTED_DTYPE)
        if self.projection_kind == "pca":
            # Reuse the PCA fit's FP32 project -> per-camera pool -> calibrate order.
            with torch.autocast(device_type=device.type, enabled=False):
                return project_pca_to_policy_canvas(
                    self.encoder, raw.to(device=device, dtype=torch.float32),
                    profile=self.profile, target_grid=grid,
                )
        native_grid = self.profile.native_canvas_grid(grid[0])
        with torch.autocast(
            device_type=device.type, dtype=PROJECTED_DTYPE,
            enabled=device.type == "cuda",
        ):
            compressed = self.encoder.encode(
                raw.to(device=device, dtype=PROJECTED_DTYPE), grid_size=native_grid
            )
            return self.encoder.resample_tokens(
                compressed, source_grid=native_grid, target_grid=grid
            )

    @torch.no_grad()
    def current(
        self, input_image: torch.Tensor, grid_size, *, device, dtype
    ) -> torch.Tensor:
        grid = tuple(int(value) for value in grid_size)
        if grid != (1, *self.target_grid[1:]):
            raise ValueError(
                "Current composition state requires the profile grid "
                f"{(1, *self.target_grid[1:])}."
            )
        device = torch.device(device)
        self._load_teacher(device)
        raw = encode_profile_current(
            self.profile,
            input_image.to(device=device),
            teacher=self._teacher,
            device=device,
        )
        compressed = self._project(raw, grid, device=device)
        return compressed.to(dtype=PROJECTED_DTYPE).to(dtype=dtype).contiguous()
