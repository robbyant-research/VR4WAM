#!/usr/bin/env python3
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Train the fixed single-space S-VAE, optionally with train-only chunk IDM."""

from __future__ import annotations

import contextlib
import copy
import json
import logging
import math
import os
import random
import shutil
import uuid
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Subset

from vr4wam.research.representation.camera_state_layout import pool_robotwin_rows
from vr4wam.research.representation.semantic_vae import (
    FrozenSemanticVAEEncoder,
    SemanticFeatureVAE,
)
from vr4wam.research.representation.single_space import get_single_space_profile
from vr4wam.research.representation.single_space_idm import (
    ChunkInverseDynamicsHead,
    SingleSpaceIDMTask,
    chunk_inverse_dynamics_per_window,
    single_space_idm_stage1_loss,
)
from vr4wam.research.representation.single_space_state_cache import (
    META_FILENAME,
    RAW_ACTION_FORMAT,
    RawFeatureDataset,
    RawFeatureIDMDataset,
    collate_raw_feature_idm,
    validate_raw_feature_cache,
)
from vr4wam.research.single_space_profiles import (
    AGIBOT_SINGLE_SPACE_PROFILES,
    SINGLE_SPACE_CHUNK_IDM_DEFAULT_HEAD_TYPE,
    SINGLE_SPACE_CHUNK_IDM_HEAD_TYPES,
    SINGLE_SPACE_LATENT_DIMS,
    SINGLE_SPACE_STAGE1_EPOCHS,
    check_recorded_profile,
    profile_contract,
    single_space_chunk_idm_contract,
    validate_compressor_profile,
    validate_single_space_chunk_idm_head_type,
    validate_single_space_chunk_idm_treatment,
    validate_single_space_idm_weight,
    validate_single_space_latent_dim,
)
from vr4wam.research.svae_schedule import (
    LR_SCHEDULE_COSINE_FLOOR_0P9,
    LR_SCHEDULES,
    resolve_svae_schedule,
    svae_lr_scale,
    validate_svae_study,
)

LOGGER = logging.getLogger("single_space_svae")
STAGE1_PROTOCOL = "single_space_visual_svae_stage1_v5"
SCHEDULED_STAGE1_PROTOCOL = "single_space_visual_svae_stage1_scheduled_v1"
IDM_STAGE1_PROTOCOL = "single_space_visual_svae_chunk_idm_stage1_v2"
STAGE1_RESUME_FORMAT = "fastwam_single_space_svae_stage1_resume_v2"
EPOCH_EXPORT_FORMAT = "fastwam_single_space_svae_epoch_export_v1"
AGIBOT_PROFILES = frozenset(AGIBOT_SINGLE_SPACE_PROFILES)
AGIBOT_EXPORT_EPOCHS = (30, 100, 200)
_EPOCH_OUTPUTS = (
    "checkpoint_final.pt",
    "checkpoint_resume.pt",
    "encoder.pt",
    "latent_stats.pt",
    "encoder_manifest.json",
)


def _resolve_profile_training_options(args, profile) -> None:
    agibot = profile.name in AGIBOT_PROFILES
    if args.validation_batches is None:
        args.validation_batches = 0 if agibot else 64
    if args.validation_batches < 0:
        raise ValueError(
            "Validation batches must be non-negative; zero means full validation."
        )
    if args.latent_stats_batch_size is None and agibot:
        args.latent_stats_batch_size = 32
    if args.latent_stats_batch_size is not None and args.latent_stats_batch_size <= 0:
        raise ValueError("Latent-stat batch size must be positive.")
    if args.latent_dim is None:
        args.latent_dim = 32  # the width the svae interface of configs/space/*.yaml reads
    if agibot:
        validate_single_space_chunk_idm_treatment(
            profile_name=profile.name,
            latent_dim=args.latent_dim,
            weight=args.idm_weight,
        )
        if (
            args.epochs != 200
            or args.scheduler_epochs not in (None, 200)
            or args.lr_schedule != LR_SCHEDULE_COSINE_FLOOR_0P9
            or args.latent_dim != 32
        ):
            raise ValueError(
                "AgiBot profiles require S-VAE32, 200 epochs and the shared "
                "200-epoch cosine_floor_0p9 schedule."
            )
        # An explicit matching horizon is the same scientific contract.
        args.scheduler_epochs = None
        if args.kl_warmup_epochs is None:
            args.kl_warmup_epochs = 10
        if not args.export_epochs and args.idm_weight == 0.0:
            args.export_epochs = list(AGIBOT_EXPORT_EPOCHS)
        expected_exports = [] if args.idm_weight > 0.0 else list(AGIBOT_EXPORT_EPOCHS)
        if args.kl_warmup_epochs != 10 or sorted(args.export_epochs) != expected_exports:
            raise ValueError(
                "AgiBot profiles require KL warmup 10ep; visual-only exports 30/100/200ep, "
                "IDM exports only the terminal codec."
            )
    if len(set(args.export_epochs)) != len(args.export_epochs) or any(
        epoch <= 0 or epoch > args.epochs for epoch in args.export_epochs
    ):
        raise ValueError("Export epochs must be unique and within the training run.")
    args.export_epochs = sorted(args.export_epochs)
    if args.export_epochs and args.idm_weight > 0:
        raise ValueError("Intermediate exports require visual-only S-VAE training.")
    if args.kl_warmup_epochs is not None and not (
        0 <= args.kl_warmup_epochs <= (args.scheduler_epochs or args.epochs)
    ):
        raise ValueError("KL warmup epochs must be within the optimizer schedule.")


def _kl_warmup_updates(*, args, updates_per_epoch: int, scheduler_updates: int) -> int:
    epochs = getattr(args, "kl_warmup_epochs", None)
    return max(
        1,
        int(0.2 * scheduler_updates)
        if epochs is None
        else int(epochs) * updates_per_epoch,
    )


def _post_pool_stats_metadata(profile) -> dict[str, Any]:
    if profile is None or getattr(profile, "policy_grid", None) is None:
        return {}
    if profile.policy_camera_layout != "robotwin" or profile.num_views != 3:
        raise ValueError("Post-pool calibration requires the three-camera layout.")
    return {
        "latent_stat_space": "post_pool_policy_grid",
        "latent_stat_split": "train",
        "latent_stat_weighting": "global_final_tokens",
        "policy_grid": list(profile.policy_grid),
        "output_view_layout": "robotwin",
        "normalize_after_resample": True,
    }


def _init_distributed() -> tuple[int, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not torch.cuda.is_available():
        raise RuntimeError("Single-space S-VAE training requires CUDA.")
    torch.cuda.set_device(local_rank)
    if world_size > 1 and not dist.is_initialized():
        # Rank zero verifies the full raw cache before the first collective.
        # Large AgiBot caches exceed NCCL's default ten-minute wait.
        dist.init_process_group(
            backend="nccl", init_method="env://", timeout=timedelta(minutes=60)
        )
    return rank, world_size, local_rank, torch.device("cuda", local_rank)


def _seed_everything(seed: int, rank: int) -> None:
    value = int(seed) + int(rank)
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)


def _atomic_torch_save(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{uuid.uuid4().hex}")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _atomic_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{uuid.uuid4().hex}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _raw_cache_summary(raw_cache_meta: dict[str, Any]) -> dict[str, Any]:
    """The fields of the raw feature cache that the S-VAE training run depends on."""
    return {
        "profile": raw_cache_meta["profile"]["name"],
        "train_windows": int(raw_cache_meta["train_windows"]),
        "validation_windows": int(raw_cache_meta["validation_windows"]),
        "rows_per_window": int(raw_cache_meta["rows_per_window"]),
        "dataset_seed": int(raw_cache_meta["dataset_seed"]),
    }


def _distributed_indices(length: int, rank: int, world_size: int) -> list[int]:
    """Shard evaluation rows exactly, without DistributedSampler padding."""
    return list(range(int(rank), int(length), int(world_size)))


def _train_sampler(dataset, *, profile_name, rank, world_size, seed):
    agibot = profile_name in AGIBOT_PROFILES
    if len(dataset) % world_size and not agibot:
        raise ValueError(
            "S-VAE training rows must divide the DDP world size exactly: "
            f"{len(dataset)} % {world_size} != 0."
        )
    return DistributedSampler(
        dataset, num_replicas=world_size, rank=rank, shuffle=True,
        seed=seed, drop_last=not agibot,
    )


def _accumulation_divisor(*, micro_step, loader_steps, accumulation, profile_name):
    if profile_name not in AGIBOT_PROFILES:
        return accumulation
    group_start = ((micro_step - 1) // accumulation) * accumulation
    return min(accumulation, loader_steps - group_start)


def _stage1_signature(
    *,
    profile,
    model: SemanticFeatureVAE,
    raw_cache_meta: dict[str, Any],
    args,
    world_size: int,
    optimizer_updates: int,
    scheduler_updates: int,
) -> dict[str, Any]:
    """Settings of this training run; a resumed or completed run must have the same."""
    signature = {
        "protocol": (
            IDM_STAGE1_PROTOCOL
            if float(args.idm_weight) > 0.0
            else (
                SCHEDULED_STAGE1_PROTOCOL
                if bool(args.explicit_schedule_contract)
                else STAGE1_PROTOCOL
            )
        ),
        "profile": profile_contract(profile),
        "architecture": model.architecture(),
        "raw_cache": _raw_cache_summary(raw_cache_meta),
        "epochs": int(args.epochs),
        "micro_batch": int(args.micro_batch),
        "world_size": int(world_size),
        "gradient_accumulation": int(args.gradient_accumulation),
        "effective_batch": int(args.micro_batch)
        * int(world_size)
        * int(args.gradient_accumulation),
        "learning_rate": float(args.learning_rate),
        "weight_decay": float(args.weight_decay),
        "kl_weight": float(args.kl_weight),
        "validation_batches": int(args.validation_batches),
        "seed": int(args.seed),
        "optimizer_updates": int(optimizer_updates),
    }
    kl_warmup_epochs = getattr(args, "kl_warmup_epochs", None)
    if bool(args.explicit_schedule_contract) or kl_warmup_epochs is not None:
        if bool(args.explicit_schedule_contract):
            signature["study"] = str(args.study)
        signature["schedule"] = {
            "lr_schedule": str(args.lr_schedule),
            "scheduler_epochs": int(args.scheduler_epochs),
            "scheduler_updates": int(scheduler_updates),
            "warmup_epochs": 1,
            "kl_warmup_fraction": 0.2,
        }
        if kl_warmup_epochs is not None:
            signature["schedule"].pop("kl_warmup_fraction")
            signature["schedule"]["kl_warmup_epochs"] = int(kl_warmup_epochs)
    if getattr(args, "export_epochs", ()):
        signature["export_epochs"] = list(args.export_epochs)
    if profile.name in AGIBOT_PROFILES:
        signature["training_posterior_readout"] = "sample"
        signature["latent_statistics"] = _post_pool_stats_metadata(profile)
        signature["row_sampling"] = "distributed_shuffle_pad_to_world_size"
        signature["partial_accumulation"] = "actual_microbatch_count"
    if float(args.idm_weight) > 0.0:
        action_contract = raw_cache_meta.get("action_sidecar")
        if not isinstance(action_contract, dict):
            raise ValueError("Chunk-IDM S-VAE training requires a raw-cache action sidecar.")
        signature["idm"] = single_space_chunk_idm_contract(
            weight=float(args.idm_weight),
            head_type=str(args.idm_head_type),
            warmup_fraction=float(args.idm_warmup_fraction),
            action_dim=int(action_contract["action_dim"]),
            action_horizon=int(action_contract["horizon"]),
            hidden_dim=int(args.idm_hidden_dim),
            num_layers=int(args.idm_num_layers),
            num_heads=int(args.idm_num_heads),
            num_views=int(profile.num_views),
        )
    return signature


def _validate_idm_cache_contract(
    *, profile, raw_cache_meta: dict[str, Any]
) -> dict[str, Any]:
    action_contract = raw_cache_meta.get("action_sidecar")
    if not isinstance(action_contract, dict):
        raise ValueError("Chunk-IDM requires a raw cache built with action sidecars.")
    expected_slots = 3
    expected_transitions = expected_slots - 1
    expected_rows = expected_slots * int(profile.num_views)
    expected_values = {
        "format": RAW_ACTION_FORMAT,
        "horizon": 32,
        "normalization": "dataset_processor_normalized_action",
        "state_slots": expected_slots,
        "actions_per_transition": 16,
        "padding": "action_is_pad_and_action_dim_is_pad",
    }
    mismatches = {
        key: (expected, action_contract.get(key))
        for key, expected in expected_values.items()
        if action_contract.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"Chunk-IDM action sidecar contract mismatch: {mismatches}.")
    if int(raw_cache_meta.get("rows_per_window", -1)) != expected_rows:
        raise ValueError(
            "Chunk-IDM requires exactly three state slots for every configured view."
        )
    horizon = int(action_contract.get("horizon", 0))
    actions_per_transition = int(action_contract.get("actions_per_transition", 0))
    if (
        horizon <= 0
        or horizon % expected_transitions
        or actions_per_transition != horizon // expected_transitions
    ):
        raise ValueError(
            "Chunk-IDM action horizon must split exactly across the two state "
            "transitions."
        )
    if int(action_contract.get("action_dim", 0)) <= 0:
        raise ValueError("Chunk-IDM action dimension must be positive.")
    target_contract = action_contract.get("target_contract")
    if not isinstance(target_contract, dict):
        raise TypeError("Chunk-IDM sidecar does not describe its normalized actions.")
    if target_contract.get("source") != "VR4WAMProcessor.normalized_action":
        raise ValueError("Chunk-IDM sidecar has the wrong action-target source.")
    stats = target_contract.get("normalization_stats")
    if not isinstance(stats, dict) or not str(stats.get("path", "")):
        raise ValueError("Chunk-IDM sidecar does not record its normalization statistics.")
    processor = target_contract.get("processor")
    required_processor_fields = {
        "_target_",
        "action_output_dim",
        "action_state_transforms",
        "action_state_merger",
        "delta_action_dim_mask",
        "use_stepwise_action_norm",
        "norm_default_mode",
        "norm_exception_mode",
    }
    if (
        not isinstance(processor, dict)
        or not required_processor_fields.issubset(processor)
        or int(processor.get("action_output_dim", 0))
        != int(action_contract["action_dim"])
    ):
        raise ValueError("Chunk-IDM action processor/dimension contract mismatch.")
    if target_contract.get("action_shape_meta") is None:
        raise ValueError("Chunk-IDM sidecar has no action shape contract.")
    return action_contract


def _validate_stage1_complete(
    output_dir: Path,
    *,
    expected_signature: dict[str, Any],
) -> dict[str, Any]:
    complete_path = output_dir / "COMPLETE.json"
    payload = json.loads(complete_path.read_text(encoding="utf-8"))
    if payload.get("signature") != expected_signature:
        raise ValueError("Existing S-VAE training run has other settings than this run.")
    outputs = payload.get("outputs")
    if not isinstance(outputs, list) or not outputs:
        raise ValueError("Existing S-VAE training completion lists no outputs.")
    for name in outputs:
        path = output_dir / str(name)
        if not path.is_file():
            raise ValueError(f"Existing S-VAE training output is missing: {path}")
    for epoch in expected_signature.get("export_epochs", ()):
        _validate_epoch_export(
            output_dir / f"epoch_{epoch:03d}",
            signature=expected_signature,
            epoch=epoch,
        )
    return payload


def _rank0_validate_or_raise(rank: int, function) -> Any:
    payload: list[Any] = [None]
    if rank == 0:
        try:
            payload[0] = {"value": function(), "error": None}
        except Exception as error:
            payload[0] = {"value": None, "error": f"{type(error).__name__}: {error}"}
    if dist.is_initialized():
        dist.broadcast_object_list(payload, src=0)
    result = payload[0]
    if not isinstance(result, dict) or result.get("error"):
        raise RuntimeError(
            "Rank-zero lifecycle validation failed: "
            f"{None if not isinstance(result, dict) else result.get('error')}"
        )
    return result.get("value")


def _capture_rng_state(device: torch.device) -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def _restore_rng_state(state: dict[str, Any], device: torch.device) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


@contextlib.contextmanager
def _preserve_training_rng(model: nn.Module, device: torch.device):
    state = _capture_rng_state(device)
    modes = [(module, module.training) for module in model.modules()]
    try:
        yield
    finally:
        for module, training in modes:
            module.training = training
        _restore_rng_state(state, device)


def _gather_rng_states(
    *,
    rank: int,
    world_size: int,
    device: torch.device,
) -> list[dict[str, Any]] | None:
    local = _capture_rng_state(device)
    if not dist.is_initialized():
        return [local]
    gathered: list[Any] | None = [None] * world_size if rank == 0 else None
    dist.gather_object(local, gathered, dst=0)
    return gathered


def _lr_scale(
    step: int,
    *,
    total_steps: int,
    warmup_steps: int,
    schedule: str = LR_SCHEDULE_COSINE_FLOOR_0P9,
) -> float:
    return svae_lr_scale(
        step,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        schedule=schedule,
    )


def _unwrapped(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, DistributedDataParallel) else model


def _codec(model: nn.Module) -> SemanticFeatureVAE:
    result = _unwrapped(model)
    if isinstance(result, SingleSpaceIDMTask):
        return result.codec
    if isinstance(result, SemanticFeatureVAE):
        return result
    raise TypeError(
        "Expected SemanticFeatureVAE or SingleSpaceIDMTask after unwrapping."
    )


def _visual_losses(model, output, tokens):
    return _codec(model).reconstruction_losses(output, tokens, cosine_weight=1.0, spectral_weight=0.01)


@torch.no_grad()
def _validation(
    model: nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    max_batches: int,
) -> dict[str, float]:
    model.eval()
    sums = torch.zeros(6, dtype=torch.float64, device=device)
    for batch_index, tokens in enumerate(loader):
        if int(max_batches) > 0 and batch_index >= int(max_batches):
            break
        tokens = tokens.to(device=device, dtype=torch.bfloat16, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            output = model(tokens, sample_posterior=False)
        losses = _visual_losses(model, output, tokens)
        batch_size = int(tokens.shape[0])
        values = [
            losses["reconstruction"],
            losses["mse"],
            losses["cosine"],
            losses["spectral"],
            losses["kl"],
        ]
        sums[:5] += torch.tensor(
            [float(value.item()) * batch_size for value in values],
            device=device,
            dtype=torch.float64,
        )
        sums[5] += batch_size
    if dist.is_initialized():
        dist.all_reduce(sums, op=dist.ReduceOp.SUM)
    count = sums[5].clamp_min(1.0)
    names = ("reconstruction", "mse", "cosine", "spectral", "kl")
    return {
        name: float((sums[index] / count).item()) for index, name in enumerate(names)
    }


@torch.no_grad()
def _idm_validation(
    task: SingleSpaceIDMTask,
    loader: DataLoader,
    *,
    device: torch.device,
    max_batches: int,
) -> dict[str, float]:
    task.eval()
    sums = torch.zeros(2, dtype=torch.float64, device=device)
    for batch_index, batch in enumerate(loader):
        if int(max_batches) > 0 and batch_index >= int(max_batches):
            break
        window_tokens = batch["window_tokens"].to(
            device=device, dtype=torch.bfloat16, non_blocking=True
        )
        actions = batch["action"].to(device=device, non_blocking=True)
        action_is_pad = batch["action_is_pad"].to(device=device, non_blocking=True)
        action_dim_is_pad = batch["action_dim_is_pad"].to(
            device=device, non_blocking=True
        )
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            predicted = task.predict_action(window_tokens)
        per_window = chunk_inverse_dynamics_per_window(
            predicted,
            actions,
            action_is_pad,
            action_dim_is_pad,
        )
        sums[0] += per_window.double().sum()
        sums[1] += int(per_window.numel())
    if dist.is_initialized():
        dist.all_reduce(sums, op=dist.ReduceOp.SUM)
    return {"idm": float((sums[0] / sums[1].clamp_min(1.0)).item())}


@torch.no_grad()
def _latent_stats(
    model: SemanticFeatureVAE,
    dataset: RawFeatureDataset,
    *,
    rank: int,
    world_size: int,
    device: torch.device,
    workers: int,
    profile=None,
    batch_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    pooled = bool(_post_pool_stats_metadata(profile))
    if pooled and getattr(dataset, "split", None) != "train":
        raise ValueError("Post-pool latent calibration requires the train split only.")
    indices = _distributed_indices(len(dataset), rank, world_size)
    local_dataset = Subset(
        dataset,
        indices,
    )
    loader = DataLoader(
        local_dataset,
        shuffle=False,
        batch_size=(32 if pooled else 1) if batch_size is None else int(batch_size),
        num_workers=int(workers),
        pin_memory=True,
        persistent_workers=int(workers) > 0,
        drop_last=False,
    )
    channel_sum = torch.zeros(model.latent_dim, dtype=torch.float64, device=device)
    channel_square_sum = torch.zeros_like(channel_sum)
    count = torch.zeros((), dtype=torch.float64, device=device)
    model.eval()
    # Match the frozen encoder used in policy training, including BF16 LayerNorm weights, without
    # changing the FP32 training parameters used after an intermediate export.
    calibration_model = (
        copy.deepcopy(model).to(device=device, dtype=torch.bfloat16)
        if pooled and device.type == "cuda"
        else model
    )
    offset = 0
    local_error = None
    try:
        for tokens in loader:
            row_count = int(tokens.shape[0])
            tokens = tokens.to(
                device=device,
                dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
                non_blocking=True,
            )
            with torch.autocast(
                device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                mean, _, _ = calibration_model.encode(tokens, sample_posterior=False)
            if pooled:
                mean = pool_robotwin_rows(
                    mean,
                    row_indices=torch.tensor(indices[offset : offset + row_count]),
                    source_grid=profile.native_grid,
                    target_grid=profile.policy_grid,
                )
            values = mean.double().reshape(-1, model.latent_dim)
            channel_sum += values.sum(dim=0)
            channel_square_sum += values.square().sum(dim=0)
            count += int(values.shape[0])
            offset += row_count
    except Exception as error:
        if not dist.is_initialized():
            raise
        local_error = f"rank={rank}: {type(error).__name__}: {error}"
    if dist.is_initialized():
        errors: list[Any] = [None] * world_size
        dist.all_gather_object(errors, local_error)
        if any(error is not None for error in errors):
            raise RuntimeError(f"Latent calibration failed: {errors}")
        for value in (channel_sum, channel_square_sum, count):
            dist.all_reduce(value, op=dist.ReduceOp.SUM)
    count_value = int(count.item())
    if count_value <= 0:
        raise RuntimeError("No S-VAE latent tokens were measured.")
    mean = channel_sum / count_value
    variance = channel_square_sum / count_value - mean.square()
    return (
        mean.float().cpu(),
        variance.clamp_min(1e-12).sqrt().float().cpu(),
        count_value,
    )


def _encoder_state(model: SemanticFeatureVAE) -> dict[str, torch.Tensor]:
    prefixes = ("encoder_input.", "encoder_blocks.", "encoder_norm.", "posterior.")
    return {
        name: value.detach().cpu().contiguous()
        for name, value in model.state_dict().items()
        if name.startswith(prefixes)
    }


def _export_encoder(
    *,
    model: SemanticFeatureVAE,
    checkpoint: Path,
    output: Path,
    profile,
    latent_mean: torch.Tensor,
    latent_std: torch.Tensor,
    token_count: int,
    stage1_objective: str,
    published_dir: Path | None = None,
) -> dict[str, Any]:
    stats_metadata = _post_pool_stats_metadata(profile)
    layout_kwargs = (
        {"output_view_layout": "robotwin", "normalize_after_resample": True}
        if stats_metadata
        else {}
    )
    encoder = FrozenSemanticVAEEncoder(
        input_dim=model.input_dim,
        latent_dim=model.latent_dim,
        model_dim=model.model_dim,
        num_layers=model.num_layers,
        num_heads=model.num_heads,
        intermediate_size=model.intermediate_size,
        num_views=profile.num_views,
        view_layout="horizontal",
        resample_mode="adaptive_avg",
        **layout_kwargs,
    )
    missing, unexpected = encoder.load_state_dict(_encoder_state(model), strict=False)
    if set(missing) != {"latent_mean", "latent_std"} or unexpected:
        raise ValueError(
            f"S-VAE encoder export mismatch: missing={missing}, unexpected={unexpected}."
        )
    encoder.set_latent_stats(mean=latent_mean, std=latent_std)
    artifact = {
        "format": FrozenSemanticVAEEncoder.artifact_format,
        "architecture": encoder.architecture(),
        "state_dict": {
            name: value.detach().cpu().contiguous()
            for name, value in encoder.state_dict().items()
            if name not in {"latent_mean", "latent_std"}
        },
        "stats": {
            "latent_mean": latent_mean.contiguous(),
            "latent_std": latent_std.contiguous(),
        },
        "metadata": {
            "source_checkpoint": str(
                checkpoint if published_dir is None else published_dir / checkpoint.name
            ),
            "profile": profile.name,
            "profile_contract": profile_contract(profile),
            "teacher_width": profile.input_dim,
            "native_grid_per_view": list(profile.native_grid),
            "num_views": profile.num_views,
            "target_contract": profile.target_contract,
            "stage1_objective": str(stage1_objective),
            "posterior_readout": "mean",
            "normalization": "per_channel_training_distribution_zscore",
            "spatial_resample": "adaptive_avg_per_view_after_svae",
            "latent_stat_token_count": int(token_count),
            **stats_metadata,
        },
    }
    _atomic_torch_save(artifact, output)
    loaded = FrozenSemanticVAEEncoder.from_artifact(output)
    if loaded.architecture() != encoder.architecture():
        raise RuntimeError("Exported S-VAE encoder failed architecture round-trip.")
    return {
        "artifact": str(
            output if published_dir is None else published_dir / output.name
        ),
        "architecture": encoder.architecture(),
        "profile": profile.name,
        "latent_std_mean": float(latent_std.mean().item()),
        "latent_std_min": float(latent_std.min().item()),
        "latent_std_max": float(latent_std.max().item()),
        "token_count": int(token_count),
    }


def _feature_checkpoint_payload(
    *, model, profile, epoch: int, update_step: int, best_validation: float
) -> dict[str, Any]:
    return {
        "format": "fastwam_semantic_feature_vae_v1",
        "architecture": model.architecture(),
        "state_dict": {
            name: value.detach().cpu().contiguous()
            for name, value in model.state_dict().items()
        },
        "epoch": int(epoch),
        "global_step": update_step,
        "best_validation": best_validation,
        "metadata": {
            "profile": profile.name,
            "teacher": profile.name,
            "teacher_width": profile.input_dim,
            "native_grid_per_view": list(profile.native_grid),
            "target_contract": profile.target_contract,
            "frame_sampling": "s0_s1_s2_equal_views",
        },
    }


def _latent_stats_payload(profile, mean, std, count: int) -> dict[str, Any]:
    return {
        "format": "fastwam_semantic_latent_stats_v1",
        "profile": profile.name,
        "latent_mean": mean,
        "latent_std": std,
        "token_count": count,
        "frame_sampling": "s0_s1_s2_equal_views",
        **_post_pool_stats_metadata(profile),
    }


def _validate_epoch_export(
    directory: Path,
    *,
    signature: dict[str, Any],
    epoch: int,
    history: list[dict[str, Any]] | None = None,
    resume_checkpoint: Path | None = None,
) -> dict[str, Any]:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if (
        manifest.get("format") != EPOCH_EXPORT_FORMAT
        or manifest.get("signature") != signature
        or manifest.get("epoch") != epoch
        or manifest.get("optimizer_step")
        != epoch * (signature["optimizer_updates"] // signature["epochs"])
    ):
        raise ValueError(f"Incompatible S-VAE epoch export: {directory}")
    if history is not None and manifest.get("history") != history[:epoch]:
        raise ValueError(
            f"S-VAE export belongs to a different training history: {directory}"
        )
    outputs = manifest.get("outputs")
    if not isinstance(outputs, list) or set(outputs) != set(_EPOCH_OUTPUTS):
        raise ValueError(f"Incomplete S-VAE epoch export: {directory}")
    for name in outputs:
        if not (directory / name).is_file():
            raise ValueError(f"Missing S-VAE epoch export file: {directory / name}")
    if resume_checkpoint is not None:
        # The export of the last completed epoch must come from the current resume state.
        state = torch.load(resume_checkpoint, map_location="cpu", weights_only=False)
        if not isinstance(state, dict) or int(state.get("epoch", -1)) != epoch:
            raise ValueError(
                f"S-VAE epoch export does not match the resume state: {directory}"
            )
    return manifest


def _validate_export_history(
    output_dir: Path,
    *,
    signature: dict[str, Any],
    completed_epoch: int,
    history: list[dict[str, Any]],
) -> None:
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("signature") != signature:
            raise ValueError("Existing S-VAE export run signature mismatch.")
    expected = {
        f"epoch_{epoch:03d}": epoch for epoch in signature.get("export_epochs", ())
    }
    for directory in output_dir.glob("epoch_*"):
        epoch = expected.get(directory.name)
        if epoch is None or epoch > completed_epoch:
            raise ValueError(f"S-VAE export has no matching resume state: {directory}")
        _validate_epoch_export(
            directory,
            signature=signature,
            epoch=epoch,
            history=history,
            resume_checkpoint=(
                output_dir / "checkpoint_resume.pt"
                if epoch == completed_epoch
                else None
            ),
        )
    for name, epoch in expected.items():
        # Only the last saved epoch can still be exported from the current weights.
        if epoch < completed_epoch and not (output_dir / name).is_dir():
            raise ValueError(f"Missing historical S-VAE export: {output_dir / name}")


def _export_epoch(
    *,
    model: SemanticFeatureVAE,
    dataset: RawFeatureDataset,
    profile,
    output_dir: Path,
    epoch: int,
    update_step: int,
    best_validation: float,
    history: list[dict[str, Any]],
    signature: dict[str, Any],
    rank: int,
    world_size: int,
    device: torch.device,
    workers: int,
    stats_batch_size: int | None = None,
) -> None:
    directory = output_dir / f"epoch_{epoch:03d}"
    resume_checkpoint = output_dir / "checkpoint_resume.pt"

    def already_exported() -> bool:
        if not directory.exists():
            return False
        _validate_epoch_export(
            directory,
            signature=signature,
            epoch=epoch,
            history=history,
            resume_checkpoint=resume_checkpoint,
        )
        return True

    # Both DataLoader iteration and encoder construction consume training RNGs.
    with _preserve_training_rng(model, device):
        if _rank0_validate_or_raise(rank, already_exported):
            return
        mean, std, count = _latent_stats(
            model,
            dataset,
            rank=rank,
            world_size=world_size,
            device=device,
            workers=workers,
            profile=profile,
            batch_size=stats_batch_size,
        )

        def publish() -> None:
            temporary = directory.with_name(f".{directory.name}.tmp.{uuid.uuid4().hex}")
            temporary.mkdir(parents=True)
            try:
                checkpoint = temporary / "checkpoint_final.pt"
                _atomic_torch_save(
                    _feature_checkpoint_payload(
                        model=model,
                        profile=profile,
                        epoch=epoch,
                        update_step=update_step,
                        best_validation=best_validation,
                    ),
                    checkpoint,
                )
                shutil.copyfile(resume_checkpoint, temporary / "checkpoint_resume.pt")
                _atomic_torch_save(
                    _latent_stats_payload(profile, mean, std, count),
                    temporary / "latent_stats.pt",
                )
                export = _export_encoder(
                    model=model,
                    checkpoint=checkpoint,
                    output=temporary / "encoder.pt",
                    published_dir=directory,
                    profile=profile,
                    latent_mean=mean,
                    latent_std=std,
                    token_count=count,
                    stage1_objective="visual_reconstruction_plus_kl",
                )
                _atomic_json(export, temporary / "encoder_manifest.json")
                _atomic_json(
                    {
                        "format": EPOCH_EXPORT_FORMAT,
                        "signature": signature,
                        "epoch": epoch,
                        "optimizer_step": update_step,
                        "history": history,
                        "encoder": export,
                        "outputs": list(_EPOCH_OUTPUTS),
                    },
                    temporary / "manifest.json",
                )
                os.rename(temporary, directory)
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)

        _rank0_validate_or_raise(rank, publish)


def _parse_args(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--latent-dim",
        type=int,
        choices=SINGLE_SPACE_LATENT_DIMS,
        default=None,
    )
    parser.add_argument("--epochs", type=int, default=SINGLE_SPACE_STAGE1_EPOCHS)
    parser.add_argument("--export-epochs", type=int, nargs="*", default=[])
    parser.add_argument("--kl-warmup-epochs", type=int, default=None)
    parser.add_argument(
        "--latent-stats-batch-size",
        type=int,
        default=None,
        help="Calibration rows per forward (default: 32 for AgiBot profiles, 1 otherwise).",
    )
    parser.add_argument(
        "--scheduler-epochs",
        type=int,
        default=None,
        help=(
            "Explicit optimizer-schedule horizon in epochs. When omitted, the "
            "horizon equals --epochs and the default S-VAE schedule contract is unchanged."
        ),
    )
    parser.add_argument(
        "--lr-schedule",
        choices=LR_SCHEDULES,
        default=LR_SCHEDULE_COSINE_FLOOR_0P9,
    )
    parser.add_argument("--study", default=None)
    parser.add_argument("--micro-batch", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-open-shards", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--kl-weight", type=float, default=1e-4)
    parser.add_argument("--idm-weight", type=float, default=0.0)
    parser.add_argument("--idm-warmup-fraction", type=float, default=0.2)
    parser.add_argument("--idm-hidden-dim", type=int, default=256)
    parser.add_argument("--idm-num-layers", type=int, default=2)
    parser.add_argument("--idm-num-heads", type=int, default=8)
    parser.add_argument(
        "--idm-head-type",
        choices=SINGLE_SPACE_CHUNK_IDM_HEAD_TYPES,
        default=SINGLE_SPACE_CHUNK_IDM_DEFAULT_HEAD_TYPE,
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--validation-batches",
        type=int,
        default=None,
        help="Per-rank batch limit; 0 means all (default: all for AgiBot profiles, 64 otherwise).",
    )
    parser.add_argument(
        "--stop-after-epoch", type=int, default=0, help=argparse.SUPPRESS
    )
    args = parser.parse_args(argv)
    profile = get_single_space_profile(args.profile)
    validate_compressor_profile(profile)
    try:
        args.idm_weight = validate_single_space_idm_weight(args.idm_weight)
        args.idm_head_type = validate_single_space_chunk_idm_head_type(
            args.idm_head_type
        )
        _resolve_profile_training_options(args, profile)
    except ValueError as error:
        parser.error(str(error))
    try:
        schedule_contract = resolve_svae_schedule(
            epochs=args.epochs,
            scheduler_epochs=args.scheduler_epochs,
            lr_schedule=args.lr_schedule,
        )
    except ValueError as error:
        parser.error(str(error))
    args.epochs = schedule_contract.epochs
    args.scheduler_epochs = schedule_contract.scheduler_epochs
    args.lr_schedule = schedule_contract.lr_schedule
    args.explicit_schedule_contract = schedule_contract.explicit
    try:
        args.study = validate_svae_study(args.study)
    except ValueError as error:
        parser.error(str(error))
    if args.study is not None and not args.explicit_schedule_contract:
        parser.error("--study requires an explicit S-VAE schedule contract.")
    if args.explicit_schedule_contract and args.study is None:
        parser.error("Explicit S-VAE schedule contracts require --study.")
    if not math.isfinite(float(args.idm_warmup_fraction)) or not (
        0.0 <= float(args.idm_warmup_fraction) <= 1.0
    ):
        parser.error("--idm-warmup-fraction must be finite and in [0, 1].")
    idm_enabled = args.idm_weight > 0.0
    if idm_enabled and args.explicit_schedule_contract:
        parser.error(
            "Explicit S-VAE schedule contracts are currently restricted to the "
            "visual-only S-VAE diagnostic."
        )
    return args, profile


def main() -> None:
    args, profile = _parse_args()
    idm_enabled = args.idm_weight > 0.0
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    rank, world_size, local_rank, device = _init_distributed()
    _seed_everything(args.seed, rank)
    latent_dim = validate_single_space_latent_dim(args.latent_dim)
    if idm_enabled:
        validate_single_space_chunk_idm_treatment(
            profile_name=profile.name,
            latent_dim=latent_dim,
            weight=args.idm_weight,
        )
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    complete_path = output_dir / "COMPLETE.json"
    raw_cache_meta = json.loads(
        (args.cache_dir / META_FILENAME).read_text(encoding="utf-8")
    )
    check_recorded_profile(
        raw_cache_meta.get("profile"), profile, what="Raw feature cache"
    )
    _rank0_validate_or_raise(rank, lambda: validate_raw_feature_cache(args.cache_dir))
    train_feature_dataset = RawFeatureDataset(
        args.cache_dir,
        split="train",
        expected_profile=profile.name,
        max_open_shards=args.max_open_shards,
    )
    validation_dataset = RawFeatureDataset(
        args.cache_dir,
        split="validation",
        expected_profile=profile.name,
        max_open_shards=args.max_open_shards,
    )
    train_dataset = (
        RawFeatureIDMDataset(
            args.cache_dir,
            split="train",
            expected_profile=profile.name,
            max_open_shards=args.max_open_shards,
        )
        if idm_enabled
        else train_feature_dataset
    )
    idm_validation_dataset = (
        RawFeatureIDMDataset(
            args.cache_dir,
            split="validation",
            expected_profile=profile.name,
            max_open_shards=args.max_open_shards,
        )
        if idm_enabled
        else None
    )
    train_sampler = _train_sampler(
        train_dataset, profile_name=profile.name,
        rank=rank, world_size=world_size, seed=args.seed,
    )
    if rank == 0:
        LOGGER.info(
            "S-VAE training rows=%d sampled_rows=%d padding=%d world_size=%d",
            len(train_dataset), train_sampler.total_size,
            max(0, train_sampler.total_size - len(train_dataset)), world_size,
        )
    validation_subset = Subset(
        validation_dataset,
        _distributed_indices(len(validation_dataset), rank, world_size),
    )
    loader_kwargs = {
        "batch_size": int(args.micro_batch),
        "num_workers": int(args.num_workers),
        "pin_memory": True,
        "persistent_workers": int(args.num_workers) > 0,
    }
    if profile.name in AGIBOT_PROFILES:
        # Raw rows are deterministic; worker seeding must not advance the model RNG
        # when a resumed run creates its loaders again.
        loader_kwargs["generator"] = torch.Generator().manual_seed(int(args.seed))
    train_loader = DataLoader(
        train_dataset,
        sampler=train_sampler,
        drop_last=True,
        collate_fn=collate_raw_feature_idm if idm_enabled else None,
        **loader_kwargs,
    )
    validation_loader = DataLoader(
        validation_subset,
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )
    idm_validation_loader = None
    if idm_validation_dataset is not None:
        anchor_indices = list(
            range(
                0,
                len(idm_validation_dataset),
                idm_validation_dataset.rows_per_window,
            )
        )
        local_anchor_positions = _distributed_indices(
            len(anchor_indices), rank, world_size
        )
        idm_validation_loader = DataLoader(
            Subset(
                idm_validation_dataset,
                [anchor_indices[position] for position in local_anchor_positions],
            ),
            shuffle=False,
            drop_last=False,
            collate_fn=collate_raw_feature_idm,
            **loader_kwargs,
        )
    model = SemanticFeatureVAE(
        input_dim=profile.input_dim, latent_dim=latent_dim, model_dim=768,
        num_layers=3, num_heads=12, intermediate_size=3072,
    )
    model = model.to(device=device)
    training_model: nn.Module = model
    if idm_enabled:
        action_contract = _validate_idm_cache_contract(
            profile=profile,
            raw_cache_meta=raw_cache_meta,
        )
        action_horizon = int(action_contract["horizon"])
        idm_head = ChunkInverseDynamicsHead(
            latent_dim=latent_dim,
            action_dim=int(action_contract["action_dim"]),
            grid_size=profile.native_grid,
            num_views=profile.num_views,
            num_transitions=2,
            actions_per_transition=action_horizon // 2,
            hidden_dim=int(args.idm_hidden_dim),
            num_layers=int(args.idm_num_layers),
            num_heads=int(args.idm_num_heads),
            head_type=args.idm_head_type,
        ).to(device=device)
        training_model = SingleSpaceIDMTask(model, idm_head).to(device=device)
    trainable: nn.Module = training_model
    if world_size > 1:
        trainable = DistributedDataParallel(
            training_model,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=False,
            find_unused_parameters=False,
        )
    accumulation = int(args.gradient_accumulation)
    if accumulation <= 0:
        raise ValueError("gradient_accumulation must be positive.")
    updates_per_epoch = math.ceil(len(train_loader) / accumulation)
    optimizer_updates = updates_per_epoch * int(args.epochs)
    scheduler_updates = updates_per_epoch * int(args.scheduler_epochs)
    warmup_updates = updates_per_epoch
    kl_warmup_updates = _kl_warmup_updates(
        args=args,
        updates_per_epoch=updates_per_epoch,
        scheduler_updates=scheduler_updates,
    )
    idm_warmup_updates = max(
        1, int(float(args.idm_warmup_fraction) * scheduler_updates)
    )
    optimizer = torch.optim.AdamW(
        trainable.parameters(),
        lr=float(args.learning_rate),
        betas=(0.9, 0.99),
        weight_decay=float(args.weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: _lr_scale(
            step,
            total_steps=scheduler_updates,
            warmup_steps=warmup_updates,
            schedule=args.lr_schedule,
        ),
    )
    stage1_signature = _stage1_signature(
        profile=profile,
        model=model,
        raw_cache_meta=train_feature_dataset.meta,
        args=args,
        world_size=world_size,
        optimizer_updates=optimizer_updates,
        scheduler_updates=scheduler_updates,
    )
    if complete_path.is_file():
        _rank0_validate_or_raise(
            rank,
            lambda: _validate_stage1_complete(
                output_dir,
                expected_signature=stage1_signature,
            ),
        )
        LOGGER.info("S-VAE training already complete and verified: %s", complete_path)
        if dist.is_initialized():
            dist.destroy_process_group()
        return
    update_step = 0
    best_validation = math.inf
    history: list[dict[str, Any]] = []
    start_epoch = 1
    resume_checkpoint = output_dir / "checkpoint_resume.pt"
    if resume_checkpoint.is_file():
        resume_payload = torch.load(
            resume_checkpoint,
            map_location="cpu",
            weights_only=False,
        )
        if resume_payload.get("signature") != stage1_signature:
            raise ValueError("S-VAE training resume has other settings than this run.")
        training_model.load_state_dict(resume_payload["model"], strict=True)
        optimizer.load_state_dict(resume_payload["optimizer"])
        scheduler.load_state_dict(resume_payload["scheduler"])
        update_step = int(resume_payload["optimizer_step"])
        best_validation = float(resume_payload["best_validation"])
        history = list(resume_payload["history"])
        completed_epoch = int(resume_payload["epoch"])
        rng_states = resume_payload.get("rng_states")
        if not isinstance(rng_states, list) or len(rng_states) != world_size:
            raise ValueError("S-VAE training resume RNG/world-size mismatch.")
        _restore_rng_state(rng_states[rank], device)
        start_epoch = completed_epoch + 1
        LOGGER.info(
            "Resuming S-VAE training at epoch=%d optimizer_step=%d",
            start_epoch,
            update_step,
        )
    if args.export_epochs:
        _rank0_validate_or_raise(
            rank,
            lambda: _validate_export_history(
                output_dir,
                signature=stage1_signature,
                completed_epoch=start_epoch - 1,
                history=history,
            ),
        )

    def write_manifest() -> None:
        manifest_payload = {
            "protocol": stage1_signature["protocol"],
            "profile": profile.name,
            "input_dim": profile.input_dim,
            "native_grid_per_view": list(profile.native_grid),
            "architecture": model.architecture(),
            "epochs": int(args.epochs),
            "global_micro_batch": int(args.micro_batch) * world_size,
            "gradient_accumulation": accumulation,
            "effective_batch": int(args.micro_batch) * world_size * accumulation,
            "optimizer_updates": optimizer_updates,
            "seed": int(args.seed),
            "raw_cache": str(args.cache_dir),
            "signature": stage1_signature,
        }
        if "schedule" in stage1_signature:
            manifest_payload["schedule"] = stage1_signature["schedule"]
        if args.latent_stats_batch_size is not None:
            manifest_payload["latent_stats_batch_size"] = args.latent_stats_batch_size
        if idm_enabled:
            manifest_payload["idm"] = stage1_signature["idm"]
        _atomic_json(manifest_payload, output_dir / "manifest.json")
        if args.export_epochs and history:
            _atomic_json(history, output_dir / "history.json")

    _rank0_validate_or_raise(rank, write_manifest)

    def export_epoch(epoch: int) -> None:
        _export_epoch(
            model=model,
            dataset=train_feature_dataset,
            profile=profile,
            output_dir=output_dir,
            epoch=epoch,
            update_step=update_step,
            best_validation=best_validation,
            history=history,
            signature=stage1_signature,
            rank=rank,
            world_size=world_size,
            device=device,
            workers=int(args.num_workers),
            stats_batch_size=args.latent_stats_batch_size,
        )

    if start_epoch - 1 in args.export_epochs:
        export_epoch(start_epoch - 1)
    for epoch in range(start_epoch, int(args.epochs) + 1):
        train_sampler.set_epoch(epoch - 1)
        trainable.train()
        optimizer.zero_grad(set_to_none=True)
        interval_total = 0.0
        interval_idm = 0.0
        interval_idm_windows = 0
        interval_batches = 0
        for micro_step, batch in enumerate(train_loader, start=1):
            if idm_enabled:
                tokens = batch["tokens"].to(
                    device=device, dtype=torch.bfloat16, non_blocking=True
                )
                idm_window_tokens = batch["window_tokens"].to(
                    device=device, dtype=torch.bfloat16, non_blocking=True
                )
                idm_actions = batch["action"].to(device=device, non_blocking=True)
                idm_action_is_pad = batch["action_is_pad"].to(
                    device=device, non_blocking=True
                )
                idm_action_dim_is_pad = batch["action_dim_is_pad"].to(
                    device=device, non_blocking=True
                )
                rows_per_window = int(batch["rows_per_window"].item())
            else:
                tokens = batch.to(
                    device=device, dtype=torch.bfloat16, non_blocking=True
                )
                idm_window_tokens = None
            should_step = micro_step % accumulation == 0 or micro_step == len(
                train_loader
            )
            sync_context = (
                contextlib.nullcontext()
                if should_step or not isinstance(trainable, DistributedDataParallel)
                else trainable.no_sync()
            )
            with sync_context:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    if idm_enabled:
                        task_output = trainable(
                            tokens,
                            idm_window_tokens=idm_window_tokens,
                            sample_posterior=True,
                        )
                        output = task_output.visual
                    else:
                        output = trainable(tokens, sample_posterior=True)
                    kl_scale = min(
                        1.0,
                        (update_step + 1) / kl_warmup_updates,
                    )
                    if idm_enabled:
                        idm_scale = min(
                            1.0,
                            (update_step + 1) / idm_warmup_updates,
                        )
                        objective = single_space_idm_stage1_loss(
                            task_output,
                            tokens,
                            idm_actions,
                            idm_action_is_pad,
                            idm_action_dim_is_pad,
                            row_batch_size=int(tokens.shape[0]),
                            rows_per_window=rows_per_window,
                            kl_weight=float(args.kl_weight),
                            kl_scale=kl_scale,
                            idm_weight=float(args.idm_weight),
                            idm_scale=idm_scale,
                        )
                        losses = objective.visual
                        loss = objective.total
                        idm_loss = objective.idm
                    else:
                        losses = _visual_losses(model, output, tokens)
                        loss = losses["reconstruction"] + (
                            float(args.kl_weight) * kl_scale * losses["kl"]
                        )
                        idm_loss = losses["reconstruction"].new_zeros(())
                    scaled_loss = loss / _accumulation_divisor(
                        micro_step=micro_step, loader_steps=len(train_loader),
                        accumulation=accumulation, profile_name=profile.name,
                    )
                scaled_loss.backward()
            interval_total += float(loss.detach().item())
            if idm_enabled:
                interval_idm += float(idm_loss.detach().item())
                interval_idm_windows += int(idm_actions.shape[0])
            interval_batches += 1
            if should_step:
                torch.nn.utils.clip_grad_norm_(trainable.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                update_step += 1
        validation = _validation(
            model,
            validation_loader,
            device=device,
            max_batches=args.validation_batches,
        )
        if idm_enabled:
            task = _unwrapped(trainable)
            if (
                not isinstance(task, SingleSpaceIDMTask)
                or idm_validation_loader is None
            ):
                raise TypeError("Chunk-IDM validation requires SingleSpaceIDMTask.")
            validation.update(
                _idm_validation(
                    task,
                    idm_validation_loader,
                    device=device,
                    max_batches=args.validation_batches,
                )
            )
        record = {
            "epoch": epoch,
            "optimizer_step": update_step,
            "train_total": interval_total / max(interval_batches, 1),
            "validation": validation,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        if idm_enabled:
            idm_statistics = torch.tensor(
                [interval_idm, float(interval_idm_windows), float(interval_batches)],
                device=device,
                dtype=torch.float64,
            )
            if dist.is_initialized():
                dist.all_reduce(idm_statistics, op=dist.ReduceOp.SUM)
            record["train_idm_row_objective"] = float(
                (idm_statistics[0] / idm_statistics[2].clamp_min(1.0)).item()
            )
            record["train_idm_windows"] = int(idm_statistics[1].item())
        history.append(record)
        best_validation = min(best_validation, validation["reconstruction"])
        if rank == 0:
            LOGGER.info("S-VAE epoch %s", json.dumps(record, sort_keys=True))
        _rank0_validate_or_raise(
            rank, lambda: _atomic_json(history, output_dir / "history.json")
        )
        rng_states = _gather_rng_states(
            rank=rank,
            world_size=world_size,
            device=device,
        )

        def save_resume(
            epoch=epoch,
            update_step=update_step,
            best_validation=best_validation,
            rng_states=rng_states,
        ) -> None:
            _atomic_torch_save(
                {
                    "format": STAGE1_RESUME_FORMAT,
                    "signature": stage1_signature,
                    "epoch": epoch,
                    "optimizer_step": update_step,
                    "best_validation": best_validation,
                    "history": history,
                    "model": {
                        name: value.detach().cpu().contiguous()
                        for name, value in training_model.state_dict().items()
                    },
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "rng_states": rng_states,
                },
                resume_checkpoint,
            )

        _rank0_validate_or_raise(rank, save_resume)
        if dist.is_initialized():
            dist.barrier()
        if epoch in args.export_epochs:
            export_epoch(epoch)
        if int(args.stop_after_epoch) == epoch:
            LOGGER.info(
                "Stopping S-VAE training cleanly after epoch %d for resume validation.", epoch
            )
            if dist.is_initialized():
                dist.destroy_process_group()
            return

    if dist.is_initialized():
        dist.barrier()
    unwrapped_training = _unwrapped(trainable)
    model = _codec(trainable)
    checkpoint = output_dir / "checkpoint_final.pt"

    def save_final_checkpoint() -> None:
        auxiliary = None
        if isinstance(unwrapped_training, SingleSpaceIDMTask):
            auxiliary = {
                "type": "chunk_inverse_dynamics",
                "architecture": unwrapped_training.inverse_dynamics.architecture(),
                "state_dict": {
                    name: value.detach().cpu().contiguous()
                    for name, value in (
                        unwrapped_training.inverse_dynamics.state_dict().items()
                    )
                },
                "discarded_before_stage2": True,
            }
        checkpoint_payload = _feature_checkpoint_payload(
            model=model,
            profile=profile,
            epoch=int(args.epochs),
            update_step=update_step,
            best_validation=best_validation,
        )
        if idm_enabled:
            checkpoint_payload["training_auxiliary"] = auxiliary
            checkpoint_payload["metadata"]["stage1_objective"] = (
                "visual_reconstruction_plus_kl_plus_chunk_idm"
            )
        _atomic_torch_save(checkpoint_payload, checkpoint)

    _rank0_validate_or_raise(rank, save_final_checkpoint)
    if dist.is_initialized():
        dist.barrier()
    if int(args.epochs) in args.export_epochs:
        terminal_stats = _rank0_validate_or_raise(
            rank,
            lambda: torch.load(
                output_dir / f"epoch_{args.epochs:03d}" / "latent_stats.pt",
                map_location="cpu",
                weights_only=True,
            ),
        )
        latent_mean = terminal_stats["latent_mean"]
        latent_std = terminal_stats["latent_std"]
        token_count = terminal_stats["token_count"]
    else:
        latent_mean, latent_std, token_count = _latent_stats(
            model,
            train_feature_dataset,
            rank=rank,
            world_size=world_size,
            device=device,
            workers=int(args.num_workers),
            profile=profile,
            batch_size=args.latent_stats_batch_size,
        )

    def finish() -> None:
        stats = output_dir / "latent_stats.pt"
        _atomic_torch_save(
            _latent_stats_payload(profile, latent_mean, latent_std, token_count),
            stats,
        )
        encoder_path = output_dir / "encoder.pt"
        export = _export_encoder(
            model=model,
            checkpoint=checkpoint,
            output=encoder_path,
            profile=profile,
            latent_mean=latent_mean,
            latent_std=latent_std,
            token_count=token_count,
            stage1_objective=(
                "visual_reconstruction_plus_kl_plus_chunk_idm"
                if idm_enabled
                else "visual_reconstruction_plus_kl"
            ),
        )
        _atomic_json(export, output_dir / "encoder_manifest.json")
        output_names = (
            "manifest.json",
            "history.json",
            "checkpoint_final.pt",
            "latent_stats.pt",
            "encoder.pt",
            "encoder_manifest.json",
        )
        output_names += tuple(
            f"epoch_{epoch:03d}/{name}"
            for epoch in args.export_epochs
            for name in (*_EPOCH_OUTPUTS, "manifest.json")
        )
        _atomic_json(
            {
                "protocol": stage1_signature["protocol"],
                "profile": profile.name,
                "signature": stage1_signature,
                "checkpoint": str(checkpoint),
                "encoder": export,
                "terminal_validation": history[-1]["validation"],
                "optimizer_updates": update_step,
                "outputs": list(output_names),
            },
            complete_path,
        )

    with (
        _preserve_training_rng(model, device)
        if args.export_epochs
        else contextlib.nullcontext()
    ):
        _rank0_validate_or_raise(rank, finish)
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
