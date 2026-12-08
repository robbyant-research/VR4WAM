#!/usr/bin/env python3
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Precompute exact frozen-Wan-VAE latents for VR4WAM training.

The output is consumed with ``video_latent_cache.mode=read``. Shards are
contiguous by dataset index, atomically written, resumable, and finalized only
after every expected shard passes dtype/shape validation.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from vr4wam.models.wan22.helpers.loader import load_wan22_vae  # noqa: E402
from vr4wam.research.multiview import maybe_attach_multiview  # noqa: E402
from vr4wam.utils import misc  # noqa: E402
from vr4wam.utils.logging_config import get_logger, setup_logging  # noqa: E402
from vr4wam.utils.video_latent_cache import (  # noqa: E402
    CACHE_INDEX_KEY,
    STORAGE_DTYPE,
    VideoLatentCacheBuilder,
    build_video_latent_cache_signature,
)


logger = get_logger(__name__)


def _distributed_context() -> tuple[int, int, int, bool]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_distributed = world_size > 1
    if is_distributed and not dist.is_initialized():
        dist.init_process_group("nccl", timeout=timedelta(hours=6))
    return rank, world_size, local_rank, is_distributed


def _contiguous_block(length: int, rank: int, world_size: int) -> range:
    start = (length * rank) // world_size
    stop = (length * (rank + 1)) // world_size
    return range(start, stop)


@torch.inference_mode()
def _encode_video_latents(vae, multiview, video: torch.Tensor, device: torch.device):
    video = video.to(device=device, dtype=STORAGE_DTYPE, non_blocking=True)

    def encode(tensor: torch.Tensor) -> torch.Tensor:
        return vae.encode(tensor, device=device, tiled=False)

    if multiview is not None:
        return multiview.encode_and_merge(video, encode)
    return encode(video)


def _build_offline_multiview(cfg, device: torch.device):
    carrier = SimpleNamespace(
        device=device,
        torch_dtype=STORAGE_DTYPE,
        multiview=None,
        # This carrier uses only MultiView.encode_and_merge. Declaring support
        # satisfies the same fail-closed attachment check as the model.
        supports_multiview=True,
    )
    maybe_attach_multiview(carrier, cfg)
    return carrier.multiview


def _compose_config(args) -> object:
    overrides = list(args.overrides)
    with initialize_config_dir(
        version_base=None,
        config_dir=str(REPO_ROOT / "configs"),
    ):
        cfg = compose(config_name="train", overrides=overrides)
    OmegaConf.set_struct(cfg, False)
    if args.pretrained_norm_stats:
        cfg.data.train.pretrained_norm_stats = args.pretrained_norm_stats
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--pretrained-norm-stats", default=None)
    parser.add_argument("--shard-size", type=int, default=None)
    parser.add_argument("--encode-batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--expected-num-samples",
        type=int,
        default=None,
        help="Fail closed if the instantiated dataset cardinality differs.",
    )
    parser.add_argument(
        "--max-shards-per-rank",
        type=int,
        default=None,
        help="Debug-only partial build; a partial cache is never finalized.",
    )
    parser.add_argument(
        "overrides",
        nargs="+",
        help="Hydra overrides of the training run, for example benchmark=agibot space=wan_vae.",
    )
    args = parser.parse_args()
    if args.encode_batch_size < 1:
        raise ValueError("encode-batch-size must be >= 1.")
    if args.num_workers < 0:
        raise ValueError("num-workers must be >= 0.")
    if args.max_shards_per_rank is not None and args.max_shards_per_rank < 0:
        raise ValueError("max-shards-per-rank must be >= 0 when provided.")

    rank, world_size, local_rank, is_distributed = _distributed_context()
    if not torch.cuda.is_available():
        raise RuntimeError("Frozen Wan VAE precompute requires CUDA.")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    torch.backends.cudnn.benchmark = False
    setup_logging(log_level=logging.INFO, is_main_process=rank == 0)

    cfg = _compose_config(args)
    out_dir = args.out or OmegaConf.select(cfg, "video_latent_cache.dir")
    if not out_dir:
        raise ValueError("Pass --out or set video_latent_cache.dir.")
    out_dir = Path(out_dir).expanduser().resolve()
    shard_size = args.shard_size or int(cfg.video_latent_cache.shard_size)

    work_dir = Path("/tmp/vr4wam-video-latent-cache") / f"rank{rank}"
    work_dir.mkdir(parents=True, exist_ok=True)
    misc.register_work_dir(str(work_dir))

    dataset = instantiate(cfg.data.train)
    if (
        args.expected_num_samples is not None
        and len(dataset) != args.expected_num_samples
    ):
        raise ValueError(
            "Video-latent cache dataset cardinality drifted: "
            f"len(dataset)={len(dataset)} != "
            f"expected_num_samples={args.expected_num_samples}."
        )
    if bool(getattr(dataset, "skip_padding_as_possible", False)):
        raise ValueError(
            "Frozen VAE cache precompute requires skip_padding_as_possible=false."
        )
    dataset.enable_video_latent_cache_index()

    vae, vae_path = load_wan22_vae(
        device=str(device),
        torch_dtype=STORAGE_DTYPE,
        model_id=str(cfg.model.model_id),
        tokenizer_model_id=str(cfg.model.tokenizer_model_id),
        redirect_common_files=bool(cfg.model.redirect_common_files),
    )
    vae.eval().requires_grad_(False)
    multiview = _build_offline_multiview(cfg, device)

    signature_payload = [None]
    if rank == 0:
        signature_payload[0] = build_video_latent_cache_signature(
            data_cfg=cfg.data.train,
            dataset=dataset,
            vae=vae,
            vae_path=vae_path,
            model_dtype=STORAGE_DTYPE,
            device=device,
            multiview=multiview,
        )
    if is_distributed:
        dist.broadcast_object_list(signature_payload, src=0)
    signature = signature_payload[0]

    builder = None
    if rank == 0:
        builder = VideoLatentCacheBuilder(
            out_dir,
            signature,
            num_samples=len(dataset),
            shard_size=shard_size,
        )
    if is_distributed:
        dist.barrier()
    if builder is None:
        builder = VideoLatentCacheBuilder(
            out_dir,
            signature,
            num_samples=len(dataset),
            shard_size=shard_size,
        )

    assigned_shards = list(_contiguous_block(builder.num_shards, rank, world_size))
    pending_shards = [
        shard_id for shard_id in assigned_shards if not builder.shard_is_valid(shard_id)
    ]
    if args.max_shards_per_rank is not None:
        pending_shards = pending_shards[: args.max_shards_per_rank]
    pending_indices: list[int] = []
    for shard_id in pending_shards:
        start, stop = builder.shard_bounds(shard_id)
        pending_indices.extend(range(start, stop))

    logger.info(
        "[rank %d/%d] samples=%d shards=%d assigned=%d pending=%d indices=%d",
        rank,
        world_size,
        len(dataset),
        builder.num_shards,
        len(assigned_shards),
        len(pending_shards),
        len(pending_indices),
    )

    loader = DataLoader(
        Subset(dataset, pending_indices),
        batch_size=args.encode_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    cursor = 0
    active_shard: int | None = None
    active_parts: list[torch.Tensor] = []
    active_rows = 0
    started = time.perf_counter()

    def flush_active() -> None:
        nonlocal active_shard, active_parts, active_rows
        if active_shard is None:
            return
        latents = torch.cat(active_parts, dim=0).contiguous()
        builder.write_shard(active_shard, latents)
        logger.info(
            "[rank %d] wrote shard %d (%d rows), %.1f samples/s",
            rank,
            active_shard,
            active_rows,
            cursor / max(time.perf_counter() - started, 1e-6),
        )
        active_shard = None
        active_parts = []
        active_rows = 0

    for batch in loader:
        actual_indices = torch.as_tensor(batch[CACHE_INDEX_KEY], dtype=torch.long)
        expected_indices = torch.tensor(
            pending_indices[cursor : cursor + actual_indices.numel()],
            dtype=torch.long,
        )
        if not torch.equal(actual_indices.cpu(), expected_indices):
            raise RuntimeError(
                "Dataset IO retry changed an index during latent precompute; refusing "
                f"to write an ambiguous cache. Expected {expected_indices.tolist()}, "
                f"got {actual_indices.tolist()}."
            )
        latents = _encode_video_latents(
            vae,
            multiview,
            batch["video"],
            device,
        ).to(device="cpu", dtype=STORAGE_DTYPE)
        if latents.shape[0] != actual_indices.numel():
            raise ValueError(
                f"VAE returned batch {latents.shape[0]} for {actual_indices.numel()} indices."
            )

        offset = 0
        index_list = actual_indices.tolist()
        while offset < len(index_list):
            shard_id = index_list[offset] // shard_size
            end = offset + 1
            while end < len(index_list) and index_list[end] // shard_size == shard_id:
                end += 1
            if active_shard is not None and shard_id != active_shard:
                flush_active()
            if active_shard is None:
                active_shard = shard_id
            active_parts.append(latents[offset:end])
            active_rows += end - offset
            expected_rows = (
                builder.shard_bounds(shard_id)[1] - builder.shard_bounds(shard_id)[0]
            )
            if active_rows == expected_rows:
                flush_active()
            elif active_rows > expected_rows:
                raise RuntimeError(
                    f"Accumulated {active_rows} rows for shard {shard_id}, expected {expected_rows}."
                )
            offset = end
        cursor += actual_indices.numel()
    flush_active()
    if cursor != len(pending_indices):
        raise RuntimeError(
            f"Processed {cursor}/{len(pending_indices)} pending indices."
        )

    if is_distributed:
        dist.barrier()
    if rank == 0 and args.max_shards_per_rank is None:
        complete_path = builder.finalize()
        logger.info("Video-latent cache COMPLETE: %s", complete_path)
    elif rank == 0:
        logger.warning(
            "Debug partial build finished; cache intentionally not finalized."
        )
    if is_distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
