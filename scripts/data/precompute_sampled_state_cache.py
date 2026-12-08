#!/usr/bin/env python3
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Build one composition space's projected states for the windows a fixed-budget run visits.

Launch with torchrun (one process per GPU). Every rank composes the training config
from the training run's Hydra overrides, builds the same AgiBot training dataset, and
encodes its share of blocks (block b goes to rank b % world) with the space's own online
``FrozenCompositionSpace.targets`` under bf16 autocast, exactly as training would. Finished
blocks are skipped on restart. Rank 0 seals the cache once every block exists.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import timedelta
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset, default_collate

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--train-overrides", type=Path, required=True,
                     help="JSON list of the training command's Hydra overrides.")
    cli.add_argument("--profile", required=True, help="Composition space to cache, e.g. agibot_vggt_temporal.")
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--optimizer-steps", type=int, required=True)
    cli.add_argument("--global-batch", type=int, required=True)
    cli.add_argument("--block-size", type=int, default=2048)
    cli.add_argument("--encode-batch", type=int, default=4)
    cli.add_argument("--num-workers", type=int, default=8)
    cli.add_argument("--report", type=Path, help="Per-rank JSON throughput/progress report.")
    cli.add_argument("--barrier-timeout-hours", type=float,
                     help="Timeout of the two end-of-build barriers, which run on their own gloo group "
                          "(default: a plain barrier with torch's 30 min). A full build needs hours: ranks finish "
                          "their round-robin block shares at different times. The default group keeps its "
                          "timeout, so a broken link fails fast.")
    return cli


def compose_config(path: Path):
    overrides = json.loads(path.read_text())
    if not isinstance(overrides, list) or not all(isinstance(item, str) for item in overrides):
        raise ValueError("Training overrides must be a JSON list of strings.")
    overrides = [item for item in overrides if not item.startswith("hydra.")]
    overrides += ["wandb.enabled=false"]
    with initialize_config_dir(version_base=None, config_dir=str(REPO / "configs")):
        return compose(config_name="train", overrides=overrides)


def space_spec(cfg, profile: str) -> dict:
    variant = OmegaConf.to_container(cfg.model.variant_config, resolve=True)
    specs = [space for space in variant.get("spaces", []) if space.get("name") == profile]
    if len(specs) != 1:
        raise ValueError(f"The training config has no single {profile!r} composition space.")
    spec = specs[0]
    # Same default as VR4WAMComposition: an unspecified space reads a full cache.
    if spec.get("cache_dir") or str(spec.get("target_mode", "cache")) != "online":
        raise ValueError("Only online composition spaces get a sampled cache.")
    return spec


def end_of_build_group(hours):
    """A gloo group for the two end-of-build waits, created by every rank at startup.

    Its own long timeout lets early ranks wait for the slowest one (rank 0 owns an extra block and may be
    last); a monitored barrier on the default group still waited for rank 0 under the 30 min group timeout
    (build 347029427). The default group keeps its short timeout, so a broken link still fails fast.
    """
    if hours is None:
        return None
    return torch.distributed.new_group(backend="gloo", timeout=timedelta(hours=hours))


def wait_for_all_ranks(group):
    """End-of-build barrier on the long-timeout group, or the default group when none was requested."""
    torch.distributed.barrier(group=group)


def main(argv=None):
    args = parser().parse_args(argv)
    from vr4wam.research.representation import sampled_state_cache as sampled
    from vr4wam.research.representation.composition_space import FrozenCompositionSpace
    from vr4wam.runtime import build_datasets
    from vr4wam.utils import misc
    from vr4wam.utils.video_latent_cache import CACHE_INDEX_KEY, build_dataset_index_contract

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1 and not torch.distributed.is_initialized():
        torch.distributed.init_process_group("gloo")
    end_group = end_of_build_group(args.barrier_timeout_hours) if world > 1 else None
    if not torch.cuda.is_available():
        raise RuntimeError("Building a sampled cache requires CUDA.")
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)

    cfg = compose_config(args.train_overrides)
    cfg.output_dir = str(args.root.parent / f".sampled_cache_work_r{rank:03d}")
    misc.register_work_dir(cfg.output_dir)
    spec = space_spec(cfg, args.profile)
    train, _ = build_datasets(cfg.data)
    train.enable_video_latent_cache_index()
    space = FrozenCompositionSpace(args.profile, spec["encoder_artifact"], target_mode="online",
                                   projection_kind=spec.get("projection_kind", "semantic_vae"))
    positions = int(args.optimizer_steps) * int(args.global_batch)
    prefix = sampled.sampler_prefix(len(train), seed=int(cfg.seed), positions=positions)
    rows_shape = (space.target_grid[0] * space.target_grid[1] * space.target_grid[2], space.state_dim)
    writer = sampled.SampledStateWriter(args.root, prefix=prefix, block_size=args.block_size,
                                        row_shape=rows_shape)
    mine = [block for block in range(rank, writer.num_blocks, world) if not writer.done(block)]
    report = {"rank": rank, "world": world, "blocks_total": writer.num_blocks,
              "blocks_assigned": len(range(rank, writer.num_blocks, world)),
              "blocks_todo": len(mine), "windows_done": 0, "seconds": 0.0}
    start = time.perf_counter()
    report_path = None
    if args.report:
        # One report per rank; ranks never share a file.
        report_path = args.report.with_name(f"{args.report.stem}_r{rank:03d}{args.report.suffix}")
    for block in mine:
        indices = writer.indices(block).tolist()
        loader = DataLoader(Subset(train, indices), batch_size=args.encode_batch, shuffle=False,
                            num_workers=args.num_workers, collate_fn=default_collate)
        chunks, served = [], []
        for batch in loader:
            served += [int(value) for value in batch[CACHE_INDEX_KEY]]
            meta = {"grid_size": space.target_grid, "batch_size": int(batch[CACHE_INDEX_KEY].numel())}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                states = space.targets(batch, meta, device=device, dtype=sampled.STATE_DTYPE)
            chunks.append(states.detach().to("cpu"))
        if served != indices:
            raise RuntimeError(f"Block {block}: the dataset served different windows than requested.")
        writer.write(block, torch.cat(chunks))
        report["windows_done"] += len(indices)
        report["seconds"] = time.perf_counter() - start
        report["windows_per_second"] = report["windows_done"] / max(report["seconds"], 1e-9)
        if report_path:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"SAMPLED_CACHE_BLOCK rank={rank} block={block} windows={len(indices)} "
              f"rate={report['windows_per_second']:.3f}/s", flush=True)
    if world > 1:
        wait_for_all_ranks(end_group)
    if rank == 0:
        sampler = sampled.sampler_contract(dataset_length=len(train), seed=int(cfg.seed),
                                           global_batch=int(args.global_batch),
                                           optimizer_steps=int(args.optimizer_steps), prefix=prefix)
        signature = sampled.cache_signature(
            space=space, dataset_contract=build_dataset_index_contract(cfg.data.train, train),
            sampler=sampler,
        )
        complete = sampled.finalize_sampled_state_cache(
            args.root, signature=signature, prefix=prefix, block_size=args.block_size,
            row_shape=rows_shape,
        )
        print(f"SAMPLED_CACHE_COMPLETE {args.profile} positions={complete['positions']} "
              f"blocks={len(complete['blocks'])}", flush=True)
    if world > 1:
        wait_for_all_ranks(end_group)
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
