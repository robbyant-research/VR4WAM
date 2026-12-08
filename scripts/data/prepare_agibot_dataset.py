#!/usr/bin/env python3
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Check frozen AgiBot windows and optionally fit train-only action/state stats."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from vr4wam.datasets.lerobot.agibot_dataset import AgiBotWindowDataset, _Moments
from vr4wam.datasets.lerobot.utils.normalizer import save_dataset_stats_to_json


def write_stats_once(stats, path):
    """Publish a complete stats file without overwriting another preparation."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".agibot-stats-", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        save_dataset_stats_to_json(stats, temporary)
        os.link(temporary, path)
    finally:
        temporary.unlink()


def inspect_windows(dataset, episode_count):
    count = min(episode_count, len(dataset.records))
    selected = sorted({i * (len(dataset.records) - 1) // max(count - 1, 1) for i in range(count)})
    checked = []
    for episode_index in selected:
        record = dataset.records[episode_index]
        first = dataset.ends[episode_index - 1] if episode_index else 0
        last = dataset.ends[episode_index] - 1
        for index in sorted({first, (first + last) // 2, last}):
            sample = dataset.raw_window(index)
            action = sample["action"]["default"]
            proprio = sample["state"]["default"]
            checked.append({
                "task": record["dataset"], "episode_index": record["episode_index"],
                "window_index": index, "start_frame": index - first,
                "action_shape": list(action.shape), "proprio_shape": list(proprio.shape),
                "current_proprio_only": bool((proprio == proprio[:1]).all()),
                "padded_actions": int(sample["action_is_pad"].sum()),
            })
    return checked


def check_source_files(dataset):
    """Check every selected numeric/video payload before reserving training GPUs."""
    checked = 0
    for record in dataset.records:
        info = dataset._info(record["dataset"])
        episode_id = record["episode_index"]
        path_args = {"episode_index": episode_id,
                     "episode_chunk": episode_id // info["chunks_size"]}
        relatives = [info["data_path"].format(**path_args)]
        relatives.extend(info["video_path"].format(
            **path_args, video_key=f"observation.images.{camera}",
        ) for camera in ("head", "hand_left", "hand_right"))
        for relative in relatives:
            path = dataset.root / record["dataset"] / relative
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(f"Missing or empty AgiBot payload: {path}")
            checked += 1
    return checked


def _stats_shard(arguments):
    root, manifest, shape_meta, begin, end, proprio_interface = arguments
    dataset = AgiBotWindowDataset(root, manifest, "train", shape_meta, proprio_interface=proprio_interface)
    moments = {key: _Moments() for key in ("action", "state")}
    for index in range(begin, end):
        episode = dataset._episode(index)
        moments["action"].add(episode["action"])
        frames = dataset.records[index]["length"] - dataset.obs_size + 1
        moments["state"].add(episode["proprio"][:frames])
    # Plain lists avoid shared-memory tensor handles outliving a worker process.
    return {key: {"count": value.count, **{
        name: getattr(value, name).tolist()
        for name in ("mean", "m2", "minimum", "maximum")
    }} for key, value in moments.items()}


def parallel_stats(dataset, workers):
    import torch

    if not dataset.is_training_set or workers < 1:
        raise ValueError("Parallel stats require training data and positive workers")
    workers = min(workers, len(dataset.records))
    arguments = [(str(dataset.root), str(dataset.manifest_path), dataset.shape_meta,
                  i * len(dataset.records) // workers,
                  (i + 1) * len(dataset.records) // workers, dataset.proprio_interface) for i in range(workers)]
    combined = {key: _Moments() for key in ("action", "state")}
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for index, shard in enumerate(pool.map(_stats_shard, arguments)):
            for key, payload in shard.items():
                moments = _Moments()
                moments.count = payload["count"]
                for name in ("mean", "m2", "minimum", "maximum"):
                    setattr(moments, name, torch.tensor(payload[name], dtype=torch.float64))
                combined[key].merge(moments)
            print(f"AGIBOT_STATS_SHARDS {index + 1}/{workers}", flush=True)
    return dataset.stats_from_moments(combined)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-episodes", type=int, default=3)
    parser.add_argument("--stats-output", type=Path, help="Fit on all selected training episodes only")
    parser.add_argument("--check-files", action="store_true", help="Check all selected Parquet and three-camera video files")
    parser.add_argument("--stats-workers", type=int, default=1)
    parser.add_argument("--openwam80", action="store_true", help="Fit separate 80D EEF action/proprio train stats")
    args = parser.parse_args()
    if args.check_episodes < 1 or args.stats_workers < 1:
        parser.error("--check-episodes and --stats-workers must be positive")
    if args.stats_output and args.stats_output.resolve() == args.output.resolve():
        parser.error("--output and --stats-output must be different files")
    for path in (args.output, args.stats_output):
        if path is not None and path.exists():
            parser.error(f"Output already exists: {path}")
    from vr4wam.datasets.lerobot.openwam80 import INTERFACE

    shape_meta = {
        "images": [],
        "action": [{"key": "default", "raw_shape": 80 if args.openwam80 else 26, "shape": 80 if args.openwam80 else 26}],
        "state": [{"key": "default", "raw_shape": 80 if args.openwam80 else 20, "shape": 80 if args.openwam80 else 20}],
    }
    report = {"manifest": str(args.manifest), "data_root": str(args.data_root),
              "scope": "numeric windows only; no video decode or model training", "splits": {}}
    train = None
    for split in ("train", "validation"):
        dataset = AgiBotWindowDataset(args.data_root, args.manifest, split, shape_meta,
                                     proprio_interface=INTERFACE if args.openwam80 else None)
        if split == "train":
            train = dataset
        report["splits"][split] = {"episodes": len(dataset.records), "windows": len(dataset),
                                    "checked": inspect_windows(dataset, args.check_episodes)}
        print(f"{split}: {len(dataset.records)} episodes / {len(dataset)} valid windows", flush=True)
        if args.check_files:
            report["splits"][split]["nonempty_source_files"] = check_source_files(dataset)
            print(f"{split}: source files complete", flush=True)
    if args.stats_output:
        processor = SimpleNamespace(action_state_transforms=None, use_stepwise_action_norm=False,
                                    norm_default_mode="min/max")
        stats = (train.get_dataset_stats(processor) if args.stats_workers == 1
                 else parallel_stats(train, args.stats_workers))
        train.validate_dataset_stats(stats)
        write_stats_once(stats, args.stats_output)
        report["train_stats"] = str(args.stats_output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
