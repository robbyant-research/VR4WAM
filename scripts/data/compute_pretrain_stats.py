#!/usr/bin/env python3
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Per-robotconfig normalization stats for pretraining windows.

Samples ``--samples-per-config`` training windows uniformly within each robotconfig (seeded),
computes their raw window numerics with the training dataset code, and writes:
  action_pose   q01/q99 of the relative EE targets per action step (32 x 18: both arms'
                xyz + rotation6D)
  proprio_pose  q01/q99 of the absolute canonical EE pose at the window start (18)
  gripper       lo/hi (q01/q99 of raw values per arm, states and targets pooled) and the
                reviewed open direction (``--gripper-direction`` JSON, required per config)
Only the training split is read (held-out episodes are not in runs.npy). No video is decoded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

_DATASET = None


def _init(index_dir):
    global _DATASET
    from vr4wam.datasets.pretrain.dataset import PretrainDataset

    _DATASET = PretrainDataset(index_dir, stats_path=None, text_cache_dir=None, split="train")


def _numerics(indices):
    out, failures = [], []
    for idx in indices:
        try:
            (target, target_grip, proprio, proprio_grip), _ = _DATASET.numerics(int(idx))
            out.append((target.numpy().reshape(32, 18), target_grip.numpy(), proprio.numpy().reshape(18),
                        proprio_grip.numpy()))
        except Exception as exc:  # counted per config; the stats need only successful windows
            failures.append(f"{idx}: {type(exc).__name__}: {str(exc)[:120]}")
    return out, failures


def sample_indices(runs, dirs, cumulative, config, k, rng):
    """``k`` window indices drawn uniformly over the config's windows."""
    starts = np.concatenate([[0], cumulative[:-1]])
    counts = cumulative - starts
    mine = np.flatnonzero(np.array([dirs[d]["config"] == config for d in runs["dir_id"]]))
    if not len(mine):
        return np.zeros(0, dtype=np.int64)
    local = np.cumsum(counts[mine])
    picks = rng.integers(0, int(local[-1]), size=k)
    j = np.searchsorted(local, picks, side="right")
    before = np.where(j > 0, local[np.maximum(j - 1, 0)], 0)
    return starts[mine[j]] + (picks - before)


def shared_arm_span(q01, q99, floor=None):
    """Per-arm centres with one half-span per pose dimension shared by both arms.

    ``q01``/``q99`` [..., 18] (two arms x 9). A mostly idle arm has a near-zero span, so its
    rare motions would clip at +-5 and its jitter would be amplified; it takes the other
    arm's (larger) span instead. ``floor`` [..., 9] is an optional lower bound on the half-span.
    """
    lo, hi = np.asarray(q01, dtype=np.float64), np.asarray(q99, dtype=np.float64)
    shape = lo.shape[:-1] + (2, 9)
    lo, hi = lo.reshape(shape), hi.reshape(shape)
    centre, half = (lo + hi) / 2, ((hi - lo) / 2).max(axis=-2, keepdims=True)
    if floor is not None:
        half = np.maximum(half, np.asarray(floor, dtype=np.float64)[..., None, :])
    flat = lo.shape[:-2] + (18,)
    return (centre - half).reshape(flat), (centre + half).reshape(flat)


def summarize(values, gripper_open_is_high):
    """Raw per-arm quantiles; ``finalize`` turns them into the normalization actually used."""
    target = np.stack([v[0] for v in values])
    target_grip = np.stack([v[1] for v in values]).reshape(-1, 2)
    proprio = np.stack([v[2] for v in values])
    proprio_grip = np.stack([v[3] for v in values])
    grips = np.concatenate([target_grip, proprio_grip])
    lo, hi = np.percentile(grips, 1, axis=0), np.percentile(grips, 99, axis=0)
    # Both arms carry the same gripper: a mostly idle arm with a collapsed range uses the union.
    if (hi - lo).min() < 0.5 * (hi - lo).max():
        lo, hi = np.full(2, lo.min()), np.full(2, hi.max())
    return {
        "samples": len(values),
        "raw_action_pose": {"q01": np.percentile(target, 1, axis=0).tolist(),
                            "q99": np.percentile(target, 99, axis=0).tolist()},
        "raw_proprio_pose": {"q01": np.percentile(proprio, 1, axis=0).tolist(),
                             "q99": np.percentile(proprio, 99, axis=0).tolist()},
        "gripper": {"lo": lo.tolist(), "hi": hi.tolist(), "open_is_high": list(gripper_open_is_high),
                    "degenerate_arms": [bool(h - l < 1e-6) for l, h in zip(lo, hi)]},
    }


def finalize(configs, floor_fraction=0.1):
    """Shared-arm spans with a floor of ``floor_fraction`` x the cross-config median half-span
    (per action step and pose dimension); writes action_pose / proprio_pose in place."""
    halves = []
    for c in configs.values():
        lo = np.asarray(c["raw_action_pose"]["q01"]).reshape(32, 2, 9)
        hi = np.asarray(c["raw_action_pose"]["q99"]).reshape(32, 2, 9)
        halves.append(((hi - lo) / 2).max(axis=1))
    floor = floor_fraction * np.median(np.stack(halves), axis=0)  # [32, 9]
    for c in configs.values():
        q01, q99 = shared_arm_span(c["raw_action_pose"]["q01"], c["raw_action_pose"]["q99"], floor)
        c["action_pose"] = {"q01": q01.tolist(), "q99": q99.tolist(), "rule": "shared_arm_span_floor"}
        q01, q99 = shared_arm_span(c["raw_proprio_pose"]["q01"], c["raw_proprio_pose"]["q99"])
        c["proprio_pose"] = {"q01": q01.tolist(), "q99": q99.tolist(), "rule": "shared_arm_span"}
    return floor


def clip_fraction(values, stats):
    """Share of normalized action-pose values beyond +-5 (clamped in training) and beyond +-1."""
    target = np.stack([v[0] for v in values])
    q01, q99 = np.asarray(stats["action_pose"]["q01"]), np.asarray(stats["action_pose"]["q99"])
    z = 2 * (target - q01) / np.maximum(q99 - q01, 1e-6) - 1
    return {"beyond_5": float((np.abs(z) > 5).mean()), "beyond_1": float((np.abs(z) > 1).mean())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--gripper-direction", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples-per-config", type=int, default=20000)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261025)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    meta = json.loads((args.index_dir / "meta.json").read_text())
    dirs = json.loads((args.index_dir / "dirs.json").read_text())
    runs = np.load(args.index_dir / "runs.npy")
    direction = json.loads(args.gripper_direction.read_text())
    _init(args.index_dir)
    cumulative = _DATASET.cumulative
    configs = sorted({dirs[d]["config"] for d in np.unique(runs["dir_id"])})
    missing = [c for c in configs if c not in direction["configs"]]
    if missing:
        raise ValueError(f"no reviewed gripper direction for {missing}")
    rng = np.random.default_rng(args.seed)
    plan = {c: sample_indices(runs, dirs, cumulative, c, args.samples_per_config, rng) for c in configs}
    t0 = time.time()
    out = {"index_files": meta["files"], "configs": {}, "samples_per_config": args.samples_per_config,
           "seed": args.seed, "gripper_direction_sha256": hashlib.sha256(args.gripper_direction.read_bytes()).hexdigest(),
           "failures": {}}
    samples = {}
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.index_dir,)) as pool:
        for config in configs:
            chunks = np.array_split(plan[config], args.workers * 4)
            values, failures = [], []
            for got, failed in pool.map(_numerics, [c for c in chunks if len(c)]):
                values += got
                failures += failed
            if len(values) < 0.9 * args.samples_per_config:
                raise RuntimeError(f"{config}: only {len(values)} usable windows; first failures {failures[:3]}")
            out["configs"][config] = summarize(values, direction["configs"][config])
            out["failures"][config] = {"count": len(failures), "examples": failures[:5]}
            samples[config] = values
            print(f"{config}: {len(values)} windows, {len(failures)} failures, {time.time() - t0:.0f} s", flush=True)
    out["action_pose_floor"] = finalize(out["configs"]).tolist()
    for config, values in samples.items():
        out["configs"][config]["clip"] = clip_fraction(values, out["configs"][config])
        print(f"{config}: clip {out['configs'][config]['clip']}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
