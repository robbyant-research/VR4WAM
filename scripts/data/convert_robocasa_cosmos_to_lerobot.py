#!/usr/bin/env python3
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Convert the Cosmos Policy RoboCasa release (24 kitchen tasks, ~50 human demos each) to LeRobot v2.0.

Source: HF dataset nvidia/RoboCasa-Cosmos-Policy, ``success_only/kitchen_*/<Task>/<date>/*.hdf5``
(24 HDF5 files, one per atomic task, demos under ``data/demo_N``). Each demo stores three upright
224x224 RGB views (the release already flipped the simulator's upside-down renders), 12-D actions
(7 arm/gripper OSC_POSE commands + 5 mobile-base slots that are constant in these atomic tasks),
``obs/ee_pos`` (3), ``obs/ee_ori`` (axis-angle, 3), ``obs/gripper_states`` (gripper qpos, 2) and a
``task_description`` attribute.

Output (one dataset, all 24 tasks): ``observation.images.{agentview_left,agentview_right,eye_in_hand}``
as H.264 videos at 20 fps, ``observation.state`` = ee_pos + ee_ori + gripper_states (8-D, the LIBERO
state layout), ``action`` = the first 7 action dims (the LIBERO OSC delta layout), one task string
per episode (the demo's own instruction). Episode order is deterministic: tasks sorted by name, then
demos by number. Needs numpy, h5py, pyarrow and an ffmpeg binary with libx264; no torch.

usage: convert_robocasa_cosmos_to_lerobot.py --src <release root> --out <new dir> [--workers 16]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

FPS = 20
CHUNK = 1000
CAMERAS = {
    "agentview_left": "robot0_agentview_left_rgb",
    "agentview_right": "robot0_agentview_right_rgb",
    "eye_in_hand": "robot0_eye_in_hand_rgb",
}
VIDEO = {"codec": "libx264", "pix_fmt": "yuv420p", "crf": "18", "gop": "2", "preset": "medium"}
EXPECTED_TASKS = 24
IMAGE_STAT_FRAMES = 8  # frames sampled per episode for the per-channel image statistics


def _demo_number(name: str) -> int:
    return int(name.rsplit("_", 1)[1])


def discover(src: Path) -> list[dict]:
    import h5py

    files = sorted(src.glob("success_only/kitchen_*/*/*/*.hdf5"))
    tasks = {}
    for path in files:
        task = path.parent.parent.name
        if task in tasks:
            raise ValueError(f"{task}: more than one HDF5 file ({tasks[task]}, {path})")
        tasks[task] = path
    if len(tasks) != EXPECTED_TASKS:
        raise ValueError(f"expected {EXPECTED_TASKS} task files, found {len(tasks)}: {sorted(tasks)}")
    episodes = []
    for task in sorted(tasks):
        with h5py.File(tasks[task], "r") as handle:
            for demo in sorted(handle["data"].keys(), key=_demo_number):
                group = handle["data"][demo]
                length = int(group["actions"].shape[0])
                episodes.append({
                    "task_name": task, "file": str(tasks[task]), "demo": demo, "length": length,
                    "instruction": str(group.attrs["task_description"]).strip(),
                })
    for index, episode in enumerate(episodes):
        episode["episode_index"] = index
    return episodes


def _encode_video(frames: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames.shape[1:3]
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-",
        "-c:v", VIDEO["codec"], "-pix_fmt", VIDEO["pix_fmt"], "-crf", VIDEO["crf"],
        "-g", VIDEO["gop"], "-preset", VIDEO["preset"], "-an", str(path),
    ]
    done = subprocess.run(command, input=np.ascontiguousarray(frames).tobytes(), capture_output=True)
    if done.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {path}: {done.stderr.decode()[-400:]}")


def _vector_stats(values: np.ndarray) -> dict:
    values = values.astype(np.float64)
    return {"min": values.min(0).tolist(), "max": values.max(0).tolist(),
            "mean": values.mean(0).tolist(), "std": values.std(0).tolist(), "count": [int(len(values))]}


def convert_episode(job: dict) -> dict:
    import h5py
    import pyarrow as pa
    import pyarrow.parquet as pq

    out = Path(job["out"])
    index, chunk = job["episode_index"], job["episode_index"] // CHUNK
    with h5py.File(job["file"], "r") as handle:
        group = handle["data"][job["demo"]]
        length = int(group["actions"].shape[0])
        if length != job["length"]:
            raise ValueError(f"{job['task_name']}/{job['demo']}: length changed")
        actions = np.asarray(group["actions"][:, :7], dtype=np.float32)
        state = np.concatenate([
            np.asarray(group["obs/ee_pos"], dtype=np.float32),
            np.asarray(group["obs/ee_ori"], dtype=np.float32),
            np.asarray(group["obs/gripper_states"], dtype=np.float32),
        ], axis=1)
        base = np.asarray(group["actions"][:, 7:], dtype=np.float32)
        image_stats = {}
        for key, source in CAMERAS.items():
            frames = np.asarray(group[f"obs/{source}"])
            if frames.shape != (length, 224, 224, 3) or frames.dtype != np.uint8:
                raise ValueError(f"{job['task_name']}/{job['demo']}/{source}: {frames.shape} {frames.dtype}")
            _encode_video(frames, out / f"videos/chunk-{chunk:03d}/observation.images.{key}/episode_{index:06d}.mp4")
            picks = np.linspace(0, length - 1, num=min(IMAGE_STAT_FRAMES, length)).round().astype(int)
            sample = frames[picks].astype(np.float64) / 255.0  # (k, H, W, 3)
            image_stats[key] = {
                "min": sample.min(axis=(0, 1, 2)).tolist(), "max": sample.max(axis=(0, 1, 2)).tolist(),
                "mean": sample.mean(axis=(0, 1, 2)).tolist(), "std": sample.std(axis=(0, 1, 2)).tolist(),
                "count": [int(len(picks))],
            }
    if not (np.isfinite(actions).all() and np.isfinite(state).all()):
        raise ValueError(f"{job['task_name']}/{job['demo']}: non-finite action or state")
    frame_index = np.arange(length, dtype=np.int64)
    table = pa.table({
        "observation.state": pa.FixedSizeListArray.from_arrays(pa.array(state.reshape(-1)), 8),
        "action": pa.FixedSizeListArray.from_arrays(pa.array(actions.reshape(-1)), 7),
        "timestamp": pa.array((frame_index / FPS).astype(np.float32)),
        "frame_index": pa.array(frame_index),
        "episode_index": pa.array(np.full(length, index, dtype=np.int64)),
        "index": pa.array(job["global_start"] + frame_index),
        "task_index": pa.array(np.full(length, job["task_index"], dtype=np.int64)),
    })
    path = out / f"data/chunk-{chunk:03d}/episode_{index:06d}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return {
        "episode_index": index, "length": length, "image_stats": image_stats,
        "action_sum": actions.astype(np.float64).sum(0).tolist(),
        "action_sq": (actions.astype(np.float64) ** 2).sum(0).tolist(),
        "action_min": actions.min(0).tolist(), "action_max": actions.max(0).tolist(),
        "state_sum": state.astype(np.float64).sum(0).tolist(),
        "state_sq": (state.astype(np.float64) ** 2).sum(0).tolist(),
        "state_min": state.min(0).tolist(), "state_max": state.max(0).tolist(),
        "base_unique": sorted({tuple(row) for row in np.round(base, 6).tolist()}),
    }


def _aggregate(parts, prefix, n):
    total = np.sum([p[f"{prefix}_sum"] for p in parts], axis=0)
    sq = np.sum([p[f"{prefix}_sq"] for p in parts], axis=0)
    mean = total / n
    return {"min": np.min([p[f"{prefix}_min"] for p in parts], axis=0).tolist(),
            "max": np.max([p[f"{prefix}_max"] for p in parts], axis=0).tolist(),
            "mean": mean.tolist(), "std": np.sqrt(np.maximum(sq / n - mean ** 2, 0)).tolist(), "count": [int(n)]}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} exists and is not empty")
    args.out.mkdir(parents=True, exist_ok=True)

    episodes = discover(args.src)
    tasks = []
    for episode in episodes:
        if episode["instruction"] not in tasks:
            tasks.append(episode["instruction"])
    task_index = {task: i for i, task in enumerate(tasks)}
    start = 0
    jobs = []
    for episode in episodes:
        jobs.append({**episode, "out": str(args.out), "task_index": task_index[episode["instruction"]],
                     "global_start": start})
        start += episode["length"]
    total_frames = start
    print(f"{len(episodes)} episodes, {total_frames} frames, {len(tasks)} instructions", flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        parts = []
        for i, part in enumerate(pool.map(convert_episode, jobs, chunksize=1)):
            parts.append(part)
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(jobs)} episodes", flush=True)
    parts.sort(key=lambda p: p["episode_index"])
    bases = sorted({tuple(row) for part in parts for row in part["base_unique"]})

    meta = args.out / "meta"
    meta.mkdir(exist_ok=True)
    with open(meta / "episodes.jsonl", "w") as handle:
        for episode in episodes:
            handle.write(json.dumps({"episode_index": episode["episode_index"], "tasks": [episode["instruction"]],
                                     "length": episode["length"]}) + "\n")
    with open(meta / "tasks.jsonl", "w") as handle:
        for i, task in enumerate(tasks):
            handle.write(json.dumps({"task_index": i, "task": task}) + "\n")

    video_info = {"video.fps": float(FPS), "video.height": 224, "video.width": 224, "video.channels": 3,
                  "video.codec": "h264", "video.pix_fmt": VIDEO["pix_fmt"], "video.is_depth_map": False,
                  "has_audio": False}
    features = {
        **{f"observation.images.{key}": {"dtype": "video", "shape": [224, 224, 3],
                                         "names": ["height", "width", "channels"], "info": video_info}
           for key in CAMERAS},
        "observation.state": {"dtype": "float32", "shape": [8],
                              "names": ["eef_x", "eef_y", "eef_z", "eef_ax", "eef_ay", "eef_az", "gripper_q0", "gripper_q1"]},
        "action": {"dtype": "float32", "shape": [7],
                   "names": ["dx", "dy", "dz", "drx", "dry", "drz", "gripper"]},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    }
    info = {
        "codebase_version": "v2.0", "robot_type": "PandaOmron", "total_episodes": len(episodes),
        "total_frames": total_frames, "total_tasks": len(tasks), "total_videos": len(episodes) * len(CAMERAS),
        "total_chunks": math.ceil(len(episodes) / CHUNK), "chunks_size": CHUNK, "fps": FPS,
        "splits": {"train": f"0:{len(episodes)}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
    }
    (meta / "info.json").write_text(json.dumps(info, indent=2) + "\n")

    def image_aggregate(key):
        rows = [p["image_stats"][key] for p in parts]
        weights = np.array([r["count"][0] for r in rows], dtype=np.float64)
        mean = np.average([r["mean"] for r in rows], axis=0, weights=weights)
        second = np.average([np.square(r["std"]) + np.square(r["mean"]) for r in rows], axis=0, weights=weights)
        per = lambda v: [[[float(x)]] for x in v]  # (3, 1, 1), the LeRobot image-stat layout
        return {"min": per(np.min([r["min"] for r in rows], axis=0)), "max": per(np.max([r["max"] for r in rows], axis=0)),
                "mean": per(mean), "std": per(np.sqrt(np.maximum(second - mean ** 2, 0))), "count": [int(weights.sum())]}

    frame_index = np.concatenate([np.arange(e["length"]) for e in episodes]).astype(np.float64)
    scalar = lambda v: {"min": [float(v.min())], "max": [float(v.max())], "mean": [float(v.mean())], "std": [float(v.std())],
                        "count": [int(v.size)]}
    stats = {
        **{f"observation.images.{key}": image_aggregate(key) for key in CAMERAS},
        "observation.state": _aggregate(parts, "state", total_frames),
        "action": _aggregate(parts, "action", total_frames),
        "timestamp": scalar(frame_index / FPS), "frame_index": scalar(frame_index),
        "episode_index": scalar(np.repeat([e["episode_index"] for e in episodes], [e["length"] for e in episodes]).astype(np.float64)),
        "index": scalar(np.arange(total_frames, dtype=np.float64)),
        "task_index": scalar(np.repeat([task_index[e["instruction"]] for e in episodes], [e["length"] for e in episodes]).astype(np.float64)),
    }
    (meta / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")

    per_task = {}
    for episode in episodes:
        row = per_task.setdefault(episode["task_name"], {"episodes": 0, "frames": 0, "file": episode["file"]})
        row["episodes"] += 1
        row["frames"] += episode["length"]
    manifest = {
        "source": "HF dataset nvidia/RoboCasa-Cosmos-Policy, success_only/ (24 kitchen_* task HDF5 files)",
        "source_files": {task: {**row, "sha256": _sha256(Path(row["file"]))} for task, row in sorted(per_task.items())},
        "episodes": len(episodes), "frames": total_frames, "instructions": len(tasks), "fps": FPS,
        "cameras": CAMERAS, "video": VIDEO,
        "state": "obs/ee_pos (3) + obs/ee_ori axis-angle (3) + obs/gripper_states (2)",
        "action": "actions[:, :7] (OSC_POSE delta pos 3 + delta axis-angle 3 + gripper); actions[:, 7:] dropped",
        "dropped_base_action_values": [list(b) for b in bases],
        "converter": "scripts/data/convert_robocasa_cosmos_to_lerobot.py",
    }
    (args.out / "conversion_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"DONE {args.out}: {len(episodes)} episodes, {total_frames} frames, base values {bases}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
