#!/usr/bin/env python3
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Check a dual-arm ARX5 LeRobot v2.1 export with 14-D joint data and write the dataset VR4WAM trains on.

Source: ``observation.state`` and ``action`` of 14 values per frame
(``[left_j0..j5, left_gripper, right_j0..j5, right_gripper]``: arm joints in rad, grippers in m), 30 fps, and the
three cameras ``observation.images.{head,left,right}``. The action of a frame is the joint state of the next
frame; where the export has ``next.observation.state``, the two are compared.

Output: the kept episodes re-indexed ``0..N-1``, with the columns the data loader reads (state, action,
timestamp and the index columns; any other column, such as a text column, is dropped), the videos symlinked from
the source (keep the source in place), and ``meta/vr4wam_arx5_joint14.json`` with the rules, the inputs and the
checks. ``vr4wam.datasets.lerobot.arx5_joint14`` refuses a dataset without this record.

All episodes are kept unless ``--episodes`` names a JSON list of source episode indices.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

PROTOCOL = "arx5_joint14_pos_next_pose_v1"
RECORD = "vr4wam_arx5_joint14.json"
CAMERAS = ("head", "left", "right")
NAMES = [
    "left_j0", "left_j1", "left_j2", "left_j3", "left_j4", "left_j5", "left_gripper",
    "right_j0", "right_j1", "right_j2", "right_j3", "right_j4", "right_j5", "right_gripper",
]  # fmt: skip
ACTION_NEXT_STATE_TOLERANCE = 1e-5
TIMESTAMP_TOLERANCE_S = 1e-4
MIN_EPISODE_FRAMES = 33  # one training window: 33 frames


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _vector_stats(array: np.ndarray) -> dict:
    arr = np.asarray(array, dtype=np.float64)
    if arr.ndim == 1:
        return {
            "min": [float(arr.min())],
            "max": [float(arr.max())],
            "mean": [float(arr.mean())],
            "std": [float(arr.std())],
            "count": [int(len(arr))],
        }
    return {
        "min": arr.min(axis=0).tolist(),
        "max": arr.max(axis=0).tolist(),
        "mean": arr.mean(axis=0).tolist(),
        "std": arr.std(axis=0).tolist(),
        "count": [int(len(arr))],
    }


def _int_scalar_stats(array: np.ndarray) -> dict:
    arr = np.asarray(array, dtype=np.int64)
    return {
        "min": [int(arr.min())],
        "max": [int(arr.max())],
        "mean": [float(arr.mean())],
        "std": [float(arr.std())],
        "count": [int(len(arr))],
    }


def _selected_episodes(episodes_meta: dict, episodes) -> list[int]:
    """Source episode indices to keep, ascending: all of them, or the listed ones."""
    if episodes is None:
        return sorted(episodes_meta)
    selected = [int(index) for index in episodes]
    if not selected or len(selected) != len(set(selected)):
        raise ValueError("--episodes needs a non-empty list of distinct episode indices")
    unknown = sorted(set(selected) - set(episodes_meta))
    if unknown:
        raise ValueError(f"--episodes names episodes that the source does not have: {unknown[:10]}")
    return sorted(selected)


def convert(source: Path, output: Path, episodes=None) -> dict:
    source, output = Path(source).resolve(), Path(output)
    if output.exists():
        raise FileExistsError(f"{output} exists; convert into a fresh directory")

    info_path = source / "meta/info.json"
    episodes_path = source / "meta/episodes.jsonl"
    episodes_stats_path = source / "meta/episodes_stats.jsonl"
    tasks_path = source / "meta/tasks.jsonl"
    for required in (info_path, episodes_path, episodes_stats_path, tasks_path):
        if not required.is_file():
            raise FileNotFoundError(f"Missing required ARX5 metadata file: {required}")

    info = json.loads(info_path.read_text())
    if info.get("robot_type") != "arx5":
        raise ValueError(f"Expected robot_type='arx5', got {info.get('robot_type')!r}")
    fps = float(info["fps"])
    if fps != 30.0:
        raise ValueError(f"The training window (33 frames, every fourth one as video) assumes 30 fps, got {fps}")
    for cam in CAMERAS:
        key = f"observation.images.{cam}"
        if key not in info.get("features", {}):
            raise ValueError(f"Missing expected camera feature {key!r} in meta/info.json")

    episodes_meta = {
        int(row["episode_index"]): row
        for row in (json.loads(line) for line in episodes_path.read_text().splitlines() if line)
    }
    old_stats = {
        int(row["episode_index"]): row
        for row in (json.loads(line) for line in episodes_stats_path.read_text().splitlines() if line)
    }
    kept_orig = _selected_episodes(episodes_meta, episodes)
    dropped_orig = [
        {"source_episode_index": index, "length": int(episodes_meta[index]["length"])}
        for index in sorted(set(episodes_meta) - set(kept_orig))
    ]

    chunks_size = int(info["chunks_size"])
    (output / "meta").mkdir(parents=True)
    shutil.copy2(tasks_path, output / "meta/tasks.jsonl")

    new_episodes_rows = []
    new_stats_rows = []
    source_episode_map = {}
    global_offset = 0
    max_action_nst_gap = 0.0
    compared_with_next_state = 0
    max_timestamp_err = 0.0
    state_min = np.full(14, np.inf, dtype=np.float64)
    state_max = np.full(14, -np.inf, dtype=np.float64)
    action_min = np.full(14, np.inf, dtype=np.float64)
    action_max = np.full(14, -np.inf, dtype=np.float64)

    for new_idx, orig_idx in enumerate(kept_orig):
        orig_chunk = orig_idx // chunks_size
        new_chunk = new_idx // chunks_size
        orig_parquet = source / info["data_path"].format(episode_chunk=orig_chunk, episode_index=orig_idx)
        if not orig_parquet.is_file():
            raise FileNotFoundError(f"Missing parquet for source episode {orig_idx}: {orig_parquet}")
        table = pq.read_table(orig_parquet)
        expected_len = int(episodes_meta[orig_idx]["length"])
        if table.num_rows != expected_len:
            raise ValueError(f"Source episode {orig_idx}: {table.num_rows} rows, metadata says {expected_len}")
        if table.num_rows < MIN_EPISODE_FRAMES:
            raise ValueError(f"Source episode {orig_idx} has only {table.num_rows} frames (< {MIN_EPISODE_FRAMES})")

        state = np.asarray(table.column("observation.state").to_pylist(), dtype=np.float32)
        action = np.asarray(table.column("action").to_pylist(), dtype=np.float32)
        if state.shape != (expected_len, 14) or action.shape != (expected_len, 14):
            raise ValueError(
                f"Source episode {orig_idx}: expected [T, 14] state/action, got {state.shape}/{action.shape}"
            )
        if not np.isfinite(state).all() or not np.isfinite(action).all():
            raise ValueError(f"Source episode {orig_idx}: non-finite values in state or action")

        if "next.observation.state" in table.column_names:
            next_state = np.asarray(table.column("next.observation.state").to_pylist(), dtype=np.float32)
            gap = float(np.abs(action - next_state).max())
            max_action_nst_gap = max(max_action_nst_gap, gap)
            compared_with_next_state += 1
            if gap > ACTION_NEXT_STATE_TOLERANCE:
                raise ValueError(f"Source episode {orig_idx}: action != next.observation.state (max gap {gap:.2e})")

        frame_index = np.asarray(table.column("frame_index").to_pylist(), dtype=np.int64)
        if not np.array_equal(frame_index, np.arange(expected_len, dtype=np.int64)):
            raise ValueError(f"Source episode {orig_idx}: frame_index is not contiguous 0..{expected_len - 1}")
        timestamp = np.asarray(table.column("timestamp").to_pylist(), dtype=np.float32)
        ts_err = float(np.abs(timestamp.astype(np.float64) - frame_index / fps).max())
        max_timestamp_err = max(max_timestamp_err, ts_err)
        if ts_err > TIMESTAMP_TOLERANCE_S:
            raise ValueError(f"Source episode {orig_idx}: timestamp deviates from frame_index/fps by {ts_err:.2e} s")

        task_index = np.asarray(table.column("task_index").to_pylist(), dtype=np.int64)
        new_ep_col = np.full(expected_len, new_idx, dtype=np.int64)
        new_global_idx = np.arange(global_offset, global_offset + expected_len, dtype=np.int64)
        global_offset += expected_len

        state_min = np.minimum(state_min, state.min(axis=0))
        state_max = np.maximum(state_max, state.max(axis=0))
        action_min = np.minimum(action_min, action.min(axis=0))
        action_max = np.maximum(action_max, action.max(axis=0))

        vec14 = pa.list_(pa.float32(), 14)
        out_table = pa.table({
            "observation.state": pa.array(state.tolist(), type=vec14),
            "action": pa.array(action.tolist(), type=vec14),
            "timestamp": pa.array(timestamp, type=pa.float32()),
            "frame_index": pa.array(frame_index, type=pa.int64()),
            "episode_index": pa.array(new_ep_col, type=pa.int64()),
            "index": pa.array(new_global_idx, type=pa.int64()),
            "task_index": pa.array(task_index, type=pa.int64()),
        })  # fmt: skip
        out_parquet = output / info["data_path"].format(episode_chunk=new_chunk, episode_index=new_idx)
        out_parquet.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(out_table, out_parquet)

        for cam in CAMERAS:
            video_key = f"observation.images.{cam}"
            src_vid = source / info["video_path"].format(
                episode_chunk=orig_chunk, video_key=video_key, episode_index=orig_idx
            )
            if not src_vid.is_file():
                raise FileNotFoundError(f"Missing video for source episode {orig_idx} ({cam}): {src_vid}")
            dst_vid = output / info["video_path"].format(
                episode_chunk=new_chunk, video_key=video_key, episode_index=new_idx
            )
            dst_vid.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(src_vid, dst_vid)

        new_episodes_rows.append({
            "episode_index": new_idx,
            "tasks": episodes_meta[orig_idx]["tasks"],
            "length": expected_len,
        })  # fmt: skip

        orig_ep_stats = old_stats[orig_idx]["stats"]
        new_ep_stats = {
            "observation.state": _vector_stats(state),
            "action": _vector_stats(action),
            "timestamp": _vector_stats(timestamp),
            "frame_index": _int_scalar_stats(frame_index),
            "episode_index": _int_scalar_stats(new_ep_col),
            "index": _int_scalar_stats(new_global_idx),
            "task_index": _int_scalar_stats(task_index),
        }
        for cam in CAMERAS:
            video_key = f"observation.images.{cam}"
            if video_key in orig_ep_stats:
                new_ep_stats[video_key] = orig_ep_stats[video_key]
        new_stats_rows.append({"episode_index": new_idx, "stats": new_ep_stats})

        source_episode_map[str(new_idx)] = {"source_episode_index": orig_idx, "length": expected_len}

    kept_features = {
        "observation.state": {"dtype": "float32", "shape": [14], "names": NAMES},
        "action": {"dtype": "float32", "shape": [14], "names": NAMES},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    }
    for cam in CAMERAS:
        video_key = f"observation.images.{cam}"
        kept_features[video_key] = info["features"][video_key]

    new_info = {
        "codebase_version": info["codebase_version"],
        "robot_type": info["robot_type"],
        "total_episodes": len(kept_orig),
        "total_frames": global_offset,
        "total_tasks": info["total_tasks"],
        "total_videos": len(kept_orig) * len(CAMERAS),
        "total_chunks": (len(kept_orig) + chunks_size - 1) // chunks_size,
        "chunks_size": chunks_size,
        "fps": info["fps"],
        "splits": {"train": f"0:{len(kept_orig)}"},
        "data_path": info["data_path"],
        "video_path": info["video_path"],
        "features": kept_features,
    }
    (output / "meta/info.json").write_text(json.dumps(new_info, indent=4) + "\n")
    (output / "meta/episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in new_episodes_rows))
    (output / "meta/episodes_stats.jsonl").write_text("".join(json.dumps(r) + "\n" for r in new_stats_rows))

    record = {
        "protocol": PROTOCOL,
        "robot_type": "arx5",
        "fps": int(fps),
        "layout": NAMES,
        "arm_joint_indices": [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12],
        "gripper_indices": [6, 13],
        "cameras": list(CAMERAS),
        "state": "measured 14D joint positions (left j0..j5 rad + gripper m, right j0..j5 rad + gripper m) at frame k",
        "action": "next-frame 14D joint target (= next.observation.state) at frame k",
        "episodes": "all" if episodes is None else "listed with --episodes",
        "source": str(source),
        "source_info_sha256": _sha256(info_path),
        "total_source_episodes": len(episodes_meta),
        "kept_episodes": len(kept_orig),
        "dropped_episodes": len(dropped_orig),
        "total_frames": global_offset,
        "episodes_compared_with_next_state": compared_with_next_state,
        "max_action_next_state_gap": max_action_nst_gap,
        "max_timestamp_err_s": max_timestamp_err,
        "state_min": [round(float(x), 6) for x in state_min],
        "state_max": [round(float(x), 6) for x in state_max],
        "action_min": [round(float(x), 6) for x in action_min],
        "action_max": [round(float(x), 6) for x in action_max],
        "dropped_source_episodes": dropped_orig,
        "source_episode_map": source_episode_map,
    }
    (output / "meta" / RECORD).write_text(json.dumps(record, indent=2) + "\n")
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="the ARX5 LeRobot v2.1 export")
    parser.add_argument("--output", type=Path, required=True, help="fresh output directory")
    parser.add_argument("--episodes", type=Path, default=None,
                        help="JSON file with the list of source episode indices to keep (default: all episodes)")
    args = parser.parse_args()
    episodes = None if args.episodes is None else json.loads(args.episodes.read_text())
    if episodes is not None and not isinstance(episodes, list):
        raise SystemExit("--episodes: the file must hold a JSON list of episode indices")
    record = convert(args.source, args.output, episodes)
    print(
        "ARX5_JOINT14_OK",
        args.output,
        "protocol", record["protocol"],
        "kept_episodes", record["kept_episodes"],
        "dropped_episodes", record["dropped_episodes"],
        "total_frames", record["total_frames"],
        "max_action_next_state_gap", f"{record['max_action_next_state_gap']:.2e}",
        flush=True,
    )  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
