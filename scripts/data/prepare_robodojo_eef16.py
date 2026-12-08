#!/usr/bin/env python3
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Build the RoboDojo EEF16 training export from the two official LeRobot releases.

Inputs (RoboDojo-Benchmark/RoboDojo, one pinned revision):
  ``--joint-root``  data/RoboDojo_lerobot_v21_video   LeRobot v2.1, per-episode parquet + mp4, 14-D joint state/action
  ``--ee-root``     data/RoboDojo_ee_lerobot_v30_video LeRobot v3.0, 16-D EE state/action (per arm xyz, quaternion wxyz,
                    gripper 0 closed / 1 open), same 3,500 episodes and frames; only its parquet files are read.
Output (``--output``, LeRobot v2.1, readable by RobotVideoDataset):
  ``observation.state`` / ``action`` = the EE release's 16-D values (``action`` is the next frame's pose there);
  the joint columns are kept as ``observation.joint_state`` / ``action_joint``; videos are a symlink to the joint
  release; ``meta/vr4wam_eef16.json`` records the protocol and the checks.
Checks per episode (all must pass): equal length, frame_index and timestamp; equal grippers (joint dims 6 / 13 vs EE
dims 7 / 15); unit quaternions; EE action == next EE state up to the quaternion sign.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

PROTOCOL = "robodojo_arx_x5_eef16_wxyz_next_pose_v1"
QUATERNION_ORDER = "wxyz"
NAMES = [f"{arm}_{field}" for arm in ("left", "right") for field in ("x", "y", "z", "qw", "qx", "qy", "qz", "gripper")]
TIMESTAMP_TOLERANCE = 1e-5
GRIPPER_TOLERANCE = 1e-6
QUATERNION_NORM_TOLERANCE = 1e-3
NEXT_POSE_TOLERANCE = 2e-3


def _stack(column) -> np.ndarray:
    return np.stack([np.asarray(value, dtype=np.float64) for value in column.to_pylist()])


def _stats(values: np.ndarray) -> dict:
    return {"min": values.min(0).tolist(), "max": values.max(0).tolist(), "mean": values.mean(0).tolist(),
            "std": values.std(0).tolist(), "count": [len(values)]}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_ee(ee_root: Path) -> dict[int, dict[str, np.ndarray]]:
    files = sorted(glob.glob(str(Path(ee_root) / "data" / "chunk-*" / "*.parquet")))
    if not files:
        raise FileNotFoundError(f"No EE parquet under {ee_root}/data")
    table = pa.concat_tables([pq.read_table(f, columns=["observation.state", "action", "timestamp", "frame_index",
                                                        "episode_index"]) for f in files])
    episode = table.column("episode_index").to_numpy()
    order = np.lexsort((table.column("frame_index").to_numpy(), episode))
    state, action = _stack(table.column("observation.state"))[order], _stack(table.column("action"))[order]
    timestamp = table.column("timestamp").to_numpy()[order]
    frame = table.column("frame_index").to_numpy()[order]
    episode = episode[order]
    bounds = np.flatnonzero(np.diff(episode)) + 1
    out = {}
    for start, stop in zip(np.r_[0, bounds], np.r_[bounds, len(episode)]):
        out[int(episode[start])] = {"state": state[start:stop], "action": action[start:stop],
                                    "timestamp": timestamp[start:stop], "frame_index": frame[start:stop]}
    return out


def episode_checks(joint_table: pa.Table, ee: dict[str, np.ndarray]) -> dict:
    n = joint_table.num_rows
    if len(ee["state"]) != n:
        raise ValueError(f"length mismatch: joint {n}, EE {len(ee['state'])}")
    if not np.array_equal(joint_table.column("frame_index").to_numpy(), ee["frame_index"]):
        raise ValueError("frame_index mismatch")
    dt = float(np.abs(joint_table.column("timestamp").to_numpy() - ee["timestamp"]).max())
    if dt > TIMESTAMP_TOLERANCE:
        raise ValueError(f"timestamp mismatch {dt}")
    joint_state = _stack(joint_table.column("observation.state"))
    gripper_gap = float(np.abs(joint_state[:, [6, 13]] - ee["state"][:, [7, 15]]).max())
    if gripper_gap > GRIPPER_TOLERANCE:
        raise ValueError(f"gripper mismatch {gripper_gap}")
    quaternion = ee["state"].reshape(n, 2, 8)[..., 3:7]
    norm_gap = float(np.abs(np.linalg.norm(quaternion, axis=-1) - 1.0).max())
    if norm_gap > QUATERNION_NORM_TOLERANCE:
        raise ValueError(f"quaternion norm {norm_gap}")
    next_gap, sign_flips = 0.0, 0
    if n > 1:
        action = ee["action"][:-1].reshape(n - 1, 2, 8).copy()
        following = ee["state"][1:].reshape(n - 1, 2, 8)
        flip = (action[..., 3:7] * following[..., 3:7]).sum(-1) < 0
        action[..., 3:7] = np.where(flip[..., None], -action[..., 3:7], action[..., 3:7])
        next_gap, sign_flips = float(np.abs(action - following).max()), int(flip.sum())
    if next_gap > NEXT_POSE_TOLERANCE:
        raise ValueError(f"EE action is not the next EE state ({next_gap})")
    return {"frames": n, "timestamp_gap": dt, "gripper_gap": gripper_gap, "quaternion_norm_gap": norm_gap,
            "next_pose_gap": next_gap, "next_pose_quaternion_sign_flips": sign_flips}


def convert(joint_root: Path, ee_root: Path, output: Path, limit: int | None = None) -> dict:
    joint_root, ee_root, output = Path(joint_root).resolve(), Path(ee_root).resolve(), Path(output)
    info = json.loads((joint_root / "meta/info.json").read_text())
    ee_info = json.loads((ee_root / "meta/info.json").read_text())
    for key in ("total_episodes", "total_frames", "fps"):
        if info[key] != ee_info[key]:
            raise ValueError(f"{key}: joint {info[key]} vs EE {ee_info[key]}")
    if output.exists():
        raise FileExistsError(f"{output} exists; convert into a fresh directory")
    (output / "meta").mkdir(parents=True)
    for name in ("episodes.jsonl", "tasks.jsonl"):
        shutil.copy2(joint_root / "meta" / name, output / "meta" / name)
    os.symlink(joint_root / "videos", output / "videos")
    ee = load_ee(ee_root)
    episodes = [json.loads(line) for line in (joint_root / "meta/episodes.jsonl").read_text().splitlines() if line]
    old_stats = {row["episode_index"]: row for row in (
        json.loads(line) for line in (joint_root / "meta/episodes_stats.jsonl").read_text().splitlines() if line)}
    if limit:
        episodes = episodes[:limit]
    rows, per_episode = [], {}
    for episode in episodes:
        index = int(episode["episode_index"])
        relative = info["data_path"].format(episode_chunk=index // int(info["chunks_size"]), episode_index=index)
        table = pq.read_table(joint_root / relative)
        checks = episode_checks(table, ee[index])
        list_type = pa.list_(pa.float32())
        columns = {name: table.column(name) for name in table.column_names
                   if name not in ("observation.state", "action")}
        columns["observation.joint_state"] = table.column("observation.state")
        columns["action_joint"] = table.column("action")
        columns["observation.state"] = pa.array(ee[index]["state"].astype(np.float32).tolist(), type=list_type)
        columns["action"] = pa.array(ee[index]["action"].astype(np.float32).tolist(), type=list_type)
        out_path = output / relative
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(columns), out_path)
        row = old_stats[index]
        row["stats"]["observation.joint_state"] = row["stats"].pop("observation.state")
        row["stats"]["action_joint"] = row["stats"].pop("action")
        row["stats"]["observation.state"] = _stats(ee[index]["state"])
        row["stats"]["action"] = _stats(ee[index]["action"])
        rows.append(row)
        per_episode[index] = checks
    if limit:  # a local check export: metadata covers only the converted episodes
        (output / "meta/episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episodes))
        info["total_episodes"] = len(episodes)
        info["total_frames"] = int(sum(v["frames"] for v in per_episode.values()))
        info["splits"] = {"train": f"0:{len(episodes)}"}
    features = dict(info["features"])
    features["observation.joint_state"] = features.pop("observation.state")
    features["action_joint"] = features.pop("action")
    for name in ("observation.state", "action"):
        features[name] = {"dtype": "float32", "shape": [16], "names": NAMES}
    info["features"] = features
    (output / "meta/info.json").write_text(json.dumps(info, indent=4) + "\n")
    (output / "meta/episodes_stats.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    values = list(per_episode.values())
    record = {
        "protocol": PROTOCOL, "quaternion_order": QUATERNION_ORDER, "layout": NAMES,
        "state": "EE release observation.state: per arm link6 position (env-origin relative) + quaternion wxyz + "
                 "gripper (0 closed, 1 open) at frame k",
        "action": "EE release action = the EE state at frame k + 1",
        "joint_root": str(joint_root), "ee_root": str(ee_root),
        "joint_info_sha256": _sha256(joint_root / "meta/info.json"), "ee_info_sha256": _sha256(ee_root / "meta/info.json"),
        "episodes": len(values), "frames": int(sum(v["frames"] for v in values)),
        "max_timestamp_gap": max(v["timestamp_gap"] for v in values),
        "max_gripper_gap": max(v["gripper_gap"] for v in values),
        "max_quaternion_norm_gap": max(v["quaternion_norm_gap"] for v in values),
        "max_next_pose_gap": max(v["next_pose_gap"] for v in values),
        "next_pose_comparison": "up to the per-arm quaternion sign (q and -q are the same rotation)",
        "next_pose_quaternion_sign_flips": sum(v["next_pose_quaternion_sign_flips"] for v in values),
        "episodes_with_sign_flips": sum(1 for v in values if v["next_pose_quaternion_sign_flips"]),
        "per_episode": {str(key): value for key, value in sorted(per_episode.items())},
    }
    (output / "meta/vr4wam_eef16.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--joint-root", type=Path, required=True)
    parser.add_argument("--ee-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None, help="first N episodes only (local checks)")
    args = parser.parse_args()
    record = convert(args.joint_root, args.ee_root, args.output, args.limit)
    print("ROBODOJO_EEF16_OK", args.output, "episodes", record["episodes"], "frames", record["frames"],
          "max_next_pose_gap", f"{record['max_next_pose_gap']:.2e}", "max_gripper_gap",
          f"{record['max_gripper_gap']:.1e}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
