#!/usr/bin/env python3
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Offline replay of a RoboDojo EEF checkpoint through the simulator's deploy path.

Plumbing check before the simulator evaluation (RoboDojo has no held-out split: every replayed episode is training
data, so the numbers show that loading, preprocessing and decoding work, not generalization). Every ``--stride``
frames an env-shaped observation is rebuilt from the export (native camera frames, link6 poses xyz + wxyz and
open-fraction grippers, ``benchmarks.robodojo.policy_adapter.robodojo_obs_from_export``), mapped by the same
``deploy_observation`` the XPolicyLab wrapper uses, and passed to the deploy policy's ``_infer_action_chunk``
(``benchmarks/robotwin/vr4wam_policy/deploy_policy.py`` with the line's task, ``train_equivalent`` images, 32-step
chunk, 10 sampling steps, text CFG 1.0). The decoded absolute targets (``ee_action_chunk``) are compared with the
recorded next poses (``action`` rows t..t+31): position (cm), rotation (deg) and gripper error per chunk step and arm,
beside a hold-still baseline (every target = the current pose).

    one shard:  robodojo_offline_eval.py --overrides benchmark=robodojo_finetune space=<space> \
                    --checkpoint step_N.pt --stats dataset_stats.json \
                    --dataset-dir <export> --num-shards 8 --shard-index i --output shard_i.json
    merge:      robodojo_offline_eval.py --merge shard_*.json --output report.json
    all GPUs:   robodojo_offline_eval.py --gpus 8 <shard args> --output report.json  (one child per GPU, then merge;
                for job runners that cannot background shell jobs with '&')
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import time
from pathlib import Path

for _key in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "GROUP_RANK",
             "ROLE_RANK", "PMI_SIZE", "OMPI_COMM_WORLD_SIZE", "MV2_COMM_WORLD_SIZE"):
    os.environ.pop(_key, None)

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HORIZON = 32
REPORT_STEPS = (1, 8, 16, 24, 32)
VIDEO_KEYS = {"head": "observation.images.cam_high", "left": "observation.images.cam_left_wrist",
              "right": "observation.images.cam_right_wrist"}


def _load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pick_episodes(dataset_dir, per_task, explicit=None):
    """The first ``per_task`` episodes of every task (export order), or the given indices."""
    rows = [json.loads(line) for line in (Path(dataset_dir) / "meta/episodes.jsonl").read_text().splitlines() if line]
    episodes = {int(row["episode_index"]): row for row in rows}
    if explicit:
        unknown = sorted(set(explicit) - set(episodes))
        if unknown:
            raise SystemExit(f"Episodes {unknown[:5]} are not in the export")
        return sorted(set(explicit)), episodes
    chosen, seen = [], {}
    for index in sorted(episodes):
        task = episodes[index]["tasks"][0]
        if seen.get(task, 0) < per_task:
            chosen.append(index)
            seen[task] = seen.get(task, 0) + 1
    return chosen, episodes


def read_episode(dataset_dir, episode_index):
    import pyarrow.parquet as pq

    info = json.loads((Path(dataset_dir) / "meta/info.json").read_text())
    chunk = episode_index // int(info["chunks_size"])
    table = pq.read_table(Path(dataset_dir) / info["data_path"].format(episode_chunk=chunk, episode_index=episode_index),
                          columns=["observation.state", "action", "frame_index"])
    state = np.asarray(table.column("observation.state").to_pylist(), dtype=np.float64)
    action = np.asarray(table.column("action").to_pylist(), dtype=np.float64)
    frame_index = np.asarray(table.column("frame_index").to_pylist(), dtype=np.int64).reshape(-1)
    videos = {camera: Path(dataset_dir) / info["video_path"].format(
        episode_chunk=chunk, video_key=key, episode_index=episode_index) for camera, key in VIDEO_KEYS.items()}
    return state, action, frame_index, videos


def decode_frames(path, wanted):
    import av

    wanted = sorted({int(index) for index in wanted})
    frames = {}
    with av.open(str(path)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if index in wanted:
                frames[index] = frame.to_ndarray(format="rgb24")
            if len(frames) == len(wanted) or index > wanted[-1]:
                break
    missing = set(wanted) - set(frames)
    if missing:
        raise ValueError(f"{path}: frames {sorted(missing)[:5]} not decoded")
    return frames


def _rotation_wxyz(quaternion):
    q = quaternion / np.linalg.norm(quaternion, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def chunk_errors(predicted, target):
    """Per step and arm: position (cm), rotation (deg), gripper; inputs [T, 16] wxyz layout."""
    predicted, target = np.asarray(predicted).reshape(-1, 2, 8), np.asarray(target).reshape(-1, 2, 8)
    position = np.linalg.norm(predicted[..., :3] - target[..., :3], axis=-1) * 100.0
    relative = np.swapaxes(_rotation_wxyz(predicted[..., 3:7]), -1, -2) @ _rotation_wxyz(target[..., 3:7])
    rotation = np.degrees(np.arccos(np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1) / 2, -1.0, 1.0)))
    gripper = np.abs(predicted[..., 7] - target[..., 7])
    return {"position_cm": position, "rotation_deg": rotation, "gripper": gripper}


def summarize(errors):
    stacked = {key: np.stack([np.asarray(window[key]) for window in errors]) for key in errors[0]}  # [N, T, 2]
    return {key: {"mean_chunk": float(value.mean()),
                  **{f"step_{step}": float(value[:, step - 1].mean()) for step in REPORT_STEPS},
                  "left_mean_chunk": float(value[..., 0].mean()), "right_mean_chunk": float(value[..., 1].mean())}
            for key, value in stacked.items()}


def merge_windows(windows):
    if not windows:
        raise ValueError("No windows to summarize")
    ordered = sorted(windows, key=lambda window: window["window"])
    per_task = {}
    for task in sorted({window["task"] for window in ordered}):
        subset = [window for window in ordered if window["task"] == task]
        per_task[task] = {"windows": len(subset), "model_position_cm": summarize([w["model"] for w in subset])["position_cm"]["mean_chunk"],
                          "hold_position_cm": summarize([w["hold_still"] for w in subset])["position_cm"]["mean_chunk"]}
    return {"model": summarize([window["model"] for window in ordered]),
            "hold_still": summarize([window["hold_still"] for window in ordered]), "per_task": per_task}


def merge_reports(paths, output):
    reports = [json.loads(Path(path).read_text()) for path in paths]
    first = reports[0]
    shards = sorted(report["shard_index"] for report in reports)
    if shards != list(range(first["num_shards"])):
        raise SystemExit(f"Expected shards 0..{first['num_shards'] - 1}, got {shards}")
    for report in reports:
        for key in ("overrides", "checkpoint", "planned_windows", "replayed_episodes"):
            if report[key] != first[key]:
                raise SystemExit(f"Shard {report['shard_index']} differs in {key}")
    windows = [window for report in reports for window in report["per_window"]]
    merged = {key: first[key] for key in first if key not in {"per_window", "shard_index", "windows", "seconds",
                                                               "model", "hold_still", "per_task"}}
    merged.update(windows=len(windows), complete=len(windows) == first["planned_windows"],
                  seconds_max_shard=max(report["seconds"] for report in reports))
    merged.update(merge_windows(windows))
    Path(output).write_text(json.dumps(merged, indent=1) + "\n")
    print_summary("ROBODOJO_OFFLINE_EVAL_MERGED", merged)
    return merged


def print_summary(tag, report):
    position = report["model"]["position_cm"]
    print(tag, f"model={' '.join(report['overrides'])}", f"windows={report['windows']}/{report['planned_windows']}",
          f"pos_cm(step1/8/24/32/mean)={position['step_1']:.3f}/{position['step_8']:.3f}/{position['step_24']:.3f}/"
          f"{position['step_32']:.3f}/{position['mean_chunk']:.3f}",
          f"hold_pos_cm(mean)={report['hold_still']['position_cm']['mean_chunk']:.3f}",
          f"rot_deg(mean)={report['model']['rotation_deg']['mean_chunk']:.3f}",
          f"grip(mean)={report['model']['gripper']['mean_chunk']:.3f}", flush=True)


def run_all_gpus(args, argv):
    """One child per GPU (CUDA_VISIBLE_DEVICES=i, shard i of n), then the merged report; non-zero if any child fails."""
    import subprocess
    import sys

    gpus = int(args.gpus)
    shard_dir = args.output.parent / f"{args.output.stem}_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    passthrough, skip = [], False
    for index, token in enumerate(argv):
        if skip:
            skip = False
            continue
        if token in ("--gpus", "--output", "--num-shards", "--shard-index"):
            skip = True
            continue
        if token.split("=", 1)[0] in ("--gpus", "--output", "--num-shards", "--shard-index"):
            continue
        passthrough.append(token)
    children = []
    for shard in range(gpus):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(shard))
        log = open(shard_dir / f"shard_{shard}.log", "w")
        command = [sys.executable, str(Path(__file__).resolve()), *passthrough, "--num-shards", str(gpus),
                   "--shard-index", str(shard), "--output", str(shard_dir / f"shard_{shard}.json")]
        children.append((shard, subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT), log))
    failed = []
    for shard, process, log in children:
        code = process.wait()
        log.close()
        tail = (shard_dir / f"shard_{shard}.log").read_text().strip().splitlines()[-1:]
        print(f"ROBODOJO_OFFLINE_EVAL_SHARD shard={shard} exit={code} {tail[0][:200] if tail else ''}", flush=True)
        if code:
            failed.append(shard)
    if failed:
        for shard in failed:
            print(f"--- shard {shard} log tail ---", flush=True)
            print("\n".join((shard_dir / f"shard_{shard}.log").read_text().splitlines()[-25:]), flush=True)
        print(f"ROBODOJO_OFFLINE_EVAL_FAILED shards={failed}", flush=True)
        return 1
    merged = merge_reports(sorted(shard_dir.glob("shard_*.json")), args.output)
    return 0 if merged.get("complete") else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpus", type=int, default=None, help="run one shard per GPU in child processes and merge")
    parser.add_argument("--merge", nargs="+", type=Path, help="merge these shard reports into --output and exit")
    parser.add_argument("--overrides", nargs="+", help="Hydra overrides of the evaluated model, e.g. benchmark=robodojo_finetune space=vjepa21")
    parser.add_argument("--checkpoint", type=str)
    parser.add_argument("--stats", type=str, default=None, help="the run's dataset_stats.json")
    parser.add_argument("--dataset-dir", type=Path, help="the converted EEF16 export")
    parser.add_argument("--episodes-per-task", type=int, default=1)
    parser.add_argument("--episodes", type=int, nargs="+", default=None)
    parser.add_argument("--stride", type=int, default=50, help="frames between chunk starts (2 s at 25 fps)")
    parser.add_argument("--max-windows", type=int, default=6, help="chunk starts per episode")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--step", type=int, default=None, help="training step, for the report")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.merge:
        merge_reports(args.merge, args.output)
        return 0
    if args.gpus:
        import sys

        return run_all_gpus(args, sys.argv[1:])
    for name in ("overrides", "checkpoint", "dataset_dir"):
        if getattr(args, name) is None:
            parser.error(f"--{name.replace('_', '-')} is required for a replay shard")
    if not 0 <= args.shard_index < args.num_shards:
        raise SystemExit("--shard-index must be inside [0, --num-shards)")

    started = time.time()
    adapter = _load("robodojo_policy_adapter", "benchmarks/robodojo/policy_adapter.py")
    deploy = _load("robodojo_eval_deploy_policy", "benchmarks/robotwin/vr4wam_policy/deploy_policy.py")
    replayed, episodes = pick_episodes(args.dataset_dir, args.episodes_per_task, args.episodes)
    plan, sources = [], {}
    for episode_index in replayed:
        sources[episode_index] = read_episode(args.dataset_dir, episode_index)
        state = sources[episode_index][0]
        for t in list(range(0, len(state) - HORIZON, args.stride))[: args.max_windows]:
            plan.append((episode_index, t, len(plan)))
    mine = [entry for entry in plan if entry[2] % args.num_shards == args.shard_index]

    policy = deploy.get_model({
        "sim_cfg_name": "sim_robotwin.yaml", "sim_overrides": json.dumps(args.overrides), "ckpt_setting": str(args.checkpoint),
        "dataset_stats_path": str(args.stats), "device": args.device, "mixed_precision": "bf16",
        "action_horizon": None, "replan_steps": 24, "num_inference_steps": 10, "sigma_shift": None,
        "seed": args.seed, "text_cfg_scale": 1.0, "negative_prompt": "", "rand_device": "cpu", "tiled": False,
        "image_preprocess_mode": "train_equivalent"})
    if not (getattr(policy, "eef_control", False) and getattr(policy, "eef_relative", False)):
        raise SystemExit("The checkpoint is not a relative-canonical EEF policy")
    if policy.action_horizon != HORIZON:
        raise SystemExit(f"Expected a {HORIZON}-step action horizon, got {policy.action_horizon}")

    windows = []
    for episode_index in replayed:
        state, action, frame_index, videos = sources[episode_index]
        starts = [(t, index) for episode, t, index in mine if episode == episode_index]
        if not starts:
            continue
        frames = {camera: decode_frames(videos[camera], [frame_index[t] for t, _ in starts]) for camera in videos}
        task = episodes[episode_index]["tasks"][0]
        for t, window in starts:
            obs = adapter.robodojo_obs_from_export(*(frames[camera][int(frame_index[t])] for camera in ("head", "left", "right")),
                                                   state[t])
            chunk = policy._infer_action_chunk(adapter.deploy_observation(obs), task)
            predicted = adapter.ee_action_chunk(chunk, HORIZON).astype(np.float64)
            target = action[t:t + HORIZON]
            windows.append({
                "episode": episode_index, "start": t, "window": window, "task": task,
                "model": {key: value.tolist() for key, value in chunk_errors(predicted, target).items()},
                "hold_still": {key: value.tolist() for key, value
                               in chunk_errors(np.repeat(state[t:t + 1], HORIZON, 0), target).items()},
            })
    report = {
        "overrides": list(args.overrides), "step": args.step, "checkpoint": str(args.checkpoint), "stats": str(args.stats),
        "dataset_dir": str(args.dataset_dir), "replayed_episodes": replayed, "episodes_are_held_out": False,
        "note": "RoboDojo has no held-out split: a plumbing check of the deploy path, not validation",
        "stride_frames": args.stride, "max_windows_per_episode": args.max_windows, "horizon": HORIZON,
        "deploy": {"image_preprocess_mode": "train_equivalent", "num_inference_steps": 10, "text_cfg_scale": 1.0,
                   "replan_steps": 24, "seed": args.seed},
        "num_shards": args.num_shards, "shard_index": args.shard_index,
        "planned_windows": len(plan), "windows": len(windows), "per_window": windows,
        "seconds": round(time.time() - started, 1),
    }
    report.update(merge_windows(windows) if windows else {})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report) + "\n")
    if windows:
        print_summary(f"ROBODOJO_OFFLINE_EVAL shard={args.shard_index}/{args.num_shards}", report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
