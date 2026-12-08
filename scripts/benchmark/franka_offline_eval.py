#!/usr/bin/env python3
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Offline replay of a Franka fine-tune on the held-out episodes.

The training subset keeps ``--train-episodes`` of the export's episodes (sha256-ranked, seed
``--episode-subset-seed``, as ``BaseLerobotDataset``); the rest are replayed here. Every ``--stride``
frames the policy gets what the deploy path gives it: the three cameras on the train-equivalent canvas
(the RoboTwin deploy policy's builder), the measured hand-TCP pose as normalized proprio and the task
prompt; ``infer_action`` samples a 32-step chunk (10 steps), which is de-normalized and composed with the
observed pose into absolute hand-TCP targets. Those are compared with the recorded next poses
(``action`` rows t..t+31 = poses t+1..t+32): position error (cm), rotation error (deg) and gripper error,
per chunk step and per arm. A hold-still baseline (every target = the current pose) is reported beside it.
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
import torch

ROOT = Path(__file__).resolve().parents[2]
HORIZON = 32
REPORT_STEPS = (1, 8, 16, 32)


def deploy_module():
    spec = importlib.util.spec_from_file_location(
        "franka_eval_deploy_policy", ROOT / "benchmarks/robotwin/vr4wam_policy/deploy_policy.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compose_config(overrides=()):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        return compose(config_name="train", overrides=list(overrides))


def split_episodes(dataset_dir, train_episodes, seed):
    """(held-out indices, train indices, episode metadata) under the training subset rule."""
    from vr4wam.datasets.lerobot.episode_subset import select_episodes_per_task

    rows = [json.loads(line) for line in (Path(dataset_dir) / "meta/episodes.jsonl").read_text().splitlines() if line]
    episodes = {int(row["episode_index"]): row for row in rows}
    selected, _ = select_episodes_per_task(episodes, list(episodes), episodes_per_task=int(train_episodes),
                                           seed=int(seed), dataset_name=Path(dataset_dir).name)
    return sorted(set(episodes) - set(selected)), sorted(selected), episodes


def read_episode(dataset_dir, episode_index):
    import pyarrow.parquet as pq

    info = json.loads((Path(dataset_dir) / "meta/info.json").read_text())
    chunk = episode_index // int(info["chunks_size"])
    table = pq.read_table(Path(dataset_dir) / info["data_path"].format(episode_chunk=chunk, episode_index=episode_index))
    state = np.asarray(table.column("observation.state").to_pylist(), dtype=np.float64)
    action = np.asarray(table.column("action").to_pylist(), dtype=np.float64)
    frame_index = {camera: np.asarray(table.column(f"observation.frame_idx.{camera}").to_pylist()).reshape(-1)
                   for camera in ("head", "left", "right")}
    videos = {camera: Path(dataset_dir) / info["video_path"].format(
        episode_chunk=chunk, video_key=f"observation.images.{camera}", episode_index=episode_index)
        for camera in ("head", "left", "right")}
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


def _rotation(quaternion_xyzw):
    q = quaternion_xyzw / np.linalg.norm(quaternion_xyzw, axis=-1, keepdims=True)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def chunk_errors(predicted, target):
    """Per step and arm: position (cm), rotation (deg), gripper; inputs [T, 16] xyzw layout."""
    predicted, target = predicted.reshape(-1, 2, 8), target.reshape(-1, 2, 8)
    position = np.linalg.norm(predicted[..., :3] - target[..., :3], axis=-1) * 100.0
    relative = np.swapaxes(_rotation(predicted[..., 3:7]), -1, -2) @ _rotation(target[..., 3:7])
    rotation = np.degrees(np.arccos(np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1) / 2, -1.0, 1.0)))
    gripper = np.abs(predicted[..., 7] - target[..., 7])
    return {"position_cm": position, "rotation_deg": rotation, "gripper": gripper}


def summarize(errors):
    """Mean over windows: per report step (both arms averaged) and per arm over the chunk."""
    stacked = {key: np.stack([np.asarray(window[key]) for window in errors]) for key in errors[0]}  # [N, T, 2]
    summary = {}
    for key, value in stacked.items():
        summary[key] = {
            "mean_chunk": float(value.mean()),
            **{f"step_{step}": float(value[:, step - 1].mean()) for step in REPORT_STEPS},
            "left_mean_chunk": float(value[..., 0].mean()), "right_mean_chunk": float(value[..., 1].mean()),
        }
    return summary


def merge_windows(windows):
    """Summaries of a window list (one shard, or every shard of a step concatenated)."""
    if not windows:
        raise ValueError("No windows to summarize")
    ordered = sorted(windows, key=lambda window: window["window"])
    per_episode = {}
    for episode in sorted({window["episode"] for window in ordered}):
        subset = [window for window in ordered if window["episode"] == episode]
        per_episode[str(episode)] = {"windows": len(subset),
                                     "model": summarize([window["model"] for window in subset]),
                                     "hold_still": summarize([window["hold_still"] for window in subset])}
    return {"model": summarize([window["model"] for window in ordered]),
            "hold_still": summarize([window["hold_still"] for window in ordered]),
            "per_episode": per_episode}


class FrankaPolicy:
    """The deploy path of benchmarks/robotwin/vr4wam_policy/deploy_policy.py on Franka inputs."""

    def __init__(self, cfg, checkpoint, stats, *, device, num_inference_steps):
        from hydra.utils import instantiate
        from omegaconf import OmegaConf

        from vr4wam.datasets.lerobot.utils.normalizer import (
            load_dataset_stats_from_json,
        )
        from vr4wam.utils.model_input import observation_input_dtype

        self.deploy = deploy_module()
        model_cfg = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))
        model_cfg.load_text_encoder = True
        self.model = instantiate(model_cfg, model_dtype=torch.bfloat16, device=device)
        self.model.load_checkpoint(str(checkpoint))
        self.model = self.model.to(device).eval()
        self.input_dtype = observation_input_dtype(self.model)
        self.processor = instantiate(cfg.data.train.processor).eval()
        self.processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(stats)))
        transforms = self.processor.action_state_transforms or []
        if len(transforms) != 1 or type(transforms[0]).__name__ != "EEF16ToRelativeCanonical":
            raise ValueError("Expected the relative-canonical EEF processor")
        self.transform = transforms[0]
        self.device = device
        self.num_inference_steps = int(num_inference_steps)
        num_frames = int(cfg.data.train.num_frames)
        self.num_video_frames = (num_frames - 1) // int(cfg.data.train.action_video_freq_ratio) + 1

    def image(self, head, left, right):
        canvas = self.deploy._build_train_equivalent_robotwin_image_tensor(
            {"head_camera": {"rgb": head}, "left_camera": {"rgb": left}, "right_camera": {"rgb": right}})
        return canvas.to(device=self.device, dtype=self.input_dtype) * 2.0 - 1.0

    def proprio(self, state16):
        batch = {"state": {"default": torch.as_tensor(state16, dtype=torch.float32).unsqueeze(0)}}
        batch = self.processor.action_state_transform(batch)
        return self.processor.normalizer.forward(batch)["state"]["default"]

    @torch.no_grad()
    def chunk(self, head, left, right, state16, prompt, seed):
        prediction = self.model.infer_action(
            prompt=prompt, input_image=self.image(head, left, right), action_horizon=HORIZON,
            num_video_frames=self.num_video_frames, proprio=self.proprio(state16), negative_prompt="",
            text_cfg_scale=1.0, num_inference_steps=self.num_inference_steps, sigma_shift=None, seed=int(seed),
            rand_device="cpu", tiled=False)
        action = prediction["action"]
        if action.ndim == 2:
            action = action.unsqueeze(0)
        normalizer = self.processor.normalizer.normalizers["action"]["default"]
        denormalized = normalizer.backward(action[..., :20].to(dtype=torch.float32, device="cpu"))
        absolute = self.transform.decode(denormalized, torch.as_tensor(state16, dtype=torch.float32))
        return absolute[0].double().numpy()  # [T, 16], xyzw


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--stats", type=Path, required=True, help="the run's dataset_stats.json")
    parser.add_argument("--dataset-dir", type=Path, required=True, help="converted EEF16 export")
    parser.add_argument("--train-episodes", type=int, required=True)
    parser.add_argument("--episode-subset-seed", type=int, required=True)
    parser.add_argument("--stride", type=int, default=15, help="frames between chunk starts (0.5 s at 30 fps)")
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--step", type=int, default=None, help="training step, for the report")
    parser.add_argument("--max-windows", type=int, default=None, help="cap per episode (smoke tests)")
    parser.add_argument("--episodes", type=int, nargs="+", default=None,
                        help="replay these episodes instead of the held-out ones (a full-data run has none "
                             "held out: its episodes are training data and the result is not generalization)")
    parser.add_argument("--num-shards", type=int, default=1, help="split the windows across this many workers")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("overrides", nargs="+",
                        help="the model's training overrides, e.g. benchmark=franka_finetune franka.task=pick_screw "
                             "space=vjepa21 (finetune_checkpoint is not needed)")
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        raise SystemExit("--shard-index must be inside [0, --num-shards)")

    started = time.time()
    held_out, train, episodes = split_episodes(args.dataset_dir, args.train_episodes, args.episode_subset_seed)
    replayed = sorted(args.episodes) if args.episodes is not None else held_out
    if not replayed:
        raise SystemExit("No episodes to replay: pass --episodes for a run that holds none out")
    unknown = sorted(set(replayed) - set(episodes))
    if unknown:
        raise SystemExit(f"Episodes {unknown} are not in the export")
    cfg = compose_config(args.overrides)
    if [str(path) for path in cfg.data.train.dataset_dirs] != [str(args.dataset_dir)]:
        raise ValueError("The task trains on another export than --dataset-dir")
    from vr4wam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT

    # One flat, deterministic window list, so every shard uses the same per-window seed and the shard
    # reports merge into exactly the single-process result.
    plan, sources = [], {}
    for episode_index in replayed:
        sources[episode_index] = read_episode(args.dataset_dir, episode_index)
        state = sources[episode_index][0]
        for t in list(range(0, len(state) - HORIZON, args.stride))[: args.max_windows]:
            plan.append((episode_index, t, len(plan)))
    mine = [entry for entry in plan if entry[2] % args.num_shards == args.shard_index]

    policy = FrankaPolicy(cfg, args.checkpoint, args.stats, device=args.device,
                          num_inference_steps=args.num_inference_steps)
    windows = []
    for episode_index in replayed:
        state, action, frame_index, videos = sources[episode_index]
        starts = [(t, index) for episode, t, index in mine if episode == episode_index]
        if not starts:
            continue
        frames = {camera: decode_frames(videos[camera], [frame_index[camera][t] for t, _ in starts])
                  for camera in videos}
        prompt = DEFAULT_PROMPT.format(task=episodes[episode_index]["tasks"][0])
        for t, window in starts:
            predicted = policy.chunk(*(frames[camera][int(frame_index[camera][t])] for camera in ("head", "left", "right")),
                                     state[t], prompt, args.seed + window)
            target = action[t:t + HORIZON]
            windows.append({
                "episode": episode_index, "start": t, "window": window,
                "model": {key: value.tolist() for key, value in chunk_errors(predicted, target).items()},
                "hold_still": {key: value.tolist() for key, value
                               in chunk_errors(np.repeat(state[t:t + 1], HORIZON, 0), target).items()},
            })
    report = {
        "overrides": args.overrides, "step": args.step, "checkpoint": str(args.checkpoint), "stats": str(args.stats),
        "dataset_dir": str(args.dataset_dir), "replayed_episodes": replayed, "held_out_episodes": held_out,
        "episodes_are_held_out": replayed == held_out, "train_episodes": len(train),
        "stride_frames": args.stride, "horizon": HORIZON, "num_inference_steps": args.num_inference_steps,
        "seed": args.seed, "num_shards": args.num_shards, "shard_index": args.shard_index,
        "planned_windows": len(plan), "windows": len(windows), "per_window": windows,
        "seconds": round(time.time() - started, 1),
    }
    report.update(merge_windows(windows))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report) + "\n")
    position = report["model"]["position_cm"]
    print("FRANKA_OFFLINE_EVAL", f"step={args.step}", f"shard={args.shard_index}/{args.num_shards}",
          f"windows={len(windows)}",
          f"pos_cm(step1/8/32/mean)={position['step_1']:.2f}/{position['step_8']:.2f}/{position['step_32']:.2f}/{position['mean_chunk']:.2f}",
          f"hold_pos_cm(mean)={report['hold_still']['position_cm']['mean_chunk']:.2f}",
          f"rot_deg(mean)={report['model']['rotation_deg']['mean_chunk']:.2f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
