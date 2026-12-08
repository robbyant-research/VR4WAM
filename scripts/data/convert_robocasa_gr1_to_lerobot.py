#!/usr/bin/env python3
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Convert OpenWAM/RoboCasa_GR1 (24 LeRobot v3.0 task archives) into one LeRobot v2.0 dataset with 29-D joints.

Source: the Hugging Face dataset ``OpenWAM/RoboCasa_GR1`` (24 archives
``gr1_unified.<Task>_GR1ArmsAndWaistFourierHands_1000.tar``, 24,000 trajectories, 20 fps, one 256x256 H.264 ego
view). Each archive keeps the original 44-D joint vectors (``observation.state`` / ``action``) next to
end-effector columns computed by forward kinematics.

The converter keeps the 29 joints that ``GR1ArmsAndWaistFourierHands`` controls:
    [left_arm(7), left_hand(6), right_arm(7), right_hand(6), waist(3)]
    = source indices [0:7, 7:13, 22:29, 29:35, 41:44]
and checks that every other dimension ([13:22, 35:41]) is zero (below 1e-5) before it drops them.

Videos are H.264 yuv420p 256x256 at 20 fps, one file per episode. By default each file is copied as it is, after
ffprobe confirms the codec, the resolution and the frame count. ``--reencode-gop N`` (N > 0) re-encodes with
libx264 and GOP N for faster seeking.

Output (one LeRobot v2.0 dataset):
  * ``data/chunk-XXX/episode_XXXXXX.parquet`` (29-D float32 ``observation.state`` & ``action``, exact
    ``timestamp = frame_index / 20.0``, 0-based global ``task_index``)
  * ``videos/chunk-XXX/observation.images.ego_view/episode_XXXXXX.mp4``
  * ``meta/{info.json,tasks.jsonl,episodes.jsonl,stats.json,vr4wam_robocasa_gr1_joint29.json}``
  * Prompts are the ``unlocked_waist: ...`` strings of ``meta/tasks.parquet``, the text that the simulator
    returns as ``annotation.human.coarse_action``.

Usage:
  convert_robocasa_gr1_to_lerobot.py --raw-tars-dir /path/to/raw_tars --out /path/to/out \\
      [--work-dir /tmp/work] [--workers 24] [--limit-per-tar N] [--reencode-gop 0]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tarfile
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

FPS = 20
CHUNK = 1000
SIZE = 256
CAMERA_KEY = "ego_view"
VIDEO_FEATURE_KEY = f"observation.images.{CAMERA_KEY}"
ACTION_DIM = 29
PROPRIO_DIM = 29
PROTOCOL = "robocasa_gr1_joint29_v1"
SOURCE_REPO = "OpenWAM/RoboCasa_GR1"
EXPECTED_TAR_COUNT = 24
UNUSED_TOL = 1e-5

ACTIVE_INDICES = np.asarray(
    [*range(0, 7), *range(7, 13), *range(22, 29), *range(29, 35), *range(41, 44)],
    dtype=np.int64,
)
UNUSED_INDICES = np.asarray([*range(13, 22), *range(35, 41)], dtype=np.int64)
RELATIVE_INDICES = np.asarray(
    [0, 1, 2, 3, 4, 5, 6, 13, 14, 15, 16, 17, 18, 19, 26, 27, 28],
    dtype=np.int64,
)
JOINT29_NAMES = [
    *[f"left_arm_{i}" for i in range(7)],
    *[f"left_hand_{i}" for i in range(6)],
    *[f"right_arm_{i}" for i in range(7)],
    *[f"right_hand_{i}" for i in range(6)],
    *[f"waist_{i}" for i in range(3)],
]


def _task_name_from_tar(tar_path: Path) -> str:
    name = tar_path.name
    prefix = "gr1_unified."
    suffix = "_GR1ArmsAndWaistFourierHands_1000.tar"
    if not (name.startswith(prefix) and name.endswith(suffix)):
        raise ValueError(f"Unexpected GR1 tar filename: {name}")
    return name[len(prefix):-len(suffix)]


def _file_index(path: Path) -> tuple[int, int]:
    return int(path.parent.name.split("-")[1]), int(path.stem.split("-")[1])


def _ffprobe_video(video_path: Path) -> tuple[str, int, int, str, int]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,width,height,pix_fmt,nb_frames",
        "-of",
        "csv=p=0",
        str(video_path),
    ]
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {video_path}: {done.stderr[-300:]}")
    line = done.stdout.strip().splitlines()[0]
    codec, width, height, pix_fmt, nb_frames = [x.strip() for x in line.split(",")]
    return codec, int(width), int(height), pix_fmt, int(nb_frames)


def _sample_video_image_stats(video_path: Path, length: int, n_samples: int = 8) -> dict:
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    done = subprocess.run(cmd, capture_output=True)
    if done.returncode != 0:
        raise RuntimeError(f"ffmpeg decode failed for {video_path}: {done.stderr.decode()[-300:]}")
    raw = np.frombuffer(done.stdout, dtype=np.uint8)
    expected_bytes = length * SIZE * SIZE * 3
    if raw.size != expected_bytes:
        raise ValueError(f"{video_path}: decoded {raw.size} bytes != expected {expected_bytes}")
    frames = raw.reshape(length, SIZE, SIZE, 3)
    picks = np.linspace(0, length - 1, num=min(n_samples, length)).round().astype(int)
    sample = frames[picks].astype(np.float64) / 255.0
    return {
        "min": sample.min(axis=(0, 1, 2)).tolist(),
        "max": sample.max(axis=(0, 1, 2)).tolist(),
        "mean": sample.mean(axis=(0, 1, 2)).tolist(),
        "std": sample.std(axis=(0, 1, 2)).tolist(),
        "count": [int(len(picks))],
    }


def _reencode_h264(src_video: Path, dst_video: Path, gop: int) -> None:
    dst_video.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(src_video),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-g",
        str(gop),
        "-bf",
        "0",
        "-preset",
        "fast",
        "-threads",
        "1",
        "-an",
        str(dst_video),
    ]
    done = subprocess.run(cmd, capture_output=True)
    if done.returncode != 0:
        raise RuntimeError(f"ffmpeg reencode failed for {src_video}: {done.stderr.decode()[-300:]}")


def _read_local_tasks(task_root: Path) -> dict[int, str]:
    import pyarrow.parquet as pq

    table = pq.read_table(task_root / "meta/tasks.parquet")
    names = table.column_names
    if "task_index" not in names:
        raise ValueError(f"{task_root}: tasks.parquet missing task_index (cols={names})")
    text_cols = [c for c in names if c != "task_index"]
    if len(text_cols) != 1:
        raise ValueError(f"{task_root}: unexpected tasks.parquet cols={names}")
    mapping = {}
    for tid, text in zip(table.column("task_index").to_pylist(), table.column(text_cols[0]).to_pylist()):
        prompt = str(text).strip()
        if not prompt:
            raise ValueError(f"{task_root}: blank task prompt for task_index={tid}")
        mapping[int(tid)] = prompt
    return mapping


def _process_one_episode(job: dict) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq_path = Path(job["parquet"])
    vid_path = Path(job["video"])
    out_root = Path(job["out"])
    global_ep = int(job["global_ep"])
    reencode_gop = int(job["reencode_gop"])
    compute_img_stats = bool(job["compute_img_stats"])
    local_tasks: dict[int, str] = job["local_tasks"]

    table = pq.read_table(
        pq_path,
        columns=[
            "observation.state",
            "action",
            "episode_index",
            "task_index",
            "annotation.human.coarse_action",
            "next.done",
            "next.reward",
        ],
    )
    n = table.num_rows
    if n < 2:
        raise ValueError(f"{pq_path}: episode too short ({n} rows)")
    ep_col = np.asarray(table.column("episode_index").to_numpy(), dtype=np.int64)
    if len(set(ep_col.tolist())) != 1:
        raise ValueError(f"{pq_path}: expected 1 episode per parquet, found {set(ep_col.tolist())}")
    local_ep = int(ep_col[0])

    # Prompt resolution: check both task_index and annotation.human.coarse_action
    tid_set = set(int(x) for x in table.column("task_index").to_pylist())
    coarse_set = set(int(x) for x in table.column("annotation.human.coarse_action").to_pylist())
    if len(tid_set) != 1 or len(coarse_set) != 1:
        raise ValueError(f"{pq_path}: non-constant task_index={tid_set} or coarse_action={coarse_set}")
    tid = next(iter(tid_set))
    cid = next(iter(coarse_set))
    if cid not in local_tasks:
        raise ValueError(f"{pq_path}: coarse_action={cid} missing from meta/tasks.parquet")
    prompt = local_tasks[cid]
    if tid in local_tasks and local_tasks[tid] != prompt:
        raise ValueError(f"{pq_path}: task_index prompt {local_tasks[tid]!r} != coarse_action prompt {prompt!r}")
    if not prompt.startswith("unlocked_waist:"):
        raise ValueError(f"{pq_path}: expected unlocked_waist prompt, got {prompt!r}")

    state44 = np.asarray(table.column("observation.state").to_pylist(), dtype=np.float32)
    action44 = np.asarray(table.column("action").to_pylist(), dtype=np.float32)
    if state44.shape != (n, 44) or action44.shape != (n, 44):
        raise ValueError(f"{pq_path}: expected (N, 44) state/action, got {state44.shape} / {action44.shape}")
    if not (np.isfinite(state44).all() and np.isfinite(action44).all()):
        raise ValueError(f"{pq_path}: non-finite state or action")

    max_unused_state = float(np.abs(state44[:, UNUSED_INDICES]).max())
    max_unused_action = float(np.abs(action44[:, UNUSED_INDICES]).max())
    if max_unused_state > UNUSED_TOL or max_unused_action > UNUSED_TOL:
        raise ValueError(
            f"{pq_path}: unused dims non-zero (state={max_unused_state:.3e}, action={max_unused_action:.3e})"
        )

    state29 = np.ascontiguousarray(state44[:, ACTIVE_INDICES], dtype=np.float32)
    action29 = np.ascontiguousarray(action44[:, ACTIVE_INDICES], dtype=np.float32)

    codec, w, h, pix_fmt, nb_frames = _ffprobe_video(vid_path)
    if (codec, w, h, pix_fmt, nb_frames) != ("h264", SIZE, SIZE, "yuv420p", n):
        raise ValueError(
            f"{vid_path}: expected (h264,{SIZE},{SIZE},yuv420p,{n}), got {(codec, w, h, pix_fmt, nb_frames)}"
        )

    img_stats = _sample_video_image_stats(vid_path, n) if compute_img_stats else None

    chunk = global_ep // CHUNK
    dst_video = out_root / f"videos/chunk-{chunk:03d}/{VIDEO_FEATURE_KEY}/episode_{global_ep:06d}.mp4"
    dst_video.parent.mkdir(parents=True, exist_ok=True)
    if reencode_gop > 0:
        _reencode_h264(vid_path, dst_video, reencode_gop)
    else:
        shutil.copyfile(vid_path, dst_video)

    # The global index and task_index are written in a final pass.
    frame_index = np.arange(n, dtype=np.int64)
    done_arr = np.asarray(table.column("next.done").to_numpy(), dtype=bool)
    rew_arr = np.asarray(table.column("next.reward").to_numpy(), dtype=np.float32)
    out_table = pa.table(
        {
            "observation.state": pa.FixedSizeListArray.from_arrays(pa.array(state29.reshape(-1)), PROPRIO_DIM),
            "action": pa.FixedSizeListArray.from_arrays(pa.array(action29.reshape(-1)), ACTION_DIM),
            "timestamp": pa.array((frame_index / float(FPS)).astype(np.float32)),
            "frame_index": pa.array(frame_index),
            "episode_index": pa.array(np.full(n, global_ep, dtype=np.int64)),
            "index": pa.array(frame_index),  # patched with global_start below
            "task_index": pa.array(np.full(n, -1, dtype=np.int64)),  # patched with global task_index below
            "next.done": pa.array(done_arr),
            "next.reward": pa.array(rew_arr),
        }
    )
    dst_pq = out_root / f"data/chunk-{chunk:03d}/episode_{global_ep:06d}.parquet"
    dst_pq.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(out_table, dst_pq)

    # Statistics of the action relative to the state of the same frame, for the record.
    s64 = state29.astype(np.float64)
    a64 = action29.astype(np.float64)
    rel_step0 = a64.copy()
    rel_step0[:, RELATIVE_INDICES] -= s64[:, RELATIVE_INDICES]

    return {
        "global_ep": global_ep,
        "local_ep": local_ep,
        "length": n,
        "prompt": prompt,
        "parquet": str(dst_pq),
        "max_unused": max(max_unused_state, max_unused_action),
        "img_stats": img_stats,
        "state_sum": s64.sum(0).tolist(),
        "state_sq": (s64 ** 2).sum(0).tolist(),
        "state_min": s64.min(0).tolist(),
        "state_max": s64.max(0).tolist(),
        "action_sum": a64.sum(0).tolist(),
        "action_sq": (a64 ** 2).sum(0).tolist(),
        "action_min": a64.min(0).tolist(),
        "action_max": a64.max(0).tolist(),
        "rel0_sum": rel_step0.sum(0).tolist(),
        "rel0_sq": (rel_step0 ** 2).sum(0).tolist(),
        "rel0_min": rel_step0.min(0).tolist(),
        "rel0_max": rel_step0.max(0).tolist(),
    }


def _patch_parquet_indices(job: tuple[str, int, int]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq_path, global_start, global_task_idx = job
    table = pq.read_table(pq_path)
    n = table.num_rows
    new_index = pa.array(np.arange(global_start, global_start + n, dtype=np.int64))
    new_task = pa.array(np.full(n, global_task_idx, dtype=np.int64))
    table = table.set_column(table.schema.get_field_index("index"), "index", new_index)
    table = table.set_column(table.schema.get_field_index("task_index"), "task_index", new_task)
    pq.write_table(table, pq_path)


def _aggregate(parts: list[dict], prefix: str, total_frames: int) -> dict:
    total = np.sum([p[f"{prefix}_sum"] for p in parts], axis=0)
    sq = np.sum([p[f"{prefix}_sq"] for p in parts], axis=0)
    mean = total / total_frames
    std = np.sqrt(np.maximum(sq / total_frames - mean ** 2, 0.0))
    return {
        "min": np.min([p[f"{prefix}_min"] for p in parts], axis=0).tolist(),
        "max": np.max([p[f"{prefix}_max"] for p in parts], axis=0).tolist(),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "count": [int(total_frames)],
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def convert_all(
    raw_tars_dir: Path,
    out_dir: Path,
    *,
    work_dir: Path | None = None,
    workers: int = 24,
    limit_per_tar: int | None = None,
    only_tars: list[str] | None = None,
    reencode_gop: int = 0,
    source_revision: str = "087329919c89e2e8985f85895e96e41d60893567",
) -> dict:
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"{out_dir} exists and is not empty")
    out_dir.mkdir(parents=True, exist_ok=True)

    tars = sorted(raw_tars_dir.glob("gr1_unified.*_GR1ArmsAndWaistFourierHands_1000.tar"))
    if only_tars:
        allowed = set(only_tars)
        tars = [t for t in tars if t.name in allowed or _task_name_from_tar(t) in allowed]
    if not tars:
        raise FileNotFoundError(f"No matching GR1 tars found in {raw_tars_dir}")
    if not only_tars and limit_per_tar is None and len(tars) != EXPECTED_TAR_COUNT:
        raise ValueError(f"Expected {EXPECTED_TAR_COUNT} GR1 tars, found {len(tars)}")

    all_parts: list[dict] = []
    per_tar_summary: dict[str, dict] = {}
    global_ep_cursor = 0

    tmp_parent = work_dir or out_dir.parent
    tmp_parent.mkdir(parents=True, exist_ok=True)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        for tar_idx, tar_path in enumerate(tars, 1):
            task_key = _task_name_from_tar(tar_path)
            print(f"[{tar_idx}/{len(tars)}] Extracting {task_key} ({tar_path.name}) ...", flush=True)
            scratch = Path(tempfile.mkdtemp(prefix=f"gr1_{task_key}_", dir=str(tmp_parent)))
            try:
                with tarfile.open(tar_path, "r") as tf:
                    if hasattr(tarfile, "data_filter"):  # refuse members that leave the directory
                        tf.extractall(scratch, filter="data")
                    else:
                        tf.extractall(scratch)
                roots = [p.parent.parent for p in scratch.rglob("meta/info.json")]
                if len(roots) != 1:
                    raise ValueError(f"{tar_path}: expected 1 meta/info.json inside tar, found {len(roots)}")
                task_root = roots[0]
                info = json.loads((task_root / "meta/info.json").read_text())
                if info.get("robot_type") != "GR1ArmsAndWaistFourierHands" or int(info.get("fps", 0)) != FPS:
                    raise ValueError(f"{tar_path}: unexpected info.json {info.get('robot_type')} fps={info.get('fps')}")
                local_tasks = _read_local_tasks(task_root)
                pq_files = sorted((task_root / "data").glob("chunk-*/file-*.parquet"), key=_file_index)
                vid_files = sorted(
                    (task_root / "videos" / VIDEO_FEATURE_KEY).glob("chunk-*/file-*.mp4"),
                    key=_file_index,
                )
                if len(pq_files) != len(vid_files) or not pq_files:
                    raise ValueError(f"{tar_path}: parquet count {len(pq_files)} != video count {len(vid_files)}")
                if limit_per_tar is not None:
                    pq_files = pq_files[:limit_per_tar]
                    vid_files = vid_files[:limit_per_tar]

                jobs = []
                for idx_in_tar, (pqp, vidp) in enumerate(zip(pq_files, vid_files)):
                    if _file_index(pqp) != _file_index(vidp):
                        raise ValueError(f"{tar_path}: mismatched parquet {pqp.name} vs video {vidp.name}")
                    jobs.append(
                        {
                            "parquet": str(pqp),
                            "video": str(vidp),
                            "out": str(out_dir),
                            "global_ep": global_ep_cursor + idx_in_tar,
                            "reencode_gop": reencode_gop,
                            "compute_img_stats": idx_in_tar < 4,  # 4 episodes x 8 frames per task
                            "local_tasks": local_tasks,
                        }
                    )

                tar_parts = list(pool.map(_process_one_episode, jobs, chunksize=4))
                tar_parts.sort(key=lambda r: r["global_ep"])
                tar_frames = sum(r["length"] for r in tar_parts)
                per_tar_summary[task_key] = {
                    "tar": tar_path.name,
                    "episodes": len(tar_parts),
                    "frames": tar_frames,
                    "global_episode_start": global_ep_cursor,
                    "global_episode_end": global_ep_cursor + len(tar_parts),
                    "unique_prompts": len({r["prompt"] for r in tar_parts}),
                    "max_unused_abs": max(r["max_unused"] for r in tar_parts),
                }
                all_parts.extend(tar_parts)
                global_ep_cursor += len(tar_parts)
                print(
                    f"  -> {task_key}: {len(tar_parts)} eps, {tar_frames:,} frames "
                    f"(cum {global_ep_cursor:,} eps)",
                    flush=True,
                )
            finally:
                shutil.rmtree(scratch, ignore_errors=True)

        # Assign deterministic 0-based global task indices and global frame offsets
        all_parts.sort(key=lambda r: r["global_ep"])
        unique_prompts = sorted({r["prompt"] for r in all_parts})
        prompt_to_tid = {p: i for i, p in enumerate(unique_prompts)}

        patch_jobs = []
        global_frame = 0
        for part in all_parts:
            part["global_task_index"] = prompt_to_tid[part["prompt"]]
            part["global_start"] = global_frame
            patch_jobs.append((part["parquet"], global_frame, part["global_task_index"]))
            global_frame += part["length"]

        print(f"Patching global index & task_index across {len(patch_jobs):,} episodes ...", flush=True)
        list(pool.map(_patch_parquet_indices, patch_jobs, chunksize=32))

    # Write LeRobot v2.0 metadata
    total_episodes = len(all_parts)
    total_frames = global_frame
    meta_dir = out_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    with (meta_dir / "tasks.jsonl").open("w") as f:
        for tid, prompt in enumerate(unique_prompts):
            f.write(json.dumps({"task_index": tid, "task": prompt}) + "\n")

    with (meta_dir / "episodes.jsonl").open("w") as f:
        for part in all_parts:
            f.write(
                json.dumps(
                    {
                        "episode_index": part["global_ep"],
                        "tasks": [part["prompt"]],
                        "length": part["length"],
                    }
                )
                + "\n"
            )

    video_info = {
        "video.fps": float(FPS),
        "video.height": SIZE,
        "video.width": SIZE,
        "video.channels": 3,
        "video.codec": "h264",
        "video.pix_fmt": "yuv420p",
        "video.is_depth_map": False,
        "has_audio": False,
    }
    features = {
        VIDEO_FEATURE_KEY: {
            "dtype": "video",
            "shape": [SIZE, SIZE, 3],
            "names": ["height", "width", "channels"],
            "info": video_info,
        },
        "observation.state": {"dtype": "float32", "shape": [PROPRIO_DIM], "names": JOINT29_NAMES},
        "action": {"dtype": "float32", "shape": [ACTION_DIM], "names": JOINT29_NAMES},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
        "next.done": {"dtype": "bool", "shape": [1], "names": None},
        "next.reward": {"dtype": "float32", "shape": [1], "names": None},
    }
    info_out = {
        "codebase_version": "v2.0",
        "robot_type": "GR1ArmsAndWaistFourierHands",
        "total_episodes": total_episodes,
        "total_frames": total_frames,
        "total_tasks": len(unique_prompts),
        "total_videos": total_episodes,
        "total_chunks": math.ceil(total_episodes / CHUNK),
        "chunks_size": CHUNK,
        "fps": FPS,
        "splits": {"train": f"0:{total_episodes}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
    }
    (meta_dir / "info.json").write_text(json.dumps(info_out, indent=2) + "\n")

    # Aggregate image + vector + scalar stats
    img_rows = [p["img_stats"] for p in all_parts if p["img_stats"] is not None]
    weights = np.array([r["count"][0] for r in img_rows], dtype=np.float64)
    img_mean = np.average([r["mean"] for r in img_rows], axis=0, weights=weights)
    img_second = np.average(
        [np.square(r["std"]) + np.square(r["mean"]) for r in img_rows],
        axis=0,
        weights=weights,
    )
    per_ch = lambda v: [[[float(x)]] for x in v]  # noqa: E731
    img_stats_agg = {
        "min": per_ch(np.min([r["min"] for r in img_rows], axis=0)),
        "max": per_ch(np.max([r["max"] for r in img_rows], axis=0)),
        "mean": per_ch(img_mean),
        "std": per_ch(np.sqrt(np.maximum(img_second - img_mean ** 2, 0.0))),
        "count": [int(weights.sum())],
    }

    lengths = [p["length"] for p in all_parts]
    frame_idx_all = np.concatenate([np.arange(n) for n in lengths]).astype(np.float64)
    scalar = lambda v: {  # noqa: E731
        "min": [float(v.min())],
        "max": [float(v.max())],
        "mean": [float(v.mean())],
        "std": [float(v.std())],
        "count": [int(v.size)],
    }
    state_agg = _aggregate(all_parts, "state", total_frames)
    action_agg = _aggregate(all_parts, "action", total_frames)
    rel0_agg = _aggregate(all_parts, "rel0", total_frames)

    stats = {
        VIDEO_FEATURE_KEY: img_stats_agg,
        "observation.state": state_agg,
        "action": action_agg,
        "timestamp": scalar(frame_idx_all / float(FPS)),
        "frame_index": scalar(frame_idx_all),
        "episode_index": scalar(np.repeat([p["global_ep"] for p in all_parts], lengths).astype(np.float64)),
        "index": scalar(np.arange(total_frames, dtype=np.float64)),
        "task_index": scalar(np.repeat([p["global_task_index"] for p in all_parts], lengths).astype(np.float64)),
    }
    (meta_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")

    manifest = {
        "protocol": PROTOCOL,
        "source_repo": SOURCE_REPO,
        "source_revision": source_revision,
        "converter": "scripts/data/convert_robocasa_gr1_to_lerobot.py",
        "converter_sha256": _sha256_file(Path(__file__).resolve()),
        "action_dim": ACTION_DIM,
        "proprio_dim": PROPRIO_DIM,
        "fps": FPS,
        "camera": CAMERA_KEY,
        "reencode_gop": reencode_gop,
        "total_tars": len(tars),
        "total_episodes": total_episodes,
        "total_frames": total_frames,
        "total_tasks": len(unique_prompts),
        "min_episode_length": int(min(lengths)),
        "max_episode_length": int(max(lengths)),
        "mean_episode_length": float(np.mean(lengths)),
        "max_unused_abs": float(max(p["max_unused"] for p in all_parts)),
        "active_indices_from_44d": ACTIVE_INDICES.tolist(),
        "relative_indices_in_29d": RELATIVE_INDICES.tolist(),
        "joint_names": JOINT29_NAMES,
        "state_stats_preview": state_agg,
        "action_stats_preview": action_agg,
        "rel_step0_action_stats_preview": rel0_agg,
        "per_tar": per_tar_summary,
    }
    (meta_dir / "vr4wam_robocasa_gr1_joint29.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"CONVERT_DONE out={out_dir} tars={len(tars)} episodes={total_episodes:,} "
        f"frames={total_frames:,} tasks={len(unique_prompts)} "
        f"len=[{min(lengths)}, {max(lengths)}] mean={np.mean(lengths):.1f}",
        flush=True,
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--raw-tars-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--limit-per-tar", type=int, default=None)
    parser.add_argument("--only-tars", nargs="*", default=None)
    parser.add_argument("--reencode-gop", type=int, default=0)
    parser.add_argument("--source-revision", default="087329919c89e2e8985f85895e96e41d60893567")
    args = parser.parse_args()
    convert_all(
        args.raw_tars_dir,
        args.out,
        work_dir=args.work_dir,
        workers=args.workers,
        limit_per_tar=args.limit_per_tar,
        only_tars=args.only_tars,
        reencode_gop=args.reencode_gop,
        source_revision=args.source_revision,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
