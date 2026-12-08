#!/usr/bin/env python3
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""One RoboCasa-GR1 eval worker: loads one policy on one GPU, claims episodes, appends JSONL records."""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[0:1] = [str(_root), str(_root / "src")]
    __package__ = "benchmarks.robocasa_gr1"

import argparse
import gc
import json
import os
import socket
import time
import traceback

from . import protocol, records, sim

MAX_CONSECUTIVE_ERRORS = 3


def claim(claims_dir: Path, unit: protocol.Unit, tag: str) -> bool:
    path = claims_dir / (unit.key.replace("/", "__") + ".claim")
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w") as handle:
        handle.write(f"{tag} {time.time():.3f}\n")
    return True


class EpisodeVideo:
    """The ego view at every policy query (one frame per ``execute_steps``), saved as MP4."""

    def __init__(self):
        self.frames = []

    def __call__(self, ego_image, state29, instruction, step):
        self.frames.append(ego_image.copy())

    def write(self, path: Path) -> None:
        import av

        path.parent.mkdir(parents=True, exist_ok=True)
        for codec in ("libx264", "mpeg4"):
            try:
                with av.open(str(path), mode="w") as container:
                    stream = container.add_stream(codec, rate=4)
                    stream.height, stream.width = self.frames[0].shape[:2]
                    stream.pix_fmt = "yuv420p"
                    for frame in self.frames:
                        for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                            container.mux(packet)
                    for packet in stream.encode():
                        container.mux(packet)
                return
            except Exception:  # noqa: BLE001
                if codec == "mpeg4":
                    raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--units", type=Path, required=True)
    parser.add_argument("--claims-dir", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--identity", type=Path, required=True)
    parser.add_argument("--overrides", nargs="+", required=True,
                        help="Hydra overrides of the trained model, e.g. benchmark=robocasa_gr1_finetune space=vjepa21")
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--stats", type=str, default=None)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--node", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=protocol.MAX_STEPS)
    parser.add_argument("--execute-steps", type=int, default=protocol.NUM_OPEN_LOOP_STEPS)
    parser.add_argument("--max-episodes", type=int, default=0)
    parser.add_argument("--video-dir", type=Path, default=None)
    parser.add_argument("--video-episodes", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-render-gate", action="store_true")
    args = parser.parse_args()

    import torch

    from .policy import VR4WAMRoboCasaGR1Policy

    torch.set_num_threads(1)
    identity = json.loads(args.identity.read_text())
    keys = json.loads(args.units.read_text())
    os.chdir(args.workdir)
    started = time.time()
    policy = VR4WAMRoboCasaGR1Policy.build(
        overrides=args.overrides,
        config_dir=args.config_dir,
        checkpoint=args.checkpoint,
        dataset_stats=args.stats,
        device=args.device,
    )
    print(
        f"[{args.tag}] policy ready in {time.time() - started:.0f}s {policy.settings} "
        f"cuda={os.environ.get('CUDA_VISIBLE_DEVICES')} gl={os.environ.get('MUJOCO_GL')}",
        flush=True,
    )
    worker = {
        "node": args.node,
        "tag": args.tag,
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    done, consecutive_errors = 0, 0
    for key in keys:
        if args.max_episodes and done >= args.max_episodes:
            break
        unit = protocol.Unit.from_key(key)
        if not claim(args.claims_dir, unit, args.tag):
            continue
        video = EpisodeVideo() if args.video_dir is not None and unit.episode_idx < args.video_episodes else None
        base = {
            "schema": records.SCHEMA,
            "identity": identity["digest"],
            "code_sha256": identity.get("code_sha256"),
            "unit": unit.key,
            "task": unit.task,
            "episode_idx": unit.episode_idx,
            "worker": worker,
        }
        try:
            query_idx = [0]

            def _policy_fn(images, state29, text, _seed=unit.env_seed):
                seed = _seed * 1000 + query_idx[0]
                query_idx[0] += 1
                return policy.predict(images, state29, text, seed=seed)

            result = sim.run_episode(
                unit,
                _policy_fn,
                max_steps=args.max_steps,
                execute_steps=args.execute_steps,
                gate_renders=not args.no_render_gate,
                frame_hook=video,
            )
            record = {**base, **result, "status": "ok"}
        except Exception as error:  # noqa: BLE001
            record = {
                **base,
                "status": "error",
                "error": repr(error)[:2000],
                "traceback": traceback.format_exc()[-6000:],
            }
        record["finished_unix"] = time.time()
        records.append_record(args.records, record)
        done += 1
        gc.collect()
        if video is not None and video.frames and record["status"] == "ok":
            try:
                outcome = "success" if record["success"] else "failure"
                video.write(args.video_dir / unit.task / f"ep{unit.episode_idx:02d}_{outcome}.mp4")
            except Exception as error:  # noqa: BLE001
                print(f"[{args.tag}] video failed for {unit.key}: {error!r}", flush=True)
        if record["status"] == "ok":
            print(
                f"[{args.tag}] {unit.key} success={record['success']} steps={record['steps']} "
                f"queries={record['policy_queries']} t={record['timing']['total_s']:.1f}s "
                f"(policy {record['timing']['policy_s']:.1f}s sim {record['timing']['sim_s']:.1f}s)",
                flush=True,
            )
        else:
            print(f"[{args.tag}] {unit.key} ERROR {record['error']}", flush=True)
        consecutive_errors = consecutive_errors + 1 if record["status"] == "error" else 0
        if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
            print(f"[{args.tag}] {consecutive_errors} consecutive errors; exiting for respawn", flush=True)
            return 4
    print(f"[{args.tag}] exit after {done} episodes, {time.time() - started:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
