#!/usr/bin/env python3
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Camera frame counts versus episode length for pretraining episodes (header only).

A camera stream whose frame count differs from the episode length (ee.h5 episode_offsets)
is either truncated or has dropped frames re-timestamped at a constant rate; in the second
case mid-episode windows decode the wrong frames without any tolerance error. The audit
opens each used camera's mp4 header (no decoding) and writes one JSON line per episode:
{"path", "episode", "config", "robot", "length", "frames": {camera: n}, "start": {camera: s}}
(or "error"). Resumable: episodes already in the output are skipped. Read-only on the data.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def episode_record(rec, episode):
    import av
    import h5py

    out = {"path": rec["path"], "episode": int(episode), "config": rec["config"], "robot": rec["robot"]}
    try:
        with h5py.File(Path(rec["path"]) / "ee.h5", "r") as f:
            lo, hi = f["episode_offsets"][episode:episode + 2]
        out["length"] = int(hi - lo)
        frames, starts = {}, {}
        for camera, key in sorted(rec["cameras"].items()):
            path = Path(rec["path"]) / rec["video_path"].format(
                episode_chunk=episode // rec["chunks_size"], video_key=key, episode_index=episode)
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                frames[camera] = int(stream.frames)
                starts[camera] = float(stream.start_time * stream.time_base) if stream.start_time else 0.0
        out.update(frames=frames, start=starts)
    except Exception as exc:  # recorded; the consumer treats it as unusable
        out["error"] = f"{type(exc).__name__}: {exc}"[:300]
    return out


def is_bad(item, tolerance=1):
    """Unusable: unreadable, any camera off by more than ``tolerance`` frames, or a non-zero start."""
    if "error" in item:
        return True
    return any(abs(n - item["length"]) > tolerance for n in item["frames"].values()) or any(
        abs(s) > 1e-6 for s in item["start"].values())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="JSONL (appended, resumable)")
    parser.add_argument("--configs", default=".*", help="regex on robotconfig names")
    parser.add_argument("--per-config", type=int, default=0, help="sample N episodes per config (0: all)")
    parser.add_argument("--heldout", action="store_true", help="audit the held-out panel episodes instead")
    parser.add_argument("--seed", type=int, default=20261026)
    parser.add_argument("--workers", type=int, default=48)
    args = parser.parse_args(argv)
    dirs = json.loads((args.index_dir / "dirs.json").read_text())
    pattern = re.compile(args.configs)
    if args.heldout:
        panel = json.loads((args.index_dir / "heldout.json").read_text())
        episodes = sorted({(e["dir_id"], e["episode"]) for entries in panel.values() for e in entries})
    else:
        runs = np.load(args.index_dir / "runs.npy", mmap_mode="r")
        keep = np.array([bool(pattern.fullmatch(d["config"])) for d in dirs])
        mask = keep[runs["dir_id"]]
        pairs = np.unique(np.stack([runs["dir_id"][mask], runs["episode"][mask]], axis=1), axis=0)
        episodes = [(int(d), int(e)) for d, e in pairs]
        if args.per_config:
            rng = random.Random(args.seed)
            by_config = {}
            for d, e in episodes:
                by_config.setdefault(dirs[d]["config"], []).append((d, e))
            episodes = sorted(p for items in by_config.values()
                              for p in rng.sample(items, min(args.per_config, len(items))))
    done = set()
    if args.output.exists():
        for line in args.output.read_text().splitlines():
            if line.strip():
                item = json.loads(line)
                done.add((item["path"], item["episode"]))
    pending = [(d, e) for d, e in episodes if (dirs[d]["path"], e) not in done]
    print(f"{len(episodes)} episodes, {len(pending)} to audit", flush=True)
    lock, t0, count = threading.Lock(), time.time(), [0]

    def run(pair):
        item = episode_record(dirs[pair[0]], pair[1])
        with lock:
            with open(args.output, "a") as f:
                f.write(json.dumps(item) + "\n")
            count[0] += 1
            if count[0] % 2000 == 0:
                print(f"{count[0]}/{len(pending)} episodes, {time.time() - t0:.0f} s", flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(run, pending))
    items = [json.loads(line) for line in args.output.read_text().splitlines() if line.strip()]
    summary = {}
    for item in items:
        s = summary.setdefault(item["config"], {"episodes": 0, "bad": 0})
        s["episodes"] += 1
        s["bad"] += int(is_bad(item))
    print(json.dumps(summary, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
