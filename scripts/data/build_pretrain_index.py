#!/usr/bin/env python3
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Build the pretraining window index and its frozen held-out panel.

Inputs are a data-list snapshot (robot-family list TXTs and robotconfig YAMLs, passed by
path) and the datasets they name.
For every listed directory the builder reads meta/info.json, the ee.h5 episode offsets
and the per-frame annotation (``annotation_bbox_affordance_0920.h5``). The annotation
holds only quality-checked frames, so training windows are cut from maximal runs of
consecutive annotated frames that share one episode and one task text.

Outputs (``--output-dir``):
  dirs.json     one record per usable directory: robot, config, path, fps, file templates,
                camera keys, EE action source and gripper columns
  runs.npy      annotated runs (dir_id, episode, episode_start, start, end, text_id) in
                global frame indices, end exclusive, held-out episodes removed
  texts.json    unique task texts
  heldout.json  the held-out panel: episodes and window starts per robot
  meta.json     inputs, seeds, window rule, counts and sha256 of the other files

Windows span 32 action steps at 30 Hz (1.067 s): 33 native frames at 30 fps, 17 at 15 fps.
Directories at other frame rates are skipped. Read-only on the data; CPU only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

WINDOW_FRAMES = {30: 33, 15: 17}
ANNOTATION = "annotation_bbox_affordance_0920.h5"
CAMERAS = ("camera_top", "camera_wrist_left", "camera_wrist_right")
RUN_DTYPE = np.dtype([("dir_id", "<i4"), ("episode", "<i4"), ("episode_start", "<i8"),
                      ("start", "<i8"), ("end", "<i8"), ("text_id", "<i4")])
SIM_MARKER = "InternData-A1/sim/"


def _items(doc, section):
    return doc.get(section) or []


def find_field(items, key):
    """The robotconfig entry for ``key``: its option dict, {} for a bare string, None if absent."""
    for item in items:
        if item == key:
            return {}
        if isinstance(item, dict) and key in item:
            return item[key] or {}
    return None


def columns(spec, default_key):
    """(column, start, end) slices of a field; start/end None means the whole column."""
    origin = (spec or {}).get("origin_keys")
    if origin is None:
        return [(default_key, None, None)]
    if isinstance(origin, str):
        return [(origin, None, None)]
    out = []
    for entry in origin:
        if isinstance(entry, str):
            out.append((entry, None, None))
            continue
        ((key, window),) = entry.items()
        out.append((key, int(window["start"]), int(window["end"])))
    return out


def parse_robot_config(doc):
    """Camera keys, EE action source and gripper columns of one robotconfig."""
    cameras = {}
    for item in _items(doc, "images"):
        if isinstance(item, str):
            name, source = item, item
        else:
            ((name, spec),) = item.items()
            source = (spec or {}).get("origin_keys") or name
        short = name.rsplit(".", 1)[-1]
        if short in CAMERAS:
            cameras[short] = source
    if set(cameras) != set(CAMERAS):
        raise ValueError(f"robotconfig lacks the three cameras: {sorted(cameras)}")
    end = find_field(_items(doc, "actions"), "action.end.position")
    if end is None:
        raise ValueError("robotconfig has no action.end.position")
    if end.get("convert_from_state"):
        ee_action = "from_state"
    elif end.get("origin_keys") == "action_canonical_ee_pose_quat":
        ee_action = "action_canonical"
    else:
        raise ValueError(f"unsupported EE action source {end}")
    if not end.get("subtract_state") or end.get("relative_type") != "quaternion_local":
        raise ValueError("expected a local quaternion EE delta in the source config")
    state = find_field(_items(doc, "states"), "observation.state.effector.position")
    if state is None:
        raise ValueError("robotconfig has no effector state")
    action = find_field(_items(doc, "actions"), "action.effector.position")
    if action is None:
        raise ValueError("robotconfig has no effector action")
    if action.get("subtract_state"):
        raise ValueError("expected an absolute gripper action")
    return {
        "cameras": cameras,
        "ee_action": ee_action,
        "gripper_state": columns(state, "observation.state.effector.position"),
        "gripper_action": "from_state" if action.get("convert_from_state")
        else columns(action, "action.effector.position"),
    }


def _key(row):
    return int(row["episode_index"]), str(row["task"])


class RunBuilder:
    """Maximal runs of consecutive annotated frames that share one episode and task."""

    def __init__(self):
        self.runs = []
        self.current = None  # [key, start, end_exclusive]

    def add(self, key, first, last):
        """Frames first..last (inclusive), contiguous and with one key."""
        if self.current and self.current[0] == key and first == self.current[2]:
            self.current[2] = last + 1
            return
        self.flush()
        self.current = [key, first, last + 1]

    def flush(self):
        if self.current:
            (episode, task), start, end = self.current
            self.runs.append((episode, start, end, task))
            self.current = None


def runs_from_rows(rows):
    """(episode, start, end, task) runs of parsed annotation rows in file order; end exclusive."""
    builder = RunBuilder()
    for row in rows:
        builder.add(_key(row), int(row["index"]), int(row["index"]))
    builder.flush()
    return builder.runs


def annotation_runs(read, n, stride=15):
    """Runs from a strided read, re-reading only segments whose endpoints disagree.

    ``read(p, q, step=1)`` returns parsed rows p, p+step, ... below q. Between two sampled
    rows p < q the segment counts as contiguous when both share episode and task and the
    frame index advanced by exactly q - p; otherwise rows p..q-1 are read in full.
    """
    if n == 0:
        return []
    marks = list(range(0, n, stride))
    sampled = dict(zip(marks, read(0, n, stride)))
    if marks[-1] != n - 1:
        marks.append(n - 1)
        sampled[n - 1] = read(n - 1, n)[0]
    builder = RunBuilder()
    for p, q in zip(marks, marks[1:]):
        a, b = sampled[p], sampled[q]
        if _key(a) == _key(b) and int(b["index"]) - int(a["index"]) == q - p:
            builder.add(_key(a), int(a["index"]), int(b["index"]) - 1)
        else:
            for row in read(p, q):
                builder.add(_key(row), int(row["index"]), int(row["index"]))
    last = sampled[marks[-1]]
    builder.add(_key(last), int(last["index"]), int(last["index"]))
    builder.flush()
    return builder.runs


def scan_directory(task):
    """Per-directory record and annotated runs; never raises (errors are recorded)."""
    import h5py

    dir_id, robot, list_name, config_name, path, parsed = task
    record = {"dir_id": dir_id, "robot": robot, "list": list_name, "config": config_name, "path": path,
              "sim": SIM_MARKER in path, **parsed}
    try:
        info = json.load(open(os.path.join(path, "meta", "info.json")))
        fps = float(info["fps"])
        record.update(fps=fps, chunks_size=int(info.get("chunks_size", 1000)),
                      data_path=info["data_path"], video_path=info["video_path"],
                      total_episodes=int(info["total_episodes"]))
        if int(round(fps)) not in WINDOW_FRAMES or abs(fps - round(fps)) > 1e-6:
            record["skip"] = f"fps {fps}"
            return record, []
        with h5py.File(os.path.join(path, "ee.h5"), "r") as f:
            offsets = f["episode_offsets"][:].astype(np.int64)
        with h5py.File(os.path.join(path, ANNOTATION), "r") as f:
            data = f["annotation"]
            n = len(data)

            def read(p, q, step=1):
                return [json.loads(x) for x in data[p:q:step]]

            runs = annotation_runs(read, n)
        out = []
        for episode, start, end, text in runs:
            if not 0 <= episode < len(offsets) - 1:
                raise ValueError(f"episode {episode} outside ee.h5 offsets")
            lo, hi = int(offsets[episode]), int(offsets[episode + 1])
            if not lo <= start < end <= hi:
                raise ValueError(f"run [{start}, {end}) outside episode {episode} [{lo}, {hi})")
            out.append((episode, lo, start, end, text))
        record["annotated_frames"] = int(n)
        record["run_frames"] = int(sum(end - start for _, _, start, end, _ in out))
        return record, out
    except Exception as exc:  # recorded and excluded; the summary reports every failure
        record["skip"] = f"{type(exc).__name__}: {exc}"[:300]
        return record, []


def stable_seed(*parts):
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], "little")


def _qualifying_episodes(rec, runs_by_dir):
    width = WINDOW_FRAMES[int(round(rec["fps"]))]
    return sorted({ep for ep, _, s, e, _ in runs_by_dir[rec["dir_id"]] if e - s >= width})


def heldout_modes(records, runs_by_dir, *, min_episodes, dirs_per_robot):
    """Per robot: "episodes" when at least ``dirs_per_robot`` real directories hold
    ``min_episodes`` qualifying episodes (hold out episodes inside them), otherwise
    "directories" (mostly one episode per directory: hold out one episode in each of
    dirs_per_robot x episodes_per_dir directories)."""
    modes = {}
    for robot in sorted({r["robot"] for r in records if "skip" not in r}):
        real = [r for r in records if r["robot"] == robot and not r["sim"] and "skip" not in r]
        multi = sum(len(_qualifying_episodes(r, runs_by_dir)) >= min_episodes for r in real)
        modes[robot] = "episodes" if multi >= dirs_per_robot else "directories"
    return modes


def select_heldout(records, runs_by_dir, *, dirs_per_robot, episodes_per_dir, windows_per_episode,
                   min_episodes, split_seed, window_seed):
    """Frozen held-out panel: real-robot directories weighted by annotated hours.

    Robots with multi-episode directories hold out ``episodes_per_dir`` episodes in each of
    ``dirs_per_robot`` directories that have at least ``min_episodes`` episodes. Robots
    without such directories hold out one episode in each of ``dirs_per_robot *
    episodes_per_dir`` directories, so every robot contributes the same number of episodes.

    Returns {robot: [{"dir_id", "path", "config", "episode", "starts": [...], "text"}]}; each
    start is a global frame index whose whole window lies inside one annotated run.
    """
    panel = {}
    modes = heldout_modes(records, runs_by_dir, min_episodes=min_episodes, dirs_per_robot=dirs_per_robot)
    for robot, mode in modes.items():
        need, per_dir = ((min_episodes, episodes_per_dir) if mode == "episodes"
                         else (1, 1))
        eligible, weights = [], []
        for rec in records:
            if rec["robot"] != robot or rec["sim"] or "skip" in rec:
                continue
            if len(_qualifying_episodes(rec, runs_by_dir)) >= need:
                eligible.append(rec)
                weights.append(rec["run_frames"] / rec["fps"])
        if not eligible:
            raise ValueError(f"no eligible held-out directory for {robot}")
        rng = np.random.default_rng(stable_seed(split_seed, robot))
        wanted = dirs_per_robot if mode == "episodes" else dirs_per_robot * episodes_per_dir
        if len(eligible) < wanted:  # every robot contributes the same number of episodes, or the build stops
            raise ValueError(f"{robot}: {len(eligible)} eligible held-out directories < {wanted}")
        count = wanted
        p = np.asarray(weights, dtype=np.float64)
        chosen = rng.choice(len(eligible), size=count, replace=False, p=p / p.sum())
        entries = []
        for i in sorted(chosen.tolist(), key=lambda k: eligible[k]["dir_id"]):
            rec = eligible[i]
            width = WINDOW_FRAMES[int(round(rec["fps"]))]
            runs = runs_by_dir[rec["dir_id"]]
            episodes = _qualifying_episodes(rec, runs_by_dir)
            erng = np.random.default_rng(stable_seed(split_seed, robot, rec["path"]))
            for episode in sorted(erng.choice(episodes, size=per_dir, replace=False).tolist()):
                spans = [(s, e, t) for ep, _, s, e, t in runs if ep == episode and e - s >= width]
                counts = np.array([e - s - width + 1 for s, e, _ in spans], dtype=np.int64)
                wrng = np.random.default_rng(stable_seed(window_seed, robot, rec["path"], episode))
                picks = sorted(wrng.choice(int(counts.sum()), size=windows_per_episode,
                                           replace=int(counts.sum()) < windows_per_episode).tolist())
                bounds = np.cumsum(counts)
                starts, texts = [], []
                for pick in picks:
                    j = int(np.searchsorted(bounds, pick, side="right"))
                    s, _, t = spans[j]
                    starts.append(int(s + pick - (bounds[j] - counts[j])))
                    texts.append(t)
                entries.append({"dir_id": rec["dir_id"], "path": rec["path"], "config": rec["config"],
                                "episode": int(episode), "starts": starts, "texts": texts})
        panel[robot] = entries
    return panel


def unusable_episodes(audit_paths, tolerance=1):
    """(path, episode) pairs an audit (scripts/data/audit_pretrain_video_frames.py) marks unusable:
    unreadable, a used camera off the episode length by more than ``tolerance`` frames, or a
    non-zero stream start (mid-episode windows would decode the wrong frames silently)."""
    bad = set()
    for audit in audit_paths:
        for line in Path(audit).read_text().splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            if "error" in item or any(abs(n - item["length"]) > tolerance for n in item["frames"].values()) \
                    or any(abs(x) > 1e-6 for x in item["start"].values()):
                bad.add((item["path"], int(item["episode"])))
    return bad


def exclude_episodes(records, runs_by_dir, bad):
    """Drop runs of unusable episodes in place; returns {robot: excluded episode count}."""
    excluded = {}
    for rec in records:
        runs = runs_by_dir[rec["dir_id"]]
        drop = {ep for ep, *_ in runs if (rec["path"], ep) in bad}
        if not drop:
            continue
        runs_by_dir[rec["dir_id"]] = [r for r in runs if r[0] not in drop]
        rec["excluded_episodes"] = sorted(drop)
        rec["run_frames"] = int(sum(e - s for _, _, s, e, _ in runs_by_dir[rec["dir_id"]]))
        excluded[rec["robot"]] = excluded.get(rec["robot"], 0) + len(drop)
    return excluded


def duplicate_exclusions(records, groups, held):
    """Training-only exclusions from duplicate directory groups (each group ordered, first kept).

    Later copies leave training entirely; an episode held out in any copy also leaves training
    in every other copy. Applied after the panel is drawn, so the panel does not change.
    Returns (dropped dir_ids, dropped (dir_id, episode) pairs)."""
    by_path = {r["path"]: r["dir_id"] for r in records}
    drop_dirs, drop_eps = set(), set()
    for group in groups:
        ids = [by_path[path] for path in group if path in by_path]
        drop_dirs.update(ids[1:])
        held_eps = {ep for d, ep in held if d in ids}
        drop_eps.update((d, ep) for d in ids for ep in held_eps)
    return drop_dirs, drop_eps


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def scan_all(tasks, log_path, workers, t0):
    """Scan every directory in its own subprocess, appending to a resumable JSONL log.

    A crash inside one directory (e.g. a corrupt HDF5 file killing the interpreter) is
    recorded as that directory's skip reason instead of breaking the whole scan.
    """
    done = {}
    if log_path.exists():
        for line in log_path.read_text().splitlines():
            if line.strip():
                item = json.loads(line)
                done[item["record"]["dir_id"]] = item
    paths = {t[0]: t[4] for t in tasks}
    stale = [i for i, item in done.items() if paths.get(i) != item["record"]["path"]]
    if stale:  # a seeded or resumed log must describe the same task list
        raise ValueError(f"scan log entries do not match the task list, e.g. dir_id {stale[0]}")
    lock = threading.Lock()
    pending = [t for t in tasks if t[0] not in done]

    def run(task):
        try:
            proc = subprocess.run([sys.executable, __file__, "--scan-one", json.dumps(task)],
                                  capture_output=True, text=True, timeout=3600)
            if proc.returncode == 0:
                item = json.loads(proc.stdout.strip().splitlines()[-1])
            else:
                raise RuntimeError(f"rc={proc.returncode}: {proc.stderr.strip()[-200:]}")
        except Exception as exc:  # crash, timeout or unparsable output
            dir_id, robot, list_name, config_name, path, parsed = task
            item = {"record": {"dir_id": dir_id, "robot": robot, "list": list_name, "config": config_name,
                               "path": path, "sim": SIM_MARKER in path, **parsed,
                               "skip": f"scan crashed: {type(exc).__name__}: {exc}"[:300]}, "runs": []}
        with lock:
            with open(log_path, "a") as f:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
            done[item["record"]["dir_id"]] = item
            if len(done) % 500 == 0:
                print(f"{len(done)}/{len(tasks)} directories, {time.time() - t0:.0f} s", flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(run, pending))
    records = [done[t[0]]["record"] for t in tasks]
    runs_by_dir = {t[0]: [tuple(r) for r in done[t[0]]["runs"]] for t in tasks}
    return records, runs_by_dir


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--scan-one"]:
        record, runs = scan_directory(tuple(json.loads(argv[1])))
        print(json.dumps({"record": record, "runs": runs}, ensure_ascii=False))
        return 0
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-lists", type=Path, required=True, help="data_lists snapshot root")
    parser.add_argument("--data-lists-commit", required=True)
    parser.add_argument("--robots", required=True, help="comma-separated robot family directories")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--heldout-dirs-per-robot", type=int, default=150)
    parser.add_argument("--heldout-episodes-per-dir", type=int, default=2)
    parser.add_argument("--heldout-windows-per-episode", type=int, default=4)
    parser.add_argument("--heldout-min-episodes", type=int, default=10)
    parser.add_argument("--split-seed", type=int, default=20261023)
    parser.add_argument("--window-seed", type=int, default=20261024)
    parser.add_argument("--limit-dirs", type=int, default=0, help="smoke: first N directories per list")
    parser.add_argument("--exclude-audit", type=Path, action="append", default=[],
                        help="video frame audit JSONL; its unusable episodes leave training and the panel")
    parser.add_argument("--duplicates", type=Path,
                        help='JSON {"groups": [[path, ...], ...]} of identical directories (training-only dedup)')
    args = parser.parse_args(argv)
    import yaml

    if args.output_dir.exists() and {p.name for p in args.output_dir.iterdir()} - {"scan.jsonl"}:
        raise FileExistsError(f"{args.output_dir} holds a finished index; use a new index version")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    robots = [r.strip() for r in args.robots.split(",") if r.strip()]
    tasks, configs = [], {}
    for robot in robots:
        lists = sorted(p for p in (args.data_lists / "assets/training_data_h5_robot/robot" / robot).glob("*.txt")
                       if not p.name.startswith("."))
        if not lists:
            raise FileNotFoundError(f"no list for {robot}")
        for list_path in lists:
            per_list = 0
            for line in list_path.read_text().splitlines():
                parts = line.split()
                if len(parts) != 2:
                    continue
                config_name, path = parts
                if config_name not in configs:
                    doc = yaml.safe_load((args.data_lists / "configs/robot" / robot / f"{config_name}.yaml").read_text())
                    configs[config_name] = parse_robot_config(doc)
                if args.limit_dirs and per_list >= args.limit_dirs:
                    continue
                tasks.append((len(tasks), robot, list_path.name, config_name, path, configs[config_name]))
                per_list += 1
    paths = [t[4] for t in tasks]
    if len(set(paths)) != len(paths):
        raise ValueError("a directory is listed twice")
    t0 = time.time()
    records, runs_by_dir = scan_all(tasks, args.output_dir / "scan.jsonl", args.workers, t0)
    excluded = exclude_episodes(records, runs_by_dir, unusable_episodes(args.exclude_audit))
    panel = select_heldout(
        records, runs_by_dir, dirs_per_robot=args.heldout_dirs_per_robot,
        episodes_per_dir=args.heldout_episodes_per_dir, windows_per_episode=args.heldout_windows_per_episode,
        min_episodes=args.heldout_min_episodes, split_seed=args.split_seed, window_seed=args.window_seed,
    )
    modes = heldout_modes(records, runs_by_dir, min_episodes=args.heldout_min_episodes,
                          dirs_per_robot=args.heldout_dirs_per_robot)
    held = {(e["dir_id"], e["episode"]) for entries in panel.values() for e in entries}
    groups = json.loads(args.duplicates.read_text())["groups"] if args.duplicates else []
    drop_dirs, drop_eps = duplicate_exclusions(records, groups, held)
    texts, text_ids, rows = [], {}, []
    for rec in records:
        width = WINDOW_FRAMES.get(int(round(rec.get("fps", 0))))
        if rec["dir_id"] in drop_dirs:
            continue
        for episode, episode_start, start, end, text in runs_by_dir[rec["dir_id"]]:
            if (rec["dir_id"], episode) in held or (rec["dir_id"], episode) in drop_eps \
                    or width is None or end - start < width:
                continue
            if text not in text_ids:
                text_ids[text] = len(texts)
                texts.append(text)
            rows.append((rec["dir_id"], episode, episode_start, start, end, text_ids[text]))
    for entries in panel.values():
        for entry in entries:
            for text in entry["texts"]:
                if text not in text_ids:
                    text_ids[text] = len(texts)
                    texts.append(text)
            entry["text_ids"] = [text_ids[t] for t in entry["texts"]]
    runs = np.array(rows, dtype=RUN_DTYPE)
    np.save(args.output_dir / "runs.npy", runs)
    json.dump(records, open(args.output_dir / "dirs.json", "w"), ensure_ascii=False)
    json.dump(texts, open(args.output_dir / "texts.json", "w"), ensure_ascii=False)
    json.dump(panel, open(args.output_dir / "heldout.json", "w"), ensure_ascii=False, indent=1)
    fps = np.array([records[i]["fps"] for i in runs["dir_id"]]) if len(runs) else np.array([])
    widths = np.where(fps == 15, WINDOW_FRAMES[15], WINDOW_FRAMES[30])
    per_robot = {}
    for robot in robots:
        mask = np.array([records[i]["robot"] == robot for i in runs["dir_id"]], dtype=bool)
        frames = (runs["end"] - runs["start"])[mask]
        per_robot[robot] = {
            "directories": sum(1 for r in records if r["robot"] == robot and "skip" not in r),
            "skipped": sum(1 for r in records if r["robot"] == robot and "skip" in r),
            "runs": int(mask.sum()),
            "run_hours": float((frames / fps[mask]).sum() / 3600) if mask.any() else 0.0,
            "windows": int((frames - widths[mask] + 1).sum()) if mask.any() else 0,
            "heldout_episodes": len(panel.get(robot, [])),
            "heldout_mode": modes.get(robot),
            "excluded_episodes": excluded.get(robot, 0),
        }
    meta = {
        "builder": "scripts/data/build_pretrain_index.py",
        "data_lists_commit": args.data_lists_commit, "robots": robots,
        "window_frames": {str(k): v for k, v in WINDOW_FRAMES.items()},
        "window_rule": "32 action steps at 30 Hz inside one annotated run (one episode, one task, consecutive frames)",
        "heldout": {"dirs_per_robot": args.heldout_dirs_per_robot, "episodes_per_dir": args.heldout_episodes_per_dir,
                    "windows_per_episode": args.heldout_windows_per_episode,
                    "min_episodes": args.heldout_min_episodes, "real_only": True,
                    "split_seed": args.split_seed, "window_seed": args.window_seed},
        "limit_dirs": args.limit_dirs,
        "exclude_audits": [{"path": str(a), "sha256": sha256_file(a)} for a in args.exclude_audit],
        "duplicates": {"path": str(args.duplicates), "sha256": sha256_file(args.duplicates), "groups": len(groups),
                       "dropped_dirs": len(drop_dirs), "dropped_heldout_twins": len(drop_eps - held)}
        if args.duplicates else None,
        "counts": {"directories": len(records), "skipped": sum("skip" in r for r in records),
                   "runs": int(len(runs)), "texts": len(texts),
                   "windows": int((runs["end"] - runs["start"] - widths + 1).sum()) if len(runs) else 0,
                   "per_robot": per_robot},
        "skipped_examples": [{"path": r["path"], "skip": r["skip"]} for r in records if "skip" in r][:50],
        "files": {name: sha256_file(args.output_dir / name)
                  for name in ("runs.npy", "dirs.json", "texts.json", "heldout.json")},
        "seconds": round(time.time() - t0, 1),
    }
    json.dump(meta, open(args.output_dir / "meta.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(meta["counts"], indent=1))


if __name__ == "__main__":
    sys.exit(main())
