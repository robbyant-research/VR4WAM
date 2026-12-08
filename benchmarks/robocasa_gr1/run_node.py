#!/usr/bin/env python3
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Run one bin of the RoboCasa-GR1 eval on one machine: resume, start workers, retry, summarize.

Workers (``--gpus`` x ``--workers-per-gpu``) claim episodes from a shared list. A worker that exits while
episodes remain is restarted, and episodes without a result are tried again in the next pass (``--max-passes``).
``summary.json`` is written in every case; the exit code is 0 only when every episode of the bin has a result.

usage: run_node.py --bin 1 --results <dir> --identity identity.json --overrides benchmark=robocasa_gr1_finetune
       space=<space> ... --config-dir <configs> --checkpoint step_050000.pt --stats dataset_stats.json
       --workdir <code root>
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[0:1] = [str(_root), str(_root / "src")]
    __package__ = "benchmarks.robocasa_gr1"

import argparse
import json
import os
import signal
import subprocess
import time
from collections import Counter

from . import protocol, records

DISTRIBUTED_ENV_KEYS = frozenset(
    {
        "GROUP_RANK",
        "GROUP_WORLD_SIZE",
        "LOCAL_RANK",
        "LOCAL_WORLD_SIZE",
        "MASTER_ADDR",
        "MASTER_PORT",
        "MV2_COMM_WORLD_LOCAL_RANK",
        "MV2_COMM_WORLD_RANK",
        "MV2_COMM_WORLD_SIZE",
        "OMPI_COMM_WORLD_LOCAL_RANK",
        "OMPI_COMM_WORLD_RANK",
        "OMPI_COMM_WORLD_SIZE",
        "PMI_FD",
        "PMI_RANK",
        "PMI_SIZE",
        "RANK",
        "ROLE_RANK",
        "ROLE_WORLD_SIZE",
        "TORCHELASTIC_RUN_ID",
        "WORLD_SIZE",
    }
)
THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "PYTHONUNBUFFERED": "1",
    "TQDM_DISABLE": "1",
}


def available_cpus() -> int:
    limits = [os.cpu_count() or 1]
    if hasattr(os, "sched_getaffinity"):
        limits.append(len(os.sched_getaffinity(0)))
    for quota_file, period_file in (
        ("/sys/fs/cgroup/cpu.max", None),
        ("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "/sys/fs/cgroup/cpu/cpu.cfs_period_us"),
    ):
        try:
            if period_file is None:
                quota, period = Path(quota_file).read_text().split()
            else:
                quota = Path(quota_file).read_text().strip()
                period = Path(period_file).read_text().strip()
            if quota not in ("max", "-1") and int(period) > 0:
                limits.append(max(1, int(quota) // int(period)))
        except (OSError, ValueError):
            pass
    return max(1, min(limits))


def worker_env(base: dict, *, gpu: int, backend: str, render_threads: int, code_root: Path) -> dict:
    env = {k: v for k, v in base.items() if k not in DISTRIBUTED_ENV_KEYS}
    env.update(THREAD_ENV)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["MUJOCO_GL"] = backend
    env["PYTHONPATH"] = os.pathsep.join([str(code_root), *filter(None, [base.get("PYTHONPATH")])])
    if backend == "osmesa":
        env["PYOPENGL_PLATFORM"] = "osmesa"
        env["GALLIUM_DRIVER"] = "llvmpipe"
        env["LP_NUM_THREADS"] = str(render_threads)
        env.pop("MUJOCO_EGL_DEVICE_ID", None)
    elif backend == "egl":
        env["PYOPENGL_PLATFORM"] = "egl"
        env["MUJOCO_EGL_DEVICE_ID"] = str(gpu)
    else:
        raise ValueError(f"render backend must be osmesa or egl, got {backend}")
    return env


LIVE_WORKERS: dict = {}


def stop_workers(signum, _frame) -> None:
    for proc, _log in LIVE_WORKERS.values():
        if proc.poll() is None:
            proc.terminate()
    deadline = time.time() + 60
    for proc, _log in LIVE_WORKERS.values():
        try:
            proc.wait(timeout=max(1.0, deadline - time.time()))
        except subprocess.TimeoutExpired:
            proc.kill()
    raise SystemExit(128 + signum)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def node_summary(units, recs, identity: dict, bin_index: int, passes: list) -> dict:
    summary = records.summarize(units, recs)
    done = records.completed(recs).values()
    timing = [r["timing"]["total_s"] for r in done]
    return {
        **summary,
        "bin": bin_index,
        "identity": identity["digest"],
        "passes": passes,
        "episode_seconds": {
            "mean": sum(timing) / len(timing) if timing else None,
            "max": max(timing) if timing else None,
        },
        "written_unix": time.time(),
    }


def run_pass(args, pass_index: int, pending, units, code_root: Path) -> dict:
    pass_dir = args.results / "passes" / f"p{pass_index}"
    claims = pass_dir / "claims"
    claims.mkdir(parents=True, exist_ok=True)
    write_json(pass_dir / "units.json", [u.key for u in pending])
    slots = min(args.gpus * args.workers_per_gpu, len(pending))
    render_threads = min(4, max(1, available_cpus() // max(1, slots) - 1))
    base_env = dict(os.environ)
    logs = args.results / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    procs, attempts, exits = LIVE_WORKERS, Counter(), []
    procs.clear()

    def spawn(slot: int):
        attempts[slot] += 1
        tag = f"n{args.bin}-p{pass_index}-w{slot:02d}-a{attempts[slot]}"
        cmd = [
            sys.executable,
            str(code_root / "benchmarks" / "robocasa_gr1" / "worker.py"),
            "--units",
            str(pass_dir / "units.json"),
            "--claims-dir",
            str(claims),
            "--records",
            str(args.results / "records" / f"{tag}.jsonl"),
            "--identity",
            str(args.identity),
            "--overrides",
            *args.overrides,
            "--config-dir",
            str(args.config_dir),
            "--checkpoint",
            str(args.checkpoint),
            "--stats",
            str(args.stats),
            "--workdir",
            str(args.workdir),
            "--tag",
            tag,
            "--node",
            str(args.bin),
            "--max-steps",
            str(args.max_steps),
            "--execute-steps",
            str(args.execute_steps),
            "--max-episodes",
            str(args.max_episodes_per_worker),
            "--video-dir",
            str(args.results / "videos"),
            "--video-episodes",
            str(args.video_episodes),
        ]
        env = worker_env(
            base_env,
            gpu=slot % args.gpus,
            backend=args.render_backend,
            render_threads=render_threads,
            code_root=code_root,
        )
        log = open(logs / f"{tag}.log", "w")
        procs[slot] = (
            subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=str(args.workdir)),
            log,
        )
        print(
            f"RUN_NODE spawn {tag} gpu={slot % args.gpus} gl={args.render_backend} lp_threads={render_threads}",
            flush=True,
        )

    for slot in range(slots):
        spawn(slot)
        time.sleep(args.stagger_seconds)
    last_report = 0.0
    while procs:
        time.sleep(5)
        for slot, (proc, log) in list(procs.items()):
            code = proc.poll()
            if code is None:
                continue
            log.close()
            del procs[slot]
            exits.append({"slot": slot, "attempt": attempts[slot], "returncode": code})
            unclaimed = len(pending) - len(list(claims.iterdir()))
            if unclaimed > 0 and attempts[slot] <= args.max_respawns:
                print(
                    f"RUN_NODE worker slot {slot} exited rc={code} with {unclaimed} unclaimed units; respawn",
                    flush=True,
                )
                spawn(slot)
            else:
                print(f"RUN_NODE worker slot {slot} exited rc={code}", flush=True)
        if time.time() - last_report > args.report_seconds:
            last_report = time.time()
            recs, _ = records.read_records([args.results / "records"])
            summary = records.summarize(units, recs)
            write_json(
                args.results / "progress.json",
                {
                    "pass": pass_index,
                    "pending_in_pass": len(pending),
                    "claimed": len(list(claims.iterdir())),
                    "episodes": summary["episodes"],
                    "successes": summary["successes"],
                    "expected": summary["expected_episodes"],
                    "live_workers": len(procs),
                    "unix": time.time(),
                },
            )
            print(
                f"RUN_NODE progress bin={args.bin} pass={pass_index} done={summary['episodes']}/"
                f"{summary['expected_episodes']} successes={summary['successes']} live={len(procs)}",
                flush=True,
            )
    return {"pass": pass_index, "pending": len(pending), "workers": slots, "exits": exits}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--bin", type=int, required=True)
    parser.add_argument("--num-bins", type=int, default=protocol.NUM_BINS)
    parser.add_argument("--episodes-per-task", type=int, default=protocol.NUM_TRIALS_PER_TASK)
    parser.add_argument("--max-steps", type=int, default=protocol.MAX_STEPS)
    parser.add_argument("--execute-steps", type=int, default=protocol.NUM_OPEN_LOOP_STEPS)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--identity", type=Path, required=True)
    parser.add_argument("--overrides", nargs="+", required=True,
                        help="Hydra overrides of the trained model, e.g. benchmark=robocasa_gr1_finetune space=vjepa21")
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--stats", type=str, default=None)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument("--workers-per-gpu", type=int, default=2)
    parser.add_argument("--render-backend", default="osmesa", choices=("osmesa", "egl"))
    parser.add_argument("--max-passes", type=int, default=3)
    parser.add_argument("--max-respawns", type=int, default=3)
    parser.add_argument("--max-episodes-per-worker", type=int, default=0)
    parser.add_argument("--video-episodes", type=int, default=2)
    parser.add_argument("--stagger-seconds", type=float, default=3.0)
    parser.add_argument("--report-seconds", type=float, default=300.0)
    args = parser.parse_args()
    args.results = args.results.resolve()
    code_root = Path(__file__).resolve().parents[2]
    if str(code_root / "src") not in sys.path:
        sys.path.insert(0, str(code_root / "src"))
    from vr4wam.hub import hub_interface_dir, resolve_checkpoint, resolve_dataset_stats

    args.stats = resolve_dataset_stats(args.stats, args.checkpoint)
    iface = hub_interface_dir(args.checkpoint)
    args.checkpoint = resolve_checkpoint(args.checkpoint)
    if args.stats in (None, "", "None", "null"):
        adjacent = Path(os.path.abspath(os.path.expanduser(str(args.checkpoint)))).parent / "dataset_stats.json"
        if not adjacent.is_file():
            parser.error("--stats is required when dataset_stats.json is not next to --checkpoint")
        args.stats = str(adjacent)
    if iface and not any(ov.split("=", 1)[0].lstrip("+~") == "benchmark.interface_dir" for ov in args.overrides):
        args.overrides = [*args.overrides, f"benchmark.interface_dir={iface}"]
    signal.signal(signal.SIGTERM, stop_workers)
    signal.signal(signal.SIGINT, stop_workers)

    identity = json.loads(args.identity.read_text())
    stored = args.results / "identity.json"
    if stored.exists() and json.loads(stored.read_text())["digest"] != identity["digest"]:
        print(f"RUN_NODE_IDENTITY_MISMATCH {stored} holds another run; use a new results directory", flush=True)
        return 2
    write_json(stored, identity)
    args.identity = stored

    units = protocol.bin_units(args.bin, num_bins=args.num_bins, episodes_per_task=args.episodes_per_task)
    passes = []
    for pass_index in range(1, args.max_passes + 1):
        recs, skipped = records.read_records([args.results / "records"])
        records.check_identity(recs, identity["digest"])
        pending = protocol.claim_order(records.pending_units(units, recs))
        print(
            f"RUN_NODE bin={args.bin} pass={pass_index} units={len(units)} pending={len(pending)} "
            f"records={len(recs)} torn_lines={skipped}",
            flush=True,
        )
        if not pending:
            break
        passes.append(run_pass(args, pass_index, pending, units, code_root))
        after, _ = records.read_records([args.results / "records"])
        if len(records.completed(after)) == len(records.completed(recs)):
            print(f"RUN_NODE pass {pass_index} finished no episode; not retrying", flush=True)
            break
    recs, _ = records.read_records([args.results / "records"])
    summary = node_summary(units, recs, identity, args.bin, passes)
    write_json(args.results / "summary.json", summary)
    print(
        f"RUN_NODE_DONE bin={args.bin} complete={summary['complete']} episodes={summary['episodes']}/"
        f"{summary['expected_episodes']} successes={summary['successes']} "
        f"rate={summary['successes'] / max(1, summary['episodes']):.4f}",
        flush=True,
    )
    return 0 if summary["complete"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
