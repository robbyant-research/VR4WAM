# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
try:
    from .protocol import (
        PROTOCOL_ENV,
        load_protocol,
        required_policy_files,
        resolve_protocol_path,
        select_runnable_tasks,
        shard_runnable_tasks,
    )
    from .runtime import (
        parse_deploy_settings,
        prepare_runtime,
        resolve_deploy_settings,
        resolve_policy_files,
        validate_runtime,
    )
except ImportError:
    from protocol import (
        PROTOCOL_ENV,
        load_protocol,
        required_policy_files,
        resolve_protocol_path,
        select_runnable_tasks,
        shard_runnable_tasks,
    )
    from runtime import (
        parse_deploy_settings,
        prepare_runtime,
        resolve_deploy_settings,
        resolve_policy_files,
        validate_runtime,
    )


def _csv_ints(value: str) -> list[int]:
    values = [item.strip() for item in value.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("Expected at least one integer.")
    try:
        parsed = [int(item) for item in values]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid integer list: {value}") from exc
    if len(parsed) != len(set(parsed)):
        raise argparse.ArgumentTypeError(f"GPU ids must be unique: {value}")
    return parsed


def _csv_strings(value: str) -> list[str]:
    parsed = [item.strip() for item in value.split(",") if item.strip()]
    if not parsed:
        raise argparse.ArgumentTypeError("Expected at least one value.")
    return parsed


def _resolve_checkpoint_dir(checkpoint_dir: str | Path) -> tuple[Path, Path, Path, dict[str, object]]:
    from vr4wam.hub import is_hub_name, resolve_checkpoint_dir

    if is_hub_name(checkpoint_dir):
        resolved = Path(os.path.abspath(str(resolve_checkpoint_dir(checkpoint_dir))))
    else:
        resolved = Path(os.path.abspath(os.path.expanduser(str(checkpoint_dir))))
    if resolved.is_file() and resolved.suffix in {".safetensors", ".pt"}:
        checkpoint = resolved
        resolved = resolved.parent
    else:
        direct_st = resolved / "model.safetensors"
        direct_pt = resolved / "model.pt"
        weights_dir = resolved / "checkpoints" / "weights"
        weights = sorted(weights_dir.glob("step_*.safetensors")) or sorted(weights_dir.glob("step_*.pt"))
        if direct_st.is_file():
            checkpoint = direct_st
        elif direct_pt.is_file():
            checkpoint = direct_pt
        elif weights:
            checkpoint = weights[-1]
        else:
            raise FileNotFoundError(
                f"No model.safetensors or checkpoints/weights/step_*.pt checkpoint found under: {resolved}"
            )
    stats = resolved / "dataset_stats.json"
    if not stats.is_file():
        raise FileNotFoundError(f"RoboDojo dataset stats not found: {stats}")
    identity: dict[str, object] = {
        "checkpoint_bytes": checkpoint.stat().st_size,
        "dataset_stats_bytes": stats.stat().st_size,
    }
    return resolved, checkpoint, stats, identity


def _trim_workers(
    tasks: Sequence[str],
    policy_gpu_ids: list[int],
    env_gpu_ids: list[int],
) -> tuple[list[int], list[int]]:
    if len(policy_gpu_ids) != len(env_gpu_ids):
        raise ValueError(
            "policy_gpu_ids and env_gpu_ids must have the same number of workers."
        )
    worker_count = min(len(tasks), len(policy_gpu_ids))
    if worker_count <= 0:
        raise ValueError("No RoboDojo tasks or GPU workers selected.")
    return policy_gpu_ids[:worker_count], env_gpu_ids[:worker_count]


def _resolve_checkpoint_label(checkpoint_dir: Path, requested: str | None) -> str:
    label = (requested or checkpoint_dir.name).strip()
    if not label:
        raise ValueError("RoboDojo checkpoint label must not be empty.")
    if Path(label).name != label or "/" in label or "\\" in label:
        raise ValueError(
            "RoboDojo checkpoint label must be a path-free name because it is "
            f"recorded in evaluator result directories, got: {label!r}"
        )
    return label


def _build_benchmark_command(
    *,
    robodojo_root: Path,
    checkpoint_label: str,
    tasks: Sequence[str],
    seed: int,
    policy_env: str,
    eval_env: str,
    policy_gpu_ids: list[int],
    env_gpu_ids: list[int],
    eval_num: str,
    run_id: str,
    resume: bool,
    dry_run: bool,
    action_type: str = "joint",
    policy_name: str = "FastWAM",
    dataset: str = "RoboDojo",
    env_cfg: str = "arx_x5",
) -> list[str]:
    policy_dir = robodojo_root / "XPolicyLab" / "policy" / policy_name
    summary_dir = robodojo_root / "smoke_results" / "fastwam"
    cmd = [
        "bash",
        str(robodojo_root / "scripts" / "robodojo.sh"),
        "benchmark",
        "--policy-dir",
        str(policy_dir),
        "--ckpt",
        checkpoint_label,
        "--policy-env",
        policy_env,
        "--eval-env",
        eval_env,
        "--dataset",
        dataset,
        "--env-cfg",
        env_cfg,
        "--action-type",
        action_type,
        "--seed",
        str(seed),
        "--eval-num",
        eval_num,
        "--only",
        ",".join(tasks),
        "--policy-gpu-ids",
        ",".join(str(item) for item in policy_gpu_ids),
        "--env-gpu-ids",
        ",".join(str(item) for item in env_gpu_ids),
        "--run-id",
        run_id,
        "--summary",
        str(summary_dir / f"{run_id}.json"),
        "--markdown",
        str(summary_dir / f"{run_id}.md"),
    ]
    if resume:
        cmd.append("--resume")
    if dry_run:
        cmd.append("--dry-run")
    return cmd


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a VR4WAM model through the pinned, official RoboDojo benchmark CLI."
    )
    parser.add_argument("--robodojo-root", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=str, required=True)
    parser.add_argument("--repo-root", type=Path, default=PROJECT_ROOT, help="this repository")
    parser.add_argument(
        "--protocol",
        help=f"Protocol pin name or JSON path (default: ${PROTOCOL_ENV}, else protocol.json: RoboDojo 87c83151).",
    )
    parser.add_argument(
        "--action-type",
        choices=["joint", "ee"],
        help="Defaults to the protocol's evaluation.action_type.",
    )
    parser.add_argument(
        "--policy-name",
        default="FastWAM",
        help="XPolicyLab policy directory (XPolicyLab/policy/<name>) served for evaluation.",
    )
    parser.add_argument(
        "--deploy-set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override one existing key of the deploy.yml of XPolicyLab's FastWAM policy slot.",
    )
    parser.add_argument(
        "--policy-file",
        action="append",
        default=[],
        metavar="NAME=SRC",
        help="Install SRC (relative to this repository, or absolute) as XPolicyLab/policy/<policy>/NAME (repeatable).",
    )
    parser.add_argument("--policy-env", default="vr4wam")
    parser.add_argument("--eval-env", default="RoboDojo")
    parser.add_argument("--seeds", type=_csv_ints, help="Defaults to the protocol's seeds.")
    parser.add_argument(
        "--dimensions",
        type=_csv_strings,
        help="Defaults to every dimension of the protocol.",
    )
    parser.add_argument(
        "--tasks",
        type=_csv_strings,
        help=(
            "Exact comma-separated runnable task names. Intended for smoke or "
            "targeted reruns; cannot be combined with multi-shard selection."
        ),
    )
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--policy-gpu-ids", type=_csv_ints)
    parser.add_argument("--env-gpu-ids", type=_csv_ints)
    parser.add_argument("--gpu-ids", type=_csv_ints, default=[0])
    parser.add_argument(
        "--workers-per-gpu",
        type=int,
        default=1,
        help=(
            "Policy-server + simulator workers per GPU in --gpu-ids (the official sweep "
            "accepts repeated GPU ids)."
        ),
    )
    parser.add_argument("--eval-num", default="native")
    parser.add_argument("--run-prefix", default="vr4wam-robodojo")
    parser.add_argument(
        "--checkpoint-label",
        help=(
            "Path-free checkpoint label recorded by RoboDojo. Defaults to the "
            "checkpoint directory name."
        ),
    )
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--skip-runtime-prepare", action="store_true")
    parser.add_argument("--allow-unpinned", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-summarize", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.protocol:
        resolve_protocol_path(args.protocol)
        os.environ[PROTOCOL_ENV] = args.protocol
    protocol = load_protocol(args.protocol)
    if args.seeds is None:
        args.seeds = list(protocol["evaluation"]["seeds"])
    if args.dimensions is None:
        args.dimensions = list(protocol["evaluation"]["dimensions"])
    action_type = args.action_type or protocol["evaluation"]["action_type"]
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.policy_name):
        raise ValueError(f"Invalid XPolicyLab policy name: {args.policy_name!r}")
    deploy_settings = parse_deploy_settings(args.deploy_set)
    policy_files = parse_deploy_settings(args.policy_file)
    if policy_files and args.policy_name != "FastWAM":
        raise ValueError("--policy-file installs into the FastWAM overlay; use --policy-name FastWAM.")
    if args.policy_name == "FastWAM" and not args.skip_runtime_prepare:
        missing = [name for name in required_policy_files(protocol, action_type) if name not in policy_files]
        if missing:
            raise ValueError(
                f"RoboDojo {protocol['name']} with `{action_type}` actions needs --policy-file for "
                f"{', '.join(missing)} (benchmarks/robodojo/xpolicylab_vr4wam/, see the README)."
            )
    repo_root = args.repo_root.expanduser().resolve()
    robodojo_root = args.robodojo_root.expanduser().resolve()
    if args.dry_run or args.skip_runtime_prepare:
        runtime_payload = validate_runtime(
            robodojo_root,
            allow_unpinned=args.allow_unpinned,
            protocol_selector=args.protocol,
        )
        overrides = resolve_policy_files(repo_root, policy_files)
        runtime_payload["deploy_settings"] = resolve_deploy_settings(
            repo_root, deploy_settings, args.protocol, base_deploy=overrides.get("deploy.yml")
        )
        runtime_payload["policy_files"] = {name: str(path) for name, path in overrides.items()}
    else:
        runtime_payload = prepare_runtime(
            robodojo_root,
            repo_root=repo_root,
            allow_unpinned=args.allow_unpinned,
            protocol_selector=args.protocol,
            deploy_settings=deploy_settings,
            policy_files=policy_files,
        )
    policy_dir = robodojo_root / "XPolicyLab" / "policy" / args.policy_name
    if not (policy_dir / "setup_eval_policy_server.sh").is_file():
        raise FileNotFoundError(f"XPolicyLab policy server not found: {policy_dir}")

    checkpoint_dir, checkpoint_file, stats_file, checkpoint_identity = (
        _resolve_checkpoint_dir(args.checkpoint_dir)
    )
    checkpoint_label = _resolve_checkpoint_label(
        checkpoint_dir,
        args.checkpoint_label,
    )
    expected_seeds = set(protocol["evaluation"]["seeds"])
    if not set(args.seeds).issubset(expected_seeds):
        raise ValueError(
            f"Official RoboDojo seeds are {sorted(expected_seeds)}, got {args.seeds}."
        )
    if args.tasks is not None:
        if args.shard_count != 1 or args.shard_index != 0:
            raise ValueError(
                "--tasks is an exact targeted selection and requires "
                "--shard-count 1 --shard-index 0."
            )
        tasks = select_runnable_tasks(protocol, args.tasks)
    else:
        tasks = shard_runnable_tasks(
            protocol,
            shard_count=args.shard_count,
            shard_index=args.shard_index,
            dimensions=args.dimensions,
        )

    if args.workers_per_gpu < 1:
        raise ValueError("--workers-per-gpu must be at least 1.")
    if args.policy_gpu_ids is None and args.env_gpu_ids is None:
        policy_gpu_ids = [gpu for gpu in args.gpu_ids for _ in range(args.workers_per_gpu)]
        env_gpu_ids = list(policy_gpu_ids)
    elif args.workers_per_gpu != 1:
        raise ValueError("--workers-per-gpu applies to --gpu-ids only.")
    elif args.policy_gpu_ids is not None and args.env_gpu_ids is not None:
        policy_gpu_ids = list(args.policy_gpu_ids)
        env_gpu_ids = list(args.env_gpu_ids)
    else:
        raise ValueError(
            "Pass both --policy-gpu-ids and --env-gpu-ids, or use --gpu-ids."
        )
    policy_gpu_ids, env_gpu_ids = _trim_workers(tasks, policy_gpu_ids, env_gpu_ids)

    launch_manifest = {
        "runtime": runtime_payload,
        "checkpoint_dir": str(checkpoint_dir),
        "checkpoint_file": str(checkpoint_file),
        "checkpoint_label": checkpoint_label,
        "dataset_stats": str(stats_file),
        "checkpoint_identity": checkpoint_identity,
        "tasks": tasks,
        "seeds": args.seeds,
        "shard_count": args.shard_count,
        "shard_index": args.shard_index,
        "policy_gpu_ids": policy_gpu_ids,
        "env_gpu_ids": env_gpu_ids,
        "eval_num": args.eval_num,
        "action_type": action_type,
        "policy_name": args.policy_name,
        "dry_run": args.dry_run,
    }
    print(json.dumps(launch_manifest, indent=2), flush=True)

    for seed in args.seeds:
        run_id = (
            f"{args.run_prefix}-seed{seed}-"
            f"shard{args.shard_index:02d}of{args.shard_count:02d}"
        )
        cmd = _build_benchmark_command(
            robodojo_root=robodojo_root,
            checkpoint_label=checkpoint_label,
            tasks=tasks,
            seed=seed,
            policy_env=args.policy_env,
            eval_env=args.eval_env,
            policy_gpu_ids=policy_gpu_ids,
            env_gpu_ids=env_gpu_ids,
            eval_num=args.eval_num,
            run_id=run_id,
            resume=not args.no_resume,
            dry_run=args.dry_run,
            action_type=action_type,
            policy_name=args.policy_name,
            dataset=protocol["evaluation"]["dataset"],
            env_cfg=protocol["evaluation"]["env_cfg"],
        )
        print("+ " + shlex.join(cmd), flush=True)
        if not args.dry_run:
            launch_env = os.environ.copy()
            launch_env.update(
                {  # read by XPolicyLab's policy/FastWAM/setup_eval_policy_server.sh
                    "FASTWAM_CKPT_ROOT": str(checkpoint_dir.parent),
                    "FASTWAM_CHECKPOINT_PATH": str(checkpoint_file),
                    "FASTWAM_DATASET_STATS_PATH": str(stats_file),
                }
            )
            subprocess.run(
                cmd,
                cwd=robodojo_root,
                check=True,
                env=launch_env,
            )

    if not args.dry_run and not args.no_summarize:
        subprocess.run(
            ["bash", str(robodojo_root / "scripts" / "robodojo.sh"), "summarize"],
            cwd=robodojo_root,
            check=True,
        )


if __name__ == "__main__":
    main()
