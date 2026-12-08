# Copyright (c) 2026 The FastWAM Authors.
# Modified from Fast-WAM (https://github.com/yuantianyuan01/FastWAM) for VR4WAM.
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

import csv
import json
import os
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import hydra
import yaml
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
SINGLE_ENTRY = PROJECT_ROOT / "benchmarks" / "robotwin" / "eval_robotwin_single.py"
# Task list and per-task step limits, read from the RoboTwin checkout (EVALUATION.robotwin_root).
EVAL_STEP_LIMIT_FILE = Path("task_config") / "_eval_step_limit.yml"
TERMINATE_TIMEOUT_SEC = 10
POLL_INTERVAL_SEC = 2


def _resolve_path(path_str: str, *, base: Path) -> Path:
    path = Path(os.path.expanduser(os.path.expandvars(str(path_str))))
    if not path.is_absolute():
        path = base / path
    return Path(os.path.abspath(str(path)))


def _resolve_ckpt_tag(ckpt_path: Path) -> str:
    parts = ckpt_path.parts if "runs" in ckpt_path.parts else ckpt_path.resolve().parts
    if "runs" in parts:
        runs_idx = parts.index("runs")
        if runs_idx + 2 >= len(parts):
            raise ValueError(
                f"`ckpt` under runs must follow .../runs/<task>/<date_dir>/..., got: {ckpt_path}"
            )
        task_name = parts[runs_idx + 1]
        date_dir = parts[runs_idx + 2]
        if task_name == "" or date_dir == "":
            raise ValueError(
                f"`ckpt` under runs must follow .../runs/<task>/<date_dir>/..., got: {ckpt_path}"
            )
        return f"{task_name}_{date_dir}"
    if ckpt_path.stem == "model" and ckpt_path.parent.name:
        return f"{ckpt_path.parent.name}_{ckpt_path.stem}"
    return ckpt_path.stem


def _is_blocked_override(raw_override: str) -> bool:
    key = raw_override.split("=", 1)[0].lstrip("+~")
    if key in {
        "ckpt",
        "gpu_id",
        "EVALUATION.task_name",
        "EVALUATION.task_config",
        "EVALUATION.output_dir",
    }:
        return True
    return key.startswith("MULTIRUN.") or key.startswith("hydra.")


def _collect_worker_overrides() -> list[str]:
    return [ov for ov in HydraConfig.get().overrides.task if not _is_blocked_override(ov)]


def _load_all_tasks(robotwin_root: Path) -> list[str]:
    step_limit_file = robotwin_root / EVAL_STEP_LIMIT_FILE
    if not step_limit_file.exists():
        raise FileNotFoundError(f"Task list file not found: {step_limit_file}")
    with step_limit_file.open("r", encoding="utf-8") as f:
        task_map = yaml.safe_load(f)
    if not isinstance(task_map, dict) or len(task_map) == 0:
        raise ValueError(f"Invalid task map in: {step_limit_file}")
    tasks = list(task_map.keys())
    # Keep original order and remove duplicates.
    seen = set()
    dedup_tasks: list[str] = []
    for task in tasks:
        if task in seen:
            continue
        seen.add(task)
        dedup_tasks.append(task)
    return dedup_tasks


def _load_task_step_limits(robotwin_root: Path) -> dict[str, int]:
    """Per-task max sim steps from _eval_step_limit.yml — used as the LPT cost proxy.

    A failed episode runs to its step_limit, so step_limit correlates with per-task wall-clock
    (the 1500/1700-horizon hard tasks are exactly the slow ones). Cheap, policy-agnostic, and
    good enough to fix the gross stride-sharding imbalance; refine with measured times if needed.
    """
    with (robotwin_root / EVAL_STEP_LIMIT_FILE).open("r", encoding="utf-8") as f:
        task_map = yaml.safe_load(f)
    out: dict[str, int] = {}
    for k, v in (task_map or {}).items():
        try:
            out[str(k)] = int(v)
        except (TypeError, ValueError):
            out[str(k)] = 400
    return out


def _lpt_partition_tasks(
    tasks: list[str], step_limits: dict[str, int], num_shards: int
) -> list[list[str]]:
    """Greedy Longest-Processing-Time partition of WHOLE tasks into `num_shards` balanced bins.

    Deterministic (sort by cost desc, ties by name; assign each to the least-loaded bin, ties by
    index) so every shard independently computes the SAME partition and selects its own bin.
    Whole tasks stay together (both phases in one shard) -> per-shard summary.csv keeps disjoint
    tasks -> concatenating shard summaries downstream is unchanged. Replaces the old stride slice
    `tasks[shard_index::num_shards]`, which interleaved by index (not cost) and clustered the
    1500/1700-horizon hard tasks into a few shards that then ran ~2x longer than the rest.
    """
    bins: list[list[str]] = [[] for _ in range(num_shards)]
    loads = [0.0] * num_shards
    for task in sorted(tasks, key=lambda t: (-step_limits.get(t, 400), t)):
        j = min(range(num_shards), key=lambda b: (loads[b], b))
        bins[j].append(task)
        loads[j] += float(step_limits.get(task, 400))
    return bins


def _parse_units(spec: Any, all_tasks: list[str]) -> list[tuple[str, str]]:
    """Ordered explicit work units from ``task/phase+task/phase`` (no commas: Hydra sweeps them)."""
    units: list[tuple[str, str]] = []
    for item in str(spec).split("+"):
        task, sep, phase = item.strip().partition("/")
        if not sep or task not in all_tasks or phase not in ("clean", "random"):
            raise ValueError(
                f"Invalid EVALUATION.units item {item!r}: use task/phase with a known task and phase clean or random."
            )
        units.append((task, phase))
    if len(set(units)) != len(units):
        raise ValueError("EVALUATION.units repeats a unit.")
    return units


def _parse_success_rate(result_file: Path) -> float:
    if not result_file.exists():
        raise FileNotFoundError(f"Result file not found: {result_file}")
    text = result_file.read_text(encoding="utf-8")
    last_value: float | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped == "":
            continue
        try:
            last_value = float(stripped)
        except ValueError:
            continue
    if last_value is None:
        raise ValueError(f"Failed to parse success rate from: {result_file}")
    return last_value


def _phase_result_filename(phase: str) -> str:
    if phase == "clean":
        return "_result_clean.txt"
    if phase == "random":
        return "_result_random.txt"
    raise ValueError(f"Unsupported phase: {phase}")


def _mean_or_none(values: list[float | None]) -> float | None:
    valid = [v for v in values if v is not None]
    if len(valid) == 0:
        return None
    return float(sum(valid) / len(valid))


def _to_jsonable(value: float | None) -> float | None:
    if value is None:
        return None
    return float(value)


@dataclass
class RunningState:
    task_name: str
    gpu_id: int
    phase: str  # "clean" | "random"
    process: subprocess.Popen[str]


@hydra.main(version_base="1.3", config_path="../../configs", config_name="sim_robotwin.yaml")
def main(cfg: DictConfig):
    if cfg.ckpt is None:
        raise ValueError("`ckpt` must not be None.")
    from vr4wam.hub import is_hub_name, resolve_checkpoint, use_hub_interfaces

    hub_iface = use_hub_interfaces(cfg, cfg.ckpt)
    if is_hub_name(cfg.ckpt):
        cfg.ckpt = resolve_checkpoint(cfg.ckpt)
    if not SINGLE_ENTRY.exists():
        raise FileNotFoundError(f"Single evaluation entry not found: {SINGLE_ENTRY}")

    ckpt_path = _resolve_path(str(cfg.ckpt), base=PROJECT_ROOT)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt_tag = _resolve_ckpt_tag(ckpt_path)

    robotwin_root = _resolve_path(str(cfg.EVALUATION.robotwin_root), base=PROJECT_ROOT)
    if not robotwin_root.exists():
        raise FileNotFoundError(f"RoboTwin root not found: {robotwin_root}")

    num_gpus = int(cfg.MULTIRUN.num_gpus)
    if num_gpus <= 0:
        raise ValueError("`MULTIRUN.num_gpus` must be > 0.")
    max_tasks_per_gpu = int(cfg.MULTIRUN.max_tasks_per_gpu)
    if max_tasks_per_gpu <= 0:
        raise ValueError("`MULTIRUN.max_tasks_per_gpu` must be > 0.")
    gpu_ids = list(range(num_gpus))

    output_dir = _resolve_path(str(cfg.EVALUATION.output_dir), base=PROJECT_ROOT)
    run_ts = output_dir.name
    if run_ts == "":
        raise ValueError(f"Invalid EVALUATION.output_dir (missing run_ts): {output_dir}")
    run_output_dir = PROJECT_ROOT / "evaluate_results" / "robotwin" / ckpt_tag / run_ts
    run_output_dir.mkdir(parents=True, exist_ok=True)

    manager_log = run_output_dir / "manager.log"
    failed_tasks_file = run_output_dir / "failed_tasks.txt"
    summary_csv = run_output_dir / "summary.csv"
    summary_json = run_output_dir / "summary.json"

    task_name_cfg = cfg.EVALUATION.task_name
    if task_name_cfg is None or str(task_name_cfg).strip() == "":
        tasks = _load_all_tasks(robotwin_root)
    else:
        tasks = [str(task_name_cfg)]

    num_shards = int(getattr(cfg.EVALUATION, "task_num_shards", 1) or 1)
    shard_index = int(getattr(cfg.EVALUATION, "task_shard_index", 0) or 0)
    step_limits = _load_task_step_limits(robotwin_root)
    units_cfg = getattr(cfg.EVALUATION, "units", None)
    explicit_units = None
    if units_cfg is not None and str(units_cfg).strip():
        if num_shards != 1 or task_name_cfg not in (None, ""):
            raise ValueError("EVALUATION.units replaces sharding and task_name; leave both unset.")
        explicit_units = _parse_units(units_cfg, tasks)
        tasks = sorted({task for task, _ in explicit_units})
    if num_shards > 1:
        if not (0 <= shard_index < num_shards):
            raise ValueError(f"task_shard_index={shard_index} out of range for task_num_shards={num_shards}")
        tasks = _lpt_partition_tasks(tasks, step_limits, num_shards)[shard_index]

    extra_overrides = _collect_worker_overrides()
    if hub_iface and not any(ov.split("=", 1)[0].lstrip("+~") == "benchmark.interface_dir" for ov in extra_overrides):
        extra_overrides.append(f"benchmark.interface_dir={hub_iface}")

    task_rates: dict[str, dict[str, float | None]] = {
        task: {"clean": None, "random": None} for task in tasks
    }
    failed_records: list[dict[str, Any]] = []
    # Work unit = (task, phase), NOT a whole task. A shard with 6 tasks -> 12 phase-units across 8
    # GPUs, so work-stealing actually fills every GPU (the old per-task unit left 1-2 GPUs idle when
    # tasks < GPUs) and a hard task's clean+random run concurrently on two GPUs instead of serially
    # on one. Ordered by step_limit desc (longest-processing-time first) to shrink the tail. Each
    # unit is still one intact eval_policy run (seed/episodes unchanged) -> metric is untouched.
    pending_units: deque[tuple[str, str]] = deque(
        explicit_units
        if explicit_units is not None
        else (
            (task, phase)
            for task in sorted(tasks, key=lambda t: (-step_limits.get(t, 400), t))
            for phase in ("clean", "random")
        )
    )
    running_states: list[RunningState] = []

    phase_to_task_config = {
        "clean": "demo_clean",
        "random": "demo_randomized",
    }

    def log(msg: str) -> None:
        line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with manager_log.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()

    def build_cmd(*, task_name: str, gpu_id: int, phase: str) -> list[str]:
        task_config = phase_to_task_config[phase]
        cmd = [
            sys.executable,
            str(SINGLE_ENTRY),
            f"ckpt={str(ckpt_path)}",
            f"gpu_id={gpu_id}",
            f"EVALUATION.task_name={task_name}",
            f"EVALUATION.task_config={task_config}",
            f"EVALUATION.output_dir={str(output_dir)}",
        ]
        cmd.extend(extra_overrides)
        return cmd

    def launch_phase(task_name: str, gpu_id: int, phase: str) -> RunningState:
        cmd = build_cmd(task_name=task_name, gpu_id=gpu_id, phase=phase)
        log(
            f"launch task={task_name} phase={phase} gpu={gpu_id} "
            f"cmd={' '.join(cmd)}"
        )
        process = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            text=True,
        )
        return RunningState(
            task_name=task_name,
            gpu_id=gpu_id,
            phase=phase,
            process=process,
        )

    def terminate_all_running() -> None:
        for state in list(running_states):
            if state.process.poll() is not None:
                continue
            log(f"terminating task={state.task_name} phase={state.phase} gpu={state.gpu_id}")
            state.process.terminate()
        deadline = time.time() + TERMINATE_TIMEOUT_SEC
        for state in list(running_states):
            if state.process.poll() is not None:
                continue
            remaining = max(0.0, deadline - time.time())
            try:
                state.process.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                log(f"killing task={state.task_name} phase={state.phase} gpu={state.gpu_id}")
                state.process.kill()
                state.process.wait()

    def gpu_running_count(gpu_id: int) -> int:
        count = 0
        for state in running_states:
            if state.gpu_id != gpu_id:
                continue
            if state.process.poll() is None:
                count += 1
        return count

    def try_launch_pending(gpu_id: int) -> None:
        while len(pending_units) > 0 and gpu_running_count(gpu_id) < max_tasks_per_gpu:
            task_name, phase = pending_units.popleft()
            running_states.append(launch_phase(task_name=task_name, gpu_id=gpu_id, phase=phase))

    def write_outputs() -> None:
        clean_mean = _mean_or_none([task_rates[t]["clean"] for t in tasks])
        random_mean = _mean_or_none([task_rates[t]["random"] for t in tasks])

        with summary_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["task_name", "clean_success_rate", "random_success_rate"])
            for task in tasks:
                writer.writerow(
                    [
                        task,
                        task_rates[task]["clean"],
                        task_rates[task]["random"],
                    ]
                )
            writer.writerow(["__overall__", clean_mean, random_mean])

        payload = {
            "per_task": [
                {
                    "task_name": task,
                    "clean_success_rate": _to_jsonable(task_rates[task]["clean"]),
                    "random_success_rate": _to_jsonable(task_rates[task]["random"]),
                }
                for task in tasks
            ],
            "overall": {
                "clean_mean_success_rate": _to_jsonable(clean_mean),
                "random_mean_success_rate": _to_jsonable(random_mean),
            },
        }
        summary_json.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        with failed_tasks_file.open("w", encoding="utf-8") as f:
            for rec in failed_records:
                f.write(
                    f"{rec['task_name']},{rec['phase']},gpu={rec['gpu_id']},"
                    f"return_code={rec['return_code']},reason={rec['reason']}\n"
                )

    log(
        f"manager start tasks={len(tasks)} units={len(pending_units)} gpu_ids={gpu_ids} "
        f"max_tasks_per_gpu={max_tasks_per_gpu} output_dir={run_output_dir} "
        f"shard={shard_index}/{num_shards} tasks_assigned={sorted(tasks)}"
        + ("" if explicit_units is None else f" explicit_units={[f'{t}/{p}' for t, p in explicit_units]}")
    )

    chunk_minutes = float(getattr(cfg.EVALUATION, "chunk_minutes", None) or 0)
    if chunk_minutes > 0:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import chunk_runner
        import episode_chunks

        units = list(pending_units)
        pending_units.clear()

        def launch_worker(gpu_id: int):
            cmd = [sys.executable, str(SINGLE_ENTRY), f"ckpt={ckpt_path}", f"gpu_id={gpu_id}",
                   "++EVALUATION.chunk_worker=true", f"EVALUATION.output_dir={output_dir}", *extra_overrides]
            log(f"launch chunk worker gpu={gpu_id} cmd={' '.join(cmd)}")
            return chunk_runner.ProcessWorker(cmd, PROJECT_ROOT)

        failure = None
        try:
            resume_from = str(getattr(cfg.EVALUATION, "resume_from", None) or "").strip()
            if resume_from:
                chunk_runner.pull_resume_records(resume_from.split("+"), run_output_dir,
                                                 copy=chunk_runner.copy_records, log=log)
            rates, failure = chunk_runner.run_chunked(
                units=units, step_limits=step_limits, run_dir=run_output_dir,
                origin=episode_chunks.protocol_origin(cfg.seed), episodes=int(cfg.EVALUATION.eval_num_episodes),
                chunk_seconds=60.0 * chunk_minutes, gpu_slots=[g for g in gpu_ids for _ in range(max_tasks_per_gpu)],
                launch_worker=launch_worker, log=log, instruction_type=str(cfg.EVALUATION.instruction_type),
                attempt=str(getattr(cfg.EVALUATION, "attempt", None) or run_ts))
        except Exception as exc:  # noqa: BLE001 - reported like a failed worker below
            rates, failure = {}, f"chunk mode failed: {exc!r}"
        for (task, phase), rate in rates.items():
            task_rates[task][phase] = rate
        if failure is not None:
            log(failure)
            failed_records.extend(
                {"task_name": task, "phase": phase, "gpu_id": -1, "return_code": -1, "reason": "chunk_mode_incomplete"}
                for task, phase in units if task_rates[task][phase] is None)
        write_outputs()
        log(f"summary saved: {summary_csv} and {summary_json}")
        if failure is not None:
            raise RuntimeError(failure)
        log("manager finished successfully")
        return

    # Launch initial tasks for each GPU up to capacity.
    for gpu_id in gpu_ids:
        try_launch_pending(gpu_id)

    has_failure = False
    failure_message = ""

    while len(running_states) > 0:
        progressed = False
        for state in list(running_states):
            gpu_id = state.gpu_id
            return_code = state.process.poll()
            if return_code is None:
                continue
            progressed = True
            running_states.remove(state)

            if return_code != 0:
                has_failure = True
                failure_message = (
                    f"worker failed: task={state.task_name}, phase={state.phase}, "
                    f"gpu={gpu_id}, return_code={return_code}"
                )
                failed_records.append(
                    {
                        "task_name": state.task_name,
                        "phase": state.phase,
                        "gpu_id": gpu_id,
                        "return_code": return_code,
                        "reason": "process_failed",
                    }
                )
                log(failure_message)
                terminate_all_running()
                running_states.clear()
                break

            # Path mirrors eval_robotwin_single's robotwin_eval_base (now includes task_config so
            # concurrent clean/random of the same task write to separate dirs and never collide).
            result_file = (
                run_output_dir
                / state.task_name
                / phase_to_task_config[state.phase]
                / _phase_result_filename(state.phase)
            )
            try:
                success_rate = _parse_success_rate(result_file)
            except Exception as exc:
                has_failure = True
                failure_message = (
                    f"result parse failed: task={state.task_name}, phase={state.phase}, "
                    f"gpu={gpu_id}, error={repr(exc)}"
                )
                failed_records.append(
                    {
                        "task_name": state.task_name,
                        "phase": state.phase,
                        "gpu_id": gpu_id,
                        "return_code": return_code,
                        "reason": "result_parse_failed",
                    }
                )
                log(failure_message)
                terminate_all_running()
                running_states.clear()
                break

            task_rates[state.task_name][state.phase] = success_rate
            log(
                f"done task={state.task_name} phase={state.phase} gpu={gpu_id} "
                f"success_rate={success_rate:.4f}"
            )

            # clean and random are independent pending units now (no clean->random chaining on the
            # same GPU); just pull the next pending unit for this GPU.
            try_launch_pending(gpu_id)

        if has_failure:
            break
        if not progressed:
            time.sleep(POLL_INTERVAL_SEC)

    # Mark not started units when failure happened.
    if has_failure:
        for task_name, phase in pending_units:
            failed_records.append(
                {
                    "task_name": task_name,
                    "phase": phase,
                    "gpu_id": -1,
                    "return_code": -1,
                    "reason": "aborted_not_started",
                }
            )

    write_outputs()
    log(f"summary saved: {summary_csv} and {summary_json}")

    if has_failure:
        raise RuntimeError(failure_message)

    log("manager finished successfully")


if __name__ == "__main__":
    main()
