# Copyright (c) 2026 The FastWAM Authors.
# Modified from Fast-WAM (https://github.com/yuantianyuan01/FastWAM) for VR4WAM.
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

import json
import os
import re
import shlex
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from libero.libero import benchmark
from omegaconf import DictConfig, OmegaConf

project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from benchmarks.libero.sharding import (  # noqa: E402
    num_workers_for,
    read_worker_group,
    standalone_worker_env,
    worker_gpu_env,
    worker_shard_coordinates,
)
from benchmarks.libero.eval_runtime import (  # noqa: E402
    atomic_json, available_cpu_count, worker_cpu_env,
)
from benchmarks.libero import libero_plus_instructions  # noqa: E402


def _load_category_lut():
    """(suite, task_id) -> (category, difficulty_level), from LIBERO-Plus task_classification.json.

    The json is ``{suite: [{id, category, difficulty_level}, ...]}`` and its ``id`` is 1-based
    (= task_id + 1 at task_order_index 0), mirroring ``summarize_results.libero_plus_breakdown``.
    Returns ``None`` when the file is absent (standard LIBERO has no classification).
    """
    try:
        import libero.libero

        tc_path = os.path.join(
            os.path.dirname(libero.libero.__file__), "benchmark", "task_classification.json"
        )
        with open(tc_path, encoding="utf-8") as f:
            tc = json.load(f)
    except Exception:
        return None
    lut = {}
    for suite, recs in tc.items():
        for r in recs:
            lut[(suite, int(r["id"]) - 1)] = (r.get("category", "?"), r.get("difficulty_level", "?"))
    return lut


def create_task_file(
    output_file: Path,
    task_suite_names: list[str],
    exclude_categories=None,
    subsample_every=None,
) -> Path:
    """Build the (suite,task_id) eval list, with two optional LIBERO-Plus knobs (both additive).

    ``exclude_categories``: drop whole perturbation categories (e.g. the CPU-bound Sensor-Noise).
    ``subsample_every`` (int N>1): keep a deterministic stratified 1/N dev subset -- every Nth task
    by id WITHIN each (suite x category x difficulty) cell, so the subset's composition matches the
    full set and its metrics track the full-set metrics. Default (None/<=1) -> full list, unchanged.
    Reported numbers must always come from a full run (no subsample).
    """
    benchmark_dict = benchmark.get_benchmark_dict()
    output_file.parent.mkdir(parents=True, exist_ok=True)

    excluded = {str(c) for c in (exclude_categories or [])}
    every = int(subsample_every) if subsample_every else 1
    lut = _load_category_lut() if (excluded or every > 1) else None
    if (excluded or every > 1) and lut is None:
        raise RuntimeError(
            "exclude_categories / subsample_every need LIBERO-Plus task_classification.json "
            "(task_id -> category x difficulty), which was not found. Is LIBERO-Plus installed?"
        )

    total_tasks = 0
    skipped = 0
    with output_file.open("w", encoding="utf-8") as f:
        for suite_name in task_suite_names:
            task_suite = benchmark_dict[suite_name]()
            n_tasks = int(task_suite.n_tasks)
            print(f"\n{suite_name}:")
            print(f"- Number of tasks: {n_tasks}")

            ids = list(range(n_tasks))
            if excluded:
                before = len(ids)
                ids = [t for t in ids if (lut.get((suite_name, t)) or ("?", "?"))[0] not in excluded]
                skipped += before - len(ids)
            if every > 1:
                # deterministic stratified 1/N: every Nth id (sorted) within each (cat, difficulty) cell
                strata = defaultdict(list)
                for t in ids:
                    strata[lut.get((suite_name, t)) or ("?", "?")].append(t)
                kept = []
                for cell_ids in strata.values():
                    cell_ids.sort()
                    kept.extend(cell_ids[::every])
                ids = sorted(kept)

            for task_id in ids:
                f.write(f"{suite_name},{task_id}\n")
                total_tasks += 1

    note = ""
    if excluded:
        note += f"  (excluded {skipped}: {sorted(excluded)})"
    if every > 1:
        note += f"  (subsampled 1/{every} stratified by category x difficulty)"
    print(f"\nTask list created: {output_file}")
    print(f"Total tasks: {total_tasks}{note}")
    return output_file


def _is_blocked_override(raw_override: str) -> bool:
    key = raw_override.split("=", 1)[0].lstrip("+~")
    blocked_exact = {
        "task",
        "ckpt",
        "gpu_id",
        "EVALUATION.task_suite_name",
        "EVALUATION.task_id",
    }
    if key in blocked_exact:
        return True
    return key.startswith("MULTIRUN.") or key.startswith("hydra.")


def collect_worker_overrides() -> list[str]:
    hydra_overrides = list(HydraConfig.get().overrides.task)
    return [ov for ov in hydra_overrides if not _is_blocked_override(ov)]


def _run_label(cfg: DictConfig) -> str:
    """benchmark / space(s) / coupling of the evaluated model, for logs."""
    spaces = cfg.space.name if cfg.space2.get("name") is None else f"{cfg.space.name}+{cfg.space2.name}"
    return f"{cfg.benchmark.name} / {spaces} / {cfg.coupling.name}"


def run_evaluation_persistent(
    *,
    task_file: Path,
    run_label: str,
    ckpt: str,
    num_gpus: int,
    render_mode: str,
    config_name: str,
    output_dir: Path,
    extra_overrides: list[str],
    render_backend: str = "osmesa",
    workers_per_gpu: int = 1,
    cpu_policy: str = "legacy",
) -> None:
    """Persistent-worker engine: ``workers_per_gpu`` long-lived workers per compute GPU.

    ``num_gpus`` = total physical GPUs to use; the worker count is ``num_workers_for(num_gpus,
    render_mode)`` (``num_gpus//2`` for ``split``, ``num_gpus`` for ``same_gpu``). Each worker
    (``eval_libero_worker.py``) loads the 5B model ONCE then runs its interleaved shard, so the
    model is loaded once per worker instead of once per task (the per-task ``engine`` reloads it
    ~10k times when ``num_trials=1`` — ~96% of wall time, measured). It writes the identical
    ``gpu{g}_task{id}_results.json`` artifacts, so ``summarize_results.py`` is unchanged: each
    task's result is bit-identical to the per-task path.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    base_workers = num_workers_for(num_gpus, render_mode)
    local_workers = base_workers * max(1, int(workers_per_gpu))
    if cpu_policy not in {"legacy", "balanced"}:
        raise ValueError(f"Unknown eval CPU policy: {cpu_policy}")
    cpu_count = available_cpu_count()
    thread_env = worker_cpu_env(cpu_count, local_workers) if cpu_policy == "balanced" else {}
    atomic_json(output_dir / "runtime_resources.json", {
        "cpu_policy": cpu_policy, "available_cpus": cpu_count,
        "host_cpus": os.cpu_count(), "local_workers": local_workers,
        "gpus": num_gpus, "thread_env": thread_env,
    })
    print(f"EVAL_RESOURCES cpus={cpu_count} workers={local_workers} policy={cpu_policy} {thread_env}", flush=True)
    nnodes = int(os.environ.get("NODE_SIZE") or os.environ.get("NNODES") or 1)
    node_rank = int(os.environ.get("NODE_RANK") or 0)
    global_workers = nnodes * local_workers

    def _produced() -> set[tuple[str, int]]:
        """(suite, task_id) pairs that already have a result JSON in output_dir."""
        out = set()
        for p in output_dir.glob("*/gpu*_task*_results.json"):
            m = re.search(r"_task(\d+)_results\.json$", p.name)
            if m:
                out.add((p.parent.name, int(m.group(1))))
        return out

    def _launch(
        tf: Path, *, node_local_task_file: bool
    ) -> dict[int, int]:
        procs: list[tuple[int, subprocess.Popen]] = []
        for i in range(local_workers):
            # i % base_workers wraps the extra packed workers back onto the same compute GPUs
            cvd, egl, compute_gpu = worker_gpu_env(i % base_workers, num_gpus, render_mode)
            env = standalone_worker_env(os.environ.copy())
            env["CUDA_VISIBLE_DEVICES"] = cvd
            env["MUJOCO_EGL_DEVICE_ID"] = egl  # ignored by osmesa (CPU render)
            env["MUJOCO_GL"] = render_backend
            env["TQDM_DISABLE"] = "1"  # keep the master log to one concise line per task
            env["PYTHONUNBUFFERED"] = "1"
            if render_backend == "osmesa":
                lp = max(1, (os.cpu_count() or local_workers) // max(1, local_workers))
                env["LP_NUM_THREADS"] = str(lp)
                env["GALLIUM_DRIVER"] = "llvmpipe"
            env.update(thread_env)
            worker_index, worker_count = worker_shard_coordinates(
                local_worker_index=i,
                local_worker_count=local_workers,
                node_rank=node_rank,
                node_count=nnodes,
                node_local_task_file=node_local_task_file,
            )
            cmd = [
                sys.executable, "benchmarks/libero/eval_libero_worker.py", "--config-name", config_name,
                f"ckpt={ckpt}", f"MULTIRUN.task_file={tf}",
                f"MULTIRUN.num_workers={worker_count}", f"EVALUATION.output_dir={output_dir}",
                *extra_overrides,
                f"MULTIRUN.worker_index={worker_index}", f"gpu_id={compute_gpu}",
            ]
            print(f"Launching worker {i}: CUDA_VISIBLE_DEVICES={cvd} MUJOCO_EGL_DEVICE_ID={egl}")
            procs.append((i, subprocess.Popen(cmd, env=env)))
        return {i: proc.wait() for i, proc in procs}

    print("\nStarting evaluation (persistent-worker engine)...")
    print(f"model: {run_label}  |  config: {config_name}")
    print(f"Checkpoint: {ckpt}")
    print(
        f"Node {node_rank}/{nnodes}: {local_workers} local workers ({global_workers} global)  |  "
        f"render_mode: {render_mode}  |  render_backend(MUJOCO_GL): {render_backend}"
    )
    print(f"Output directory: {output_dir}")

    # RECOVERY LOOP: a worker can die mid-shard from a C-level abort that Python can't catch — observed as
    # SIGABRT (rc -6) when the long-horizon libero_10 render path degrades the EGL/GL context under sustained
    # load (rendering slows ~30x then the GL driver abort()s). Such a death silently drops the worker's
    # remaining shard tasks. Re-run ONLY the still-missing tasks with FRESH worker processes (fresh EGL
    # contexts that won't have accumulated the degradation) — success is now "every task has a result",
    # NOT "no worker aborted". The first pass runs the full list; recovery passes run the small leftover set.
    first_worker_index = node_rank * local_workers
    full_set = read_worker_group(
        task_file,
        first_worker_index=first_worker_index,
        worker_count=local_workers,
        num_workers=global_workers,
    )
    MAX_RECOVERY_PASSES = 2
    current_tf = task_file
    return_codes: dict[int, int] = {}
    for attempt in range(MAX_RECOVERY_PASSES + 1):
        missing_before = full_set - _produced()
        if attempt == 0:
            print(f"\n[pass 0] full eval: {len(full_set)} tasks on {local_workers} worker(s).")
        else:
            print(
                f"\n[recovery pass {attempt}/{MAX_RECOVERY_PASSES}] {len(missing_before)} task(s) dropped by a "
                f"worker abort — re-running them with FRESH workers (fresh EGL contexts)."
            )
        return_codes = _launch(
            current_tf,
            node_local_task_file=attempt > 0,
        )
        missing = full_set - _produced()
        print(
            f"[pass {attempt}] return codes {return_codes}; "
            f"{len(full_set) - len(missing)}/{len(full_set)} tasks have results, {len(missing)} missing."
        )
        if not missing or attempt == MAX_RECOVERY_PASSES:
            break
        current_tf = output_dir / f"recovery_pass_{attempt + 1}.txt"
        current_tf.write_text("".join(f"{s},{t}\n" for s, t in sorted(missing)), encoding="utf-8")

    missing = full_set - _produced()
    total_results = len(list(output_dir.glob("*/gpu*_task*_results.json")))
    print(
        f"\nPersistent eval finished: {total_results} task results, {len(missing)} of {len(full_set)} "
        f"task(s) still missing after {min(attempt, MAX_RECOVERY_PASSES)} recovery pass(es)."
    )
    summarize = Path("benchmarks/libero/summarize_results.py")
    if summarize.exists():
        subprocess.run([sys.executable, str(summarize), f"--output_dir={output_dir}"], check=False)

    if missing:
        for i in range(local_workers):
            fail_file = output_dir / f"worker{i}_failed.txt"
            if fail_file.exists():
                print(f"--- worker {i} failures ({fail_file}) ---")
                print(fail_file.read_text(encoding="utf-8"))
        raise RuntimeError(
            f"{len(missing)} task(s) have NO result after {MAX_RECOVERY_PASSES} recovery pass(es) "
            f"(last return codes {return_codes}); e.g. {sorted(missing)[:10]}."
        )
    if any(rc != 0 for rc in return_codes.values()):
        print(
            "NOTE: a worker exited non-zero (likely a C-level EGL/render abort), but ALL "
            f"{len(full_set)} tasks were recovered by the fresh-worker retry — eval is complete."
        )


@hydra.main(version_base="1.3", config_path="../../configs", config_name="sim_libero.yaml")
def main(cfg: DictConfig):
    if cfg.ckpt is None:
        raise ValueError("ckpt must not be None.")
    from vr4wam.hub import is_hub_name, resolve_checkpoint, use_hub_interfaces

    hub_iface = use_hub_interfaces(cfg, cfg.ckpt)
    if is_hub_name(cfg.ckpt):
        # A released model (hf://...) is downloaded once, here; the workers read the local file and find the
        # dataset_stats.json next to it.
        cfg.ckpt = resolve_checkpoint(cfg.ckpt)
    if cfg.EVALUATION.output_dir is None:
        raise ValueError("EVALUATION.output_dir must not be None.")

    run_label = _run_label(cfg)
    manager = cfg.MULTIRUN

    output_dir = Path(os.path.expanduser(os.path.expandvars(str(cfg.EVALUATION.output_dir))))
    output_dir.mkdir(parents=True, exist_ok=True)

    task_file_cfg = manager.get("task_file")
    if task_file_cfg:
        task_file = Path(os.path.expanduser(os.path.expandvars(str(task_file_cfg))))
    else:
        task_file = output_dir / "tasks.txt"
    task_file = create_task_file(
        task_file,
        list(manager.task_suite_names),
        exclude_categories=manager.get("exclude_categories", None),
        subsample_every=manager.get("subsample_every", None),
    )

    OmegaConf.save(config=cfg, f=str(output_dir / "manager_config.yaml"))

    if bool(manager.get("create_only", False)):
        print("create_only=True, only create the task list and exit.")
        return

    # LIBERO-Plus instruction protocol: workers skip every task whose result exists, so a run never resumes
    # into results of the other protocol (released or corrected).
    instruction_mode = libero_plus_instructions.mode_of(cfg.EVALUATION)
    checked = libero_plus_instructions.check_result_tree(output_dir, instruction_mode)
    if instruction_mode != libero_plus_instructions.DEFAULT_MODE:
        print(f"Instruction protocol: {instruction_mode} ({checked} existing result(s) of the same protocol)")

    engine = str(manager.get("engine", "persistent"))
    if engine == "persistent":
        # Render backend: OSMesa (CPU, software rasterizer) is GPU-independent and DETERMINISTIC run-to-run
        # (verified: same-state cross-process maxdiff=0), unlike EGL which is non-deterministic (the camera
        # images jitter ~3% run-to-run -> closed-loop chaos -> ~8% task-flip noise). OSMesa is the default.
        # Because OSMesa renders on the CPU there is NO GPU render contention, so the EGL compute/render GPU
        # split is pointless -> use ALL GPUs as compute (same_gpu) -> more workers, ~offsets the slower render.
        render_backend = str(cfg.EVALUATION.get("render_backend", "osmesa"))
        render_mode = "same_gpu" if render_backend == "osmesa" else str(manager.get("render_mode", "same_gpu"))
        extra_overrides = collect_worker_overrides()
        if hub_iface and not any(ov.split("=", 1)[0].lstrip("+~") == "benchmark.interface_dir" for ov in extra_overrides):
            extra_overrides.append(f"benchmark.interface_dir={hub_iface}")
        run_evaluation_persistent(
            task_file=task_file,
            run_label=run_label,
            ckpt=str(cfg.ckpt),
            num_gpus=int(manager.num_gpus),
            render_mode=render_mode,
            render_backend=render_backend,
            config_name=str(HydraConfig.get().job.config_name),
            output_dir=output_dir,
            extra_overrides=extra_overrides,
            workers_per_gpu=int(manager.get("workers_per_gpu", 1)),
            cpu_policy=str(manager.get("cpu_policy", "legacy")),
        )
    else:
        raise ValueError(f"Unknown MULTIRUN.engine: {engine!r}. The released runner is 'persistent'.")


if __name__ == "__main__":
    main()
