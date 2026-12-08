# Copyright (c) 2026 The FastWAM Authors.
# Modified from Fast-WAM (https://github.com/yuantianyuan01/FastWAM) for VR4WAM.
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Persistent per-GPU LIBERO eval worker — loads the model ONCE, then runs a shard of tasks.

Additive infra acceleration; it does NOT change the eval setting. The legacy harness
(``run_libero_manager.py`` ``engine=per_task``) spawns a fresh ``eval_libero_single.py`` per
task, so the 5B model is reloaded for *every* task. With ``num_trials=1`` (e.g. LIBERO-Plus)
that load is never amortized — the dominant fixed cost across ~10k tasks. This worker loads
the model once and loops over its shard of the task list, writing the SAME per-task result
JSON (``gpu{gpu_id}_task{task_id}_results.json``) as ``eval_libero_single`` by reusing
``run_single_task`` verbatim.

Why this is bit-identical to the per-task path:
  * Determinism — every task re-seeds via ``set_global_seed(cfg.seed)`` (matching what a fresh
    process does at startup), and ``infer_action`` / ``get_libero_env`` key their RNG off
    ``cfg.seed`` explicitly, so a task's result does not depend on execution order.
  * No state leakage — the model is stateless between ``infer_action`` calls: ``video_kv_cache``
    is a *local* built inside each call (``vr4wam.py``), never stored on ``self``. Running
    task-after-task on one model instance cannot pollute a later task.
Validated by the ``engine=persistent`` vs ``engine=per_task`` diff in ``run_libero_manager``.
"""

import json
import logging
import os
import sys
import time
from pathlib import Path

import hydra
import torch
from accelerate import PartialState
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from benchmarks.libero.eval_libero_single import (  # noqa: E402
    NumpyEncoder,
    _load_model_checkpoint,
    _log_fusion_condition_mode,
    _log_predictive_readout_mode,
    _mixed_precision_to_model_dtype,
    _resolve_dataset_stats_path,
    _resolve_eval_device,
    _validate_visualize_future_video_cfg,
    run_single_task,
)
from benchmarks.libero.eval_contracts import (  # noqa: E402
    processor_action_key,
    validate_model_dataset_stats_contract,
)
from benchmarks.libero.eval_runtime import load_task_init_states  # noqa: E402
from benchmarks.libero.sharding import read_shard  # noqa: E402
from vr4wam.datasets.lerobot.processors.vr4wam_processor import VR4WAMProcessor  # noqa: E402
from vr4wam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json  # noqa: E402
from vr4wam.utils.pytorch_utils import set_global_seed  # noqa: E402
from libero.libero import benchmark  # noqa: E402


def _run_one_task(
    *,
    suite_name: str,
    task_id: int,
    task_suite,
    model: torch.nn.Module,
    processor: VR4WAMProcessor,
    cfg: DictConfig,
    output_root: Path,
    gpu_id: int,
    action_horizon: int,
    input_w: int,
    input_h: int,
    model_device: str,
    predictive_readout_mode: str,
    fusion_condition_mode: str,
) -> dict:
    """Run one task and write its result JSON — mirrors ``eval_single_process``'s tail exactly."""
    if cfg.get("seed") is not None:
        # Match a fresh per-task process's RNG state at task start (cheap insurance; the result
        # is already order-independent because infer_action/env seed off cfg.seed directly).
        set_global_seed(int(cfg.seed), get_worker_init_fn=False)

    task = task_suite.get_task(task_id)
    initial_states = load_task_init_states(task_suite, task_id)
    while len(initial_states) < int(cfg.EVALUATION.num_trials):
        initial_states.extend(initial_states[: int(cfg.EVALUATION.num_trials) - len(initial_states)])

    # run_single_task reads cfg.EVALUATION.task_id / task_suite_name (for video filenames); set
    # them per task so the reused logic produces the same artifacts as the per-task path.
    cfg.EVALUATION.task_suite_name = suite_name
    cfg.EVALUATION.task_id = task_id

    video_dir = output_root / suite_name / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    predicted_video_dir = output_root / suite_name / "predicted_videos"
    if bool(cfg.EVALUATION.get("visualize_future_video", False)):
        predicted_video_dir.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    results = {
        "task_suite": suite_name,
        "task_id": task_id,
        "task_description": None,
        "successes": 0,
        "total_episodes": int(cfg.EVALUATION.num_trials),
        "gpu_id": gpu_id,
        "success_episodes": [],
        "failure_episodes": [],
        "predictive_readout_mode": predictive_readout_mode,
        "fusion_condition_mode": fusion_condition_mode,
        "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "duration": 0,
    }
    task_results = run_single_task(
        task=task,
        initial_states=initial_states,
        model=model,
        processor=processor,
        cfg=cfg,
        video_dir=video_dir,
        predicted_video_dir=predicted_video_dir,
        action_horizon=action_horizon,
        input_w=input_w,
        input_h=input_h,
        model_device=model_device,
    )
    results.update(task_results)
    results["duration"] = time.time() - start_time

    output_dir = output_root / suite_name
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"gpu{gpu_id}_task{task_id}_results.json"
    # Atomic write: completion is existence-only (the skip-glob + the manager's _produced both just check the
    # filename), so a worker killed mid-write (OOM or preemption)
    # must NOT leave a truncated JSON under the FINAL name — recovery would never re-run it, and summarize's
    # json.load would crash. Write to a .tmp then os.replace() (atomic rename); the final name only ever appears
    # complete, and a partial .tmp (which the *_results.json glob does not match) is just re-run by recovery.
    tmp_file = output_file.with_name(output_file.name + ".tmp")
    with open(tmp_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, cls=NumpyEncoder)
    os.replace(tmp_file, output_file)
    return results


@hydra.main(version_base="1.3", config_path="../../configs", config_name="sim_libero.yaml")
def eval_worker_process(cfg: DictConfig):
    logging.basicConfig(level=logging.WARNING)
    if "VR4WAM_EVAL_CPU_THREADS" in os.environ:
        torch.set_num_threads(int(os.environ["VR4WAM_EVAL_CPU_THREADS"]))
    partial_state = PartialState()
    partial_state.config = cfg
    OmegaConf.set_struct(cfg, False)  # allow per-task cfg.EVALUATION.task_id assignment

    if cfg.ckpt is None:
        raise ValueError("cfg.ckpt must not be None.")
    from vr4wam.hub import is_hub_name, resolve_checkpoint, resolve_dataset_stats, use_hub_interfaces

    use_hub_interfaces(cfg, cfg.ckpt)
    if is_hub_name(cfg.EVALUATION.get("dataset_stats_path")):
        cfg.EVALUATION.dataset_stats_path = resolve_dataset_stats(cfg.EVALUATION.dataset_stats_path, cfg.ckpt)
    if is_hub_name(cfg.ckpt):
        cfg.ckpt = resolve_checkpoint(cfg.ckpt)
    _validate_visualize_future_video_cfg(cfg)

    # The persistent worker reuses the serial (env_num==1) run_single_task path. env_num>1 is the
    # separate vectorized engine (eval_libero_vectorized.py) — refuse it loudly rather than
    # silently ignoring the setting and running serially.
    env_num = int(cfg.EVALUATION.get("env_num", 1))
    if env_num != 1:
        raise ValueError(
            f"engine=persistent supports only EVALUATION.env_num=1 (got {env_num}); it uses the "
            "serial run_single_task path. env_num>1 (vectorized) is a separate engine."
        )

    worker_index = int(cfg.MULTIRUN.worker_index)
    num_workers = int(cfg.MULTIRUN.num_workers)
    gpu_id = int(cfg.gpu_id)

    task_file_cfg = cfg.MULTIRUN.get("task_file")
    if not task_file_cfg:
        raise ValueError("MULTIRUN.task_file must be set for the persistent worker.")
    task_file = Path(os.path.expanduser(os.path.expandvars(str(task_file_cfg))))
    shard = read_shard(task_file, worker_index, num_workers)

    output_root = Path(os.path.expanduser(os.path.expandvars(str(cfg.EVALUATION.output_dir))))
    print(
        f"[worker {worker_index}/{num_workers} gpu{gpu_id}] shard={len(shard)} tasks; "
        f"output={output_root}",
        flush=True,
    )

    # ---- load model + processor ONCE (the whole point) ----
    model_device = _resolve_eval_device(cfg)
    model_dtype = _mixed_precision_to_model_dtype(cfg.get("mixed_precision", "bf16"))
    model = instantiate(cfg.model, model_dtype=model_dtype, device=model_device)
    # The multi-view encoder is used AT INFERENCE (unlike REPA, which is dropped) —
    # attach before load so the per-view path + any view embedding exist. No-op unless configured.
    from vr4wam.research.multiview import maybe_attach_multiview
    maybe_attach_multiview(model, cfg)
    _load_model_checkpoint(model, str(cfg.ckpt))
    model = model.to(model_device).eval()
    predictive_readout_mode = _log_predictive_readout_mode(model, cfg)
    fusion_condition_mode = _log_fusion_condition_mode(model, cfg)

    dataset_stats_path = _resolve_dataset_stats_path(cfg)
    dataset_stats = load_dataset_stats_from_json(str(dataset_stats_path))
    processor: VR4WAMProcessor = instantiate(cfg.data.train.processor).eval()
    validate_model_dataset_stats_contract(
        model,
        dataset_stats,
        action_key=processor_action_key(processor),
    )
    processor.set_normalizer_from_stats(dataset_stats)

    action_horizon_cfg = cfg.EVALUATION.get("action_horizon", None)
    if action_horizon_cfg is None:
        action_horizon = int(cfg.data.train.num_frames) - 1
    else:
        action_horizon = int(action_horizon_cfg)
    if action_horizon <= 0:
        raise ValueError(f"action_horizon must be positive, got {action_horizon}")

    video_size = cfg.data.train.get("video_size", [224, 224])
    if len(video_size) != 2:
        raise ValueError(f"data.train.video_size must be [H, W], got {video_size}")
    input_h, input_w = int(video_size[0]), int(video_size[1])

    benchmark_dict = benchmark.get_benchmark_dict()
    suite_cache: dict = {}  # constructing a benchmark suite is non-trivial — cache per suite

    n_done = 0
    n_fail = 0
    failed: list[tuple[str, int, str]] = []
    for suite_name, task_id in shard:
        # Resume support + no double-count: skip if ANY gpu*_task{id} result exists (matches the
        # legacy harness's completion glob), so a re-launch under a different GPU mapping is safe.
        if list((output_root / suite_name).glob(f"gpu*_task{task_id}_results.json")):
            n_done += 1
            continue
        try:
            if suite_name not in suite_cache:
                suite_cache[suite_name] = benchmark_dict[suite_name]()
            results = _run_one_task(
                suite_name=suite_name,
                task_id=task_id,
                task_suite=suite_cache[suite_name],
                model=model,
                processor=processor,
                cfg=cfg,
                output_root=output_root,
                gpu_id=gpu_id,
                action_horizon=action_horizon,
                input_w=input_w,
                input_h=input_h,
                model_device=model_device,
                predictive_readout_mode=predictive_readout_mode,
                fusion_condition_mode=fusion_condition_mode,
            )
            n_done += 1
            print(
                f"[worker {worker_index} gpu{gpu_id}] {suite_name}/{task_id} "
                f"{results['successes']}/{cfg.EVALUATION.num_trials} "
                f"({n_done}/{len(shard)}) {results['duration']:.1f}s",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 — record + continue, don't abort the whole shard
            n_fail += 1
            failed.append((suite_name, task_id, repr(exc)))
            logging.exception("worker %d task %s/%s FAILED", worker_index, suite_name, task_id)
            print(
                f"[worker {worker_index} gpu{gpu_id}] {suite_name}/{task_id} FAILED: {exc!r}",
                flush=True,
            )

    print(
        f"[worker {worker_index} gpu{gpu_id}] WORKER_DONE done={n_done} fail={n_fail} "
        f"shard={len(shard)}",
        flush=True,
    )
    if failed:
        fail_file = output_root / f"worker{worker_index}_failed.txt"
        with open(fail_file, "w", encoding="utf-8") as f:
            for suite_name, task_id, err in failed:
                f.write(f"{suite_name},{task_id},{err}\n")
        sys.exit(3)  # non-zero so the manager surfaces the failures


if __name__ == "__main__":
    eval_worker_process()
