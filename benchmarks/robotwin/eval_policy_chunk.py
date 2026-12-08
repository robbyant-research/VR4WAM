#!/usr/bin/env python3
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Persistent RoboTwin chunk worker: RoboTwin's own episode loop over assigned seed ranges.

eval_robotwin_single.py (``EVALUATION.chunk_worker=true``) starts this inside the RoboTwin root
with the same ``--config/--overrides`` as script/eval_policy.py, minus the task keys. The worker
loads the policy once and then reads one JSON chunk assignment per stdin line (written by
run_robotwin_manager.py). For each chunk it calls RoboTwin's unmodified ``main()`` and
``eval_policy()`` loop with only these changes:

* the loop starts at the chunk's resume seed (after its last record) instead of the origin, and
  ends at the range end, at the tail target or when the manager creates the chunk's stop file;
* one record per candidate seed is appended to the chunk's records.jsonl (episode_chunks.py);
* the instruction list keeps the protocol's episode count: the loop passes its own count to
  generate_episode_descriptions, and a shorter list changes the np.random draw that picks the
  instruction (and every later draw of the episode);
* main()'s per-run result file is renamed _result_chunk_<phase>.txt so it is never read as a unit.

After each chunk the worker writes <chunk>/<run_id>/end.json for the manager.

cuRobo plans every end-effector action (and the expert's moves) with MotionGenPlanConfig(max_attempts=10)
and its default 10 s wall-clock budget; a plan that fails leaves the arm still for that action. Each
record therefore carries the planner calls of its expert check and policy episode, counting failures
that stopped on the wall clock before using all attempts (``budget_stops``). VR4WAM_CUROBO_PLAN_TIMEOUT
sets that budget (seconds, or ``inf`` for attempts only); unset keeps cuRobo's default. The planners live as
long as one chunk's task env, so their random seeds carry over between episodes; VR4WAM_CUROBO_RESEED=episode
resets them at every episode setup, which makes an episode's planning independent of the chunk layout.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import episode_chunks as ec

UNBOUNDED_COUNT = 10**9  # loop count of a seed-bounded chunk: only the range end stops it
TASK_KEYS = {"task_name", "task_config", "eval_output_dir"}
PLANNER_TIMEOUT_ENV = "VR4WAM_CUROBO_PLAN_TIMEOUT"
PLANNER_RESEED_ENV = "VR4WAM_CUROBO_RESEED"


def planner_timeout(value: str | None) -> float | None:
    """None keeps cuRobo's default budget; ``inf`` plans until max_attempts; else seconds."""
    if value is None or value.strip() in ("", "default"):
        return None
    timeout = float(value)
    if not timeout > 0:
        raise ValueError(f"{PLANNER_TIMEOUT_ENV} must be positive or inf, got {value!r}")
    return timeout


class PlannerStats:
    """Cumulative counts over this worker's cuRobo plan_single calls; records keep per-phase deltas."""

    KEYS = ("calls", "fails", "budget_stops", "attempts", "seconds")

    def __init__(self):
        self.totals = dict.fromkeys(self.KEYS, 0)
        self.max_seconds = 0.0

    def add(self, result, plan_config) -> None:
        seconds = float(getattr(result, "total_time", 0.0) or 0.0)
        attempts = int(getattr(result, "attempts", 1) or 1)
        self.totals["calls"] += 1
        self.totals["attempts"] += attempts
        self.totals["seconds"] += seconds
        self.max_seconds = max(self.max_seconds, seconds)
        if not bool(result.success.reshape(-1)[0].item()):
            self.totals["fails"] += 1
            # A failure before the last attempt stopped on the wall clock (or on an invalid query).
            if attempts < plan_config.max_attempts and seconds > plan_config.timeout:
                self.totals["budget_stops"] += 1

    def mark(self) -> dict:
        self.max_seconds = 0.0
        return dict(self.totals)

    def since(self, mark: dict) -> dict:
        delta = {key: self.totals[key] - mark[key] for key in self.KEYS}
        delta["seconds"] = round(delta["seconds"], 3)
        delta["max_seconds"] = round(self.max_seconds, 3)
        return delta


def reseed_planners(env) -> int:
    """Reset the cuRobo seed generators of both arms' planners (MotionGen.reset_seed)."""
    count = 0
    for arm in ("left_planner", "right_planner"):
        planner = getattr(getattr(env, "robot", None), arm, None)
        for name in ("motion_gen", "motion_gen_batch"):
            generator = getattr(planner, name, None)
            if generator is not None:
                generator.reset_seed()
                count += 1
    if count == 0:  # e.g. planners in separate processes: a requested reseed must not silently do nothing
        raise RuntimeError("no in-process cuRobo planner to reseed")
    return count


def install_planner_hooks(stats: PlannerStats, timeout: float | None, planner_module=None, motion_gen_module=None):
    """Count every MotionGen.plan_single call and optionally replace RoboTwin's plan budget."""
    if planner_module is None or motion_gen_module is None:
        import envs.robot.planner as planner_module
        from curobo.wrap.reacher import motion_gen as motion_gen_module
    original = motion_gen_module.MotionGen.plan_single

    def plan_single(self, start_state, goal_pose, plan_config=None, link_poses=None):
        plan_config = motion_gen_module.MotionGenPlanConfig() if plan_config is None else plan_config
        result = original(self, start_state, goal_pose, plan_config, link_poses=link_poses)
        stats.add(result, plan_config)
        return result

    motion_gen_module.MotionGen.plan_single = plan_single
    if timeout is not None:
        config = planner_module.MotionGenPlanConfig  # CuroboPlanner looks this name up at every plan

        def budgeted(*args, **kwargs):
            kwargs.setdefault("timeout", timeout)
            return config(*args, **kwargs)

        planner_module.MotionGenPlanConfig = budgeted
    return stats


class ChunkEnd(BaseException):
    """Leaves RoboTwin's loop at a range end or stop request (its handlers catch only Exception)."""

    def __init__(self, reason: str, seed: int):
        super().__init__(reason)
        self.reason, self.seed = reason, seed


class Recorder:
    """Wraps one task env so every candidate seed of the loop leaves exactly one record."""

    def __init__(self, path: Path, *, run_id: str, attempt: str, hi: int | None, stop_path: Path,
                 clock=time.time, planner: PlannerStats | None = None, planner_budget: str = "default",
                 reseed: bool = False):
        self.path, self.hi, self.stop_path, self.clock = Path(path), hi, Path(stop_path), clock
        self.base = {"run": run_id, "attempt": attempt}
        if planner is not None:
            self.base["planner_budget"] = planner_budget
        if reseed:
            self.base["planner_reseed"] = "episode"
        self.reseed = reseed
        self.file = self.path.open("a", encoding="utf-8")
        self.seed: int | None = None
        self.calls, self.error, self.written = 0, None, False
        self.successes = 0
        self.accepted = 0
        self.planner, self.planner_mark, self.expert_planner = planner, None, None

    def attach(self, env) -> None:
        setup, close = env.setup_demo, env.close_env
        self.successes = 0  # eval_policy() resets env.suc at the start of every loop

        def setup_demo(*args, **kwargs):
            seed = int(kwargs["seed"])
            if seed != self.seed:
                self._finalize()
                self.seed, self.calls, self.error, self.written = seed, 0, None, False
                self.expert_planner = None
            if self.hi is not None and seed >= self.hi:
                raise ChunkEnd("range_end", seed)
            if self.stop_path.exists():
                raise ChunkEnd("stopped", seed)
            self.calls += 1
            if self.planner is not None:
                self.planner_mark = self.planner.mark()
            try:
                result = setup(*args, **kwargs)
            except Exception as exc:
                self.error = (self.calls, type(exc).__name__)
                raise
            if self.reseed:
                reseed_planners(env)
            return result

        def close_env(*args, **kwargs):
            # The loop closes a policy episode with clear_cache=...; expert checks close without it.
            planner = None if self.planner is None or self.planner_mark is None else self.planner.since(self.planner_mark)
            if "clear_cache" in kwargs and self.seed is not None and not self.written:
                success = env.suc - self.successes
                if success not in (0, 1):
                    raise RuntimeError(f"success counter moved by {success} in one episode")
                record = {"seed": self.seed, "accepted": True, "success": bool(success),
                          "steps": int(env.take_action_cnt), "video": int(env.test_num)}
                if planner is not None:
                    record.update(planner=planner, expert_planner=self.expert_planner)
                self._write(record)
                self.successes, self.written = env.suc, True
                self.accepted += 1
            elif "clear_cache" not in kwargs and planner is not None and self.calls == 1:
                self.expert_planner = planner
            return close(*args, **kwargs)

        env.setup_demo, env.close_env = setup_demo, close_env

    def _finalize(self) -> None:
        if self.seed is None or self.written:
            return
        if self.error is None:
            reason = "expert_rejected"
        else:
            reason = f"{'expert' if self.error[0] == 1 else 'policy'}_setup_error:{self.error[1]}"
        record = {"seed": self.seed, "accepted": False, "reason": reason}
        if self.planner is not None:
            record["expert_planner"] = self.expert_planner
        self._write(record)
        self.written = True

    def _write(self, record: dict) -> None:
        record = {**record, **self.base, "time": round(self.clock(), 1)}
        self.file.write(json.dumps(record, sort_keys=True) + "\n")
        self.file.flush()

    def close(self) -> None:
        self.file.close()


def load_robotwin_eval(robotwin_root: Path):
    """script/eval_policy.py as a module (its imports resolve relative to the RoboTwin root)."""
    spec = importlib.util.spec_from_file_location("robotwin_eval_policy", Path(robotwin_root) / "script/eval_policy.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Worker:
    def __init__(self, module, base_args: dict, planner: PlannerStats | None = None, planner_budget: str = "default",
                 reseed: bool = False):
        bound = sorted(key for key in TASK_KEYS if base_args.get(key) is not None)
        if bound:  # deploy_policy.yml declares them as null; each chunk sets them
            raise ValueError(f"chunk worker base arguments must not set {bound}")
        self.module, self.base = module, dict(base_args)
        self.planner, self.planner_budget, self.reseed = planner, planner_budget, reseed
        self.current = None
        self.recorder: Recorder | None = None
        self.end_reason: str | None = None
        self.model, self.model_key = None, None
        self._install()

    def _install(self) -> None:
        module, worker = self.module, self
        loop, describe = module.eval_policy, module.generate_episode_descriptions
        suffix, decorator = module._result_suffix_from_task_config, module.eval_function_decorator

        def eval_policy(task_name, TASK_ENV, args, model, st_seed, test_num=100, **kwargs):
            job = worker.current
            if st_seed != job.origin or test_num != job.episodes:
                raise RuntimeError(f"chunk protocol mismatch: loop origin/count {st_seed}/{test_num}, "
                                   f"assignment {job.origin}/{job.episodes}")
            worker.recorder.attach(TASK_ENV)
            count = UNBOUNDED_COUNT if job.target_left is None else job.target_left
            try:
                result = loop(task_name, TASK_ENV, args, model, job.start, test_num=count, **kwargs)
                worker.end_reason = "target"
            except ChunkEnd as end:
                worker.end_reason = end.reason
                result = (end.seed, TASK_ENV.suc)
            return result

        def descriptions(task_name, episodes, _count):
            return describe(task_name, episodes, worker.current.episodes)

        def get_model_decorator(policy_name, model_name):
            function = decorator(policy_name, model_name)
            if model_name != "get_model":
                return function

            def get_model(usr_args):
                key = json.dumps({k: v for k, v in usr_args.items() if k not in TASK_KEYS}, sort_keys=True, default=str)
                if worker.model is None:
                    worker.model, worker.model_key = function(usr_args), key
                elif key != worker.model_key:
                    raise RuntimeError("policy arguments changed inside one chunk worker")
                return worker.model

            return get_model

        module.eval_policy = eval_policy
        module.generate_episode_descriptions = descriptions
        module._result_suffix_from_task_config = lambda task_config: "chunk_" + suffix(task_config)
        module.eval_function_decorator = get_model_decorator

    def run(self, job: dict) -> dict:
        chunk = ec.Chunk(job["task"], job["phase"], int(job["lo"]), hi=job.get("hi"), target=job.get("target"))
        chunk_dir = Path(job["chunk_dir"])
        if chunk_dir.name != chunk.name:
            raise ValueError(f"chunk directory {chunk_dir} does not match chunk {chunk.name}")
        records_path = chunk_dir / ec.RECORDS
        frontier, accepted = ec.chunk_progress(chunk, ec.read_records(records_path))
        run_dir = chunk_dir / job["run_id"]
        run_dir.mkdir(parents=True, exist_ok=True)
        end = {"run_id": job["run_id"], "chunk": chunk.name, "start": frontier, "accepted_before": accepted}
        try:
            if ec.chunk_complete(chunk, frontier, accepted):
                end["reason"] = "already_complete"
            else:
                self._run(job, chunk, chunk_dir, run_dir, frontier, accepted)
                end["reason"] = self.end_reason
        except BaseException as exc:
            end.update(reason="error", error=repr(exc))
            raise
        finally:
            try:
                end["frontier"], end["accepted"] = ec.chunk_progress(chunk, ec.read_records(records_path))
            except ValueError as exc:  # never mask the chunk's own error
                end["records_error"] = repr(exc)
            temporary = run_dir / (ec.END + ".tmp")
            temporary.write_text(json.dumps(end, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(temporary, run_dir / ec.END)
        return end

    def _run(self, job, chunk, chunk_dir, run_dir, frontier, accepted) -> None:
        target_left = None if chunk.target is None else chunk.target - accepted
        self.current = SimpleNamespace(origin=int(job["origin"]), episodes=int(job["episodes"]), start=frontier,
                                       target_left=target_left)
        self.recorder = Recorder(chunk_dir / ec.RECORDS, run_id=job["run_id"], attempt=str(job.get("attempt", "")),
                                 hi=chunk.hi, stop_path=chunk_dir / ec.STOP, planner=self.planner,
                                 planner_budget=self.planner_budget, reseed=self.reseed)
        self.end_reason = None
        usr_args = dict(self.base, task_name=chunk.task, task_config=ec.PHASE_CONFIG[chunk.phase],
                        eval_output_dir=str(run_dir))
        try:
            self.module.main(usr_args)
        finally:
            self.recorder.close()
            self.recorder, self.current = None, None


def serve(worker: Worker, stream) -> None:
    for line in stream:
        if not line.strip():
            continue
        job = json.loads(line)
        print(f"CHUNK_START {json.dumps(job, sort_keys=True)}", flush=True)
        end = worker.run(job)
        print(f"CHUNK_END {json.dumps(end, sort_keys=True)}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--serve", action="store_true", required=True,
                        help="read chunk assignments (JSON lines) from stdin until it closes")
    _, rest = parser.parse_known_args(argv)
    root = Path.cwd()
    sys.path.insert(0, str(root / "script"))
    # RoboTwin's own render check, as in the __main__ block of script/eval_policy.py.
    from test_render import Sapien_TEST

    Sapien_TEST()
    module = load_robotwin_eval(root)
    raw_budget = os.environ.get(PLANNER_TIMEOUT_ENV)
    timeout = planner_timeout(raw_budget)
    try:
        planner = install_planner_hooks(PlannerStats(), timeout)
    except ImportError:
        if timeout is not None:  # a requested budget must not be silently ignored
            raise
        planner = None
    budget = "default" if timeout is None else str(raw_budget).strip()
    reseed = os.environ.get(PLANNER_RESEED_ENV, "").strip()
    if reseed not in ("", "episode"):
        raise ValueError(f"{PLANNER_RESEED_ENV} must be unset or 'episode', got {reseed!r}")
    print(f"CHUNK_WORKER_PLANNER_BUDGET {budget} reseed={reseed or 'off'}", flush=True)
    sys.argv = [sys.argv[0], *rest]
    serve(Worker(module, module.parse_args_and_config(), planner=planner, planner_budget=budget,
                 reseed=reseed == "episode"), sys.stdin)


if __name__ == "__main__":
    main()
