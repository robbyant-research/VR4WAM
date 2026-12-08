# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Chunk mode of run_robotwin_manager.py: persistent per-GPU workers run seed-range chunks.

The manager keeps all chunks of its units. ChunkScheduler (episode_chunks.py) chooses each free
worker's next chunk, and a unit is finalized (RoboTwin's _result_<phase>.txt, episodes.json and
the usual ``done`` log line) once its contiguous records hold ``episodes`` accepted seeds. Its
still-running chunks are then asked to stop at their next seed. Workers are
eval_robotwin_single.py processes in chunk-worker mode reading JSON assignments from stdin; one
is retired after ``worker_max_chunks`` chunks (bounding resource growth across tasks), and a
chunk whose worker dies resumes from its records on a fresh worker, at most
``max_chunk_failures`` times.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import episode_chunks as ec

TERMINATE_TIMEOUT_SEC = 10


class ProcessWorker:
    """One chunk-worker process; assignments are JSON lines on its stdin."""

    def __init__(self, cmd: list[str], cwd: Path):
        self.process = subprocess.Popen(cmd, cwd=str(cwd), text=True, stdin=subprocess.PIPE)

    def send(self, job: dict) -> None:
        self.process.stdin.write(json.dumps(job, sort_keys=True) + "\n")
        self.process.stdin.flush()

    def poll(self) -> int | None:
        return self.process.poll()

    def retire(self) -> None:
        try:
            self.process.stdin.close()
        except OSError:
            pass

    def kill(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=TERMINATE_TIMEOUT_SEC)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


@dataclass
class _Slot:
    gpu: int
    worker: object | None = None
    chunk: ec.Chunk | None = None
    run_id: str | None = None
    chunks_done: int = 0


def copy_records(source: str, target: Path) -> None:
    """Copy only the chunk records (``records.jsonl``) of an earlier attempt's result directory."""
    root = Path(source)
    if not root.is_dir():
        raise ValueError(f"resume source must be a result directory: {source!r}")
    for path in root.rglob(ec.RECORDS):
        dest = target / path.relative_to(root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)


def pull_resume_records(sources: list[str], run_dir: Path, *, copy: Callable[[str, Path], None], log) -> None:
    """Copy records.jsonl of earlier attempts (result directories, oldest first) and union them into run_dir."""
    with tempfile.TemporaryDirectory(prefix="robotwin_resume_") as staging:
        local = []
        for index, source in enumerate(sources):
            target = Path(staging) / str(index)
            target.mkdir()
            copy(source, target)
            local.append(target)
        stats = ec.merge_record_sources(local, run_dir)
    log(f"resume records from {sources}: {stats}")


def run_chunked(*, units: list[tuple[str, str]], step_limits: dict[str, int], run_dir: Path, origin: int,
                episodes: int, chunk_seconds: float, gpu_slots: list[int], launch_worker: Callable[[int], object],
                log: Callable[[str], None], instruction_type: str, attempt: str, worker_max_chunks: int = 8,
                max_chunk_failures: int = 2, poll_seconds: float = 2.0, refresh_seconds: float = 30.0,
                clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep,
                ) -> tuple[dict[tuple[str, str], float], str | None]:
    """Run every unit to completion; return ({(task, phase): success rate}, failure message or None)."""
    scheduler = ec.ChunkScheduler(units, run_dir=run_dir, origin=origin, episodes=episodes,
                                  chunk_seconds=chunk_seconds, step_limits=step_limits)
    rates: dict[tuple[str, str], float] = {}
    failures: Counter = Counter()
    stop_sent: set[tuple[str, str, str]] = set()
    retired: list = []
    slots = [_Slot(gpu) for gpu in gpu_slots]
    sequence = 0

    def finalize(keys, gpu: int) -> None:
        for task, phase in keys:
            merge = scheduler.complete[(task, phase)]
            chunks = sorted(scheduler.units[(task, phase)].chunks)
            rate = ec.write_unit_result(run_dir, task, phase, merge, origin=origin, episodes=episodes,
                                        instruction_type=instruction_type,
                                        timestamp=datetime.now().strftime("%Y%m%d_%H%M%S"), chunks=chunks)
            rates[(task, phase)] = rate
            log(f"done task={task} phase={phase} gpu={gpu} success_rate={rate:.4f}")
            log(f"unit task={task} phase={phase} episodes={episodes} last_seed={merge.seeds[-1]} "
                f"chunks={len(chunks)} discarded_accepted={merge.discarded}")

    def shutdown(kill: bool) -> None:
        for slot in slots:
            if slot.worker is not None:
                (slot.worker.kill if kill else slot.worker.retire)()
                retired.append(slot.worker)
                slot.worker = None
        deadline = clock() + (0 if kill else 60)
        for worker in retired:
            while worker.poll() is None and clock() < deadline:
                sleep(poll_seconds)
            if worker.poll() is None:
                worker.kill()

    try:
        finalize(scheduler.load(), -1)
        last_refresh = clock()
        while True:
            finished_gpu = None
            for slot in slots:  # reap finished or crashed chunks
                if slot.chunk is None:
                    if slot.worker is not None and slot.worker.poll() is not None:
                        slot.worker = None  # an idle worker exited (e.g. retired)
                    continue
                end = slot.chunk.directory(run_dir) / slot.run_id / ec.END
                if end.exists():
                    outcome = json.loads(end.read_text(encoding="utf-8"))
                    log(f"chunk end task={slot.chunk.task} phase={slot.chunk.phase} chunk={slot.chunk.name} "
                        f"gpu={slot.gpu} run={slot.run_id} reason={outcome.get('reason')} "
                        f"frontier={outcome.get('frontier')} accepted={outcome.get('accepted')}")
                    scheduler.mark_idle(slot.chunk)
                    if outcome.get("reason") == "error":  # the worker exits after an error
                        failures[(slot.chunk.task, slot.chunk.phase, slot.chunk.name)] += 1
                        slot.chunks_done = worker_max_chunks
                    finished_gpu, slot.chunk, slot.run_id = slot.gpu, None, None
                    slot.chunks_done += 1
                    if slot.chunks_done >= worker_max_chunks:
                        slot.worker.retire()
                        retired.append(slot.worker)
                        slot.worker = None
                elif slot.worker.poll() is not None:
                    key = (slot.chunk.task, slot.chunk.phase, slot.chunk.name)
                    failures[key] += 1
                    log(f"worker exited during chunk task={key[0]} phase={key[1]} chunk={key[2]} gpu={slot.gpu} "
                        f"return_code={slot.worker.poll()} failures={failures[key]}")
                    scheduler.mark_idle(slot.chunk)
                    finished_gpu, slot.chunk, slot.run_id, slot.worker = slot.gpu, None, None, None
            failed = [key for key, count in failures.items() if count > max_chunk_failures]
            if failed:
                task, phase, name = failed[0]
                return rates, f"chunk failed {failures[failed[0]]} times: task={task}, phase={phase}, chunk={name}"
            if finished_gpu is not None or clock() - last_refresh >= refresh_seconds:
                finalize(scheduler.refresh(), finished_gpu if finished_gpu is not None else -1)
                last_refresh = clock()
            for chunk in scheduler.stop_requests():
                key = (chunk.task, chunk.phase, chunk.name)
                if key not in stop_sent:
                    (chunk.directory(run_dir) / ec.STOP).touch()
                    stop_sent.add(key)
                    log(f"chunk stop requested task={chunk.task} phase={chunk.phase} chunk={chunk.name} (unit complete)")
            if scheduler.all_complete() and all(slot.chunk is None for slot in slots):
                return rates, None
            for slot in slots:  # dispatch
                if slot.chunk is not None:
                    continue
                chunk = scheduler.next_assignment()
                if chunk is None:
                    break
                if slot.worker is None:
                    slot.worker, slot.chunks_done = launch_worker(slot.gpu), 0
                sequence += 1
                run_id = f"{attempt}-{sequence:04d}"
                directory = chunk.directory(run_dir)
                directory.mkdir(parents=True, exist_ok=True)
                try:
                    slot.worker.send({"task": chunk.task, "phase": chunk.phase, "lo": chunk.lo, "hi": chunk.hi,
                                      "target": chunk.target, "chunk_dir": str(directory), "run_id": run_id,
                                      "origin": origin, "episodes": episodes, "attempt": attempt})
                except OSError as exc:  # the worker died before taking the chunk (e.g. at startup)
                    failures[(chunk.task, chunk.phase, chunk.name)] += 1
                    log(f"worker on gpu={slot.gpu} unavailable ({exc!r}); chunk={chunk.name} relaunches")
                    retired.append(slot.worker)
                    slot.worker = None
                    break
                scheduler.mark_running(chunk)
                slot.chunk, slot.run_id = chunk, run_id
                log(f"chunk start task={chunk.task} phase={chunk.phase} chunk={chunk.name} gpu={slot.gpu} run={run_id}")
            if (all(slot.chunk is None for slot in slots) and not scheduler.all_complete()
                    and scheduler.next_assignment() is None):
                raise RuntimeError("chunk scheduler has incomplete units but nothing to run")
            sleep(poll_seconds)
    except Exception as exc:  # noqa: BLE001 - keep the units finished so far in the summary
        return rates, f"chunk mode error: {exc!r}"
    finally:
        shutdown(kill=not scheduler.all_complete())
