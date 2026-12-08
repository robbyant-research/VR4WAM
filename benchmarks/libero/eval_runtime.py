# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Bounded CPU/I/O helpers for LIBERO evaluation; no policy or simulator changes."""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

logger = logging.getLogger(__name__)


def available_cpu_count(
    *,
    cgroup_root: Path = Path("/sys/fs/cgroup"),
    process_cgroup: Path = Path("/proc/self/cgroup"),
) -> int:
    """Respect affinity and cgroup quotas, not just the host's logical CPU count."""
    limits = [os.cpu_count() or 1]
    if hasattr(os, "sched_getaffinity"):
        try:
            limits.append(len(os.sched_getaffinity(0)))
        except OSError:
            pass
    paths = {cgroup_root, cgroup_root / "cpu", cgroup_root / "cpu,cpuacct"}
    try:
        for entry in process_cgroup.read_text().splitlines():
            _, controllers, relative = entry.split(":", 2)
            if not controllers or "cpu" in controllers.split(","):
                roots = (
                    [cgroup_root]
                    if not controllers
                    else [cgroup_root / "cpu", cgroup_root / "cpu,cpuacct"]
                )
                for root in roots:
                    current = root / relative.lstrip("/")
                    while current.is_relative_to(root):
                        paths.add(current)
                        if current == root:
                            break
                        current = current.parent
    except (OSError, ValueError):
        pass
    for path in paths:
        try:
            quota, period = (path / "cpu.max").read_text().split()
            if quota != "max" and int(period) > 0:
                limits.append(max(1, math.floor(int(quota) / int(period))))
        except (OSError, ValueError):
            pass
        try:
            quota = int((path / "cpu.cfs_quota_us").read_text())
            period = int((path / "cpu.cfs_period_us").read_text())
            if quota > 0 and period > 0:
                limits.append(max(1, quota // period))
        except (OSError, ValueError):
            pass
    return max(1, min(limits))


def worker_cpu_env(cpu_count: int, worker_count: int) -> dict[str, str]:
    """Leave CPU capacity for physics and video encoding alongside Mesa rendering."""
    share = max(1, cpu_count // max(1, worker_count))
    return {
        "LP_NUM_THREADS": str(min(4, max(1, share - 1))),
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "VR4WAM_EVAL_CPU_THREADS": "1",
    }


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_task_init_states(task_suite, task_id: int):
    """Initial states of a task, read by the suite's own loader.

    LIBERO, LIBERO-Plus and LIBERO-PRO store the states as pickled NumPy arrays and read them with a bare
    ``torch.load``, which PyTorch 2.6 and later refuses because ``weights_only`` defaults to true. For this one
    call ``torch.load`` defaults to ``weights_only=False``. The files belong to the installed LIBERO checkout.
    """
    import torch

    original = torch.load

    def load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original(*args, **kwargs)

    torch.load = load
    try:
        return task_suite.get_task_init_states(task_id)
    finally:
        torch.load = original


class VideoWriter:
    """One encoder thread, at most one pending episode per worker."""

    def __init__(self, *, asynchronous: bool):
        self.executor = ThreadPoolExecutor(max_workers=1) if asynchronous else None
        self.pending: Future | None = None

    def submit(self, save: Callable, *args, **kwargs) -> None:
        if self.executor is None:
            save(*args, **kwargs)
            return
        if self.pending is not None:
            self.pending.result()
        self.pending = self.executor.submit(save, *args, **kwargs)

    def close(self) -> None:
        try:
            if self.pending is not None:
                self.pending.result()
        finally:
            if self.executor is not None:
                self.executor.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
