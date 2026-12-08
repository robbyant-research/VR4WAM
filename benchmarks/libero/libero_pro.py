# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""LIBERO-PRO suite contract for the shared LIBERO runner (``BENCH=pro``).

LIBERO-PRO (arXiv 2510.03827; github.com/Zxy-MLlab/LIBERO-PRO, pinned at commit
eafdb809426b13153aa1e4c42d6601844217dfec) registers ``<base>_<perturbation>`` suites for the four
LIBERO base suites. Their bddl and init files come from the HF dataset zhouxueyang/LIBERO-Pro
(pinned at revision c86fc3b8293185a6f373677018ff3e37f8391602), which ships object, swap, lan and
task but no env suites. Every perturbed suite keeps its base suite's 10 task names and bddl file
names; the perturbation is written into the bddl body. Two consequences for our worker:

* Max steps follow the base suite of our own protocol (400/400/400/700), not the fork README's
  220/280/300/520.
* ``task.language`` is derived from the file name, so for ``lan`` (paraphrase) and ``task`` (new goal
  and instruction) it is still the original instruction. Those two suites must read the bddl
  ``(:language ...)`` text (``env.language_instruction``), as the maintainers advise (LIBERO-PRO issue
  #14; also #27 and the open PR #34). ``object`` and ``swap`` keep the bddl language of the original
  suite, which for spatial/object/goal differs from the file-name text that vanilla LIBERO evals and
  training use, so they keep ``task.language`` and only the scene changes.

No libero or torch import at module level: the runner, the summarizer and the tests use this
module on hosts without LIBERO. ``python libero_pro.py check-assets <suite>...`` runs on the eval pod.
"""

from __future__ import annotations

import os
import sys

BASE_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
PERTURBATIONS = ("object", "swap", "lan", "task", "env")
# env is registered by the fork but its bddl/init files were never released (LIBERO-PRO issue #9,
# "simulation stability"), so the default is the four released perturbations; env stays selectable.
DEFAULT_PERTURBATIONS = ("object", "swap", "lan", "task")
LABELS = {
    "object": "Object",
    "swap": "Position",
    "lan": "Semantic",
    "task": "Task",
    "env": "Environment",
}
BDDL_INSTRUCTION_PERTURBATIONS = frozenset({"lan", "task"})
TASKS_PER_SUITE = 10
TRIALS_PER_TASK = 50


def suite_names(perturbations=DEFAULT_PERTURBATIONS) -> list[str]:
    """PRO suites in canonical order: perturbation-major, then the four base suites."""
    chosen = set(perturbations)
    return [f"{base}_{p}" for p in PERTURBATIONS if p in chosen for base in BASE_SUITES]


ALL_SUITES = tuple(suite_names(PERTURBATIONS))


def split_suite(task_suite_name: str):
    """``(base, perturbation)`` for a LIBERO-PRO suite name, ``None`` for any other suite."""
    for base in BASE_SUITES:
        prefix = base + "_"
        if str(task_suite_name).startswith(prefix):
            perturbation = str(task_suite_name)[len(prefix):]
            if perturbation in PERTURBATIONS:
                return base, perturbation
    return None


def base_suite(task_suite_name: str):
    parts = split_suite(task_suite_name)
    return None if parts is None else parts[0]


def instruction_source(task_suite_name: str):
    """``"bddl"`` for lan/task, ``"task_name"`` for the other PRO suites, ``None`` outside PRO."""
    parts = split_suite(task_suite_name)
    if parts is None:
        return None
    return "bddl" if parts[1] in BDDL_INSTRUCTION_PERTURBATIONS else "task_name"


def parse_perturbations(spec) -> tuple[str, ...]:
    """Comma-separated perturbations -> canonical tuple; an empty spec selects the four released ones."""
    if spec is None or not str(spec).strip():
        return DEFAULT_PERTURBATIONS
    tokens = [token.strip() for token in str(spec).split(",") if token.strip()]
    unknown = [token for token in tokens if token not in PERTURBATIONS]
    if unknown or not tokens:
        raise ValueError(f"Unknown LIBERO-PRO perturbation(s) {unknown}; choose from {PERTURBATIONS}.")
    return tuple(p for p in PERTURBATIONS if p in tokens)


def check_assets(suites) -> list[str]:
    """Problems with the installed bddl/init files of ``suites`` (empty list = all present)."""
    from libero.libero import benchmark, get_libero_path

    bddl_root = get_libero_path("bddl_files")
    init_root = get_libero_path("init_states")
    registry = benchmark.get_benchmark_dict()
    problems = []
    for suite in suites:
        if split_suite(suite) is None or suite not in registry:
            problems.append(f"{suite}: not a registered LIBERO-PRO suite")
            continue
        task_suite = registry[suite]()
        if int(task_suite.n_tasks) != TASKS_PER_SUITE:
            problems.append(f"{suite}: {task_suite.n_tasks} tasks, expected {TASKS_PER_SUITE}")
        for index in range(int(task_suite.n_tasks)):
            task = task_suite.get_task(index)
            for root, name in ((bddl_root, task.bddl_file), (init_root, task.init_states_file)):
                path = os.path.join(root, task.problem_folder, name)
                if not os.path.isfile(path):
                    problems.append(f"{suite}: missing {path}")
    return problems


def main(argv) -> int:
    if len(argv) >= 2 and argv[1] == "check-assets":
        problems = check_assets(argv[2:])
        for problem in problems:
            print(f"LIBERO_PRO_ASSET_MISSING {problem}")
        if problems or len(argv) < 3:
            print(f"LIBERO_PRO_ASSETS_INCOMPLETE suites={len(argv) - 2} problems={len(problems)}")
            return 1
        print(f"LIBERO_PRO_ASSETS_OK suites={len(argv) - 2}")
        return 0
    print("usage: libero_pro.py check-assets <suite>...", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
