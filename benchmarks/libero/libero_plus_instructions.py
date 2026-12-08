# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""LIBERO-Plus instruction protocols.

The released LIBERO-Plus evaluator takes ``task.language`` from the file name of the perturbed task, so every
task outside the language category (8,493 of the 10,030) hands the policy the training instruction of its base
task followed by the parameters of the perturbation, e.g. "... and place it on the plate light 1" or
"... in the basket view 0 0 100 2 4 initstate 0". Only the 1,537 "Language Instructions" tasks carry an intended
paraphrase.

``released``   keeps the evaluator's text (the default).
``corrected``  gives each task outside the language category the training instruction of its base task and
               leaves the language tasks unchanged.

The two protocols never share a result directory: the manager refuses to resume into results of the other
protocol (``check_result_tree``) and the summarizer refuses a mix. A result of the default protocol carries no
extra field; a corrected result records ``instruction_mode``, ``instruction_kind`` and the evaluator's text as
``released_task_description``.

The training instructions are in ``libero_training_instructions.json``. This module imports neither libero nor
torch at module level, so the manager, the summarizer and the tests use it without a simulator.
``python benchmarks/libero/libero_plus_instructions.py check`` maps every installed task without a rollout.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from functools import cache
from pathlib import Path

MODES = ("released", "corrected")
DEFAULT_MODE = "released"
LANGUAGE_CATEGORY = "Language Instructions"
BASE_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
TRAINING_INSTRUCTIONS_PATH = Path(__file__).with_name("libero_training_instructions.json")
# The parameter suffixes the evaluator appends, one family per category outside language (camera, robot
# initial state and sensor noise share the view/initstate form; light; background; object layout). On the
# full task list each of the 8,493 affected instructions strips to a training instruction of its own suite.
SUFFIX = re.compile(
    r"^(?P<base>.+?) (?P<suffix>view -?\d+ -?\d+ -?\d+ -?\d+ -?\d+ initstate \d+(?: noise \d+)?"
    r"|light \d+|add \d+|table \d+|tb \d+|(?:moved )?level\d+ sample\d+)$"
)
# A full LIBERO-Plus install: instructions with a parameter suffix, and language tasks.
FULL_SET_COUNTS = {"suffix_removed": 8493, "language_variant": 1537}


def mode_of(evaluation_cfg) -> str:
    """``EVALUATION.instruction_mode`` (absent = released), validated."""
    getter = getattr(evaluation_cfg, "get", None)
    raw = getter("instruction_mode", DEFAULT_MODE) if callable(getter) else DEFAULT_MODE
    mode = str(raw if raw is not None else DEFAULT_MODE).strip()
    if mode not in MODES:
        raise ValueError(f"EVALUATION.instruction_mode must be one of {MODES}, got {raw!r}.")
    return mode


@cache
def training_instructions() -> dict:
    """``{suite: (10 training instructions in task-id order)}`` for the four LIBERO suites."""
    data = json.loads(TRAINING_INSTRUCTIONS_PATH.read_text(encoding="utf-8"))
    suites = {suite: tuple(str(text) for text in data["suites"][suite]) for suite in BASE_SUITES}
    for suite, texts in suites.items():
        if len(texts) != 10 or len(set(texts)) != 10:
            raise ValueError(f"{TRAINING_INSTRUCTIONS_PATH.name}: {suite} needs 10 distinct instructions.")
    return suites


def policy_instruction(suite: str, description: str, mode: str, *, category=None) -> tuple:
    """The instruction for the policy and how it was obtained.

    Kinds: ``released`` (default mode, text unchanged), ``training`` (already a training instruction,
    as in LIBERO itself), ``suffix_removed`` (a LIBERO-Plus task outside the language category) and
    ``language_variant`` (an intended paraphrase, kept). ``category`` is the LIBERO-Plus category of the
    task when known. Anything that does not fit raises, so a corrected run never gives the policy a
    partly corrected instruction.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown instruction mode {mode!r}; choose from {MODES}.")
    if mode == DEFAULT_MODE:
        return description, "released"
    if suite not in BASE_SUITES:
        raise ValueError(f"Corrected instructions cover the four LIBERO(-Plus) suites, not {suite!r}.")
    training = training_instructions()[suite]
    if description in training:
        if category == LANGUAGE_CATEGORY:
            raise ValueError(f"{suite}: a language variant carries the training instruction {description!r}.")
        return description, "training"
    match = SUFFIX.match(description)
    if match:
        if category == LANGUAGE_CATEGORY:
            raise ValueError(f"{suite}: a language variant ends with perturbation parameters: {description!r}.")
        base = match.group("base")
        if base not in training:
            raise ValueError(f"{suite}: {description!r} strips to {base!r}, which is not a {suite} training "
                             "instruction.")
        return base, "suffix_removed"
    if category is None:
        raise ValueError(f"{suite}: {description!r} is neither a training instruction nor a suffixed variant, and "
                         "its LIBERO-Plus category is unknown (corrected mode needs task_classification.json).")
    if category != LANGUAGE_CATEGORY:
        raise ValueError(f"{suite}: {category} variant without a recognised parameter suffix: {description!r}.")
    return description, "language_variant"


def find_task_classification():
    """task_classification.json of an installed LIBERO-Plus package (None with LIBERO itself)."""
    try:
        import libero.libero
    except Exception:  # noqa: BLE001 (no LIBERO installed)
        return None
    path = os.path.join(os.path.dirname(libero.libero.__file__), "benchmark", "task_classification.json")
    return path if os.path.exists(path) else None


@cache
def _category_table(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        table = json.load(handle)
    # Same join as summarize_results.libero_plus_breakdown: the classification id is 1-based (task_id + 1).
    return {(suite, int(record["id"])): record.get("category") for suite, records in table.items()
            for record in records}


def task_category(suite: str, task_id: int, *, path=None):
    """LIBERO-Plus category of task ``task_id`` of ``suite``; None when no classification is installed."""
    path = path if path is not None else find_task_classification()
    if path is None:
        return None
    return _category_table(str(path)).get((str(suite), int(task_id) + 1))


def result_mode(result: dict) -> str:
    """Protocol of one task result JSON (no field: released)."""
    return str(result.get("instruction_mode") or DEFAULT_MODE)


def check_result_tree(output_dir, mode: str) -> int:
    """Refuse to resume into task results of the other protocol; returns how many results were checked.

    The workers skip every task whose result file exists, so a corrected run started on a released
    tree (or the reverse) would silently report the other protocol's numbers.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown instruction mode {mode!r}; choose from {MODES}.")
    checked, mismatched = 0, []
    for path in sorted(Path(output_dir).glob("*/gpu*_task*_results.json")):
        with open(path, encoding="utf-8") as handle:
            found = result_mode(json.load(handle))
        checked += 1
        if found != mode:
            mismatched.append(f"{path.parent.name}/{path.name}={found}")
    if mismatched:
        raise ValueError(f"{len(mismatched)} existing task result(s) under {output_dir} use another instruction "
                         f"protocol than {mode!r} (e.g. {mismatched[:3]}); use a fresh result directory.")
    return checked


def check_installed(suites=BASE_SUITES) -> tuple:
    """Map every installed task of ``suites`` under the corrected protocol (no rollout)."""
    from libero.libero import benchmark

    registry = benchmark.get_benchmark_dict()
    classification = find_task_classification()
    kinds, per_category, errors = Counter(), Counter(), []
    for suite in suites:
        task_suite = registry[suite]()
        for task_id in range(int(task_suite.n_tasks)):
            description = task_suite.get_task(task_id).language
            category = task_category(suite, task_id, path=classification) if classification else None
            try:
                _, kind = policy_instruction(suite, description, "corrected", category=category)
            except ValueError as exc:
                errors.append(str(exc))
                continue
            kinds[kind] += 1
            per_category[(category or "-", kind)] += 1
    return kinds, per_category, errors, classification


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="map every installed LIBERO(-Plus) task under the corrected protocol")
    check.add_argument("--expect-suffixed", type=int, default=None)
    check.add_argument("--expect-language", type=int, default=None)
    args = parser.parse_args(argv)

    kinds, per_category, errors, classification = check_installed()
    for (category, kind), count in sorted(per_category.items()):
        print(f"LIBERO_PLUS_INSTRUCTIONS category={category!r} kind={kind} tasks={count}")
    for error in errors[:20]:
        print(f"LIBERO_PLUS_INSTRUCTIONS_ERROR {error}")
    problems = len(errors)
    for kind, expected in (("suffix_removed", args.expect_suffixed), ("language_variant", args.expect_language)):
        if expected is not None and kinds[kind] != expected:
            print(f"LIBERO_PLUS_INSTRUCTIONS_COUNT_MISMATCH {kind}={kinds[kind]} expected={expected}")
            problems += 1
    summary = " ".join(f"{kind}={kinds[kind]}" for kind in ("suffix_removed", "language_variant", "training"))
    if problems:
        print(f"LIBERO_PLUS_INSTRUCTIONS_FAILED {summary} errors={len(errors)} classification={classification}")
        return 1
    print(f"LIBERO_PLUS_INSTRUCTIONS_OK {summary} classification={classification}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
