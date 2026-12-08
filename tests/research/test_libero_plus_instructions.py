# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""LIBERO-Plus instruction protocols: released (the evaluator's text) and corrected.

The released evaluator builds each instruction from the file name of the perturbed task, so 8,493 of the 10,030
instructions end with the perturbation's parameters ("... place it on the plate light 1"). ``corrected`` gives
those tasks the training instruction of their base task and keeps the 1,537 language tasks. These tests pin the
mapping, the cases that must fail, and the guards of the evaluator, the manager and the summarizer.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import time
from pathlib import Path
from typing import Optional

import pytest
from omegaconf import OmegaConf

LIBERO_DIR = Path(__file__).resolve().parents[2] / "benchmarks" / "libero"


def _module(name: str):
    spec = importlib.util.spec_from_file_location(name, LIBERO_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lpi = _module("libero_plus_instructions")
libero_pro = _module("libero_pro")

SPATIAL = "pick up the black bowl between the plate and the ramekin and place it on the plate"
GOAL = "open the middle drawer of the cabinet"


def _load_functions(path: Path, names: tuple[str, ...], namespace: dict) -> dict:
    """Execute selected top-level functions of a module that needs a simulator to import."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert sorted(n.name for n in nodes) == sorted(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def test_released_mode_feeds_the_evaluator_text_unchanged():
    """The default protocol is the identity, whatever the text."""
    text = SPATIAL + " light 1"

    assert lpi.policy_instruction("libero_spatial", text, "released") == (text, "released")
    assert lpi.mode_of(OmegaConf.create({"task_id": 0})) == "released"
    assert lpi.mode_of({"instruction_mode": None}) == "released"
    with pytest.raises(ValueError, match="instruction_mode"):
        lpi.mode_of({"instruction_mode": "fixed"})


@pytest.mark.parametrize(
    "suffix",
    ["light 1", "view 0 0 100 2 4 initstate 0", "view 0 0 100 0 0 initstate 17 noise 22", "add 20", "table 5",
     "tb 6", "level3 sample2", "moved level1 sample3", "view -12 15 100 354 356 initstate 0"],
)
def test_corrected_mode_strips_every_parameter_family(suffix):
    """Camera, robot initial state, noise, light, background and layout suffixes strip to the training text."""
    assert lpi.policy_instruction("libero_spatial", f"{SPATIAL} {suffix}", "corrected",
                                  category="Camera Viewpoints") == (SPATIAL, "suffix_removed")


def test_corrected_mode_keeps_language_tasks_and_training_text():
    paraphrase = "could you put the black bowl thats next to the ramekin on the plate"
    appended = SPATIAL + " this is the first step in our meal preparation"

    assert lpi.policy_instruction("libero_spatial", paraphrase, "corrected", category=lpi.LANGUAGE_CATEGORY) == (
        paraphrase, "language_variant")
    assert lpi.policy_instruction("libero_spatial", appended, "corrected", category=lpi.LANGUAGE_CATEGORY) == (
        appended, "language_variant")
    assert lpi.policy_instruction("libero_goal", GOAL, "corrected") == (GOAL, "training")  # LIBERO itself


@pytest.mark.parametrize(
    ("suite", "text", "category", "match"),
    [
        ("libero_goal", SPATIAL + " light 1", None, "not a libero_goal training instruction"),
        ("libero_spatial", "pick up the red bowl and place it on the plate light 1", None, "not a libero_spatial"),
        ("libero_spatial", "could you put the bowl on the plate", None, "category is unknown"),
        ("libero_spatial", "could you put the bowl on the plate", "Light Conditions", "without a recognised"),
        ("libero_spatial", SPATIAL + " light 1", "Language Instructions", "ends with perturbation parameters"),
        ("libero_spatial", SPATIAL, "Language Instructions", "carries the training instruction"),
        ("libero_goal_lan", GOAL, None, "four LIBERO"),
        ("libero_90", GOAL, None, "four LIBERO"),
    ],
)
def test_corrected_mode_refuses_what_it_cannot_map(suite, text, category, match):
    """No partly corrected instruction reaches the policy: every misfit raises."""
    with pytest.raises(ValueError, match=match):
        lpi.policy_instruction(suite, text, "corrected", category=category)


def test_training_instructions_are_forty_distinct_strings():
    suites = lpi.training_instructions()

    assert list(suites) == list(lpi.BASE_SUITES)
    assert [len(texts) for texts in suites.values()] == [10, 10, 10, 10]
    assert suites["libero_spatial"][0] == SPATIAL
    assert "pick up the alphabet soup and place it in the basket" in suites["libero_object"]
    assert len({text for texts in suites.values() for text in texts}) == 40


def test_task_category_joins_on_the_one_based_classification_id(tmp_path):
    table = {"libero_spatial": [{"id": 1, "category": "Light Conditions"}, {"id": 2, "category": "Language Instructions"}]}
    path = tmp_path / "task_classification.json"
    path.write_text(json.dumps(table))

    assert lpi.task_category("libero_spatial", 0, path=path) == "Light Conditions"
    assert lpi.task_category("libero_spatial", 1, path=path) == "Language Instructions"
    assert lpi.task_category("libero_spatial", 7, path=path) is None


def _write_result(root: Path, suite: str, task: int, **extra) -> None:
    (root / suite).mkdir(parents=True, exist_ok=True)
    record = {"task_suite": suite, "task_id": task, "successes": 1, "total_episodes": 1, "duration": 1.0,
              "task_description": SPATIAL, **extra}
    (root / suite / f"gpu0_task{task}_results.json").write_text(json.dumps(record))


def test_check_result_tree_refuses_the_other_protocol(tmp_path):
    """Workers skip existing results, so the manager must never resume into results of the other protocol."""
    _write_result(tmp_path, "libero_spatial", 0)  # no field = released
    _write_result(tmp_path, "libero_spatial", 1)

    assert lpi.check_result_tree(tmp_path, "released") == 2
    with pytest.raises(ValueError, match="another instruction protocol"):
        lpi.check_result_tree(tmp_path, "corrected")
    assert lpi.check_result_tree(tmp_path / "fresh", "corrected") == 0


def test_manager_checks_the_result_tree_before_any_worker_starts():
    source = (LIBERO_DIR / "run_libero_manager.py").read_text(encoding="utf-8")

    check = source.index("libero_plus_instructions.check_result_tree(output_dir, instruction_mode)")
    assert check < source.index('engine = str(manager.get("engine", "persistent"))')


def test_vectorized_path_refuses_corrected_instructions():
    source = (LIBERO_DIR / "eval_libero_single.py").read_text(encoding="utf-8")

    assert "Corrected LIBERO-Plus instructions are applied on the serial/persistent path only" in source


def test_libero_plus_config_names_the_protocol():
    """The LIBERO-Plus config carries the key (default: the evaluator's text), so the override needs no `+`."""
    text = (LIBERO_DIR.parents[1] / "configs" / "sim_libero_plus.yaml").read_text(encoding="utf-8")

    assert OmegaConf.create(text)["EVALUATION"]["instruction_mode"] == lpi.DEFAULT_MODE == "released"


def _trial_functions(extra: dict) -> dict:
    namespace = _load_functions(LIBERO_DIR / "eval_libero_single.py", ("_get_max_steps", "_task_instruction"),
                                {"libero_pro": libero_pro, "Optional": Optional})
    return _load_functions(LIBERO_DIR / "eval_libero_single.py", ("_run_task_trials",),
                           {**namespace, "time": time, "Path": Path, "hashlib": hashlib,
                            "save_rollout_video": None, **extra})


def _run_trials(tmp_path, suite, description, mode):
    seen = []

    def run_single_episode(**kwargs):
        seen.append(kwargs["task_description"])
        return False, [], [], None

    class Writer:
        def submit(self, *args, **kwargs):
            seen.append(kwargs["task_description"])

    plus = type("PlusInstructions", (), {
        "mode_of": staticmethod(lpi.mode_of), "DEFAULT_MODE": lpi.DEFAULT_MODE,
        "policy_instruction": staticmethod(lpi.policy_instruction),
        "task_category": staticmethod(lambda suite, task_id: None),  # no LIBERO-Plus install here
    })
    namespace = _trial_functions({"libero_plus_instructions": plus, "run_single_episode": run_single_episode})
    evaluation = {"task_suite_name": suite, "num_trials": 1, "task_id": 3}
    if mode is not None:
        evaluation["instruction_mode"] = mode
    cfg = OmegaConf.create({"EVALUATION": evaluation})
    results = namespace["_run_task_trials"](
        object(), description, [None], None, None, cfg, tmp_path, tmp_path,
        action_horizon=32, input_w=224, input_h=224, model_device="cpu", video_writer=Writer(),
    )
    return seen, results


def test_run_task_trials_feeds_the_corrected_instruction_and_records_both_texts(tmp_path):
    seen, results = _run_trials(tmp_path, "libero_spatial", SPATIAL + " view 0 0 100 0 0 initstate 17", "corrected")

    assert seen == [SPATIAL, SPATIAL]  # rollout + saved video
    assert results["task_description"] == SPATIAL
    assert (results["instruction_mode"], results["instruction_kind"]) == ("corrected", "suffix_removed")
    assert results["released_task_description"] == SPATIAL + " view 0 0 100 0 0 initstate 17"


@pytest.mark.parametrize("mode", [None, "released"])
def test_run_task_trials_released_results_carry_no_extra_field(tmp_path, mode):
    text = SPATIAL + " light 1"
    seen, results = _run_trials(tmp_path, "libero_spatial", text, mode)

    assert seen == [text, text]
    assert results["task_description"] == text
    assert not any(key.startswith(("instruction_", "released_")) for key in results)


def test_run_task_trials_refuses_corrected_mode_on_libero_pro(tmp_path):
    class Env:
        language_instruction = "open the cabinet’s middle drawer"

    namespace = _trial_functions({"libero_plus_instructions": lpi, "run_single_episode": None})
    cfg = OmegaConf.create({"EVALUATION": {"task_suite_name": "libero_goal_lan", "num_trials": 1, "task_id": 0,
                                           "instruction_mode": "corrected"}})
    with pytest.raises(ValueError, match="not LIBERO-PRO"):
        namespace["_run_task_trials"](Env(), GOAL, [None], None, None, cfg, tmp_path, tmp_path, action_horizon=32,
                                      input_w=224, input_h=224, model_device="cpu", video_writer=None)


def _summarizer(monkeypatch):
    monkeypatch.syspath_prepend(str(LIBERO_DIR))
    spec = importlib.util.spec_from_file_location("summarize_results_under_test", LIBERO_DIR / "summarize_results.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_summarizer_labels_corrected_runs_and_refuses_a_mix(tmp_path, monkeypatch):
    summarize = _summarizer(monkeypatch)
    corrected = {"instruction_mode": "corrected", "instruction_kind": "suffix_removed",
                 "released_task_description": SPATIAL + " light 1"}
    _write_result(tmp_path / "ok", "libero_spatial", 0, **corrected)
    _write_result(tmp_path / "ok", "libero_spatial", 1, **corrected)

    summarize.summarize_results(str(tmp_path / "ok"))
    summary = json.loads((tmp_path / "ok" / "summary.json").read_text())
    assert summary["instruction_mode"] == "corrected"
    assert summary["task_results"]["libero_spatial_0"]["released_task_description"] == SPATIAL + " light 1"

    _write_result(tmp_path / "released", "libero_spatial", 0)
    summarize.summarize_results(str(tmp_path / "released"))
    assert "instruction_mode" not in json.loads((tmp_path / "released" / "summary.json").read_text())

    _write_result(tmp_path / "mixed", "libero_spatial", 0)
    _write_result(tmp_path / "mixed", "libero_spatial", 1, **corrected)
    with pytest.raises(ValueError, match="Mixed LIBERO-Plus instruction protocols"):
        summarize.summarize_results(str(tmp_path / "mixed"))


@pytest.mark.parametrize("mode", ["released", "corrected"])
def test_plus_breakdown_records_its_protocol(tmp_path, monkeypatch, mode):
    """libero_plus_categories.json always says which instructions the policy was given."""
    summarize = _summarizer(monkeypatch)
    table = tmp_path / "task_classification.json"
    table.write_text(json.dumps({"libero_spatial": [{"id": 1, "category": "Light Conditions", "difficulty_level": 1}]}))
    result = {"successes": 1, "total_episodes": 1, **({"instruction_mode": mode} if mode == "corrected" else {})}

    summarize.libero_plus_breakdown({"libero_spatial_0": result}, str(table), str(tmp_path))

    breakdown = json.loads((tmp_path / "libero_plus_categories.json").read_text())
    assert breakdown["instruction_mode"] == mode and breakdown["total"]["trials"] == 1


def test_plus_breakdown_refuses_a_mix(tmp_path, monkeypatch):
    summarize = _summarizer(monkeypatch)
    table = tmp_path / "task_classification.json"
    table.write_text(json.dumps({"libero_spatial": [{"id": 1, "category": "Light Conditions", "difficulty_level": 1},
                                                    {"id": 2, "category": "Light Conditions", "difficulty_level": 1}]}))
    results = {"libero_spatial_0": {"successes": 1, "total_episodes": 1, "instruction_mode": "corrected"},
               "libero_spatial_1": {"successes": 1, "total_episodes": 1}}

    with pytest.raises(ValueError, match="Mixed LIBERO-Plus instruction protocols"):
        summarize.libero_plus_breakdown(results, str(table), str(tmp_path))
