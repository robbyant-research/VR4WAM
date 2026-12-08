# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

import ast
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_PATH = REPO_ROOT / "benchmarks" / "robotwin" / "eval_robotwin_single.py"


def _load_path_functions():
    tree = ast.parse(EVAL_PATH.read_text(encoding="utf-8"))
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"_eval_config_path", "_eval_log_path"}
    ]
    assert {function.name for function in functions} == {"_eval_config_path", "_eval_log_path"}
    isolated = ast.Module(
        body=[
            ast.ImportFrom(module="pathlib", names=[ast.alias(name="Path")], level=0),
            ast.ImportFrom(module="typing", names=[ast.alias(name="Any")], level=0),
            *functions,
        ],
        type_ignores=[],
    )
    ast.fix_missing_locations(isolated)
    namespace = {}
    exec(compile(isolated, str(EVAL_PATH), "exec"), namespace)
    return namespace["_eval_config_path"], namespace["_eval_log_path"]


def test_eval_config_path_separates_clean_and_randomized_phases(tmp_path: Path) -> None:
    eval_config_path, _ = _load_path_functions()

    clean = eval_config_path(
        tmp_path,
        task_name="rotate_qrcode",
        task_config="demo_clean",
    )
    randomized = eval_config_path(
        tmp_path,
        task_name="rotate_qrcode",
        task_config="demo_randomized",
    )

    assert clean.name == "eval_config_rotate_qrcode_demo_clean.yaml"
    assert randomized.name == "eval_config_rotate_qrcode_demo_randomized.yaml"
    assert clean != randomized


def test_eval_log_path_separates_clean_and_randomized_phases(tmp_path: Path) -> None:
    _, eval_log_path = _load_path_functions()

    clean = eval_log_path(
        tmp_path,
        task_name="rotate_qrcode",
        task_config="demo_clean",
        timestamp="20260719_120000",
    )
    randomized = eval_log_path(
        tmp_path,
        task_name="rotate_qrcode",
        task_config="demo_randomized",
        timestamp="20260719_120000",
    )

    assert clean.name == "eval_rotate_qrcode_demo_clean_20260719_120000.log"
    assert randomized.name == "eval_rotate_qrcode_demo_randomized_20260719_120000.log"
    assert clean != randomized
