# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Static regression for persistent-worker predictive readout provenance."""

from __future__ import annotations

import ast
from pathlib import Path


def _worker_tree() -> ast.Module:
    source = (
        Path(__file__).resolve().parents[2]
        / "benchmarks/libero/eval_libero_worker.py"
    ).read_text(encoding="utf-8")
    return ast.parse(source)


def _function(tree: ast.Module, name: str) -> ast.FunctionDef:
    return next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def test_persistent_worker_records_effective_inference_interventions() -> None:
    """The Plus worker must validate, thread, and persist both effective modes."""
    tree = _worker_tree()
    run_one_task = _function(tree, "_run_one_task")
    eval_worker = _function(tree, "eval_worker_process")

    imported_names = {
        alias.name
        for node in tree.body
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    run_args = {arg.arg for arg in run_one_task.args.kwonlyargs}
    result_keys = {
        key.value
        for node in ast.walk(run_one_task)
        if isinstance(node, ast.Dict)
        for key in node.keys
        if isinstance(key, ast.Constant) and isinstance(key.value, str)
    }
    called_names = {
        node.func.id
        for node in ast.walk(eval_worker)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    threaded_keywords = {
        keyword.arg
        for node in ast.walk(eval_worker)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_run_one_task"
        for keyword in node.keywords
    }

    assert "_log_predictive_readout_mode" in imported_names
    assert "_log_predictive_readout_mode" in called_names
    assert "predictive_readout_mode" in run_args
    assert "predictive_readout_mode" in threaded_keywords
    assert "predictive_readout_mode" in result_keys
    assert "_log_fusion_condition_mode" in imported_names
    assert "_log_fusion_condition_mode" in called_names
    assert "fusion_condition_mode" in run_args
    assert "fusion_condition_mode" in threaded_keywords
    assert "fusion_condition_mode" in result_keys
