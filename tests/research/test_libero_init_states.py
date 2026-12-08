# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""LIBERO initial states load under PyTorch's weights-only default."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch


def _eval_runtime():
    path = Path(__file__).resolve().parents[2] / "benchmarks/libero/eval_runtime.py"
    spec = importlib.util.spec_from_file_location("libero_eval_runtime", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Suite:
    """LIBERO's loader: a bare ``torch.load`` of a pickled NumPy array."""

    def __init__(self, path: Path):
        self.path = path

    def get_task_init_states(self, task_id: int):
        return torch.load(self.path)


def _saved_states(tmp_path: Path) -> tuple[Path, np.ndarray]:
    states = np.arange(12, dtype=np.float64).reshape(3, 4)
    path = tmp_path / "task.pruned_init"
    torch.save(states, path)
    return path, states


def test_load_task_init_states_numpy_pickle_returns_the_states(tmp_path):
    """The suite's own loader fails on a NumPy pickle; the helper returns the array."""
    path, states = _saved_states(tmp_path)
    suite = _Suite(path)

    with pytest.raises(Exception, match="[Ww]eights"):
        suite.get_task_init_states(0)
    loaded = _eval_runtime().load_task_init_states(suite, 0)

    assert isinstance(loaded, np.ndarray) and np.array_equal(loaded, states)


def test_load_task_init_states_restores_torch_load(tmp_path):
    """``torch.load`` is the original function again after the call, also when the loader fails."""
    path, _ = _saved_states(tmp_path)
    original = torch.load
    runtime = _eval_runtime()

    runtime.load_task_init_states(_Suite(path), 0)
    after_success = torch.load
    with pytest.raises(FileNotFoundError):
        runtime.load_task_init_states(_Suite(tmp_path / "missing.pruned_init"), 0)

    assert after_success is original and torch.load is original
