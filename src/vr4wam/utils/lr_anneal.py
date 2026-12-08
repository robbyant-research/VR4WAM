# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Final learning-rate anneal on top of the existing scheduler (pretraining).

Pretraining runs at a constant LR after warmup and anneals linearly over its last 50k steps (450k -> 500k).
The anneal is applied after each scheduler step as an absolute rescale of every param group's base LR (``initial_lr``), as a function of the
completed optimizer steps only. It therefore needs no scheduler state of its own: a run forked from a constant-LR
full state, or resumed mid-anneal, follows the same curve, and runs without ``lr_anneal`` are untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional


@dataclass(frozen=True)
class LrAnneal:
    """Linear decay of the LR factor from 1 at ``start_step`` to ``min_ratio`` at ``end_step`` (completed steps)."""

    start_step: int
    end_step: int
    min_ratio: float = 0.01

    def __post_init__(self) -> None:
        if int(self.start_step) < 0 or int(self.end_step) <= int(self.start_step):
            raise ValueError(f"lr_anneal needs 0 <= start_step < end_step, got {self.start_step}, {self.end_step}")
        if not 0.0 < float(self.min_ratio) <= 1.0:
            raise ValueError(f"lr_anneal.min_ratio must be in (0, 1], got {self.min_ratio}")

    def factor(self, completed_steps: int) -> float:
        """LR factor for the update that follows ``completed_steps`` optimizer steps."""
        s = int(completed_steps)
        if s <= self.start_step:
            return 1.0
        progress = min((s - self.start_step) / float(self.end_step - self.start_step), 1.0)
        return 1.0 - (1.0 - float(self.min_ratio)) * progress

    def apply(self, param_groups, completed_steps: int) -> float:
        """Set every group's LR to its base LR times the factor; returns the factor.

        A no-op before ``start_step``, so the warmup and constant phases stay with the scheduler. Each group keeps
        its own base (``initial_lr``, set by the torch scheduler), so per-group LR ratios are preserved, and the
        rescale is absolute, so applying it every step never compounds."""
        f = self.factor(completed_steps)
        if int(completed_steps) <= self.start_step:
            return f
        for group in param_groups:
            if "initial_lr" not in group:
                raise RuntimeError("lr_anneal needs the scheduler's initial_lr in every param group")
            group["lr"] = float(group["initial_lr"]) * f
        return f


def from_config(cfg: Optional[Mapping[str, Any]]) -> Optional[LrAnneal]:
    """``lr_anneal: {start_step, end_step, min_ratio}`` (rendered as ``+lr_anneal.*``); None when absent."""
    if not cfg:
        return None
    if "start_step" not in cfg or "end_step" not in cfg:
        raise ValueError("lr_anneal needs start_step and end_step")
    return LrAnneal(int(cfg["start_step"]), int(cfg["end_step"]), float(cfg.get("min_ratio", 0.01)))
