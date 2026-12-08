# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Joint actions relative to the joint state at the start of the action chunk."""

from __future__ import annotations

from typing import Dict, List, Sequence

import torch


class RelativeJointKeepGripperTransform:
    """Subtract the chunk-start state on the listed joint dimensions; all other dimensions stay absolute.

    Works on ``batch["action"][k]`` of shape ``[..., T, D]`` and ``batch["state"][k]`` of shape ``[..., S, D]``.
    Frame 0 of the state is the anchor, both for the dataset statistics (``[N, 1, D]``) and for a training window.
    The state itself stays absolute, so the proprio input keeps the joint configuration.
    """

    def __init__(self, relative_indices: Sequence[int], keys: Sequence[str] = ("default",)):
        self.keys: List[str] = list(keys)
        indices = [int(i) for i in relative_indices]
        if not indices or len(indices) != len(set(indices)) or any(i < 0 for i in indices):
            raise ValueError(f"relative_indices must be non-empty unique non-negative ints, got {indices}")
        self.relative_indices: List[int] = indices

    def forward(self, batch: Dict) -> Dict:
        if "action" not in batch:
            return batch
        for k in self.keys:
            action = batch["action"][k].clone()
            base = batch["state"][k][..., :1, :]
            idx = torch.as_tensor(self.relative_indices, dtype=torch.long, device=action.device)
            action[..., idx] = action[..., idx] - base[..., idx]
            batch["action"][k] = action
        return batch

    def backward(self, batch: Dict) -> Dict:
        for k in self.keys:
            action = batch["action"][k].clone()
            base = batch["state"][k][..., :1, :]
            idx = torch.as_tensor(self.relative_indices, dtype=torch.long, device=action.device)
            action[..., idx] = action[..., idx] + base[..., idx]
            batch["action"][k] = action
        return batch

    def decode(self, action: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """A de-normalized action ``[..., T, D]`` with relative joints back to absolute joint targets."""
        out = action.clone()
        base = state.to(device=out.device, dtype=out.dtype)
        while base.ndim < out.ndim:
            base = base.unsqueeze(-2)
        base = base[..., :1, :]
        idx = torch.as_tensor(self.relative_indices, dtype=torch.long, device=out.device)
        out[..., idx] = out[..., idx] + base[..., idx]
        return out
