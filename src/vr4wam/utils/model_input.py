# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

import torch


def observation_input_dtype(model: torch.nn.Module) -> torch.dtype:
    """Return the observation dtype required before model-specific preprocessing."""
    if getattr(model, "requires_fp32_observation_input", False):
        return torch.float32
    return model.torch_dtype
