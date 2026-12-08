# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

from types import SimpleNamespace

import torch

from vr4wam.utils.model_input import observation_input_dtype


def test_default_observation_dtype_matches_model_compute_dtype() -> None:
    model = SimpleNamespace(torch_dtype=torch.bfloat16)

    assert observation_input_dtype(model) is torch.bfloat16


def test_model_can_require_fp32_observations_before_internal_casts() -> None:
    model = SimpleNamespace(
        torch_dtype=torch.bfloat16,
        requires_fp32_observation_input=True,
    )

    assert observation_input_dtype(model) is torch.float32
