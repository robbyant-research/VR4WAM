# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Small model-aware contracts shared by all LIBERO evaluator engines."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def validate_model_dataset_stats_contract(
    model: Any,
    dataset_stats: Mapping[str, Any],
    *,
    action_key: str,
) -> None:
    """Run an optional policy-owned normalization/provenance check."""

    validate = getattr(model, "validate_dataset_stats_contract", None)
    if callable(validate):
        validate(dataset_stats, action_key=action_key)


def processor_action_key(processor: Any) -> str:
    """Return the only action field consumed by the LIBERO processor."""

    action_meta = processor.shape_meta["action"]
    if len(action_meta) != 1:
        raise ValueError(
            "LIBERO evaluation requires exactly one processor action field."
        )
    action_key = action_meta[0].get("key")
    if not isinstance(action_key, str) or not action_key:
        raise ValueError("LIBERO processor action key is invalid.")
    return action_key
