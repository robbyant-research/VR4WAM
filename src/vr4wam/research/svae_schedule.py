# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Dependency-free S-VAE training-schedule contracts for single-space interfaces."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Mapping

LR_SCHEDULE_COSINE_FLOOR_0P9 = "cosine_floor_0p9"
LR_SCHEDULE_COSINE_TO_ZERO = "cosine_to_zero"
LR_SCHEDULES = (
    LR_SCHEDULE_COSINE_FLOOR_0P9,
    LR_SCHEDULE_COSINE_TO_ZERO,
)
SCHEDULED_STAGE1_PROTOCOL = "single_space_visual_svae_stage1_scheduled_v1"
_STUDY_PATTERN = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")


@dataclass(frozen=True)
class SVAEScheduleContract:
    epochs: int
    scheduler_epochs: int
    lr_schedule: str
    explicit: bool


def validate_svae_study(study: str | None) -> str | None:
    if study is None:
        return None
    value = str(study)
    if _STUDY_PATTERN.fullmatch(value) is None:
        raise ValueError(f"Invalid S-VAE study name: {study!r}.")
    return value


def resolve_svae_schedule(
    *,
    epochs: int,
    scheduler_epochs: int | None,
    lr_schedule: str,
) -> SVAEScheduleContract:
    epochs = int(epochs)
    if epochs <= 0:
        raise ValueError("S-VAE training epochs must be positive.")
    explicit = scheduler_epochs is not None or (
        lr_schedule != LR_SCHEDULE_COSINE_FLOOR_0P9
    )
    scheduler_epochs = epochs if scheduler_epochs is None else int(scheduler_epochs)
    if scheduler_epochs < epochs:
        raise ValueError("S-VAE scheduler epochs must cover all training epochs.")
    if lr_schedule not in LR_SCHEDULES:
        raise ValueError(f"Unknown S-VAE learning-rate schedule: {lr_schedule!r}.")
    return SVAEScheduleContract(
        epochs=epochs,
        scheduler_epochs=scheduler_epochs,
        lr_schedule=lr_schedule,
        explicit=explicit,
    )


def svae_lr_scale(
    step: int,
    *,
    total_steps: int,
    warmup_steps: int,
    schedule: str = LR_SCHEDULE_COSINE_FLOOR_0P9,
) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return max((step + 1) / warmup_steps, 1e-8)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    if schedule == LR_SCHEDULE_COSINE_FLOOR_0P9:
        return 0.9 + 0.1 * cosine
    if schedule == LR_SCHEDULE_COSINE_TO_ZERO:
        return cosine
    raise ValueError(f"Unknown learning-rate schedule: {schedule!r}.")


def validate_svae_stage1_binding(
    *,
    manifest_stage1: Mapping[str, Any],
    stage1_signature: Mapping[str, Any],
) -> None:
    """Reject a manifest that names a different S-VAE training contract."""
    protocol = stage1_signature.get("protocol")
    if protocol != SCHEDULED_STAGE1_PROTOCOL:
        return

    manifest_epochs = manifest_stage1.get("epochs")
    signature_epochs = stage1_signature.get("epochs")
    if not isinstance(manifest_epochs, int) or manifest_epochs <= 0:
        raise ValueError("Single-space manifest has no valid S-VAE epoch count.")
    if signature_epochs != manifest_epochs:
        raise ValueError(
            "Single-space manifest and S-VAE training completion disagree on epochs: "
            f"manifest={manifest_epochs!r}, training={signature_epochs!r}."
        )

    manifest_study = validate_svae_study(manifest_stage1.get("study"))
    signature_study = validate_svae_study(stage1_signature.get("study"))
    if manifest_study is None or manifest_study != signature_study:
        raise ValueError(
            "Single-space manifest and scheduled S-VAE training completion disagree on "
            f"study: manifest={manifest_study!r}, training={signature_study!r}."
        )

    manifest_schedule = manifest_stage1.get("schedule")
    signature_schedule = stage1_signature.get("schedule")
    if not isinstance(manifest_schedule, dict) or not isinstance(
        signature_schedule, dict
    ):
        raise TypeError("Scheduled S-VAE training has no schedule contract.")
    scheduler_updates = signature_schedule.get("scheduler_updates")
    optimizer_updates = stage1_signature.get("optimizer_updates")
    scheduler_epochs = signature_schedule.get("scheduler_epochs")
    if (
        not isinstance(scheduler_updates, int)
        or scheduler_updates <= 0
        or not isinstance(optimizer_updates, int)
        or optimizer_updates <= 0
        or not isinstance(scheduler_epochs, int)
        or scheduler_epochs < manifest_epochs
        or scheduler_updates * manifest_epochs != optimizer_updates * scheduler_epochs
    ):
        raise ValueError("Scheduled S-VAE update counts are inconsistent.")

    public_signature_schedule = dict(signature_schedule)
    public_signature_schedule.pop("scheduler_updates", None)
    if manifest_schedule != public_signature_schedule:
        raise ValueError(
            "Single-space manifest and S-VAE training completion disagree on schedule: "
            f"manifest={manifest_schedule!r}, training={public_signature_schedule!r}."
        )
