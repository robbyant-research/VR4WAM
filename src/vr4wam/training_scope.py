# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Trainable-parameter scopes shared by the VR4WAM trainer and probes."""

from __future__ import annotations


VALID_TRAIN_SCOPES = {"dit", "injection_only"}


def normalize_train_scope(value) -> str:
    """Normalize and validate a configured training scope."""
    train_scope = str(value).strip().lower()
    if train_scope not in VALID_TRAIN_SCOPES:
        raise ValueError(
            f"Unsupported train_scope: {train_scope!r}. "
            f"Expected one of: {sorted(VALID_TRAIN_SCOPES)}."
        )
    return train_scope


def _apply_model_train_scope_overrides(model, train_scope: str) -> None:
    """Let additive model variants preserve stricter parameter ownership."""
    hook = getattr(model, "apply_train_scope_overrides", None)
    if hook is not None:
        hook(train_scope)


def apply_train_mode(model, train_scope: str) -> None:
    """Apply module modes and ``requires_grad`` for one training scope."""
    train_scope = normalize_train_scope(train_scope)
    model.eval()
    model.requires_grad_(False)
    injection = getattr(model, "injection", None)

    if train_scope == "injection_only":
        if injection is None:
            raise ValueError(
                "train_scope='injection_only' requires model.injection to be configured."
            )
        # Match the default training forward exactly while freezing its weights.
        # This matters if a future architecture enables dropout or another
        # ``module.training`` branch; only gradient ownership should differ.
        model.dit.train()
        proprio_encoder = getattr(model, "proprio_encoder", None)
        if proprio_encoder is not None:
            proprio_encoder.train()
        multiview = getattr(model, "multiview", None)
        if multiview is not None:
            multiview.train()
        injection.set_train_mode()
        if not any(
            parameter.requires_grad for parameter in injection.trainable_parameters()
        ):
            raise ValueError(
                "train_scope='injection_only' requires an injection with trainable parameters."
            )
        _apply_model_train_scope_overrides(model, train_scope)
        return

    # Match DiffSynth's freeze_except("dit"), while keeping additive research
    # modules trainable exactly as before this scope switch was introduced.
    model.dit.train()
    model.dit.requires_grad_(True)
    proprio_encoder = getattr(model, "proprio_encoder", None)
    if proprio_encoder is not None:
        proprio_encoder.train()
        proprio_encoder.requires_grad_(True)
    if injection is not None:
        injection.set_train_mode()
    multiview = getattr(model, "multiview", None)
    if multiview is not None:
        multiview.set_train_mode()
    _apply_model_train_scope_overrides(model, train_scope)


def train_scope_is_active(model, train_scope: str) -> bool:
    """Return whether the selected scope is currently in training mode."""
    train_scope = normalize_train_scope(train_scope)
    if train_scope == "injection_only":
        injection = getattr(model, "injection", None)
        return bool(injection is not None and injection.coupling.training)
    return bool(model.dit.training)


def trainable_parameters_for_scope(model, train_scope: str) -> list:
    """Collect optimizer parameters while preserving the baseline's original order."""
    train_scope = normalize_train_scope(train_scope)
    if train_scope == "injection_only":
        injection = getattr(model, "injection", None)
        parameters = (
            list(injection.trainable_parameters()) if injection is not None else []
        )
    else:
        parameters = list(model.dit.parameters())
        proprio_encoder = getattr(model, "proprio_encoder", None)
        if proprio_encoder is not None:
            parameters.extend(list(proprio_encoder.parameters()))
        injection = getattr(model, "injection", None)
        if injection is not None:
            parameters.extend(list(injection.trainable_parameters()))
        multiview = getattr(model, "multiview", None)
        if multiview is not None:
            parameters.extend(list(multiview.trainable_parameters()))

    if not parameters:
        raise ValueError(
            f"train_scope={train_scope!r} selected no trainable parameters. "
            "The 'injection_only' scope requires an injection with a trainable coupling."
        )
    return parameters


# DeepSpeed ZeRO flattens every optimizer parameter group into one buffer and gives each rank one slice of it. A
# slice of more than 2**31 elements turns the parameters into NaN at the first optimizer step (observed on one GPU,
# where the slice of a 6B-parameter group is the whole group). Groups of at most 2**30 elements keep every slice
# below that size on any number of GPUs; AdamW updates each element on its own, so the optimization is unchanged.
MAX_OPTIMIZER_GROUP_ELEMENTS = 2**30


def split_optimizer_groups(parameters, max_elements: int = MAX_OPTIMIZER_GROUP_ELEMENTS) -> list[dict]:
    """Split optimizer parameter groups into groups of at most ``max_elements`` elements.

    ``parameters`` is a list of parameters or of torch parameter-group dicts; each group keeps its options (for
    example its learning rate) and its parameter order.
    """
    groups = list(parameters)
    if groups and not isinstance(groups[0], dict):
        groups = [{"params": groups}]
    split = []
    for group in groups:
        options = {key: value for key, value in group.items() if key != "params"}
        chunk, size = [], 0
        for parameter in group["params"]:
            if chunk and size + parameter.numel() > max_elements:
                split.append({**options, "params": chunk})
                chunk, size = [], 0
            chunk.append(parameter)
            size += parameter.numel()
        if chunk:
            split.append({**options, "params": chunk})
    return split
