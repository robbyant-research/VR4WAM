# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Unit tests for the trainer's opt-in parameter-scope switch."""

from __future__ import annotations

import torch.nn as nn

from vr4wam.training_scope import (
    apply_train_mode,
    train_scope_is_active,
    trainable_parameters_for_scope,
)


class _TrainableExtension(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 4)

    def trainable_parameters(self):
        yield from self.parameters()

    def set_train_mode(self) -> None:
        self.train()
        self.requires_grad_(True)


class _Injection(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.coupling = _TrainableExtension()
        self.teacher = nn.Linear(4, 4)

    def trainable_parameters(self):
        yield from self.coupling.parameters()

    def set_train_mode(self) -> None:
        self.coupling.train()
        self.coupling.requires_grad_(True)
        self.teacher.eval()
        self.teacher.requires_grad_(False)


class _Model(nn.Module):
    def __init__(self, *, with_injection: bool = True) -> None:
        super().__init__()
        self.dit = nn.Linear(4, 4)
        self.proprio_encoder = nn.Linear(4, 4)
        self.frozen_backbone = nn.Linear(4, 4)
        self.multiview = _TrainableExtension()
        self.injection = _Injection() if with_injection else None


def _all_require_grad(module: nn.Module, expected: bool) -> None:
    assert all(parameter.requires_grad is expected for parameter in module.parameters())


def test_apply_train_mode_dit_preserves_historical_trainable_modules() -> None:
    """The default scope keeps the pre-existing DiT plus extension behavior."""
    model = _Model()

    apply_train_mode(model, "dit")

    assert model.training is False
    assert model.dit.training is True
    assert model.proprio_encoder.training is True
    assert model.injection.coupling.training is True
    assert model.multiview.training is True
    _all_require_grad(model.dit, True)
    _all_require_grad(model.proprio_encoder, True)
    _all_require_grad(model.injection.coupling, True)
    _all_require_grad(model.multiview, True)
    _all_require_grad(model.frozen_backbone, False)
    _all_require_grad(model.injection.teacher, False)
    assert train_scope_is_active(model, "dit") is True


def test_apply_train_mode_injection_only_refreezes_dit_and_extensions() -> None:
    """The probe scope leaves only the injection coupling trainable."""
    model = _Model()
    apply_train_mode(model, "dit")

    apply_train_mode(model, "injection_only")

    assert model.training is False
    assert model.dit.training is True
    assert model.proprio_encoder.training is True
    assert model.multiview.training is True
    assert model.injection.coupling.training is True
    _all_require_grad(model.dit, False)
    _all_require_grad(model.proprio_encoder, False)
    _all_require_grad(model.frozen_backbone, False)
    _all_require_grad(model.multiview, False)
    _all_require_grad(model.injection.teacher, False)
    _all_require_grad(model.injection.coupling, True)
    assert train_scope_is_active(model, "injection_only") is True


def test_apply_train_mode_injection_only_restores_after_eval() -> None:
    """Calling the shared restore helper reopens the coupling after model.eval()."""
    model = _Model()
    apply_train_mode(model, "injection_only")
    model.eval()
    assert train_scope_is_active(model, "injection_only") is False

    apply_train_mode(model, "injection_only")

    assert model.injection.coupling.training is True
    assert model.dit.training is True
    _all_require_grad(model.injection.coupling, True)
    _all_require_grad(model.dit, False)


def test_apply_train_mode_injection_only_requires_injection() -> None:
    """A baseline model fails clearly instead of silently creating an empty optimizer."""
    model = _Model(with_injection=False)

    try:
        apply_train_mode(model, "injection_only")
    except ValueError as exc:
        assert "requires model.injection" in str(exc)
    else:
        raise AssertionError(
            "Expected injection_only to reject a model without injection"
        )


def test_trainable_parameters_for_scope_preserves_default_order() -> None:
    """The default optimizer order remains DiT, proprio, injection, multiview."""
    model = _Model()
    apply_train_mode(model, "dit")

    parameters = trainable_parameters_for_scope(model, "dit")
    expected = [
        *model.dit.parameters(),
        *model.proprio_encoder.parameters(),
        *model.injection.trainable_parameters(),
        *model.multiview.trainable_parameters(),
    ]

    assert [id(parameter) for parameter in parameters] == [
        id(parameter) for parameter in expected
    ]


def test_trainable_parameters_for_scope_injection_only_selects_coupling() -> None:
    """The probe optimizer contains only the REPA-style coupling parameters."""
    model = _Model()
    apply_train_mode(model, "injection_only")

    parameters = trainable_parameters_for_scope(model, "injection_only")

    assert [id(parameter) for parameter in parameters] == [
        id(parameter) for parameter in model.injection.coupling.parameters()
    ]
