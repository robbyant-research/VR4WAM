# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Name registries for teachers (Φ) and couplings (C).

Teachers and couplings register themselves under a string name via the
:func:`register_teacher` / :func:`register_coupling` decorators; models resolve them
with :func:`get_teacher` / :func:`get_coupling`. The registries map ``name -> builder``,
where the builder is usually a :class:`~vr4wam.research.injection.teachers.base.Teacher`
or :class:`~vr4wam.research.injection.couplings.base.Coupling` subclass. Importing this
module never loads encoder weights.
"""

from __future__ import annotations

from typing import Callable, Dict, TypeVar

from vr4wam.utils.logging_config import get_logger

logger = get_logger(__name__)

# Registered teacher / coupling builders, keyed by config name.
TEACHERS: Dict[str, Callable[..., object]] = {}
COUPLINGS: Dict[str, Callable[..., object]] = {}

_B = TypeVar("_B", bound=Callable[..., object])


def register_teacher(name: str) -> Callable[[_B], _B]:
    """Decorator: register a teacher builder under ``name`` in :data:`TEACHERS`.

    Raises:
        ValueError: if ``name`` is already registered (duplicate names would
            silently shadow one another).
    """

    def _decorator(builder: _B) -> _B:
        if name in TEACHERS:
            raise ValueError(
                f"Teacher '{name}' is already registered (existing: {TEACHERS[name]!r})."
            )
        TEACHERS[name] = builder
        return builder

    return _decorator


def register_coupling(name: str) -> Callable[[_B], _B]:
    """Decorator: register a coupling builder under ``name`` in :data:`COUPLINGS`.

    Raises:
        ValueError: if ``name`` is already registered.
    """

    def _decorator(builder: _B) -> _B:
        if name in COUPLINGS:
            raise ValueError(
                f"Coupling '{name}' is already registered (existing: {COUPLINGS[name]!r})."
            )
        COUPLINGS[name] = builder
        return builder

    return _decorator


def get_teacher(name: str) -> Callable[..., object]:
    """Look up a registered teacher builder by ``name``.

    Raises:
        KeyError: with the list of registered names if ``name`` is unknown
            (e.g. the teacher module was not imported before lookup).
    """
    try:
        return TEACHERS[name]
    except KeyError:
        raise KeyError(
            f"Unknown teacher '{name}'. Registered teachers: {sorted(TEACHERS)}. "
            "Did the teacher module fail to import / register itself?"
        ) from None


def get_coupling(name: str) -> Callable[..., object]:
    """Look up a registered coupling builder by ``name``.

    Raises:
        KeyError: with the list of registered names if ``name`` is unknown.
    """
    try:
        return COUPLINGS[name]
    except KeyError:
        raise KeyError(
            f"Unknown coupling '{name}'. Registered couplings: {sorted(COUPLINGS)}. "
            "Did the coupling module fail to import / register itself?"
        ) from None
