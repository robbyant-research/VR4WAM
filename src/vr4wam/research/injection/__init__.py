# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Frozen visual encoders (teachers) and the REPA coupling used by the composition models.

* :class:`Teacher` / :class:`Coupling` — base classes that concrete teacher /
  coupling modules (``teachers.*`` / ``couplings.*``) subclass.
* Registry helpers — :data:`TEACHERS` / :data:`COUPLINGS`,
  :func:`register_teacher` / :func:`register_coupling`,
  :func:`get_teacher` / :func:`get_coupling`.

Importing this package is cheap and side-effect-free: concrete teachers and couplings
(and their encoder weights) are imported only where a model builds them.
"""

from __future__ import annotations

from .couplings.base import Coupling
from .registry import (
    COUPLINGS,
    TEACHERS,
    get_coupling,
    get_teacher,
    register_coupling,
    register_teacher,
)
from .teachers.base import Teacher

__all__ = [
    "Teacher",
    "Coupling",
    "TEACHERS",
    "COUPLINGS",
    "register_teacher",
    "register_coupling",
    "get_teacher",
    "get_coupling",
]
