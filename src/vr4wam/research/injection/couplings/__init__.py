# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Coupling heads between the world Transformer's hidden states and frozen teacher features.

The released coupling is REPA (:class:`RepaCoupling`), used by the composition model's
``repa`` method. Concrete couplings register themselves by name on import via
:func:`vr4wam.research.injection.registry.register_coupling`.
"""

from __future__ import annotations

from vr4wam.research.injection.couplings.base import Coupling
from vr4wam.research.injection.couplings.repa import RepaCoupling

__all__ = [
    "Coupling",
    "RepaCoupling",
]
