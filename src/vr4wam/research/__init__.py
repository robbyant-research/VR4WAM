# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Additive research scaffolding for VR4WAM.

Everything under ``vr4wam.research`` is *additive*: it extends the baseline
model (``src/vr4wam/models/wan22/``) with new modules/variants without
editing the baseline architecture. The injection scaffold (REPA and the other couplings)
lives here so that the baseline stays bit-identical when injection is off.
"""
