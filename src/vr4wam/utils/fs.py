# Copyright (c) 2026 The FastWAM Authors.
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

import os


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)
