#!/usr/bin/env python3
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Fit the normalization of the raw interface (`space.interface=raw`) from a raw feature cache.

The raw interface keeps every channel of the encoder and z-scores each channel with statistics of the training
features, taken after the features are pooled the way the policy sees them: each camera to a 7x7 grid on LIBERO,
the three cameras to one 12x10 canvas on AgiBot / RoboTwin / RoboCasa. Only training rows enter the statistics.

    python scripts/data/fit_raw_normalization.py --profile agibot_dinov3_4l --cache-dir data/agibot/dinov3/raw

The cache is the one `precompute_single_space_state_cache.py ... +single_space_cache.mode=raw` writes (the same one
the S-VAE trains on). The default output, <cache-dir>/normalization.pt, is the file the config reads
(`${benchmark.interface_dir}/<space>/raw/normalization.pt`) when the cache was written to its default directory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from vr4wam.research.representation import agibot_raw_state, libero_raw_state


def fit(cache_dir: Path, profile_name: str, batch_rows: int | None = None) -> dict:
    """Return the normalization artifact; it is checked by the loader the model uses."""
    if profile_name in libero_raw_state.PROFILES:
        artifact = libero_raw_state.fit_normalization(
            cache_dir, profile_name=profile_name, batch_rows=batch_rows or 24
        )
        libero_raw_state.LiberoRawStateNormalization(artifact, profile_name=profile_name)
    elif profile_name in agibot_raw_state.PROFILES:
        artifact = agibot_raw_state.fit_raw_state_normalization(
            cache_dir, profile_name=profile_name, batch_rows=batch_rows or 9
        )
        agibot_raw_state.AgiBotRawStateNormalization(artifact, profile_name=profile_name)
    else:
        supported = sorted(libero_raw_state.PROFILES + agibot_raw_state.PROFILES)
        raise ValueError(f"No raw interface for profile {profile_name!r}; supported: {supported}.")
    return artifact


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--profile", required=True,
        help="the space's profile for the benchmark's camera layout (`profiles:` in configs/space/<space>.yaml)",
    )
    parser.add_argument("--cache-dir", type=Path, required=True, help="a finished raw feature cache")
    parser.add_argument("--output", type=Path, default=None, help="default: <cache-dir>/normalization.pt")
    parser.add_argument("--batch-rows", type=int, default=None, help="cache rows per step (memory only)")
    args = parser.parse_args(argv)

    artifact = fit(args.cache_dir, args.profile, args.batch_rows)
    output = args.output or args.cache_dir / "normalization.pt"
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, output)
    print(
        f"wrote {output}: profile={args.profile} rows={artifact['fit_row_count']} "
        f"pooled_tokens={artifact['fit_token_count']} channels={artifact['mean'].numel()}"
    )


if __name__ == "__main__":
    main()
