# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Compare the vendored V-JEPA 2.1 encoder with an official source checkout."""

from __future__ import annotations

import argparse
import sys
from functools import partial
from pathlib import Path

import torch
from torch import nn

from vr4wam.research.injection.teachers._vjepa21_encoder import (
    VJEPA21VisionTransformer,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--upstream-root",
        type=Path,
        default=Path("references/vjepa2"),
    )
    args = parser.parse_args()
    upstream = args.upstream_root.resolve()
    if not (upstream / "app/vjepa_2_1/models/vision_transformer.py").is_file():
        raise SystemExit(f"not a V-JEPA 2.1 source checkout: {upstream}")
    sys.path.insert(0, str(upstream))
    from app.vjepa_2_1.models.vision_transformer import (
        VisionTransformer as OfficialVisionTransformer,
    )

    kwargs = {
        "img_size": (32, 32),
        "patch_size": 16,
        "num_frames": 4,
        "tubelet_size": 2,
        "embed_dim": 24,
        "depth": 12,
        "num_heads": 2,
        "mlp_ratio": 4.0,
        "qkv_bias": True,
        "norm_layer": partial(nn.LayerNorm, eps=1e-6),
        "n_output_distillation": 4,
    }
    torch.manual_seed(20260825)
    official = OfficialVisionTransformer(
        **kwargs,
        use_rope=True,
        img_temporal_dim_size=1,
        interpolate_rope=True,
        modality_embedding=True,
    ).eval()
    vendored = VJEPA21VisionTransformer(**kwargs).eval()
    vendored.load_state_dict(official.state_dict(), strict=True)
    clip = torch.randn(2, 3, 4, 32, 32)
    with torch.no_grad():
        expected = official(clip)
        actual = vendored(clip)
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
    print(
        "VJEPA21_PARITY_OK "
        f"shape={tuple(actual.shape)} max_abs={(actual - expected).abs().max().item():.3g}"
    )


if __name__ == "__main__":
    main()
