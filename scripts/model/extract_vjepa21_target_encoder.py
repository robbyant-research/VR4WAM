# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Extract and validate the V-JEPA 2.1 ViT-g/16 384 target encoder.

The official release bundles encoder, target encoder, and predictor states. VR4WAM
uses only the downstream ``target_encoder`` and wraps it with immutable lineage
metadata so a context encoder cannot be substituted silently.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch

from vr4wam.research.injection.teachers._vjepa21_encoder import (
    build_vjepa21_vit,
    clean_vjepa21_target_encoder_state_dict,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--source-url",
        default="https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitg_384.pt",
    )
    args = parser.parse_args()

    source = args.src.resolve()
    if not source.is_file():
        raise SystemExit(f"source checkpoint does not exist: {source}")
    source_bytes = source.stat().st_size
    source_sha256 = _sha256(source)
    payload = torch.load(source, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or not isinstance(
        payload.get("target_encoder"), dict
    ):
        raise SystemExit(
            "official V-JEPA 2.1 checkpoint has no target_encoder dictionary"
        )
    state_dict = clean_vjepa21_target_encoder_state_dict(payload["target_encoder"])

    encoder = build_vjepa21_vit()
    encoder.load_state_dict(state_dict, strict=True)
    parameters = sum(value.numel() for value in state_dict.values())
    print(
        f"validated target_encoder: {len(state_dict)} tensors, "
        f"{parameters / 1e9:.3f}B parameters"
    )
    del encoder

    output = args.out.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "vjepa21_slim/v1",
            "source_key": "target_encoder",
            "model_name": "vjepa2_1_vit_giant_384",
            "source_file": source.name,
            "source_url": args.source_url,
            "source_bytes": source_bytes,
            "source_sha256": source_sha256,
            "state_dict": state_dict,
        },
        output,
    )
    print(f"wrote {output} bytes={output.stat().st_size} sha256={_sha256(output)}")


if __name__ == "__main__":
    main()
