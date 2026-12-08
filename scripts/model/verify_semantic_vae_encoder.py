#!/usr/bin/env python3
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Verify semantic encoder artifact integrity and declared provenance."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from vr4wam.research.representation.semantic_vae import FrozenSemanticVAEEncoder


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-epoch", type=int)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    expected = str(manifest.get("sha256", ""))
    actual = _sha256(args.artifact)
    if not expected or actual != expected:
        raise ValueError(
            f"Semantic encoder SHA256 mismatch: expected={expected}, actual={actual}."
        )
    encoder = FrozenSemanticVAEEncoder.from_artifact(args.artifact)
    source_epoch = int(encoder.artifact_metadata.get("source_epoch", -1))
    if args.source_epoch is not None and source_epoch != args.source_epoch:
        raise ValueError(
            f"Semantic encoder source epoch {source_epoch} != {args.source_epoch}."
        )
    if encoder.architecture() != manifest.get("architecture"):
        raise ValueError("Semantic encoder manifest architecture mismatch.")
    print(
        json.dumps(
            {
                "sha256": actual,
                "source_epoch": source_epoch,
                "architecture": encoder.architecture(),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
