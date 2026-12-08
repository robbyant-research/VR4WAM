#!/usr/bin/env bash
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

# Download the public V-JEPA 2.1 ViT-g/384 checkpoint and extract its target encoder (the frozen V-JEPA 2.1 space).
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
WORK_DIR=${VJEPA21_STAGE_DIR:-$ROOT/checkpoints/vjepa21-source}
SOURCE_URL=${VJEPA21_SOURCE_URL:-https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitg_384.pt}
OUTPUT_PATH=${VJEPA21_OUTPUT:-$ROOT/checkpoints/vjepa21_vitg384_target_encoder.pt}
SOURCE_PATH="$WORK_DIR/vjepa2_1_vitg_384.pt"

mkdir -p "$WORK_DIR" "$(dirname "$OUTPUT_PATH")"
curl --fail --location --retry 8 --retry-all-errors --continue-at - \
  --output "$SOURCE_PATH" "$SOURCE_URL"
PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" python3 \
  "$ROOT/scripts/model/extract_vjepa21_target_encoder.py" \
  --src "$SOURCE_PATH" \
  --out "$OUTPUT_PATH" \
  --source-url "$SOURCE_URL"
echo "wrote $OUTPUT_PATH"
