# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Convert a VR4WAM checkpoint or interface artifact (.pt) to safetensors and check that nothing changed.

    python scripts/model/convert_to_safetensors.py <run>/checkpoints/weights/step_030000.pt model.safetensors

The output is written as <name>.partial.safetensors and renamed only after it reads back as the same dictionary: the same
entries, the same tensor names, dtypes, shapes and values (exact equality), and the same plain values.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch

from vr4wam.checkpoint_io import compare_checkpoint_payloads, load_checkpoint_payload, save_checkpoint_safetensors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="checkpoint or artifact written by torch.save")
    parser.add_argument("output", type=Path, help="the .safetensors file to write")
    args = parser.parse_args(argv)
    if args.output.suffix != ".safetensors":
        parser.error("the output name must end in .safetensors")
    if args.output.exists():
        parser.error(f"{args.output} exists")
    start = time.time()
    source = torch.load(str(args.source), map_location="cpu", mmap=True, weights_only=True)
    if not isinstance(source, dict):
        print(f"FAIL {args.source}: holds a {type(source).__name__}, not a dictionary", file=sys.stderr)
        return 1
    partial = args.output.with_name(args.output.stem + ".partial.safetensors")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint_safetensors(source, partial)
    problems = compare_checkpoint_payloads(source, load_checkpoint_payload(partial))
    if problems:
        partial.unlink()
        print(f"FAIL {args.source}: {len(problems)} differences, first: {problems[:3]}", file=sys.stderr)
        return 1
    os.replace(partial, args.output)
    tensors = sum(len(v) if isinstance(v, dict) and v and all(torch.is_tensor(x) for x in v.values()) else
                  int(torch.is_tensor(v)) for v in source.values())
    print(f"OK {args.source} -> {args.output} tensors={tensors} bytes={args.output.stat().st_size} "
          f"seconds={time.time() - start:.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
