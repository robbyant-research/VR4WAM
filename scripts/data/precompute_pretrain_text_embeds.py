#!/usr/bin/env python3
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""T5 prompt embeddings for every task text of a pretraining index.

Run with torchrun; rank r encodes texts r, r + world, ... of ``texts.json`` with the Wan2.2
text encoder (prompt = DEFAULT_PROMPT.format(task=text), 128 tokens, same tokenizer and
cleaning as scripts/precompute_text_embeds.py). Only valid (unpadded) token rows are kept;
the training dataset zero-pads them back to 128 with an all-ones mask, which is exactly what
RobotVideoDataset does with the full cached context.

Output directory: tokens.npy (uint16 bf16 bits, [total_tokens, dim]), offsets.npy (int64,
[n_texts + 1]) and meta.json (dim, template, texts.json sha256, encoder ids, counts).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from vr4wam.datasets.pretrain.dataset import DEFAULT_PROMPT

CONTEXT_LEN = 128
BATCH = 64


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-id", default="Wan-AI/Wan2.2-TI2V-5B")
    parser.add_argument("--tokenizer-model-id", default="Wan-AI/Wan2.1-T2V-1.3B")
    parser.add_argument("--limit", type=int, default=0, help="smoke: first N texts only")
    parser.add_argument("--merge-only", action="store_true",
                        help="skip encoding and merge the complete rank parts already in OUTPUT_DIR/parts")
    args = parser.parse_args(argv)
    texts_path = args.index_dir / "texts.json"
    if args.merge_only:
        texts = json.loads(texts_path.read_text())
        merge(args, texts[: args.limit] if args.limit else texts, texts_path,
              len(list((args.output_dir / "parts").glob("done_*.json"))))
        return
    from vr4wam.models.wan22.helpers.loader import _load_registered_model, _resolve_configs
    from vr4wam.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer

    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if distributed:
        dist.init_process_group("nccl")
    rank, world = (dist.get_rank(), dist.get_world_size()) if distributed else (0, 1)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    texts = json.loads(texts_path.read_text())
    if args.limit:
        texts = texts[: args.limit]
    parts = args.output_dir / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    _, text_config, _, tokenizer_config = _resolve_configs(
        model_id=args.model_id, tokenizer_model_id=args.tokenizer_model_id, redirect_common_files=False)
    text_config.download_if_necessary()
    tokenizer_config.download_if_necessary()
    encoder = _load_registered_model(text_config.path, "wan_video_text_encoder", torch_dtype=torch.bfloat16,
                                     device=device).eval()
    tokenizer = HuggingfaceTokenizer(name=tokenizer_config.path, seq_len=CONTEXT_LEN, clean="whitespace")
    mine = list(range(rank, len(texts), world))
    rows, lengths, over = [], [], 0
    with torch.no_grad():
        for start in range(0, len(mine), BATCH):
            ids_batch = mine[start:start + BATCH]
            prompts = [DEFAULT_PROMPT.format(task=texts[i]) for i in ids_batch]
            ids, mask = tokenizer(prompts, return_mask=True, add_special_tokens=True)
            mask = mask.to(device=device, dtype=torch.bool)
            context = encoder(ids.to(device), mask)
            over += int(mask.all(dim=1).sum())
            for j in range(len(ids_batch)):
                n = int(mask[j].sum())
                rows.append(context[j, :n].to(dtype=torch.bfloat16).cpu().view(torch.uint16).numpy())
                lengths.append(n)
            if rank == 0 and (start // BATCH) % 200 == 0:
                print(f"rank0 {start}/{len(mine)}", flush=True)
    dim = int(rows[0].shape[1]) if rows else 0
    np.save(parts / f"tokens_{rank:03d}.npy", np.concatenate(rows) if rows else np.zeros((0, dim), np.uint16))
    np.save(parts / f"lengths_{rank:03d}.npy", np.asarray(lengths, dtype=np.int64))
    (parts / f"done_{rank:03d}.json").write_text(json.dumps({"texts": len(mine), "over_length": over, "dim": dim}))
    if distributed:
        dist.barrier()
    if rank == 0:
        merge(args, texts, texts_path, world)
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


def merge(args, texts, texts_path, world):
    """Interleave the rank parts back into text-id order.

    tokens.npy is written front to back: some FUSE file systems cannot extend a file for a
    writable memmap ("mmap length is greater than file size"). Text t is row block t // world
    of part t % world, so every part is also read front to back.
    """
    parts = args.output_dir / "parts"
    done = [json.loads((parts / f"done_{r:03d}.json").read_text()) for r in range(world)]
    lengths = [np.load(parts / f"lengths_{r:03d}.npy") for r in range(world)]
    if [len(n) for n in lengths] != [len(range(r, len(texts), world)) for r in range(world)]:
        raise ValueError("rank parts do not cover the texts")
    dim = max(d["dim"] for d in done)
    order = np.zeros(len(texts), dtype=np.int64)
    for r in range(world):
        order[r::world] = lengths[r]
    offsets = np.concatenate([[0], np.cumsum(order)]).astype(np.int64)
    sources = []
    for r in range(world):
        source = open(parts / f"tokens_{r:03d}.npy", "rb")
        version = np.lib.format.read_magic(source)
        read_header = {(1, 0): np.lib.format.read_array_header_1_0,
                       (2, 0): np.lib.format.read_array_header_2_0}[version]
        shape, fortran, dtype = read_header(source)
        if shape != (int(lengths[r].sum()), dim) or fortran or dtype != np.uint16:
            raise ValueError(f"part {r}: {shape} {dtype} does not match its lengths")
        sources.append(source)
    with open(args.output_dir / "tokens.npy", "wb") as out:
        np.lib.format.write_array_header_1_0(out, {"descr": np.lib.format.dtype_to_descr(np.dtype(np.uint16)),
                                                   "fortran_order": False, "shape": (int(offsets[-1]), dim)})
        buffer = bytearray()
        for text_id in range(len(texts)):
            r, k = text_id % world, text_id // world
            buffer += sources[r].read(int(lengths[r][k]) * dim * 2)
            if len(buffer) >= 1 << 28:
                out.write(buffer)
                buffer.clear()
        out.write(buffer)
    for source in sources:
        if source.read(1):
            raise ValueError(f"{source.name} has rows past its lengths")
        source.close()
    np.save(args.output_dir / "offsets.npy", offsets)
    full_texts = json.loads(texts_path.read_text())
    meta = {
        "dim": dim, "context_len": CONTEXT_LEN, "prompt_template": DEFAULT_PROMPT,
        "texts_sha256": hashlib.sha256(texts_path.read_bytes()).hexdigest() if not args.limit else None,
        "texts": len(texts), "texts_in_index": len(full_texts), "limit": args.limit,
        "total_tokens": int(offsets[-1]), "over_length": sum(d["over_length"] for d in done),
        "model_id": args.model_id, "tokenizer_model_id": args.tokenizer_model_id, "world_size": world,
    }
    (args.output_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
