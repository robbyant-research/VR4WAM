# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Summarize policy_compute.py outputs into one JSON and the paper-facing Markdown tables.

Inference rows: one policy call (batch 1, bf16, 10 action steps) on the standard eval path.
Training rows: one optimizer update (per window x global batch 128), encoders listed separately
because the training runs read some of them from caches.

    python scripts/benchmark/summarize_policy_compute.py \
        --root <output dir of scripts/benchmark/policy_compute.py> --output summary.json --markdown tables.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

POLICY_STAGES = ("world", "action", "other")


def _results(paths):
    rows = {}
    for path in sorted(paths):
        payload = json.loads(path.read_text())
        for label, result in payload.get("results", {}).items():
            if result.get("status") == "passed":
                rows[label] = result
    return rows


def inference_row(label, result):
    stages = result["flops"]["flops_by_stage"]
    encoders = {k.removeprefix("encoder/"): v for k, v in stages.items() if k.startswith("encoder/")}
    times = result["latency_by_stage_median_ms"]
    return {
        "label": label,
        "flops_total": result["flops"]["flops_total"],
        "flops_encoders": encoders,
        "flops_text": stages.get("text", 0),
        "flops_policy": sum(stages.get(k, 0) for k in POLICY_STAGES),
        "flops_world": stages.get("world", 0),
        "flops_action": stages.get("action", 0),
        "latency_median_ms": result["latency_end_to_end"]["median_ms"],
        "latency_p90_ms": result["latency_end_to_end"]["p90_ms"],
        "latency_encoders_ms": {k.removeprefix("encoder/"): v for k, v in times.items() if k.startswith("encoder/")},
        "latency_text_ms": times.get("text", 0.0),
        "latency_world_ms": times.get("world", 0.0),
        "latency_action_ms": times.get("action", 0.0),
        "peak_memory_gib": result["peak_memory_gib"],
    }


def training_row(label, result):
    per_update = result["per_update"]
    return {
        "label": label,
        "policy_flops_per_update": per_update["policy"],
        "encoder_flops_per_update_if_online": {
            k.removeprefix("encoder/"): v for k, v in per_update["encoders_if_online"].items()},
        "policy_flops_per_window": result["per_window"]["policy_total"],
        "batch_linearity_policy": result["batch_linearity_policy"],
        "global_batch": result["global_batch"],
        "training_windows": result["counts"]["train"]["windows"],
        "space_target_modes": result.get("space_target_modes", {}),
    }


def _t(value):
    return f"{value / 1e12:.2f}"


def markdown(summary):
    lines = ["## Inference, one policy call (TFLOPs; ms)", "",
             "| Config | Total | Encoders | Text | World | Action | Median ms | p90 ms | Encoder ms | Action ms | Peak GiB |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in summary["inference"]:
        encoders = " + ".join(f"{k} {_t(v)}" for k, v in row["flops_encoders"].items()) or "0"
        encoder_ms = " + ".join(f"{v:.1f}" for v in row["latency_encoders_ms"].values()) or "0"
        lines.append(
            f"| {row['label']} | {_t(row['flops_total'])} | {encoders} | {_t(row['flops_text'])} | "
            f"{_t(row['flops_world'])} | {_t(row['flops_action'])} | {row['latency_median_ms']:.1f} | "
            f"{row['latency_p90_ms']:.1f} | {encoder_ms} | {row['latency_action_ms']:.1f} | "
            f"{row['peak_memory_gib']:.1f} |")
    lines += ["", "## Training, one update of 128 windows (PFLOPs)", "",
              "| Config | Policy | Encoders if online | Windows |", "|---|---|---|---|"]
    for row in summary["training"]:
        encoders = " + ".join(f"{k} {v / 1e15:.3f}"
                              for k, v in row["encoder_flops_per_update_if_online"].items()) or "0"
        lines.append(f"| {row['label']} | {row['policy_flops_per_update'] / 1e15:.3f} | {encoders} | "
                     f"{row['training_windows']:,} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()
    policies = _results(list(args.root.glob("*/robotwin_policy/*.json")) + list(args.root.glob("*/libero_policy/*.json")))
    steps = _results(args.root.glob("*/train_step/*.json"))
    summary = {
        "inference": [inference_row(label, result) for label, result in sorted(policies.items())],
        "training": [training_row(label, result) for label, result in sorted(steps.items())],
    }
    args.output.write_text(json.dumps(summary, indent=1) + "\n")
    if args.markdown:
        args.markdown.write_text(markdown(summary))


if __name__ == "__main__":
    main()
