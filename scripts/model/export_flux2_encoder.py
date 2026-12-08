#!/usr/bin/env python3
# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Export the official FLUX.2 AE encode path without installing the FLUX stack."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

from vr4wam.research.native_tokenizer_profiles import get_native_tokenizer_profile
from vr4wam.utils.video_latent_cache import file_sha256


class _EncodeOnly(torch.nn.Module):
    def __init__(self, ae: torch.nn.Module) -> None:
        super().__init__()
        self.ae = ae

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.ae.encode(image)


@torch.no_grad()
@torch.jit.optimized_execution(False)
def export_encoder(
    *, source: Path, weights: Path, output: Path, device: str, source_revision: str
) -> dict:
    """Use the explicit, trusted upstream autoencoder.py as a build-time input."""
    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError(
            f"Refusing to replace an existing encoder export: {output}"
        )
    if not source.is_file() or not weights.is_file():
        raise FileNotFoundError(
            "Provide the official autoencoder.py and ae.safetensors."
        )
    spec = importlib.util.spec_from_file_location("_vr4wam_flux2_export", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        ae = module.AutoEncoder(module.AutoEncoderParams())
    finally:
        sys.modules.pop(spec.name, None)
    ae.load_state_dict(load_file(str(weights), device="cpu"), strict=True)
    # Keep the unchanged upstream encode() but do not ship or allocate a decoder.
    ae.decoder = torch.nn.Identity()
    profile = get_native_tokenizer_profile("flux2_ae")
    dtype = getattr(torch, profile.compute_dtype)
    ae = ae.eval().requires_grad_(False).to(device=device, dtype=dtype)
    encoder = _EncodeOnly(ae).eval()
    generator = torch.Generator(device=device).manual_seed(42)

    def inputs(batch):
        return (
            torch.rand(
                batch,
                3,
                profile.input_size,
                profile.input_size,
                device=device,
                dtype=dtype,
                generator=generator,
            )
            * 2
            - 1
        )

    sample = inputs(2)
    expected = encoder(sample)
    if expected.shape != (2, profile.channels, profile.grid_size, profile.grid_size):
        raise ValueError(f"Unexpected official FLUX.2 encode shape: {expected.shape}")
    traced = torch.jit.trace(encoder, sample, check_trace=False)
    checks = {}
    for batch in (1, 2, 8):
        image = inputs(batch)
        eager, exported = encoder(image), traced(image)
        torch.testing.assert_close(exported, eager, rtol=0, atol=0)
        checks[str(batch)] = float((eager - exported).abs().max())
    output.parent.mkdir(parents=True, exist_ok=True)
    traced.save(str(output))
    reloaded = torch.jit.load(str(output), map_location=device).eval()
    torch.testing.assert_close(reloaded(sample), expected, rtol=0, atol=0)
    manifest = {
        "contract": profile.contract(),
        "encoder_sha256": file_sha256(output),
        "weights_sha256": file_sha256(weights),
        "source_revision": source_revision,
        "source_sha256": file_sha256(source),
        "torch_version": torch.__version__,
        "export_dtype": profile.compute_dtype,
        "eager_export_max_abs": checks,
    }
    output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Official flux2/src/flux2/autoencoder.py; executed only for export.",
    )
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    print(json.dumps(export_encoder(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
