# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vr4wam.research.representation.full_cache_pca import (
    fit_full_cache_pca_artifact,
    iter_full_cache_token_batches,
)


def _rows(count):
    generator = torch.Generator().manual_seed(119)
    return [torch.randn(5, 6, generator=generator) + i * 100 for i in range(count)]


def _calibrate(rows, row_start):
    offsets = torch.arange(row_start, row_start + len(rows), dtype=rows.dtype)
    return rows.mean(dim=1) + offsets[:, None]


def _fit(rows, *, distributed=False, pooled=False):
    return fit_full_cache_pca_artifact(
        dataset=rows, output_dim=3, source={}, device=torch.device("cpu"),
        batch_tokens=13, distributed=distributed,
        calibration_transform=_calibrate if pooled else None,
    )


def _worker(rank, world_size, rendezvous, output, row_count, pooled):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank,
        world_size=world_size, timeout=timedelta(seconds=60),
    )
    try:
        artifact = _fit(_rows(row_count), distributed=True, pooled=pooled)
        torch.save(artifact, Path(output) / f"rank{rank}.pt")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("row_count,pooled", [(7, False), (2, False), (7, True)])
def test_distributed_pca_matches_serial_including_empty_partitions(tmp_path, row_count, pooled):
    expected = _fit(_rows(row_count), pooled=pooled)
    mp.spawn(
        _worker, nprocs=3,
        args=(3, str(tmp_path / "rendezvous"), str(tmp_path), row_count, pooled),
    )
    for rank in range(3):
        actual = torch.load(tmp_path / f"rank{rank}.pt", weights_only=True)
        assert actual["fit_token_count"] == row_count * 5
        assert actual["source"]["fit_world_size"] == 3
        for key in ("mean", "components", "explained_variance", "explained_variance_ratio"):
            torch.testing.assert_close(actual[key], expected[key], atol=2e-5, rtol=2e-5)
        for key in expected["output_calibration"]:
            torch.testing.assert_close(
                actual["output_calibration"][key], expected["output_calibration"][key],
                atol=2e-5, rtol=2e-5,
            )
        if pooled:
            assert actual["source"]["calibration_token_count"] == row_count


def test_partition_iterator_has_no_padding_or_dropped_rows():
    rows = [torch.full((5, 6), float(i)) for i in range(7)]
    partitions = [(0, 2), (2, 4), (4, 7)]
    batches = [
        batch for start, end in partitions
        for batch, _, _ in iter_full_cache_token_batches(
            rows, batch_tokens=13, row_start=start, row_end=end,
        )
    ]
    torch.testing.assert_close(torch.cat(batches), torch.cat(rows))


def test_distributed_fit_requires_explicit_process_group():
    with pytest.raises(ValueError, match="Gloo"):
        _fit(_rows(3), distributed=True)
