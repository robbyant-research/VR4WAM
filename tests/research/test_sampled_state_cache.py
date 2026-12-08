# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Contracts for the sampled projected-state cache (training-window prefix of one sampler)."""

from __future__ import annotations

import pickle
from types import SimpleNamespace

import pytest
import torch

from vr4wam.research.representation import sampled_state_cache as sampled
from vr4wam.utils.samplers import ResumableEpochSampler
from vr4wam.utils.video_latent_cache import CACHE_INDEX_KEY

ROW = (12, 4)


class _Indexed(torch.utils.data.Dataset):
    def __init__(self, length, substitute=None):
        self.length, self.substitute, self.enabled = length, substitute or {}, False

    def enable_video_latent_cache_index(self):
        self.enabled = True

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        served = self.substitute.get(index, index)
        return {"x": torch.tensor(float(served)), CACHE_INDEX_KEY: served}


def _rows(indices, sign=1.0):
    return torch.stack([torch.full(ROW, sign * float(i)) for i in indices]).to(torch.bfloat16)


def _build(root, *, length=1000, seed=42, global_batch=8, steps=10, block=16, signature=None, sign=1.0):
    prefix = sampled.sampler_prefix(length, seed=seed, positions=global_batch * steps)
    writer = sampled.SampledStateWriter(root, prefix=prefix, block_size=block, row_shape=ROW)
    for b in range(writer.num_blocks):
        writer.write(b, _rows(writer.indices(b).tolist(), sign))
    sampler = sampled.sampler_contract(dataset_length=length, seed=seed, global_batch=global_batch,
                                       optimizer_steps=steps, prefix=prefix)
    signature = {**(signature or {"profile": "p"}), "sampler": sampler}
    sampled.finalize_sampled_state_cache(root, signature=signature, prefix=prefix, block_size=block,
                                         row_shape=ROW)
    return prefix, signature


def test_prefix_equals_the_trainer_sampler_stream():
    """The cached prefix is exactly what ResumableEpochSampler yields first in epoch 0."""
    dataset = _Indexed(5000)
    sampler = ResumableEpochSampler(dataset, seed=42, batch_size=4, num_processes=32)
    stream = list(iter(sampler))[:1280]
    assert sampled.sampler_prefix(5000, seed=42, positions=1280).tolist() == stream
    # A continuation skips exactly the consumed batches of the same permutation.
    sampler.set_resume_batch_offset(5)
    assert list(iter(sampler))[:640] == sampled.sampler_prefix(5000, seed=42, positions=1280).tolist()[640:1280]


def test_roundtrip_reads_rows_by_window_and_fails_closed_outside(tmp_path):
    """Rows come back by dataset index; any window outside the prefix raises KeyError."""
    prefix, signature = _build(tmp_path)
    cache = sampled.SampledStateCache(tmp_path, expected_signature={"profile": "p"})
    assert len(cache) == 80
    for position in (0, 15, 16, 79):
        index = int(prefix[position])
        assert cache.position(index) == position
        assert torch.equal(cache.get_row(index), torch.full(ROW, float(index)).to(torch.bfloat16))
    outside = next(i for i in range(1000) if i not in set(prefix.tolist()))
    with pytest.raises(KeyError, match="outside the sampled cache prefix"):
        cache.get_row(outside)
    restored = pickle.loads(pickle.dumps(cache))
    assert torch.equal(restored.get_row(int(prefix[3])), cache.get_row(int(prefix[3])))


def test_open_rejects_signature_drift_truncation_and_missing_blocks(tmp_path):
    """Signature mismatch, a truncated block or an unsealed cache are refused."""
    _build(tmp_path / "a")
    with pytest.raises(ValueError, match="profile differs"):
        sampled.SampledStateCache(tmp_path / "a", expected_signature={"profile": "other"})
    block = tmp_path / "a" / sampled.block_name(2)
    block.write_bytes(block.read_bytes()[:-10])
    with pytest.raises(ValueError, match="missing or truncated"):
        sampled.SampledStateCache(tmp_path / "a", expected_signature={"profile": "p"})
    prefix = sampled.sampler_prefix(1000, seed=1, positions=64)
    writer = sampled.SampledStateWriter(tmp_path / "b", prefix=prefix, block_size=16, row_shape=ROW)
    writer.write(0, _rows(writer.indices(0).tolist()))
    assert writer.done(0) and not writer.done(1)
    with pytest.raises(RuntimeError, match="block 1 is missing"):
        sampled.finalize_sampled_state_cache(tmp_path / "b", signature={}, prefix=prefix,
                                             block_size=16, row_shape=ROW)
    with pytest.raises(FileNotFoundError, match="not sealed"):
        sampled.SampledStateCache(tmp_path / "b", expected_signature={})


def test_writer_rejects_wrong_shapes_and_non_finite_rows(tmp_path):
    """A block must hold exactly its positions' rows, all finite."""
    prefix = sampled.sampler_prefix(100, seed=0, positions=20)
    writer = sampled.SampledStateWriter(tmp_path, prefix=prefix, block_size=16, row_shape=ROW)
    with pytest.raises(ValueError, match="rows"):
        writer.write(1, _rows(range(16)))
    bad = _rows(writer.indices(0).tolist()).float()
    bad[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        writer.write(0, bad)


def test_dataset_wrapper_adds_the_state_and_refuses_substitution(tmp_path):
    """Training samples gain the cached state; a substituted or uncached window fails closed."""
    prefix, _ = _build(tmp_path)
    cache = sampled.SampledStateCache(tmp_path, expected_signature={})
    dataset = _Indexed(1000, substitute={int(prefix[1]): int(prefix[2])})
    wrapped = sampled.SampledStateDataset(dataset, cache, "agibot_vggt_temporal")
    assert dataset.enabled and len(wrapped) == 1000
    sample = wrapped[int(prefix[0])]
    assert torch.equal(sample[sampled.sampled_state_key("agibot_vggt_temporal")],
                       torch.full(ROW, float(prefix[0])).to(torch.bfloat16))
    with pytest.raises(ValueError, match="served window"):
        wrapped[int(prefix[1])]
    outside = next(i for i in range(1000) if i not in set(prefix.tolist()))
    marked = wrapped[outside]
    assert sampled.sampled_state_key("agibot_vggt_temporal") not in marked
    assert marked[sampled.sampled_state_outside_key("agibot_vggt_temporal")] is True
    assert wrapped.length == 1000  # attributes forward to the wrapped dataset


def test_end_of_budget_look_ahead_is_marked_and_refused_only_if_trained(tmp_path):
    """The loader's batch after the last step reads past the prefix: marked, collated, never silently encoded.

    Regression: a 40k-step run died at its last steps when accelerate fetched one batch past the end.
    """
    from torch.utils.data import default_collate

    from vr4wam.research.representation.composition_space import FrozenCompositionSpace

    prefix, _ = _build(tmp_path, steps=10, global_batch=8)
    cache = sampled.SampledStateCache(tmp_path, expected_signature={})
    wrapped = sampled.SampledStateDataset(_Indexed(1000), cache, "agibot_vggt_temporal")
    after = sampled.sampler_prefix(1000, seed=42, positions=8 * 11)[8 * 10:]  # the look-ahead batch
    batch = default_collate([wrapped[int(i)] for i in after])
    key = sampled.sampled_state_key("agibot_vggt_temporal")
    assert key not in batch and bool(batch[sampled.sampled_state_outside_key("agibot_vggt_temporal")].all())
    space = SimpleNamespace(target_grid=(3, 2, 2), state_dim=4, target_mode="online", sampled_state_key=key)
    with pytest.raises(KeyError, match="outside the sampled cache prefix"):
        FrozenCompositionSpace.targets(space, batch, {"grid_size": (3, 2, 2), "batch_size": 8},
                                       device="cpu", dtype=torch.float32)
    mixed = [wrapped[int(prefix[0])], wrapped[int(after[0])]]
    with pytest.raises((KeyError, RuntimeError)):
        default_collate(mixed)


def _attach_fixture(tmp_path, monkeypatch, *, steps=10):
    space = SimpleNamespace(
        profile=SimpleNamespace(name="agibot_vggt_temporal"), target_mode="online",
        target_grid=(3, 2, 2), state_dim=4, sampled_state_key=None, projection_kind="pca",
    )
    monkeypatch.setattr("vr4wam.research.single_space_profiles.profile_contract",
                        lambda profile: {"name": profile.name})
    monkeypatch.setattr("vr4wam.utils.video_latent_cache.build_dataset_index_contract",
                        lambda data_cfg, dataset: {"dataset_length": len(dataset)})
    dataset = _Indexed(1000)
    signature = sampled.cache_signature(space=space, dataset_contract={"dataset_length": 1000}, sampler={})
    signature.pop("sampler")
    _build(tmp_path, steps=steps, signature=signature)
    cfg = SimpleNamespace(data=SimpleNamespace(train={}),
                          sampled_state_cache={"profile": "agibot_vggt_temporal", "dir": str(tmp_path)})
    monkeypatch.setattr("omegaconf.OmegaConf.to_container", lambda value, resolve=True: dict(value))
    return SimpleNamespace(_frozen_spaces=[None, space]), dataset, cfg, space


def test_attach_checks_seed_batch_and_step_budget(tmp_path, monkeypatch):
    """Only a run with the cache's seed, global batch and at most its steps may attach."""
    model, dataset, cfg, space = _attach_fixture(tmp_path, monkeypatch)
    wrapped = sampled.attach_sampled_state_cache(model, dataset, cfg, seed=42, global_batch=8, max_steps=10)
    assert isinstance(wrapped, sampled.SampledStateDataset)
    assert space.sampled_state_key == "sampled_projected_state/agibot_vggt_temporal"
    for kwargs, message in (
        ({"seed": 43, "global_batch": 8, "max_steps": 10}, "seed"),
        ({"seed": 42, "global_batch": 16, "max_steps": 5}, "global_batch"),
        ({"seed": 42, "global_batch": 8, "max_steps": 11}, "needs 11 steps"),
    ):
        with pytest.raises(ValueError, match=message):
            sampled.attach_sampled_state_cache(model, dataset, cfg, **kwargs)


def test_attach_wraps_each_configured_cache_in_turn(tmp_path, monkeypatch):
    """Two online spaces each read their own sampled cache; the two config forms are exclusive."""
    model, dataset, cfg, vggt = _attach_fixture(tmp_path / "vggt", monkeypatch)
    vjepa = SimpleNamespace(
        profile=SimpleNamespace(name="agibot_vjepa21"), target_mode="online",
        target_grid=(3, 2, 2), state_dim=4, sampled_state_key=None, projection_kind="pca",
    )
    signature = sampled.cache_signature(space=vjepa, dataset_contract={"dataset_length": 1000}, sampler={})
    signature.pop("sampler")
    _build(tmp_path / "vjepa", signature=signature, sign=-1.0)
    model._frozen_spaces.append(vjepa)
    cfg.sampled_state_cache = {"mode": "read", "caches": {"agibot_vggt_temporal": str(tmp_path / "vggt"),
                                                          "agibot_vjepa21": str(tmp_path / "vjepa")}}
    wrapped = sampled.attach_sampled_state_cache(model, dataset, cfg, seed=42, global_batch=8, max_steps=10)
    assert vjepa.sampled_state_key == "sampled_projected_state/agibot_vjepa21"
    index = next(int(i) for i in sampled.sampler_prefix(1000, seed=42, positions=80) if int(i))
    sample = wrapped[index]
    assert torch.equal(sample[vggt.sampled_state_key], torch.full(ROW, float(index)).to(torch.bfloat16))
    assert torch.equal(sample[vjepa.sampled_state_key], torch.full(ROW, -float(index)).to(torch.bfloat16))
    for settings in ({"mode": "read"}, {"caches": {}}, {"caches": [["agibot_vjepa21", "x"]]},
                     {"profile": "agibot_vjepa21", "dir": "x", "caches": {"agibot_vjepa21": "x"}}):
        with pytest.raises(ValueError):
            sampled.sampled_cache_entries(settings)


def test_composition_space_prefers_cached_states_only_when_present():
    """targets() returns the cached rows for wrapped training samples and checks their shape."""
    from vr4wam.research.representation.composition_space import FrozenCompositionSpace

    space = SimpleNamespace(target_grid=(3, 2, 2), state_dim=4, target_mode="online",
                            sampled_state_key="sampled_projected_state/x")
    rows = torch.randn(2, 12, 4).to(torch.bfloat16)
    meta = {"grid_size": (3, 2, 2), "batch_size": 2}
    out = FrozenCompositionSpace.targets(space, {"sampled_projected_state/x": rows}, meta,
                                         device="cpu", dtype=torch.float32)
    assert out.dtype == torch.float32 and torch.equal(out, rows.float())
    with pytest.raises(ValueError, match="must be"):
        FrozenCompositionSpace.targets(space, {"sampled_projected_state/x": rows[:1]}, meta,
                                       device="cpu", dtype=torch.float32)
