# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""EQUIVALENCE GATE for the teacher patch-grid cache (REPA / VFM-Inject memoization).

These CPU-only tests prove the cache-read path is numerically identical to the
online teacher — the whole premise of the cache. The DINOv2/SigLIP backbone is
replaced by a deterministic, content-dependent *mock* (no weights, no GPU), so
the grid for a given crop is a fixed function of its pixels — exactly the
property the content-addressed cache relies on. With a CPU mock there is no
fp32-GPU nondeterminism, so equivalence here is **bit-exact** (``==``); on real
weights/GPU the same construction holds to ~1e-5 (see the design note in
``vr4wam/research/injection/teachers/grid_cache.py``).

What is gated:

1. **Round-trip identity** — a grid written by ``GridCacheWriter`` reads back
   byte-identical through ``GridCache``.
2. **encode equivalence** — ``_encode`` with ``cache_mode='read'`` (cache built
   from the mock) equals ``_encode`` online (the same mock backbone), for both
   ``whole`` and ``per_camera`` multicam.
3. **Signature guard** — a cache built for a different teacher config is rejected.
4. **Miss policy** — legacy mode falls back to the live backbone, while production
   strict mode fails before touching it.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from vr4wam.research.injection.teachers.dinov2 import DINOv2Teacher
from vr4wam.research.injection.teachers.dinov3 import DINOv3Teacher
from vr4wam.research.injection.teachers.grid_cache import (
    GridCache,
    GridCacheWriter,
    crop_sha256,
    teacher_cache_signature,
)


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #
def _make_mock_backbone(out_dim: int, ph: int, pw: int):
    """Deterministic, content-dependent stand-in for ``_backbone_patch_grid``.

    Maps a STACK of crops ``[N, 3, H, W]`` to grids ``[N, out_dim, ph, pw]`` by
    average-pooling to ``(ph, pw)`` and tiling the 3 channels up to ``out_dim`` —
    so distinct crops yield distinct grids (the cache must key on content), and
    the mapping is a pure function of the pixels (the cache's premise). Counts
    its invocations so the miss-fallback test can assert the backbone ran.
    """
    state = {"calls": 0, "rows": 0}

    def mock(frames: torch.Tensor) -> torch.Tensor:
        state["calls"] += 1
        state["rows"] += int(frames.shape[0])
        pooled = F.adaptive_avg_pool2d(frames.float(), (ph, pw))  # [N, 3, ph, pw]
        reps = (out_dim + 2) // 3
        return pooled.repeat(1, reps, 1, 1)[:, :out_dim].contiguous()

    return mock, state


def _build_teacher(
    multicam: str = "per_camera",
    model_id: str = "mock/dinov2",
    camera_layout: str = "horizontal",
    frame_target_mode: str = "block_first",
):
    """A DINOv2Teacher with the backbone monkeypatched to a deterministic mock."""
    out_dim, input_size, patch_size = 8, 48, 16  # ph = pw = 3
    ph = pw = input_size // patch_size
    kwargs = {
        "out_dim": out_dim,
        "input_size": input_size,
        "patch_size": patch_size,
        "model_id": model_id,
        "frame_target_mode": frame_target_mode,
    }
    if multicam == "per_camera":
        kwargs.update(
            multicam="per_camera",
            num_cameras=3 if camera_layout == "robotwin" else 2,
            camera_layout=camera_layout,
        )
    teacher = DINOv2Teacher(**kwargs)
    teacher.num_register_tokens = (
        0  # would normally be inferred from the backbone config
    )
    mock, state = _make_mock_backbone(out_dim, ph, pw)
    teacher._backbone_patch_grid = mock  # type: ignore[assignment]
    teacher.backbone = object()  # non-None so `_ensure_loaded` is a no-op
    return teacher, state


def _make_video(b: int = 1, t_rgb: int = 33, per_camera: bool = True):
    """A [b,3,T,H,W] video with a distinct constant per (frame, camera) -> unique crops."""
    h, w = 8, (16 if per_camera else 8)
    video = torch.zeros(b, 3, t_rgb, h, w)
    for i in range(t_rgb):
        if per_camera:
            video[:, :, i, :, : w // 2] = float(i)  # cam0
            video[:, :, i, :, w // 2 :] = float(i + 100)  # cam1
        else:
            video[:, :, i] = float(i)
    return video


def _make_robotwin_video(b: int = 1, t_rgb: int = 33) -> torch.Tensor:
    """A RoboTwin-layout video with distinct content per frame and camera crop."""
    video = torch.zeros(b, 3, t_rgb, 12, 10)
    for i in range(t_rgb):
        video[:, :, i, :8, :] = float(i)
        video[:, :, i, 8:, :5] = float(i + 100)
        video[:, :, i, 8:, 5:] = float(i + 200)
    return video


def _build_cache_from_mock(teacher, video, video_meta, cache_dir) -> None:
    """Populate ``cache_dir`` by running the SAME crop enumeration training uses.

    Driving ``_encode_with_backbone`` with a writer callable guarantees the cached
    keys are exactly the keys the cache-read path will request (same crops, same
    ``crop_sha256``), so the equivalence test isolates the cache plumbing.
    """
    writer = GridCacheWriter(
        cache_dir, teacher_cache_signature(teacher), rank=0, flush_rows=4
    )

    def writer_frames_to_grids(frames: torch.Tensor) -> torch.Tensor:
        grids = teacher._backbone_patch_grid(frames)  # the mock
        for i in range(frames.shape[0]):
            writer.add(crop_sha256(frames[i]), grids[i])
        return grids

    with torch.no_grad():
        teacher._encode_with_backbone(video, video_meta, writer_frames_to_grids)
    writer.close()


def _build_full_frame_cache_from_mock(teacher, video, cache_dir) -> None:
    """Mirror production precompute: cache every RGB frame before grouping."""
    writer = GridCacheWriter(
        cache_dir, teacher_cache_signature(teacher), rank=0, flush_rows=4
    )
    pending = []
    for frame_index in range(int(video.shape[2])):
        frame = video[:, :, frame_index]
        crops = (
            teacher._split_cameras(frame)
            if teacher.multicam == "per_camera"
            else [frame]
        )
        pending.extend(crops)
    frames = torch.cat(pending, dim=0)
    grids = teacher._backbone_patch_grid(frames)
    for frame, grid in zip(frames, grids):
        writer.add(crop_sha256(frame), grid)
    writer.close()


def _switch_to_cache_read(teacher, cache_dir, *, strict: bool = False) -> None:
    teacher.cache_mode = "read"
    teacher.cache_dir = str(cache_dir)
    teacher.cache_strict = strict
    teacher._grid_cache = None


# --------------------------------------------------------------------------- #
# Tests                                                                         #
# --------------------------------------------------------------------------- #
def test_writer_reader_round_trip_is_byte_identical() -> None:
    """A grid written by GridCacheWriter reads back byte-identical via GridCache."""
    teacher, _ = _build_teacher(multicam="whole")
    sig = teacher_cache_signature(teacher)
    grids = {}
    with tempfile.TemporaryDirectory() as d:
        writer = GridCacheWriter(d, sig, rank=0, flush_rows=2)
        for k in range(5):  # > flush_rows to exercise multiple shards
            key = f"{k:032x}"
            grid = torch.randn(8, 3, 3)
            grids[key] = grid
            writer.add(key, grid)
        writer.close()

        cache = GridCache(d, expected_signature=sig)
        assert len(cache) == 5
        for key, grid in grids.items():
            got = cache.get(key)
            assert got is not None
            assert torch.equal(got, grid), f"round-trip mismatch for {key}"
        assert cache.get("dead" * 8) is None  # absent key -> None


def test_letterbox_cache_signature_is_distinct_without_invalidating_legacy_stretch() -> None:
    """Stretch keeps the legacy signature; letterbox cannot read a stretch cache."""
    stretch = DINOv2Teacher(
        model_id="mock/dino",
        out_dim=8,
        input_size=48,
        patch_size=16,
    )
    letterbox = DINOv2Teacher(
        model_id="mock/dino",
        out_dim=8,
        input_size=48,
        patch_size=16,
        resize_mode="letterbox",
    )
    stretch_signature = teacher_cache_signature(stretch)
    letterbox_signature = teacher_cache_signature(letterbox)

    assert "teacher_specific" not in stretch_signature
    assert letterbox_signature["teacher_specific"] == {
        "resize_mode": "letterbox",
        "letterbox_value": [0.485, 0.456, 0.406],
    }
    assert letterbox_signature["preprocess"] == {
        "resize_mode": "letterbox",
        "letterbox_value": [0.485, 0.456, 0.406],
    }

    with tempfile.TemporaryDirectory() as directory:
        writer = GridCacheWriter(directory, stretch_signature)
        writer.close()
        with pytest.raises(ValueError, match="preprocess"):
            GridCache(
                directory,
                expected_signature=letterbox_signature,
                allow_missing_teacher_specific=True,
            )


def test_native_balanced_cache_signature_is_distinct_and_cache_fails_closed() -> None:
    """The current grid-cache schema must not guess a rectangular row's geometry."""
    teacher = DINOv3Teacher(
        model_id="mock/dinov3",
        out_dim=8,
        input_size=224,
        patch_size=16,
        resize_mode="native_balanced",
    )
    signature = teacher_cache_signature(teacher)

    assert signature["preprocess"] == {
        "resize_mode": "native_balanced",
        "shape_rule": "balanced_token_budget_v1",
        "interpolation": "bilinear",
        "max_token_budget_rel_error": 0.125,
    }
    assert signature["teacher_specific"]["resize_mode"] == "native_balanced"

    with tempfile.TemporaryDirectory() as directory:
        with pytest.raises(ValueError, match="shape-aware cache schema"):
            GridCacheWriter(directory, signature)

        Path(directory).mkdir(parents=True, exist_ok=True)
        (Path(directory) / "meta.json").write_text(
            json.dumps(signature), encoding="utf-8"
        )
        with pytest.raises(ValueError, match="shape-aware cache schema"):
            GridCache(directory, expected_signature=signature, require_complete=True)


def test_letterbox_rejects_legacy_dinov3_cache_even_with_attestation_bypass() -> None:
    """Strict preprocessing survives the DINOv3 legacy teacher-field exception."""
    stretch = DINOv3Teacher(model_id="mock/dinov3", resize_mode="stretch")
    letterbox = DINOv3Teacher(model_id="mock/dinov3", resize_mode="letterbox")
    legacy_stretch_signature = teacher_cache_signature(stretch)
    legacy_stretch_signature.pop("teacher_specific")
    letterbox_signature = teacher_cache_signature(letterbox)

    assert "resize_mode" in letterbox_signature["teacher_specific"]
    with tempfile.TemporaryDirectory() as directory:
        writer = GridCacheWriter(directory, legacy_stretch_signature)
        writer.close()
        with pytest.raises(ValueError, match="preprocess"):
            GridCache(
                directory,
                expected_signature=letterbox_signature,
                allow_missing_teacher_specific=True,
            )


def test_encode_cache_read_equals_online_per_camera() -> None:
    """cache-read `_encode` == online `_encode` (per_camera), bit-exact on CPU mock."""
    teacher, state = _build_teacher(multicam="per_camera")
    video = _make_video(per_camera=True)
    video_meta = {"grid_size": (9, 4, 8), "batch_size": 1}
    sample = {"video": video}

    z_online = teacher.encode(sample, video_meta)
    online_calls = state["calls"]

    with tempfile.TemporaryDirectory() as d:
        _build_cache_from_mock(teacher, video, video_meta, d)
        _switch_to_cache_read(teacher, d)
        calls_before = state["calls"]
        z_cache = teacher.encode(sample, video_meta)

    assert tuple(z_cache.shape) == tuple(z_online.shape)
    assert torch.equal(z_cache, z_online), "cache-read z_Φ differs from online z_Φ"
    assert online_calls > 0
    # Cache-read must NOT touch the backbone (every crop hit the cache).
    assert state["calls"] == calls_before, (
        "cache-read unexpectedly invoked the backbone"
    )


def test_encode_cache_read_equals_online_whole() -> None:
    """cache-read `_encode` == online `_encode` for multicam='whole' too."""
    teacher, state = _build_teacher(multicam="whole")
    video = _make_video(per_camera=False)
    video_meta = {"grid_size": (9, 3, 3), "batch_size": 1}
    sample = {"video": video}

    z_online = teacher.encode(sample, video_meta)
    with tempfile.TemporaryDirectory() as d:
        _build_cache_from_mock(teacher, video, video_meta, d)
        _switch_to_cache_read(teacher, d)
        z_cache = teacher.encode(sample, video_meta)

    assert torch.equal(z_cache, z_online)


def test_encode_cache_read_equals_online_robotwin_layout() -> None:
    """RoboTwin three-camera cache-read matches the online teacher exactly."""
    teacher, state = _build_teacher(camera_layout="robotwin")
    video = _make_robotwin_video()
    video_meta = {"grid_size": (9, 24, 20), "batch_size": 1}
    sample = {"video": video}

    z_online = teacher.encode(sample, video_meta)
    with tempfile.TemporaryDirectory() as d:
        _build_cache_from_mock(teacher, video, video_meta, d)
        _switch_to_cache_read(teacher, d, strict=True)
        calls_before = state["calls"]
        z_cache = teacher.encode(sample, video_meta)

    assert tuple(z_cache.shape) == (1, 9 * 24 * 20, 8)
    assert torch.equal(z_cache, z_online)
    assert state["calls"] == calls_before, (
        "RoboTwin cache-read unexpectedly hit the backbone"
    )


def test_signature_mismatch_is_rejected() -> None:
    """A cache built for a different teacher (model_id) is refused at read time."""
    teacher_a, _ = _build_teacher(multicam="whole", model_id="mock/teacher-A")
    video = _make_video(per_camera=False)
    video_meta = {"grid_size": (9, 3, 3), "batch_size": 1}

    with tempfile.TemporaryDirectory() as d:
        _build_cache_from_mock(teacher_a, video, video_meta, d)
        # A teacher with a DIFFERENT model_id must reject this cache.
        teacher_b, _ = _build_teacher(multicam="whole", model_id="mock/teacher-B")
        try:
            GridCache(d, expected_signature=teacher_cache_signature(teacher_b))
        except ValueError as exc:
            assert "signature mismatch" in str(exc).lower()
        else:  # pragma: no cover - defensive
            raise AssertionError("expected ValueError on signature mismatch")


def test_cache_miss_falls_back_to_backbone() -> None:
    """An absent key falls back to the live backbone (correct, not silently wrong)."""
    teacher, state = _build_teacher(multicam="whole")
    video_meta = {"grid_size": (9, 3, 3), "batch_size": 1}

    # Build the cache from a DIFFERENT video, then read with the original -> all miss.
    video_cached = _make_video(t_rgb=33, per_camera=False)
    video_query = _make_video(t_rgb=33, per_camera=False) + 0.5  # disjoint crop content
    sample = {"video": video_query}

    z_online = teacher.encode(sample, video_meta)
    with tempfile.TemporaryDirectory() as d:
        _build_cache_from_mock(teacher, video_cached, video_meta, d)
        _switch_to_cache_read(teacher, d)
        calls_before = state["calls"]
        z_cache = teacher.encode(sample, video_meta)

    # Fallback ran the backbone and produced the correct (== online) features.
    assert state["calls"] > calls_before, "miss did not fall back to the backbone"
    assert torch.equal(z_cache, z_online)


def test_strict_cache_miss_fails_without_backbone_fallback() -> None:
    """Production strict mode treats any absent crop as protocol corruption."""
    teacher, state = _build_teacher(multicam="whole")
    video_meta = {"grid_size": (9, 3, 3), "batch_size": 1}
    video_cached = _make_video(t_rgb=33, per_camera=False)
    video_query = video_cached + 0.5

    with tempfile.TemporaryDirectory() as d:
        _build_cache_from_mock(teacher, video_cached, video_meta, d)
        _switch_to_cache_read(teacher, d, strict=True)
        calls_before = state["calls"]
        with pytest.raises(RuntimeError, match="Strict teacher grid cache MISS"):
            teacher.encode({"video": video_query}, video_meta)

    assert state["calls"] == calls_before


def test_encode_cache_read_equals_online_batch2() -> None:
    """B>1: each (sample, frame, camera) row hashes/gathers independently (no mis-pairing).

    The two batch rows carry DISJOINT content (row 1 offset by +1000) so a sample/frame
    mis-pairing in the cat(dim=0)/chunk regrouping would change z and fail torch.equal.
    """
    teacher, state = _build_teacher(multicam="per_camera")
    video = _make_video(b=2, per_camera=True)
    video[1] = video[1] + 1000.0  # make sample 1 distinct from sample 0
    video_meta = {"grid_size": (9, 4, 8), "batch_size": 2}
    sample = {"video": video}

    z_online = teacher.encode(sample, video_meta)
    with tempfile.TemporaryDirectory() as d:
        _build_cache_from_mock(teacher, video, video_meta, d)
        _switch_to_cache_read(teacher, d, strict=True)
        calls_before = state["calls"]
        z_cache = teacher.encode(sample, video_meta)

    assert tuple(z_cache.shape) == (2, 9 * 4 * 8, 8)
    assert torch.equal(z_cache, z_online), "B>1 cache-read mis-pairs sample/frame rows"
    assert state["calls"] == calls_before, (
        "B>1 cache-read unexpectedly hit the backbone"
    )


def _build_siglip_teacher(model_id: str = "mock/siglip"):
    """A SiglipTeacher (subclass) with its backbone monkeypatched to a deterministic mock."""
    from vr4wam.research.injection.teachers.siglip import SiglipTeacher

    out_dim, input_size, patch_size = 8, 48, 16  # ph = pw = 3
    ph = pw = input_size // patch_size
    teacher = SiglipTeacher(
        model_id=model_id,
        out_dim=out_dim,
        input_size=input_size,
        patch_size=patch_size,
        multicam="per_camera",
        num_cameras=2,
        camera_layout="horizontal",
    )
    teacher.num_register_tokens = 0
    mock, state = _make_mock_backbone(out_dim, ph, pw)
    teacher._backbone_patch_grid = mock  # type: ignore[assignment]
    teacher.backbone = object()
    return teacher, state


def test_siglip_subclass_cache_read_equals_online() -> None:
    """SigLIP inherits the cache logic via **kwargs: cache-read == online (per_camera)."""
    teacher, state = _build_siglip_teacher()
    video = _make_video(per_camera=True)
    video_meta = {"grid_size": (9, 4, 8), "batch_size": 1}
    sample = {"video": video}

    z_online = teacher.encode(sample, video_meta)
    with tempfile.TemporaryDirectory() as d:
        _build_cache_from_mock(teacher, video, video_meta, d)
        _switch_to_cache_read(teacher, d)
        calls_before = state["calls"]
        z_cache = teacher.encode(sample, video_meta)

    assert torch.equal(z_cache, z_online)
    assert state["calls"] == calls_before


def _build_dinov3_teacher(
    model_id: str = "mock/dinov3",
    *,
    arch: str = "dinov3_vitl16",
    compute_dtype: str = "float32",
    cache_model_fingerprint: str = "",
    cache_source_fingerprint: str = "",
):
    """A DINOv3Teacher (DINOv2 subclass) with its backbone monkeypatched to a deterministic mock."""
    from vr4wam.research.injection.teachers.dinov3 import DINOv3Teacher

    out_dim, input_size, patch_size = 8, 48, 16  # ph = pw = 3 (DINOv3 patch_size = 16)
    ph = pw = input_size // patch_size
    teacher = DINOv3Teacher(
        model_id=model_id,
        out_dim=out_dim,
        input_size=input_size,
        patch_size=patch_size,
        arch=arch,
        compute_dtype=compute_dtype,
        cache_model_fingerprint=cache_model_fingerprint,
        cache_source_fingerprint=cache_source_fingerprint,
        multicam="per_camera",
        num_cameras=2,
        camera_layout="horizontal",
    )
    teacher.num_register_tokens = 0
    mock, state = _make_mock_backbone(out_dim, ph, pw)
    teacher._backbone_patch_grid = mock  # type: ignore[assignment]
    teacher.backbone = object()
    return teacher, state


@pytest.mark.parametrize(
    ("changed_field", "teacher_kwargs"),
    [
        ("arch", {"arch": "dinov3_vitb16"}),
        ("compute_dtype", {"compute_dtype": "bfloat16"}),
    ],
)
def test_dinov3_teacher_specific_signature_mismatch_is_rejected(
    changed_field: str, teacher_kwargs: dict
) -> None:
    """DINOv3 arch/dtype changes cannot reuse a numerically different cache."""
    source, _ = _build_dinov3_teacher()
    target, _ = _build_dinov3_teacher(**teacher_kwargs)
    signature = teacher_cache_signature(source)
    assert signature["teacher_specific"] == {
        "arch": "dinov3_vitl16",
        "compute_dtype": "float32",
    }

    with tempfile.TemporaryDirectory() as d:
        writer = GridCacheWriter(d, signature)
        writer.add("a" * 32, torch.ones(8, 3, 3))
        writer.close()
        with pytest.raises(ValueError, match=f"teacher_specific.*{changed_field}"):
            GridCache(d, expected_signature=teacher_cache_signature(target))


def test_dinov3_artifact_fingerprints_are_signed_and_enforced() -> None:
    source, _ = _build_dinov3_teacher(
        cache_model_fingerprint="weights-v1",
        cache_source_fingerprint="source-v1",
    )
    target, _ = _build_dinov3_teacher(
        cache_model_fingerprint="weights-v2",
        cache_source_fingerprint="source-v1",
    )
    signature = teacher_cache_signature(source)
    assert signature["teacher_specific"]["cache_model_fingerprint"] == "weights-v1"
    assert signature["teacher_specific"]["cache_source_fingerprint"] == "source-v1"

    with tempfile.TemporaryDirectory() as directory:
        writer = GridCacheWriter(directory, signature)
        writer.add("a" * 32, torch.ones(8, 3, 3))
        writer.close()
        with pytest.raises(ValueError, match="cache_model_fingerprint"):
            GridCache(
                directory,
                expected_signature=teacher_cache_signature(target),
            )


def test_grid_cache_writer_rejects_existing_different_meta() -> None:
    teacher, _ = _build_dinov3_teacher(cache_model_fingerprint="weights-v1")
    signature = teacher_cache_signature(teacher)
    with tempfile.TemporaryDirectory() as directory:
        GridCacheWriter(directory, signature)
        changed = dict(signature)
        changed["model_id"] = "different/model"
        with pytest.raises(ValueError, match="different meta.json"):
            GridCacheWriter(directory, changed)


def test_legacy_dinov3_signature_always_needs_explicit_attestation() -> None:
    """Legacy reads need an explicit opt-in independent of completion strictness."""
    teacher, _ = _build_dinov3_teacher()
    signature = teacher_cache_signature(teacher)
    with tempfile.TemporaryDirectory() as d:
        writer = GridCacheWriter(d, signature)
        writer.add("a" * 32, torch.ones(8, 3, 3))
        writer.close()
        meta_path = Path(d) / "meta.json"
        legacy_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        del legacy_meta["teacher_specific"]
        meta_path.write_text(json.dumps(legacy_meta), encoding="utf-8")

        with pytest.raises(ValueError, match="teacher_specific"):
            GridCache(d, expected_signature=signature)
        with pytest.raises(ValueError, match="teacher_specific"):
            GridCache(d, expected_signature=signature, require_complete=True)
        assert (
            len(
                GridCache(
                    d,
                    expected_signature=signature,
                    allow_missing_teacher_specific=True,
                )
            )
            == 1
        )
        assert (
            len(
                GridCache(
                    d,
                    expected_signature=signature,
                    require_complete=True,
                    allow_missing_teacher_specific=True,
                )
            )
            == 1
        )


def test_legacy_signature_attestation_does_not_allow_known_mismatch() -> None:
    """The opt-in only covers an absent field, never a present conflicting value."""
    source, _ = _build_dinov3_teacher()
    target, _ = _build_dinov3_teacher(compute_dtype="bfloat16")
    with tempfile.TemporaryDirectory() as d:
        writer = GridCacheWriter(d, teacher_cache_signature(source))
        writer.add("a" * 32, torch.ones(8, 3, 3))
        writer.close()
        with pytest.raises(ValueError, match="teacher_specific.*compute_dtype"):
            GridCache(
                d,
                expected_signature=teacher_cache_signature(target),
                require_complete=True,
                allow_missing_teacher_specific=True,
            )


def test_dinov3_subclass_cache_read_equals_online() -> None:
    """DINOv3 (cacheable per-frame semantic teacher) inherits the cache logic: cache-read == online."""
    teacher, state = _build_dinov3_teacher()
    video = _make_video(per_camera=True)
    video_meta = {"grid_size": (9, 4, 8), "batch_size": 1}
    sample = {"video": video}

    z_online = teacher.encode(sample, video_meta)
    with tempfile.TemporaryDirectory() as d:
        _build_cache_from_mock(teacher, video, video_meta, d)
        _switch_to_cache_read(teacher, d, strict=True)
        calls_before = state["calls"]
        z_cache = teacher.encode(sample, video_meta)

    assert torch.equal(z_cache, z_online)
    assert state["calls"] == calls_before


@pytest.mark.parametrize("frame_target_mode", ["block_last", "block_mean"])
def test_full_frame_cache_covers_grouped_dino_targets(frame_target_mode: str) -> None:
    """One full-frame cache is exact for every post-cache temporal grouping."""
    teacher, state = _build_teacher(
        multicam="per_camera", frame_target_mode=frame_target_mode
    )
    video = _make_video(t_rgb=9, per_camera=True)
    video_meta = {"grid_size": (3, 4, 8), "batch_size": 1}
    sample = {"video": video}

    z_online = teacher.encode(sample, video_meta)
    with tempfile.TemporaryDirectory() as directory:
        _build_full_frame_cache_from_mock(teacher, video, directory)
        _switch_to_cache_read(teacher, directory, strict=True)
        calls_before = state["calls"]
        z_cache = teacher.encode(sample, video_meta)

    assert torch.equal(z_cache, z_online)
    assert state["calls"] == calls_before


def test_frame_target_mode_does_not_change_crop_cache_signature() -> None:
    signatures = {
        mode: teacher_cache_signature(
            _build_teacher(multicam="per_camera", frame_target_mode=mode)[0]
        )
        for mode in ("block_first", "block_last", "block_mean")
    }

    assert signatures["block_first"] == signatures["block_last"]
    assert signatures["block_first"] == signatures["block_mean"]


def test_dinov3_cache_rejected_by_dinov2_teacher() -> None:
    """A DINOv3 cache (patch_size=16 / teacher_class) is refused by a DINOv2 teacher — no cross-load."""
    dinov3, _ = _build_dinov3_teacher()
    video = _make_video(per_camera=True)
    video_meta = {"grid_size": (9, 4, 8), "batch_size": 1}
    with tempfile.TemporaryDirectory() as d:
        _build_cache_from_mock(dinov3, video, video_meta, d)
        dino2, _ = _build_teacher(multicam="per_camera")
        try:
            GridCache(d, expected_signature=teacher_cache_signature(dino2))
        except ValueError as exc:
            assert "signature mismatch" in str(exc).lower()
        else:  # pragma: no cover - defensive
            raise AssertionError(
                "expected ValueError when a DINOv2 teacher reads a DINOv3 cache"
            )


def test_cross_teacher_class_signature_rejected() -> None:
    """A DINOv2-built cache is refused by a SigLIP teacher (teacher_class discriminator)."""
    dino, _ = _build_teacher(multicam="per_camera")
    video = _make_video(per_camera=True)
    video_meta = {"grid_size": (9, 4, 8), "batch_size": 1}
    with tempfile.TemporaryDirectory() as d:
        _build_cache_from_mock(dino, video, video_meta, d)
        siglip, _ = _build_siglip_teacher()
        try:
            GridCache(d, expected_signature=teacher_cache_signature(siglip))
        except ValueError as exc:
            assert "signature mismatch" in str(exc).lower()
        else:  # pragma: no cover - defensive
            raise AssertionError(
                "expected ValueError when a SigLIP teacher reads a DINOv2 cache"
            )


def test_prepare_cache_opens_cache_without_loading_backbone() -> None:
    """prepare_cache() builds the reader but never triggers the backbone load."""
    teacher, _ = _build_teacher(multicam="whole")
    video = _make_video(per_camera=False)
    video_meta = {"grid_size": (9, 3, 3), "batch_size": 1}
    with tempfile.TemporaryDirectory() as d:
        _build_cache_from_mock(teacher, video, video_meta, d)
        reader, _ = _build_teacher(multicam="whole")
        reader.backbone = None  # production cache-read starts with NO backbone
        reader.cache_mode = "read"
        reader.cache_dir = str(d)
        reader.prepare_cache()
        assert reader._grid_cache is not None
        assert reader.backbone is None, "prepare_cache must NOT load the backbone"


def test_prepare_cache_rejects_non_read_mode() -> None:
    """prepare_cache() is only valid in cache_mode='read'."""
    teacher, _ = _build_teacher(multicam="whole")  # cache_mode defaults to 'off'
    try:
        teacher.prepare_cache()
    except RuntimeError:
        pass
    else:  # pragma: no cover - defensive
        raise AssertionError(
            "expected RuntimeError calling prepare_cache() with cache off"
        )


def test_ctor_read_mode_requires_cache_dir() -> None:
    """cache_mode='read' without cache_dir is rejected at construction."""
    try:
        DINOv2Teacher(
            out_dim=8, input_size=48, patch_size=16, cache_mode="read", cache_dir=None
        )
    except ValueError:
        pass
    else:  # pragma: no cover - defensive
        raise AssertionError(
            "expected ValueError for cache_mode='read' without cache_dir"
        )


def test_ctor_strict_cache_requires_read_mode() -> None:
    """Strictness cannot be configured while cache reads are disabled."""
    with pytest.raises(ValueError, match="cache_strict=true"):
        DINOv2Teacher(
            out_dim=8,
            input_size=48,
            patch_size=16,
            cache_mode="off",
            cache_strict=True,
        )


def test_ctor_legacy_attestation_requires_read_mode() -> None:
    """A legacy-cache attestation cannot leak into the default online config."""
    with pytest.raises(ValueError, match="cache_allow_missing_teacher_specific=true"):
        DINOv2Teacher(
            out_dim=8,
            input_size=48,
            patch_size=16,
            cache_mode="off",
            cache_allow_missing_teacher_specific=True,
        )


def test_gridcache_strict_completion_rejects_missing_rank() -> None:
    """A partial distributed precompute cannot open in production strict mode."""
    teacher, _ = _build_teacher(multicam="whole")
    with tempfile.TemporaryDirectory() as d:
        writer = GridCacheWriter(
            d, teacher_cache_signature(teacher), rank=0, world_size=2
        )
        writer.add("a" * 32, torch.ones(8, 3, 3))
        writer.close()

        with pytest.raises(
            ValueError, match=r"missing completion marker rank\(s\) \[1\]"
        ):
            GridCache(d, require_complete=True)


def test_gridcache_strict_completion_rejects_marker_row_mismatch() -> None:
    """Marker row counts must agree with the durable key/shard pairs."""
    teacher, _ = _build_teacher(multicam="whole")
    with tempfile.TemporaryDirectory() as d:
        writer = GridCacheWriter(d, teacher_cache_signature(teacher))
        writer.add("a" * 32, torch.ones(8, 3, 3))
        writer.close()
        marker_path = Path(d) / "done_r0.json"
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        marker["n_written"] += 1
        marker_path.write_text(json.dumps(marker), encoding="utf-8")

        with pytest.raises(
            ValueError, match="marker n_written=2 but keys contain 1 rows"
        ):
            GridCache(d, require_complete=True)


def test_gridcache_strict_open_rejects_torn_shard_rows() -> None:
    """The strict startup guard validates tensor rows, not only marker/key counts."""
    teacher, _ = _build_teacher(multicam="whole")
    with tempfile.TemporaryDirectory() as d:
        writer = GridCacheWriter(d, teacher_cache_signature(teacher), flush_rows=4)
        writer.add("a" * 32, torch.ones(8, 3, 3))
        writer.add("b" * 32, torch.ones(8, 3, 3))
        writer.close()
        torch.save(torch.ones(1, 8, 3, 3), Path(d) / "shard_r0_000000.pt")

        with pytest.raises(ValueError, match="has 1 rows.*has 2 keys"):
            GridCache(d, require_complete=True)


@pytest.mark.parametrize(
    ("replacement", "message"),
    [
        (torch.ones(1, 7, 3, 3), "has shape"),
        (torch.ones(1, 8, 3, 3, dtype=torch.bfloat16), "has dtype"),
    ],
)
def test_gridcache_strict_open_rejects_wrong_grid_contract(
    replacement: torch.Tensor, message: str
) -> None:
    """Strict startup validates the cached feature width/grid/dtype contract."""
    teacher, _ = _build_teacher(multicam="whole")
    with tempfile.TemporaryDirectory() as d:
        writer = GridCacheWriter(d, teacher_cache_signature(teacher))
        writer.add("a" * 32, torch.ones(8, 3, 3))
        writer.close()
        torch.save(replacement, Path(d) / "shard_r0_000000.pt")

        with pytest.raises(ValueError, match=message):
            GridCache(d, require_complete=True)


def test_gridcache_errors_on_missing_dir_meta_and_empty() -> None:
    """GridCache surfaces clear errors for missing dir / missing meta / empty cache."""
    teacher, _ = _build_teacher(multicam="whole")
    sig = teacher_cache_signature(teacher)

    # (a) missing dir -> FileNotFoundError
    try:
        GridCache("/nonexistent/teacher/cache/dir")
    except FileNotFoundError:
        pass
    else:  # pragma: no cover - defensive
        raise AssertionError("expected FileNotFoundError for a missing cache dir")

    with tempfile.TemporaryDirectory() as d:
        # (b) dir without meta.json -> FileNotFoundError
        try:
            GridCache(d)
        except FileNotFoundError:
            pass
        else:  # pragma: no cover - defensive
            raise AssertionError(
                "expected FileNotFoundError for a dir without meta.json"
            )

    with tempfile.TemporaryDirectory() as d:
        # (c) meta.json present but no shards (writer constructed, nothing added) -> ValueError
        GridCacheWriter(
            d, sig, rank=0
        ).close()  # writes meta + done marker, zero shards
        try:
            GridCache(d, expected_signature=sig)
        except ValueError:
            pass
        else:  # pragma: no cover - defensive
            raise AssertionError("expected ValueError for a meta-only (empty) cache")
