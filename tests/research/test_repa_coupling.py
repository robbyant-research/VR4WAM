# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""CPU-only unit tests for :class:`RepaCoupling` (the REPA coupling head ``C``).

These tests exercise the coupling in isolation — no teacher, no Wan model, no
DINOv2, no network. They pin the frozen :class:`Coupling` contract the seam
relies on: ``loss(tap_hidden, z_phi) -> (scalar Tensor, {"align_cos": float})``,
``drop_at_inference is True``, and that the ``neg_cos`` objective actually drives
the per-token cosine toward +1 (and ``-cos`` toward -1) when the projected
hidden states are aligned with the teacher features.
"""

from __future__ import annotations

import pytest
import torch

from vr4wam.research.injection.couplings.repa import RepaCoupling
from vr4wam.utils.logging_config import get_logger

logger = get_logger(__name__)


def test_repa_coupling_loss_returns_finite_scalar_and_align_cos() -> None:
    """``loss`` returns a finite scalar Tensor and an ``align_cos`` in [-1, 1]."""
    # Arrange: a small REPA head and random (grad-carrying) inputs on CPU.
    coupling = RepaCoupling(in_dim=32, out_dim=16, proj_hidden=24)
    tap_hidden = torch.randn(2, 5, 32, requires_grad=True)
    z_phi = torch.randn(2, 5, 16)

    # Act.
    raw, metrics = coupling.loss(tap_hidden, z_phi)

    # Assert: scalar, finite, differentiable, and a valid cosine metric.
    assert isinstance(raw, torch.Tensor)
    assert raw.ndim == 0
    assert torch.isfinite(raw).item()
    assert raw.requires_grad  # head is trainable -> raw carries grad
    assert coupling.drop_at_inference is True
    assert "align_cos" in metrics
    assert isinstance(metrics["align_cos"], float)
    assert -1.0 - 1e-5 <= metrics["align_cos"] <= 1.0 + 1e-5


def test_repa_coupling_loss_is_backprop_safe() -> None:
    """``raw.backward()`` populates grads on the projection head (and not the teacher)."""
    # Arrange.
    coupling = RepaCoupling(in_dim=32, out_dim=16, proj_hidden=24)
    tap_hidden = torch.randn(2, 5, 32, requires_grad=True)
    z_phi = torch.randn(2, 5, 16)  # frozen teacher features: no grad

    # Act.
    raw, _ = coupling.loss(tap_hidden, z_phi)
    raw.backward()

    # Assert: gradient flows into the head params and back to the tap hidden.
    grads = [p.grad for p in coupling.parameters()]
    assert any(g is not None and torch.isfinite(g).all() for g in grads)
    assert tap_hidden.grad is not None
    assert z_phi.grad is None  # teacher features stay frozen


def test_repa_linear_projector_is_weaker_and_backprop_safe() -> None:
    """The weak-head ablation is one Linear with fewer parameters and valid grads."""
    mlp = RepaCoupling(in_dim=32, out_dim=16, proj_hidden=24)
    linear = RepaCoupling(
        in_dim=32,
        out_dim=16,
        proj_hidden=24,
        proj_type="linear",
    )
    tap_hidden = torch.randn(2, 5, 32, requires_grad=True)
    z_phi = torch.randn(2, 5, 16)

    raw, _ = linear.loss(tap_hidden, z_phi)
    raw.backward()

    assert mlp.proj_type == "mlp"
    assert isinstance(mlp.proj, torch.nn.Sequential)
    assert set(mlp.state_dict()) == {
        "proj.0.weight",
        "proj.0.bias",
        "proj.2.weight",
        "proj.2.bias",
    }
    assert linear.proj_type == "linear"
    assert isinstance(linear.proj, torch.nn.Linear)
    assert sum(p.numel() for p in linear.parameters()) < sum(
        p.numel() for p in mlp.parameters()
    )
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in linear.parameters()
    )
    assert tap_hidden.grad is not None


def test_repa_invalid_projector_type_raises() -> None:
    """A misspelled projector ablation fails before training starts."""
    import pytest

    with pytest.raises(ValueError, match="proj_type"):
        RepaCoupling(in_dim=32, out_dim=16, proj_type="small")


def test_repa_coupling_neg_cos_rewards_alignment() -> None:
    """Identical normalized projection/teacher dirs push cos -> +1 / -cos -> -1.

    The REPA head is an MLP, so we cannot make ``proj(h) == z`` exactly without
    training; instead we contrast the *optimisation direction*: following the
    negative gradient of the ``neg_cos`` loss must increase the mean cosine
    (i.e. decrease ``-cos``), confirming the objective rewards alignment. We pick
    the step size by a tiny backtracking line search so the test asserts the
    descent *direction* is correct without depending on a hand-tuned lr (a
    first-order step along ``-grad`` is guaranteed to decrease a smooth loss for
    small enough η, since ``f(θ-η∇) ≈ f(θ) - η‖∇‖²``).
    """
    # Arrange: fix the seed so the random head + inputs are deterministic.
    torch.manual_seed(0)
    coupling = RepaCoupling(in_dim=16, out_dim=16, proj_hidden=16, loss_form="neg_cos")
    h = torch.randn(4, 7, 16)
    z = torch.randn(4, 7, 16)

    raw_before, metrics_before = coupling.loss(h, z)
    # neg_cos == -align_cos by construction (within float tolerance).
    assert abs(raw_before.item() + metrics_before["align_cos"]) < 1e-5

    coupling.zero_grad()
    raw_before.backward()
    grads = [p.grad.detach().clone() for p in coupling.parameters()]
    grad_sq = sum(float((g * g).sum()) for g in grads)
    assert grad_sq > 0.0  # non-degenerate: there IS a descent direction

    # Act: backtracking line search along -grad until -cos strictly decreases.
    raw_after = None
    metrics_after = None
    for lr in (1.0, 0.1, 1e-2, 1e-3, 1e-4):
        with torch.no_grad():
            for p, g in zip(coupling.parameters(), grads):
                p.add_(g, alpha=-lr)  # step along the negative gradient
            raw_try, metrics_try = coupling.loss(h, z)
            for p, g in zip(coupling.parameters(), grads):
                p.add_(g, alpha=lr)  # undo, so each lr is tested from the same θ
        if raw_try.item() < raw_before.item():
            raw_after, metrics_after = raw_try, metrics_try
            break

    # Assert: some small step along -grad lowered -cos and raised the cosine.
    assert raw_after is not None, "no descent step decreased the neg_cos loss"
    assert raw_after.item() < raw_before.item()
    assert metrics_after["align_cos"] > metrics_before["align_cos"]
    assert abs(raw_after.item() + metrics_after["align_cos"]) < 1e-5


def test_repa_coupling_perfectly_aligned_inputs_give_cos_one() -> None:
    """When the head is the identity and z == proj(h), ``align_cos`` is ~ +1.

    We bypass the random MLP by aligning the teacher features to the head's
    *actual* output for a fixed input, so the per-token cosine is exactly 1 and
    ``neg_cos`` is exactly -1 — the alignment optimum.
    """
    # Arrange.
    coupling = RepaCoupling(in_dim=8, out_dim=8, proj_hidden=8, loss_form="neg_cos")
    h = torch.randn(3, 4, 8)
    # Teacher = the head's own (detached) projection -> perfect per-token match.
    with torch.no_grad():
        z = coupling.proj(h.float())

    # Act.
    raw, metrics = coupling.loss(h, z)

    # Assert: cosine saturates at +1 and neg_cos at -1.
    assert abs(metrics["align_cos"] - 1.0) < 1e-4
    assert abs(raw.item() + 1.0) < 1e-4


# --------------------------------------------------------------------------- #
# align_views - layout-aware multi-camera supervision                          #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "align_views,expected_tokens_per_frame",
    [
        ("main", 80),
        ("left_wrist", 20),
        ("right_wrist", 20),
        ("wrists", 40),
    ],
)
def test_repa_robotwin_view_mask_selects_named_camera_region(
    align_views: str,
    expected_tokens_per_frame: int,
) -> None:
    """RoboTwin view names select main/left-wrist/right-wrist token regions."""
    f, h, w = 2, 12, 10
    top_h, half_w = 2 * h // 3, w // 2
    coupling = RepaCoupling(
        in_dim=8,
        out_dim=8,
        proj_hidden=8,
        align_views=align_views,
        camera_layout="robotwin",
        num_cameras=3,
    )

    mask = coupling._view_mask((f, h, w), torch.zeros(1, f * h * w, 8))

    assert mask is not None
    per_frame = mask.reshape(f, h, w)
    assert torch.equal(per_frame[0], per_frame[1])
    assert int(per_frame[0].sum()) == expected_tokens_per_frame
    if align_views == "main":
        assert per_frame[:, :top_h].all()
        assert not per_frame[:, top_h:].any()
    elif align_views == "left_wrist":
        assert per_frame[:, top_h:, :half_w].all()
        assert not per_frame[:, :top_h].any()
        assert not per_frame[:, top_h:, half_w:].any()
    elif align_views == "right_wrist":
        assert per_frame[:, top_h:, half_w:].all()
        assert not per_frame[:, :top_h].any()
        assert not per_frame[:, top_h:, :half_w].any()
    else:
        assert per_frame[:, top_h:].all()
        assert not per_frame[:, :top_h].any()


def test_repa_robotwin_rejects_ambiguous_left_right_aliases() -> None:
    """RoboTwin must use explicit wrist names instead of canvas-half aliases."""
    with pytest.raises(ValueError, match="ambiguous or invalid.*left_wrist"):
        RepaCoupling(
            in_dim=8,
            out_dim=8,
            proj_hidden=8,
            align_views="left",
            camera_layout="robotwin",
            num_cameras=3,
        )


def test_repa_robotwin_both_keeps_pre_fix_loss_bit_identical() -> None:
    """Layout metadata is inert when all camera regions are aligned."""
    torch.manual_seed(8)
    robotwin = RepaCoupling(
        in_dim=16,
        out_dim=8,
        proj_hidden=12,
        align_views="both",
        camera_layout="robotwin",
        num_cameras=3,
    )
    legacy = RepaCoupling(in_dim=16, out_dim=8, proj_hidden=12)
    legacy.load_state_dict(robotwin.state_dict())
    tap_hidden = torch.randn(2, 72, 16)
    z_phi = torch.randn(2, 72, 8)

    robotwin_loss, robotwin_metrics = robotwin.loss(
        tap_hidden, z_phi, grid_size=(3, 6, 4)
    )
    legacy_loss, legacy_metrics = legacy.loss(
        tap_hidden, z_phi, grid_size=(3, 6, 4)
    )

    assert torch.equal(robotwin_loss, legacy_loss)
    assert robotwin_metrics == legacy_metrics


# --------------------------------------------------------------------------- #
# align_frames — temporal twin of align_views (future-frame knob)  #
# --------------------------------------------------------------------------- #
def _twin_couplings(**kw):
    """A knobbed coupling and a plain-'all' twin sharing identical head weights."""
    knobbed = RepaCoupling(in_dim=32, out_dim=16, proj_hidden=24, **kw)
    plain = RepaCoupling(in_dim=32, out_dim=16, proj_hidden=24)
    plain.load_state_dict(knobbed.state_dict())
    return knobbed, plain


def test_repa_align_frames_first_equals_manual_frame0_mask() -> None:
    """align_frames='first' == masking every token outside latent frame 0 by hand."""
    torch.manual_seed(0)
    f, h, w = 3, 2, 2
    n = f * h * w
    tap_hidden = torch.randn(2, n, 32)
    z_phi = torch.randn(2, n, 16)
    first, plain = _twin_couplings(align_frames="first")

    raw_first, m_first = first.loss(tap_hidden, z_phi, grid_size=(f, h, w))
    manual = torch.zeros(1, n, dtype=torch.bool)
    manual[:, : h * w] = True  # (f h w) flattening -> frame 0 is the leading h*w block
    raw_manual, m_manual = plain.loss(
        tap_hidden, z_phi, valid_mask=manual, grid_size=(f, h, w)
    )

    assert torch.allclose(raw_first, raw_manual, atol=1e-6)
    assert abs(m_first["align_cos"] - m_manual["align_cos"]) < 1e-6


def test_repa_align_frames_future_equals_manual_nonzero_frame_mask() -> None:
    """align_frames='future' keeps exactly latent frames 1..f-1."""
    torch.manual_seed(4)
    f, h, w = 3, 2, 2
    n = f * h * w
    tap_hidden = torch.randn(2, n, 32)
    z_phi = torch.randn(2, n, 16)
    future, plain = _twin_couplings(align_frames="future")

    raw_future, m_future = future.loss(tap_hidden, z_phi, grid_size=(f, h, w))
    manual = torch.ones(1, n, dtype=torch.bool)
    manual[:, : h * w] = False
    raw_manual, m_manual = plain.loss(
        tap_hidden, z_phi, valid_mask=manual, grid_size=(f, h, w)
    )

    assert torch.allclose(raw_future, raw_manual, atol=1e-6)
    assert abs(m_future["align_cos"] - m_manual["align_cos"]) < 1e-6


def test_repa_align_frames_future_requires_temporal_grid() -> None:
    """Future-only alignment fails closed when the temporal partition is unknowable."""
    import pytest

    future = RepaCoupling(in_dim=32, out_dim=16, proj_hidden=24, align_frames="future")
    tap_hidden = torch.randn(1, 8, 32)
    z_phi = torch.randn(1, 8, 16)

    with pytest.raises(ValueError, match="requires grid_size"):
        future.loss(tap_hidden, z_phi, grid_size=None)
    with pytest.raises(ValueError, match="at least two latent frames"):
        future.loss(tap_hidden, z_phi, grid_size=(1, 2, 4))


def test_repa_align_frames_all_is_inert_default() -> None:
    """Default == explicit 'all' == the pre-knob loss (bit-identical, no grid needed)."""
    torch.manual_seed(1)
    tap_hidden = torch.randn(2, 12, 32)
    z_phi = torch.randn(2, 12, 16)
    explicit, plain = _twin_couplings(align_frames="all")

    raw_explicit, _ = explicit.loss(tap_hidden, z_phi)
    raw_plain, _ = plain.loss(tap_hidden, z_phi)

    assert plain.align_frames == "all"  # the default
    assert torch.equal(raw_explicit, raw_plain)


def test_repa_align_frames_composes_with_align_views() -> None:
    """first+left == manual mask of (frame-0 block ∩ left camera half): masks AND."""
    torch.manual_seed(2)
    f, h, w = 2, 2, 4  # left half = w-cols [0, 1]
    n = f * h * w
    tap_hidden = torch.randn(1, n, 32)
    z_phi = torch.randn(1, n, 16)
    both, plain = _twin_couplings(align_frames="first", align_views="left")

    raw_both, _ = both.loss(tap_hidden, z_phi, grid_size=(f, h, w))
    manual = torch.zeros(f, h, w, dtype=torch.bool)
    manual[0, :, : w // 2] = True
    raw_manual, _ = plain.loss(
        tap_hidden, z_phi, valid_mask=manual.reshape(1, n), grid_size=(f, h, w)
    )

    assert torch.allclose(raw_both, raw_manual, atol=1e-6)


def test_repa_align_frames_missing_grid_size_falls_back_to_all_frames() -> None:
    """No grid_size -> warn and align all frames (never crash a training step)."""
    torch.manual_seed(3)
    tap_hidden = torch.randn(2, 12, 32)
    z_phi = torch.randn(2, 12, 16)
    first, plain = _twin_couplings(align_frames="first")

    raw_first, _ = first.loss(tap_hidden, z_phi, grid_size=None)
    raw_plain, _ = plain.loss(tap_hidden, z_phi, grid_size=None)

    assert torch.equal(raw_first, raw_plain)


def test_repa_align_frames_invalid_value_raises() -> None:
    """Typos fail at construction, not silently mid-train."""
    import pytest

    with pytest.raises(ValueError, match="align_frames"):
        RepaCoupling(in_dim=32, out_dim=16, proj_hidden=24, align_frames="frame0")
