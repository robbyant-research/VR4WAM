# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Unit checks for the partial-depth action-expert seam (`mot_layer_indices`).

Tiny-dims, CPU-runnable (no Wan weights): ``flash_attention`` is plain SDPA in
compatibility mode, so ``MoT`` runs anywhere torch does. This file checks the
*mapped* path's correctness:

1. config validation (ActionDiT / MoT reject malformed maps; the released
   equal-num-layers contract is untouched for unmapped experts);
2. **joint forward ≡ prefill + cached-action** on a mapped expert — the
   training-vs-inference consistency the eval depends on (a wrong cache index
   would silently break every rollout);
3. the video path is independent of the action expert (uncond mask), mapped or
   not — so skipping action at a layer cannot perturb video;
4. the unmapped (baseline) cache path is unchanged by the loop rewrite;
5. the backbone script's action→video key mapping.

Run: ``pytest tests/research/test_action_layer_map.py -v`` (CPU ok).
"""

from __future__ import annotations

import importlib.util
import os

import pytest

try:  # torch may be absent in a docs-only / lint env; skip the whole module then.
    import torch
except Exception:  # pragma: no cover - environment guard
    torch = None  # type: ignore[assignment]

pytestmark = pytest.mark.skipif(torch is None, reason="torch not installed")

if torch is not None:
    from vr4wam.models.wan22.action_dit import ActionDiT
    from vr4wam.models.wan22.mot import MoT

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# Tiny shared dims: heads/head_dim must match across experts (joint-attention contract).
_HIDDEN = 32
_HEADS = 2
_HEAD_DIM = 8
_ACTION_DIM = 5
_TEXT_DIM = 16


def _tiny_expert(num_layers: int, mot_layer_indices=None) -> "ActionDiT":
    """A tiny ActionDiT doubling as either expert (MoT only needs blocks/heads/head_dim)."""
    return ActionDiT(
        hidden_dim=_HIDDEN,
        action_dim=_ACTION_DIM,
        ffn_dim=2 * _HIDDEN,
        text_dim=_TEXT_DIM,
        freq_dim=32,
        eps=1e-6,
        num_heads=_HEADS,
        attn_head_dim=_HEAD_DIM,
        num_layers=num_layers,
        use_gradient_checkpointing=False,
        mot_layer_indices=mot_layer_indices,
    )


def _pre(expert: "ActionDiT", seq_len: int, seed: int):
    """Deterministic pre_dit state (tokens/freqs/t_mod/context payload) for one expert."""
    g = torch.Generator().manual_seed(seed)
    tokens = torch.randn(1, seq_len, _ACTION_DIM, generator=g)
    context = torch.randn(1, 3, _TEXT_DIM, generator=g)
    return expert.pre_dit(
        action_tokens=tokens,
        timestep=torch.zeros(1),
        context=context,
    )


def _uncond_mask(video_len: int, action_len: int) -> torch.Tensor:
    """VR4WAM-uncond-shaped joint mask: video never attends action (video block dense here)."""
    total = video_len + action_len
    mask = torch.zeros((total, total), dtype=torch.bool)
    mask[:video_len, :video_len] = True  # video -> video
    mask[video_len:, video_len:] = True  # action -> action
    mask[video_len:, :video_len] = True  # action -> video
    return mask


def _run_joint(mot: "MoT", vpre, apre, mask):
    return mot(
        embeds_all={"video": vpre["tokens"], "action": apre["tokens"]},
        attention_mask=mask,
        freqs_all={"video": vpre["freqs"], "action": apre["freqs"]},
        context_all={
            "video": {"context": vpre["context"], "mask": vpre["context_mask"]},
            "action": {"context": apre["context"], "mask": apre["context_mask"]},
        },
        t_mod_all={"video": vpre["t_mod"], "action": apre["t_mod"]},
    )


def _run_cached(mot: "MoT", vpre, apre, mask, video_len: int):
    kv = mot.prefill_video_cache(
        video_tokens=vpre["tokens"],
        video_freqs=vpre["freqs"],
        video_t_mod=vpre["t_mod"],
        video_context_payload={"context": vpre["context"], "mask": vpre["context_mask"]},
        video_attention_mask=mask[:video_len, :video_len],
    )
    return mot.forward_action_with_video_cache(
        action_tokens=apre["tokens"],
        action_freqs=apre["freqs"],
        action_t_mod=apre["t_mod"],
        action_context_payload={"context": apre["context"], "mask": apre["context_mask"]},
        video_kv_cache=kv,
        attention_mask=mask,
        video_seq_len=video_len,
    )


# ---------------------------------------------------------------- validation


def test_action_dit_layer_map_wrong_length_raises():
    """len(mot_layer_indices) must equal num_layers."""
    with pytest.raises(ValueError, match="length must equal"):
        _tiny_expert(2, mot_layer_indices=[1, 2, 3])


def test_action_dit_layer_map_not_increasing_raises():
    """mot_layer_indices must be strictly increasing."""
    with pytest.raises(ValueError, match="strictly increasing"):
        _tiny_expert(2, mot_layer_indices=[3, 1])


def test_mot_unequal_layers_without_map_still_raises():
    """The released equal-num-layers contract is untouched for unmapped experts."""
    with pytest.raises(ValueError, match="same number of layers"):
        MoT(
            mixtures={"video": _tiny_expert(4), "action": _tiny_expert(2)},
            mot_checkpoint_mixed_attn=False,
        )


def test_mot_layer_map_out_of_range_raises():
    """Map entries must fit inside the reference expert's depth."""
    with pytest.raises(ValueError, match="must lie in"):
        MoT(
            mixtures={"video": _tiny_expert(4), "action": _tiny_expert(2, mot_layer_indices=[1, 5])},
            mot_checkpoint_mixed_attn=False,
        )


def test_mot_reference_expert_with_map_raises():
    """The first (reference) expert defines MoT depth and must stay unmapped."""
    with pytest.raises(ValueError, match="Reference expert"):
        MoT(
            mixtures={"video": _tiny_expert(4, mot_layer_indices=[0, 1, 2, 3]), "action": _tiny_expert(4)},
            mot_checkpoint_mixed_attn=False,
        )


# ---------------------------------------------------------- mapped correctness


@pytest.mark.parametrize("layer_map", [[1, 3], [2, 3], [0, 1]])
def test_mapped_joint_forward_matches_cached_action(layer_map):
    """Training path (joint forward) ≡ eval path (prefill + cached action) for a MAPPED expert.

    This is the invariant the LIBERO eval rides on: `forward_action_with_video_cache` must read
    the video K/V of exactly the layers the mapped action expert joined during the joint forward.
    (Video never attends action under the uncond mask, so the two paths are numerically equal.)
    """
    torch.manual_seed(0)
    video = _tiny_expert(4).eval()
    action = _tiny_expert(2, mot_layer_indices=layer_map).eval()
    mot = MoT(mixtures={"video": video, "action": action}, mot_checkpoint_mixed_attn=False).eval()

    video_len, action_len = 7, 3
    vpre = _pre(video, video_len, seed=0)
    apre = _pre(action, action_len, seed=1)
    mask = _uncond_mask(video_len, action_len)

    with torch.no_grad():
        joint = _run_joint(mot, vpre, apre, mask)
        cached = _run_cached(mot, vpre, apre, mask, video_len)

    assert cached.shape == joint["action"].shape
    torch.testing.assert_close(cached, joint["action"], rtol=1e-4, atol=1e-5)


def test_mapped_video_path_independent_of_action():
    """Under the uncond mask the video tokens must not depend on the action expert at all —
    which is what makes skipping action at unmapped layers a video-no-op."""
    torch.manual_seed(0)
    video = _tiny_expert(4).eval()
    action = _tiny_expert(2, mot_layer_indices=[1, 3]).eval()
    mot = MoT(mixtures={"video": video, "action": action}, mot_checkpoint_mixed_attn=False).eval()

    video_len, action_len = 7, 3
    vpre = _pre(video, video_len, seed=0)
    mask = _uncond_mask(video_len, action_len)

    with torch.no_grad():
        out_a = _run_joint(mot, vpre, _pre(action, action_len, seed=1), mask)
        out_b = _run_joint(mot, vpre, _pre(action, action_len, seed=2), mask)

    torch.testing.assert_close(out_a["video"], out_b["video"], rtol=0.0, atol=0.0)


def test_unmapped_cache_path_unchanged():
    """Baseline guard for the loop rewrite: dense (unmapped) joint forward ≡ prefill + cached action."""
    torch.manual_seed(0)
    video = _tiny_expert(3).eval()
    action = _tiny_expert(3).eval()
    mot = MoT(mixtures={"video": video, "action": action}, mot_checkpoint_mixed_attn=False).eval()

    video_len, action_len = 6, 2
    vpre = _pre(video, video_len, seed=0)
    apre = _pre(action, action_len, seed=1)
    mask = _uncond_mask(video_len, action_len)

    with torch.no_grad():
        joint = _run_joint(mot, vpre, apre, mask)
        cached = _run_cached(mot, vpre, apre, mask, video_len)

    torch.testing.assert_close(cached, joint["action"], rtol=1e-4, atol=1e-5)


# ------------------------------------------------------------ backbone script


def _load_preprocess_module():
    path = os.path.join(_REPO_ROOT, "scripts", "preprocess_action_dit_backbone.py")
    spec = importlib.util.spec_from_file_location("preprocess_action_dit_backbone", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def test_backbone_key_mapping():
    """Action block j sources video block video_layer_map[j]; non-block keys pass through."""
    mod = _load_preprocess_module()
    assert mod._map_backbone_key_to_video("blocks.2.ffn.0.weight", [1, 3, 5]) == "blocks.5.ffn.0.weight"
    assert mod._map_backbone_key_to_video("blocks.0.norm1.weight", [1, 3, 5]) == "blocks.1.norm1.weight"
    assert mod._map_backbone_key_to_video("time_embedding.0.weight", [1, 3, 5]) == "time_embedding.0.weight"
    assert mod._map_backbone_key_to_video("blocks.2.ffn.0.weight", None) == "blocks.2.ffn.0.weight"


def test_backbone_map_resolution_conflict_raises():
    """CLI map must match the yaml's mot_layer_indices when both are present."""
    mod = _load_preprocess_module()
    with pytest.raises(ValueError, match="source of truth"):
        mod._resolve_video_layer_map("1,2", {"mot_layer_indices": [1, 3]}, video_num_layers=4)
    assert mod._resolve_video_layer_map(None, {"mot_layer_indices": [1, 3]}, video_num_layers=4) == [1, 3]
    assert mod._resolve_video_layer_map(None, {}, video_num_layers=4) is None
