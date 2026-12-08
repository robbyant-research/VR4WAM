# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""RoboCasa-GR1 evaluation: the protocol, the records, the episode loop on a stand-in simulator, the policy config."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.robocasa_gr1 import aggregate, policy, protocol, records, sim, worker  # noqa: E402


def test_protocol_has_24_tasks_and_bins_that_cover_every_episode_once():
    assert len(protocol.TASKS) == len(set(protocol.TASKS)) == 24
    units = protocol.all_units()
    assert len(units) == protocol.TOTAL_UNITS == 1200
    binned = [unit for index in range(1, 5) for unit in protocol.bin_units(index)]
    assert len(binned) == 1200 and {unit.key for unit in binned} == {unit.key for unit in units}
    for index in range(1, 5):  # every bin holds every task
        assert {unit.task for unit in protocol.bin_units(index)} == set(protocol.TASKS)
    with pytest.raises(ValueError, match="bin must be in 1..4"):
        protocol.bin_units(5)

    unit = protocol.Unit("PnPCanToDrawerClose", 7)
    assert (unit.key, unit.env_seed, protocol.Unit.from_key(unit.key)) == ("PnPCanToDrawerClose/7", 7, unit)
    assert protocol.env_id(unit.task) == "gr1_unified/PnPCanToDrawerClose_GR1ArmsAndWaistFourierHands_Env"
    with pytest.raises(ValueError, match="Unknown RoboCasa-GR1 task"):
        protocol.env_id("PnPCanToDrawer")
    ordered = protocol.claim_order(reversed(protocol.all_units(episodes_per_task=2)))
    assert [u.key for u in ordered[:3]] == ["PnPBottleToCabinetClose/0", "PnPBottleToCabinetClose/1", "PnPCanToDrawerClose/0"]


def test_protocol_spec_changes_the_digest_with_the_number_of_episodes():
    full = protocol.protocol_spec()
    assert (full["episodes_per_task"], full["max_steps"], full["execute_steps"], full["chunk_size"]) == (50, 720, 16, 32)
    assert protocol.digest(full) == protocol.digest(protocol.protocol_spec())
    assert protocol.digest(full) != protocol.digest(protocol.protocol_spec(episodes_per_task=2))
    # the view and the decoding are part of the identity
    assert (full["name"], full["camera_key"], full["decoder_version"]) == (
        "robocasa-gr1-tabletop-joint29-v2-bgcrop", "video.ego_view_bg_crop_pad_res256_freq20", "const_hand_clamp_v1")


def _ok_records(episodes_per_task: int, identity: str = "id1") -> list[dict]:
    return [{"identity": identity, "unit": unit.key, "task": unit.task, "episode_idx": unit.episode_idx, "status": "ok",
             "success": unit.episode_idx == 0, "finished_unix": float(index), "timing": {"total_s": 1.0}}
            for index, unit in enumerate(protocol.all_units(episodes_per_task=episodes_per_task))]


def test_aggregate_counts_each_episode_once_and_averages_over_tasks():
    recs = _ok_records(2)
    recs.append({**recs[0], "success": False, "finished_unix": 999.0})  # a later duplicate does not count

    result = records.aggregate(recs, episodes_per_task=2)

    assert (result["complete"], result["episodes"], result["successes"], result["duplicate_ok_records"]) == (True, 48, 24, 1)
    assert result["average_success"] == pytest.approx(0.5)
    text = aggregate.markdown(result, {"sink": "demo", "render_backend": "osmesa", "protocol": {"episodes_per_task": 2}})
    assert "| Average (24 tasks) | 24/48 | 50.0 |" in text
    with pytest.raises(ValueError, match="another run identity"):
        records.check_identity(recs, "id2")


def test_aggregate_reports_no_average_while_episodes_are_missing():
    recs = _ok_records(2)[:-1] + [{"identity": "id1", "unit": protocol.all_units(2)[-1].key, "status": "error"}]

    result = records.aggregate(recs, episodes_per_task=2)

    assert result["complete"] is False and result["average_success"] is None
    assert result["missing"] == [protocol.all_units(2)[-1].key]
    assert result["unresolved_errors"] == {protocol.all_units(2)[-1].key: 1}
    assert "INCOMPLETE" in aggregate.markdown(result, {})
    assert [unit.key for unit in records.pending_units(protocol.all_units(2), recs)] == result["missing"]


def test_records_survive_a_torn_line(tmp_path):
    path = tmp_path / "records" / "w0.jsonl"
    records.append_record(path, {"unit": "PnPCanToDrawerClose/0", "status": "ok", "success": True})
    with open(path, "a", encoding="utf-8") as handle:
        handle.write('{"unit": "PnPCanToDrawerClose/1", "status"')  # the process died while writing

    recs, skipped = records.read_records([tmp_path / "records"])

    assert [r["unit"] for r in recs] == ["PnPCanToDrawerClose/0"] and skipped == 1


def test_workers_claim_each_episode_once(tmp_path):
    unit = protocol.Unit("PnPCanToDrawerClose", 3)

    assert worker.claim(tmp_path, unit, "w0") is True
    assert worker.claim(tmp_path, unit, "w1") is False
    assert [p.name for p in tmp_path.iterdir()] == ["PnPCanToDrawerClose__3.claim"]


class _Env:
    """A stand-in for the simulator: counts steps, reports success at a chosen step."""

    def __init__(self, success_at=None, terminate_at=None, rows=protocol.EGO_CONTENT_ROWS):
        self.success_at, self.terminate_at, self.rows = success_at, terminate_at, rows
        self.steps, self.actions, self.seed, self.closed = 0, [], None, False

    def _obs(self):
        ego = np.zeros((256, 256, 3), dtype=np.uint8)
        ego[self.rows[0]:self.rows[1] + 1] = 2 + self.steps % 250
        return {
            protocol.EGO_CAMERA_KEY: ego,
            protocol.PROMPT_KEY: "unlocked_waist: put the can in the drawer",
            "state.left_arm": np.full(7, 0.1 * self.steps), "state.left_hand": np.zeros(6),
            "state.right_arm": np.zeros(7), "state.right_hand": np.zeros(6), "state.waist": np.zeros(3),
        }

    def reset(self, seed):
        self.seed = seed
        return self._obs(), {}

    def step(self, action):
        self.steps += 1
        self.actions.append(action)
        success = self.success_at is not None and self.steps >= self.success_at
        return self._obs(), 0.0, self.steps == self.terminate_at, False, {"success": success}

    def close(self):
        self.closed = True


def _run(monkeypatch, env, **kwargs):
    monkeypatch.setattr(sim, "make_env", lambda unit, enable_render=True: env)
    queries = []

    def policy_fn(images, state29, instruction):
        queries.append((images["ego_view"].copy(), state29.copy(), instruction))
        return np.full((32, 29), float(len(queries)), dtype=np.float32)

    result = sim.run_episode(protocol.Unit("PnPCanToDrawerClose", 5), policy_fn, gate_renders=False, **kwargs)
    return result, queries


def test_episode_executes_sixteen_actions_per_query_and_stops_at_success(monkeypatch):
    env = _Env(success_at=20)

    result, queries = _run(monkeypatch, env)

    assert (result["success"], result["steps"], result["policy_queries"], result["env_seed"]) == (True, 20, 2, 5)
    assert env.seed == 5 and env.closed is True
    assert result["instruction"] == "unlocked_waist: put the can in the drawer"
    # the second query reads the observation after 16 executed actions
    assert queries[1][1][0] == pytest.approx(1.6) and int(queries[1][0][100, 0, 0]) == 2 + 16
    assert set(env.actions[0]) == {"action.left_arm", "action.left_hand", "action.right_arm", "action.right_hand", "action.waist"}
    assert [float(a["action.waist"][0]) for a in env.actions] == [1.0] * 16 + [2.0] * 4


def test_episode_fails_at_the_step_budget_or_when_the_simulator_ends_it(monkeypatch):
    result, queries = _run(monkeypatch, _Env(), max_steps=40)
    assert (result["success"], result["steps"], len(queries)) == (False, 40, 3)

    result, _ = _run(monkeypatch, _Env(terminate_at=9))
    assert (result["success"], result["steps"]) == (False, 9)


def test_episode_refuses_a_chunk_of_the_wrong_shape(monkeypatch):
    monkeypatch.setattr(sim, "make_env", lambda unit, enable_render=True: _Env())

    with pytest.raises(ValueError, match="policy chunk must be"):
        sim.run_episode(protocol.Unit("PnPCanToDrawerClose", 0), lambda *args: np.zeros((32, 26)), gate_renders=False)


def test_render_gate_renders_only_when_asked_and_never_feeds_a_placeholder_to_the_policy():
    rendered = []

    def sensor(obs_cache):
        rendered.append(1)
        return np.ones((protocol.RAW_RENDER_HEIGHT, protocol.RAW_RENDER_WIDTH, 3), dtype=np.uint8)

    observable = SimpleNamespace(_sensor=sensor)
    robosuite_env = SimpleNamespace(_observables={"egoview_image": observable})
    gym_env = SimpleNamespace(unwrapped=SimpleNamespace(env=robosuite_env),
                              step=lambda action: observable._sensor(None))
    gate = sim.RenderGate(gym_env)
    gate.mark_reset_fresh()
    gate.assert_fresh()

    skipped = gate.step(gym_env, {}, render=False)
    assert skipped.shape == (800, 1280, 3) and not skipped.any() and rendered == []
    with pytest.raises(RuntimeError, match="was not rendered at step 1"):
        gate.assert_fresh()
    shown = gate.step(gym_env, {}, render=True)
    assert shown.all() and rendered == [1] and gate.renders == 1
    gate.assert_fresh()


def test_ego_view_must_be_framed_like_the_demonstrations(monkeypatch):
    """The cropped view has content on rows 42 to 213; the view without the crop (rows 48 to 207) is refused."""
    ego = np.zeros((256, 256, 3), dtype=np.uint8)
    ego[42:214] = 90
    assert sim.check_ego_rows(ego) == (42, 213)
    ego[42:44] = 0  # two dark rows at an edge are within the slack
    assert sim.check_ego_rows(ego) == (44, 213)

    uncropped = np.zeros((256, 256, 3), dtype=np.uint8)
    uncropped[48:208] = 90
    with pytest.raises(RuntimeError, match=r"content on rows \[48..207\], the demonstrations have \[42..213\]"):
        sim.check_ego_rows(uncropped)
    with pytest.raises(RuntimeError, match="does not return the view the policy was trained on"):
        sim.check_ego_rows(np.zeros((256, 256, 3), dtype=np.uint8))

    monkeypatch.setattr(sim, "make_env", lambda unit, enable_render=True: _Env(rows=(48, 207)))
    asked = []
    with pytest.raises(RuntimeError, match="content on rows"):  # before the policy sees a frame
        sim.run_episode(protocol.Unit("PnPCanToDrawerClose", 0), lambda *args: asked.append(1), gate_renders=False)
    assert asked == []


def test_observation_checks_name_what_is_wrong():
    with pytest.raises(KeyError, match="video.ego_view_bg_crop_pad_res256_freq20"):
        sim.extract_ego_image({})
    with pytest.raises(ValueError, match="expected \\(256, 256, 3\\) uint8"):
        sim.extract_ego_image({protocol.EGO_CAMERA_KEY: np.zeros((224, 224, 3), dtype=np.uint8)})
    with pytest.raises(ValueError, match="task instruction"):
        sim.extract_prompt({protocol.PROMPT_KEY: "  "})
    assert sim.extract_prompt({protocol.FALLBACK_PROMPT_KEY: " pick the cup "}) == "pick the cup"


INTERFACE = "data/pretrain/vjepa21/pca/encoder.pt"
ENCODER = "checkpoints/vjepa21_vitg384_target_encoder.pt"


@pytest.mark.parametrize(("overrides", "needed"), [
    (["space=wan_vae"], []),
    (["space=vjepa21"], [ENCODER, INTERFACE]),
    (["space=vjepa21", "space2=wan_vae", "coupling=feature_forcing"], [INTERFACE, ENCODER]),
])
def test_policy_config_check_accepts_the_benchmark_and_lists_the_files_it_needs(overrides, needed):
    cfg = policy.compose_eval_config(ROOT / "configs", ["benchmark=robocasa_gr1_finetune", *overrides])

    settings = policy.check_eval_config(cfg)

    assert (settings["action_horizon"], settings["num_video_frames"], settings["num_inference_steps"]) == (32, 9, 10)
    assert cfg.model.load_text_encoder is True and cfg.model.skip_dit_load_from_pretrain is True
    assert policy.staged_model_files(cfg) == needed


def test_policy_config_check_refuses_another_benchmark():
    cfg = policy.compose_eval_config(ROOT / "configs", ["benchmark=robocasa_finetune", "space=wan_vae"])

    with pytest.raises(ValueError, match="RoboCasa-GR1 eval config mismatch"):
        policy.check_eval_config(cfg)
