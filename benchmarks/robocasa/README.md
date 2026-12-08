# RoboCasa

Closed-loop evaluation in RoboCasa kitchens with the protocol of
[Cosmos Policy](https://github.com/NVlabs/cosmos-policy) (`cosmos_policy/experiments/robot/robocasa/run_robocasa_eval.py`
at commit `18a2acca`). `protocol.py` copies its constants and `sim.py` its episode loop. `benchmark=robocasa` trains
on the 24-task demonstrations of the same release; `robocasa_finetune` fine-tunes a pretrained model on them.

## Protocol

- 24 atomic kitchen tasks (pick and place, doors, drawers, stove, sink, coffee, microwave), each with its own budget of
  300 to 1,000 policy steps (`protocol.TASK_MAX_STEPS`).
- Seeds 195, 196 and 197, with 50 episodes per task and seed: 3,600 episodes.
- A new environment per episode: robot `PandaMobile`, object split `B`, environment seed = seed × episode × 256, and
  one of five fixed kitchen layouts, which changes every 10 episodes.
- Inputs: the left and right agent views and the wrist camera at 224×224 (flipped upright), and an 8-D state
  (end-effector position, axis-angle rotation, two gripper joints).
- After 10 zero-action steps, the policy predicts 32 actions and executes 16 per query. Each 7-D arm command is padded
  with `[0, 0, 0, 0, -1]` for the mobile base. Success: `env._check_success()` after any step.
- Sampling: 10 steps, with the protocol seed as the sampler seed and text CFG 1.0.
- The robot's initial joint noise is drawn as in a Cosmos Policy process: `sim.py` replays the global NumPy stream for
  each episode and checks it after the reset (`rng_replay_ok`).
- Score: success rate per task and seed, the mean over the 24 tasks for each seed, then the mean and sample SD over
  the three seeds.

## Install the simulator

- Install RoboCasa from Cosmos Policy's fork with its kitchen assets, following Cosmos Policy's RoboCasa
  instructions (`ROBOCASA.md` of NVlabs/cosmos-policy). Our numbers used the fork at commit `edd9a328` and these
  simulator packages, installed with `--no-deps` so that the training environment keeps `numpy==1.26.4`:

  ```bash
  git clone https://github.com/moojink/robocasa-cosmos-policy.git
  git -C robocasa-cosmos-policy checkout edd9a328b3ec98050f42d194c1419307a79c4d87
  pip install --no-deps robosuite==1.5.1 mujoco==3.2.6 numba==0.63.1 llvmlite==0.46.0 glfw==2.10.0 pyopengl==3.1.10 \
    scipy==1.15.3 opencv-python-headless==4.11.0.86 lxml==6.0.2 termcolor==3.2.0
  pip install --no-deps -e robocasa-cosmos-policy
  python robocasa-cosmos-policy/robocasa/scripts/download_kitchen_assets.py
  python robocasa-cosmos-policy/robocasa/scripts/setup_macros.py
  ```
- Get Cosmos Policy's `robocasa_controller_configs.pkl` (the OSC_POSE arm controller;
  `cosmos_policy/experiments/robot/robocasa/` of NVlabs/cosmos-policy). `sim.py` refuses a file that is not such a
  dictionary.
- For the default CPU rendering, install OSMesa (Ubuntu: `libosmesa6-dev libgl1-mesa-dev`, as in
  `docker/Dockerfile.libero`).

## Data for training

Download the `success_only/` part of the Hugging Face dataset `nvidia/RoboCasa-Cosmos-Policy` (24 HDF5 files, one per
task, about 50 human demonstrations each) and convert it:

```bash
huggingface-cli download nvidia/RoboCasa-Cosmos-Policy --repo-type dataset --include "success_only/*" \
  --local-dir <release>
python scripts/data/convert_robocasa_cosmos_to_lerobot.py --src <release> \
  --out data/robocasa/robocasa_cosmos50_lerobot_v1 --workers 16
python scripts/precompute_text_embeds.py benchmark=robocasa
```

- The converter writes one LeRobot v2.0 dataset: three H.264 videos at 20 fps (`agentview_left`, `agentview_right`,
  `eye_in_hand`), the 8-D state, the first 7 of the 12 recorded action dimensions (the 5 mobile-base slots are
  dropped), and each demonstration's own instruction. It needs an `ffmpeg` binary with libx264.
- The text cache goes to `data/text_embeds_cache/robocasa/`.
- Normalization statistics are fitted in every run (`pretrained_norm_stats: null`) and written to
  `<run>/dataset_stats.json`, which the evaluation reads.
- Encoder spaces read the interface fitted on AgiBot from `data/agibot/<space>/` (`benchmark.interface_dir`);
  `robocasa_finetune` reads the pretrained model's interface from `data/pretrain/<space>/`.

## Evaluate

The 3,600 episodes are split into four bins of 900 (every fourth episode in canonical order), one bin per machine or
one after another. Each bin needs an identity file: a JSON object whose `digest` names the evaluated checkpoint,
statistics, model and protocol. Every record carries this digest, so results of another run are never mixed in. The
repository has no tool that writes it; for example, from the repository root:

```bash
RUN=runs/robocasa_vjepa21/<time>
python - <<EOF
import json
from benchmarks.robocasa import protocol
identity = {"sink": "robocasa_vjepa21", "render_backend": "osmesa", "checkpoint": "$RUN/checkpoints/weights/step_030000.pt",
            "stats": "$RUN/dataset_stats.json", "overrides": ["benchmark=robocasa", "space=vjepa21"],
            "protocol": protocol.protocol_spec()}
identity["digest"] = protocol.digest(identity)
json.dump(identity, open("identity.json", "w"), indent=1)
EOF
for BIN in 1 2 3 4; do
  python benchmarks/robocasa/run_node.py --bin $BIN --results results/robocasa_vjepa21/node$BIN \
    --identity identity.json --overrides benchmark=robocasa space=vjepa21 --config-dir configs \
    --checkpoint $RUN/checkpoints/weights/step_030000.pt --stats $RUN/dataset_stats.json \
    --controller-configs <path>/robocasa_controller_configs.pkl --workdir .
done
python benchmarks/robocasa/aggregate.py results/robocasa_vjepa21 --json robocasa.json --markdown robocasa.md
```

`--overrides` takes the model's training overrides (`benchmark`, `space`, `space2`, `coupling`, ...). `--workdir` is
the directory from which the relative model paths resolve (`checkpoints/`, `data/`): use the repository root.

| Option | Default | Meaning |
|---|---|---|
| `--gpus` | `8` | GPUs 0 to N-1 |
| `--workers-per-gpu` | `2` | policy copies per GPU; workers claim episodes from a shared list, longest tasks first |
| `--render-backend` | `osmesa` | or `egl` (GPU rendering) |
| `--max-passes` | `3` | passes over episodes without a result; errors are retried in the next pass |
| `--max-respawns` | `3` | restarts of a worker that exits while episodes remain |
| `--video-episodes` | `2` | save videos of episodes 0 to N-1 of each task and seed |

Workers run single-threaded (`OMP_NUM_THREADS=1` and the like, set by `run_node.py`) and render only the frames the
policy reads.

## Results

Each bin directory (`--results`) holds:

- `identity.json`, and `records/*.jsonl` with one line per finished episode;
- `summary.json`: episodes, successes, missing episodes, and `rng_replay_mismatches` / `scene_mismatches`;
- `progress.json`, `logs/`, and `videos/<task>/seed<s>_ep<nn>_<success|failure>.mp4`.

`run_node.py` exits with 0 only when every episode of its bin has a result. Start the same command again to finish
missing episodes. `aggregate.py` takes the parent of `node1` to `node4` (or the node directories) and prints a table of
successes per task and seed, the mean per task, the average per seed, and the mean and sample SD over the seeds. It
exits with 3 while the evaluation is incomplete.

## Notes for reproducing numbers

- Evaluate the last checkpoint: `step_030000.pt` for `robocasa` and `robocasa_finetune` (30,000 steps).
- Use one render backend for runs you compare, and record it in the identity file.
- Use a new `--results` directory for every checkpoint: `run_node.py` refuses a directory that holds another identity.
- `rng_replay_mismatches` and `scene_mismatches` in `summary.json` should be empty. An entry is an episode whose
  initial robot state or kitchen differs from the Cosmos Policy protocol.
