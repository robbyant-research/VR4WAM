# RoboCasa-GR1

Closed-loop evaluation on the 24 tabletop tasks of
[RoboCasa GR-1 Tabletop Tasks](https://github.com/robocasa/robocasa-gr1-tabletop-tasks) (commit `4840e671`). A Fourier
GR-1 with dexterous hands is controlled through 29 joints and sees one ego view. `benchmark=robocasa_gr1_finetune`
fine-tunes a pretrained model on 1,000 demonstrations per task; `protocol.py` holds the constants of the evaluation and
`sim.py` its episode loop.

## Protocol

- 24 tasks (`protocol.TASKS`): six place an object in a cabinet, a drawer or a microwave and close it, and 18 are
  pick-and-place tasks on the table.
- 50 episodes per task, 1,200 in all. The environment seed of an episode is its index, 0 to 49.
- A budget of 720 steps at 20 Hz, without settling steps. An episode succeeds when the environment reports `success`
  or a positive reward at any step.
- Inputs: the ego view `video.ego_view_bg_crop_pad_res256_freq20` at 256×256, the 29-D joint state (left arm 7, left
  hand 6, right arm 7, right hand 6, waist 3), and the instruction that the observation carries as
  `annotation.human.coarse_action` (`unlocked_waist: ...`). The ego view fills the top slot of the three-view canvas;
  the two bottom slots are black.
- The ego view is the camera frame cropped to the workspace, the view of the demonstrations' videos (content on rows
  42 to 213). The simulator also returns `video.ego_view_pad_res256_freq20`, the frame without the crop (rows 48 to
  207), which shows the scene at another scale. The episode loop checks the rows of every episode's first frame and
  stops on another framing.
- The policy predicts 32 actions and executes 16 per query. Actions are joint targets. The 17 arm and waist joints are
  predicted relative to the state at the query and added back; the 12 hand dimensions are commands and stay as
  predicted. One hand command never changes in the demonstrations and is set to its constant.
- Sampling: 10 steps, text CFG 1.0, and the sampler seed `1000 × environment seed + query index`.
- Score: the success rate of each task, then the plain mean over the 24 tasks.

## Install the simulator

- Install the simulator at the commit above, with these packages. `--no-deps` keeps `numpy==1.26.4` and the other
  packages of the training environment:

  ```bash
  git clone https://github.com/robocasa/robocasa-gr1-tabletop-tasks.git
  git -C robocasa-gr1-tabletop-tasks checkout 4840e671596f93ca03651524b9f72ffb1aadfeff
  pip install --no-deps robosuite==1.5.1 mujoco==3.2.6 numba==0.61.2 llvmlite==0.44.0 glfw==2.10.0 pyopengl==3.1.10 \
    gymnasium==1.0.0 farama-notifications==0.0.4 scipy==1.15.3 opencv-python-headless==4.11.0.86 lxml==6.0.2 \
    termcolor==3.2.0 h5py==3.12.1 imageio==2.37.0
  pip install --no-deps -e robocasa-gr1-tabletop-tasks
  python robocasa-gr1-tabletop-tasks/robocasa/scripts/download_tabletop_assets.py -y
  python robocasa-gr1-tabletop-tasks/robocasa/scripts/download_kitchen_assets.py
  cp robocasa-gr1-tabletop-tasks/robocasa/macros.py robocasa-gr1-tabletop-tasks/robocasa/macros_private.py
  ```
- Our evaluation environment had five asset sets under `robocasa/models/assets/`: `textures`, `fixtures`,
  `objects/objaverse` (the kitchen assets) and `objects/sketchfab`, `objects/lightwheel` (the tabletop objects).
- The package is named `robocasa`, like the one of [RoboCasa](../robocasa/README.md). Keep the two simulators in
  separate environments.
- For the default CPU rendering, install OSMesa and GLU (Ubuntu: `libosmesa6-dev libgl1-mesa-dev libglu1-mesa`).

## Data for training

The demonstrations are the Hugging Face dataset `OpenWAM/RoboCasa_GR1` (revision `08732991`): 24 archives
`gr1_unified.<Task>_GR1ArmsAndWaistFourierHands_1000.tar`, 44 GB, a conversion of the `gr1_unified` part of
`nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim`. Download them and convert:

```bash
huggingface-cli download OpenWAM/RoboCasa_GR1 --repo-type dataset \
  --revision 087329919c89e2e8985f85895e96e41d60893567 --local-dir <release>
python scripts/data/convert_robocasa_gr1_to_lerobot.py --raw-tars-dir <directory with the 24 archives> \
  --out data/robocasa_gr1/robocasa_gr1_joint29_lerobot_v20 --workers 24
python scripts/precompute_text_embeds.py benchmark=robocasa_gr1_finetune
```

- The converter writes one LeRobot v2.0 dataset: 24,000 episodes and 6,020,058 frames at 20 fps, with the ego-view
  video copied as it is, the 29 controlled joints of the 44-D state and action vectors, and each episode's own
  instruction (186 different ones). It checks that the 15 dropped dimensions are zero, and it needs `ffmpeg` and
  `ffprobe`.
- The text cache goes to `data/text_embeds_cache/robocasa_gr1/`.
- Normalization statistics are fitted in every run (`pretrained_norm_stats: null`) and written to
  `<run>/dataset_stats.json`, which the evaluation reads. Actions are normalized per chunk step with their minimum
  and maximum.
- Encoder spaces read the pretrained model's interface from `data/pretrain/<space>/` (`benchmark.interface_dir`).
- Training: `bash scripts/train.sh 8 benchmark=robocasa_gr1_finetune space=<s> [space2=<s2> coupling=<c>]
  finetune_checkpoint=<pretrained checkpoint>`, 50,000 steps at global batch 256. The default `batch_size=8` gives
  this batch on 32 GPUs; `batch_size=4 gradient_accumulation_steps=2` gives it with less memory per GPU.
- A pretrained model has 26 action dimensions and a 20-D proprio input. Fine-tuning loads every weight except the
  proprio projection and the action expert's input and output projections, which start fresh.

## Evaluate

The 1,200 episodes are split into four bins of 300 (every fourth episode in canonical order), one bin per machine or
one after another. Each bin needs an identity file: a JSON object whose `digest` names the evaluated checkpoint,
statistics, model and protocol. Every record carries this digest, so results of another run are never mixed in. The
repository has no tool that writes it; for example, from the repository root:

```bash
RUN=runs/robocasa_gr1_finetune_vjepa21/<time>
python - <<EOF
import json
from benchmarks.robocasa_gr1 import protocol
identity = {"sink": "robocasa_gr1_vjepa21", "render_backend": "osmesa", "checkpoint": "$RUN/checkpoints/weights/step_050000.pt",
            "stats": "$RUN/dataset_stats.json", "overrides": ["benchmark=robocasa_gr1_finetune", "space=vjepa21"],
            "protocol": protocol.protocol_spec()}
identity["digest"] = protocol.digest(identity)
json.dump(identity, open("identity.json", "w"), indent=1)
EOF
for BIN in 1 2 3 4; do
  python benchmarks/robocasa_gr1/run_node.py --bin $BIN --results results/robocasa_gr1_vjepa21/node$BIN \
    --identity identity.json --overrides benchmark=robocasa_gr1_finetune space=vjepa21 --config-dir configs \
    --checkpoint $RUN/checkpoints/weights/step_050000.pt --stats $RUN/dataset_stats.json --workdir .
done
python benchmarks/robocasa_gr1/aggregate.py results/robocasa_gr1_vjepa21 --json robocasa_gr1.json --markdown robocasa_gr1.md
```

`--overrides` takes the model's training overrides (`benchmark`, `space`, `space2`, `coupling`, ...) without
`finetune_checkpoint`. `--workdir` is the directory from which the relative model paths resolve (`checkpoints/`,
`data/`): use the repository root.

| Option | Default | Meaning |
|---|---|---|
| `--gpus` | `8` | GPUs 0 to N-1 |
| `--workers-per-gpu` | `2` | policy copies per GPU; workers claim episodes from a shared list |
| `--render-backend` | `osmesa` | or `egl` (GPU rendering) |
| `--episodes-per-task` | `50` | fewer for a trial run; pass the same value to `protocol.protocol_spec` in the identity |
| `--max-passes` | `3` | passes over episodes without a result; errors are retried in the next pass |
| `--max-respawns` | `3` | restarts of a worker that exits while episodes remain |
| `--video-episodes` | `2` | save videos of episodes 0 to N-1 of each task |

Workers run single-threaded (`OMP_NUM_THREADS=1` and the like, set by `run_node.py`) and render only the frames the
policy reads.

## Results

Each bin directory (`--results`) holds:

- `identity.json`, and `records/*.jsonl` with one line per finished episode;
- `summary.json`: episodes, successes and missing episodes;
- `progress.json`, `logs/`, and `videos/<task>/ep<nn>_<success|failure>.mp4` (one frame per policy query).

`run_node.py` exits with 0 only when every episode of its bin has a result. Start the same command again to finish
missing episodes. `aggregate.py` takes the parent of `node1` to `node4` (or the node directories) and prints the
successes and the success rate of each task and the average over the 24 tasks. It reports the average only when
every task is complete, and exits with 3 until then.

## Notes for reproducing numbers

- Evaluate the last checkpoint, `step_050000.pt`.
- Use one render backend for runs you compare, and record it in the identity file.
- Use a new `--results` directory for every checkpoint: `run_node.py` refuses a directory that holds another identity.
