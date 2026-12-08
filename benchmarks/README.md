# Benchmarks

Closed-loop evaluation of trained models. Each folder holds one harness and its guide: the protocol, the simulator's
installation, the data for training, the evaluation command and the result files.

| Folder | Benchmark | Simulator | Entry point |
|---|---|---|---|
| [libero/](libero/README.md) | LIBERO, LIBERO-Plus and LIBERO-PRO | robosuite on MuJoCo | `run_libero_manager.py` |
| [robotwin/](robotwin/README.md) | RoboTwin 2.0, clean and randomized scenes | SAPIEN | `run_robotwin_manager.py` |
| [robocasa/](robocasa/README.md) | RoboCasa, 24 kitchen tasks | robosuite on MuJoCo | `run_node.py`, then `aggregate.py` |
| [robocasa_gr1/](robocasa_gr1/README.md) | RoboCasa GR-1 Tabletop Tasks, 24 tasks | robosuite on MuJoCo | `run_node.py`, then `aggregate.py` |
| [robodojo/](robodojo/README.md) | RoboDojo | Isaac Sim | `run_robodojo_manager.py` |

- Every harness takes the model's training overrides (`benchmark`, `space`, `space2`, `coupling`, ...), its checkpoint
  and the `dataset_stats.json` of its run.
- The simulators are not part of this repository; each guide gives the commit and the packages to install.
- AgiBot World runs have no simulator: they report their validation metrics during training.
- The real-robot models are checked offline: `scripts/benchmark/franka_offline_eval.py` and `arx5_offline_eval.py`
  replay recorded episodes and compare the predicted action chunks with the recorded ones.
