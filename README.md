# Robot Learning from Evaluation Feedback

This repository provides a simulation-based learning framework for robot manipulation, covering three pick-and-place tasks. It includes tools for recording demonstrations in Isaac Lab using a provided state machine or keyboard teleoperation, verifying collected datasets, training imitation-learning policies with LeRobot, and evaluating trained policies using a provided rollout script.

> **Platform:** Linux with an NVIDIA GPU. Simulation runs on the host in the
> simulator environment (`make install-sim`, `make launch-sim`), or optionally
> in a Docker container; training and data verification run in the general
> environment.

**Start here: [Getting Started](docs/getting_started.md).** It walks through
the whole pipeline (setup, recording, verification, training, evaluation, and
diagnosis) and links to the detailed guides below.

## Python environments

Two [uv](https://docs.astral.sh/uv/) environments are kept separate, because
Isaac Sim needs older packages (NumPy 1.26, PyTorch 2.7) than training does.

| | General environment | Simulator environment |
|---|---|---|
| Folder | `.venv` | `.venv-sim` (or the Isaac Lab container) |
| Created by | `make install-gen` | `make install-sim` |
| Activated by | `make launch-gen` (a new shell; `exit` leaves it), or `source .venv/bin/activate` | `make launch-sim` (a new shell; `exit` leaves it), or `source scripts/sim_env.sh` |
| Prompt starts with | `general` | `simulator` |
| Used for | `lerobot-train`, `lerobot-dataset-viz`, `scripts/store.py`, `hf`, `make test` | `scripts/datagen/generate.py`, `scripts/teleop.py`, `scripts/rollout.py`: everything that starts Isaac Sim |

`uv run` inside the simulator shell still uses the general environment, and
prints a harmless `VIRTUAL_ENV ... does not match` warning. Setup is described
in [Getting Started §3](docs/getting_started.md#3-step-0-set-up-the-machine).

## Pipeline

| Step | Runs in | Guide |
|---|---|---|
| 0. Set up the machine | General and simulator environment | [Getting Started §3](docs/getting_started.md#3-step-0-set-up-the-machine) |
| 1. Choose a task | – | [Getting Started §4](docs/getting_started.md#4-step-1-choose-a-task) |
| 2. Record demonstrations | Simulator environment | [Data Collection](docs/data_collection.md) |
| 3. Inspect and verify the dataset | General environment | [Dataset Visualizer](docs/lerobot_dataset_visualizer.md), [Data Verification](docs/data_verification.md) |
| 4. Train a policy | General environment | [LeRobot Training](docs/lerobot_training.md) |
| 5. Evaluate the policy | Simulator environment | [Rollout](docs/rollout.md) |
| 6. Diagnose and iterate | General environment | [Getting Started §9](docs/getting_started.md#9-step-6-diagnose-and-iterate) |

## Documentation

| Document | Content |
|---|---|
| [Getting Started](docs/getting_started.md) | End-to-end walkthrough, key terms, setup, repository layout |
| [Data Collection](docs/data_collection.md) | State machine, keyboard teleoperation, adjustable settings, recorder |
| [LeRobot Dataset Visualizer](docs/lerobot_dataset_visualizer.md) | Inspecting recorded episodes |
| [Data Verification](docs/data_verification.md) | The verification store and the three generalization axes: writing specs, verifying, comparing rollouts, querying with SPARQL |
| [Object Poses: Object Position](docs/object_pose.md) | Axis Object Poses: where the objects start |
| [Image Augmentations: Lighting](docs/image_augmentation.md) | Axis Image Augmentations: light intensity and color temperature |
| [Object Properties: Referencing Objects by Color](docs/object_property.md) | Axis Object Properties: how the task text names the objects |
| [LeRobot Training](docs/lerobot_training.md) | Training flags, multi-GPU, checkpoint layout |
| [Rollout](docs/rollout.md) | Rollout flags, eval files, policy input and output contract |
| [Adding a New Task](docs/adding_new_task.md) | Writing and registering a self-defined task |

## Progress log

### 2026-12-12: cup stacking dataset `cup_stacking_1` (68 episodes)

Dataset: [bincu008/cup_stacking_1](https://huggingface.co/datasets/bincu008/cup_stacking_1) (task `HCIS-CupStacking-SingleArm-v0`).
Per-episode table and run details: [docs/cup_stacking_1](docs/cup_stacking_1/COLLECTION_SUMMARY.md).

**Checker** (`scripts/datagen/check_dataset.py`)

| Check | Result |
|---|---|
| BAD episodes | 0 (7 WARN-only: blue cup still moving 6-10 mm at the end) |
| Short cells (need >= 2 per cell) | 0/9 blue cup, 0/9 pink cup, 0/9 light |
| Wording (need >= 10 each) | blue cup: 31 by name, 37 by colour; pink cup: 31 by name, 37 by colour |

**Verifier** (`scripts/store.py ingest` + `verify` against `my_specs/object_pose.ttl`, `image_augmentation.ttl`, `object_property.ttl`)

| Step | Result |
|---|---|
| ingest | 68 episodes, objects blue_cup and pink_cup |
| verify | exit 0, **coverage spec met** |

**Episodes per cell**

Blue cup start (x 8.80-9.00, y 6.38-6.58; back = near the wall)

| | left | mid | right |
|---|---|---|---|
| **back** | 6 | 6 | 6 |
| **middle** | 4 | 9 | 7 |
| **front** | 7 | 13 | 10 |

Pink cup start (x 9.00-9.20, y 6.38-6.58)

| | left | mid | right |
|---|---|---|---|
| **back** | 8 | 7 | 7 |
| **middle** | 8 | 7 | 7 |
| **front** | 9 | 8 | 7 |

Light (intensity 2500-8000, colour temperature 3000-6500 K)

| | dim | mid | bright |
|---|---|---|---|
| **cool** | 6 | 9 | 7 |
| **neutral** | 9 | 9 | 7 |
| **warm** | 8 | 6 | 7 |

**Collection scripts**

| Episodes | Script | Purpose |
|---|---|---|
| 0-53 | `scripts/datagen/generate.py` (+ `--resume`) | Random starts |
| 54-61 | `scripts/datagen/generate_fill2.py` | Target cells with fewer than 7 episodes |
| 62-64 | `scripts/datagen/generate_fix.py` | Blue cup in the back-left cell; longer move/approach phases |
| 65-67 | `scripts/datagen/generate_fix2.py` | As above, plus longer carry and open-before-lift |

The original state machine got 0 successes with the blue cup in the back-left cell: the arm was still moving when the
gripper closed. See [docs/cup_stacking_1](docs/cup_stacking_1/COLLECTION_SUMMARY.md) for details.

## License

MIT — see [LICENSE](LICENSE).
