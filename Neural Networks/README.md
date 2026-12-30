# Neural Networks

Trains a neural-network controller for each model (`state -> control`) from the trajectories made by the expert solvers in
`../Generators`, exports it to ONNX, and drives the system with it in closed loop.

| Model | State -> control | Train | Predict | ONNX file |
|---|---|---|---|---|
| Simple | (x, y) -> (vx, vy) | `train_simple.py` | `predict_simple.py` | `Simple.onnx` |
| Unicycle | (x, y, theta) -> (v, omega) | `train_unicycle.py` | `predict_unicycle.py` | `Unicycle.onnx` |
| Docking | (x, y, vx, vy) -> (ax, ay) | `train_docking.py` | `predict_docking.py` | `Docking.onnx` |
| Cart-pole | (x, v, theta, omega) -> F | `train_cartpole.py` | `predict_cartpole.py` | `Cartpole.onnx` |

`train_all.py` trains all four in parallel. Run everything from this folder, e.g. `python train_docking.py`, then
`python predict_docking.py`. The dataset size (`DATASET_SIZE` in `config.py`) selects the dataset folder and all output folders;
the paths are listed under Paths in `config.py`.

## The two losses (`LOSS_TYPE` in `config.py`)

| `LOSS_TYPE` | Function in `utils.py` | Compares | Networks | Rollouts |
|---|---|---|---|---|
| `"pibc"` (default) | `pibc_loss` | next state computed from the predicted control with the **true** dynamics, with the next state in the dataset | `../Networks/Trained/<N> Trained/PIBC` | `../Rollouts/<N> rollout/PIBC` |
| `"bc"` (ablation) | `bc_loss` | predicted control with the control in the dataset | `../Networks/Trained/<N> Trained/BC` | `../Rollouts/<N> rollout/BC` |

Neither loss knows the obstacles, the start, the goal or the bounds. Data, split, architecture, horizon, batch size, learning rate and
number of updates are the same for both; only `PIBC_LOSS_WEIGHTS` / `BC_LOSS_WEIGHTS` differ. With a horizon K > 1 PIBC feeds the
network its own predicted states K times; BC compares the K controls of the same window. The environment variable `LOSS_TYPE`
overrides the config, e.g. `LOSS_TYPE=bc python train_unicycle.py`.

For the simple model with K = 1 the two losses are the same up to constant factors (x' = x + v dt is linear in the control and exact). With
its preset K = 4 they differ, because PIBC also learns from the states its own controls lead to.

## What makes the closed loop work

* **One-cycle learning rate** (`LR`, `UPDATES`): warm-up, then decay to zero, instead of a constant rate.
* **Gradient clipping** (`CLIP`): 0.1 for the Unicycle, 1.0 for the others. With looser clipping and a higher learning rate some Unicycle runs blew up.
  Training stops with an error if the loss is no longer a number.
* **Horizon** per model.
* **Routes that depend on the start** (`ROUTE_COUNT` in `../Generators/config.py`): averaging over routes leads into obstacles, so the dataset gives
  every part of the start region one route.
* **Recovery trajectories** (`<Model> Model Recovery.csv`, made by `../Generators/recovery.py`): expert trajectories that start next to the normal paths and, for the Unicycle, close to a border between two routes.
  They are added to the training part automatically if the file exists.
* **Long training with a high peak learning rate**: the switch from one route to the next is sharp, and a short training smooths it out.
* **Route selection** (`ROUTE_KEEP`): 1.0 = off. For datasets without assigned routes (`ROUTE_COUNT = 0`) a value like 0.2 keeps only the largest group
  of similar trajectories, so the network drives one single route.
* **Pauses removed** (`DROP_PAUSES`): waiting on the way cannot be expressed by a controller that only sees the state.
* **Stopping at the end** (`END_HOLD`): a Unicycle expert may arrive on its last step, still driving. Six standing-still steps (last state
  repeated, control 0) are added to every training trajectory, otherwise the network drives through the goal and out of it. Only the
  last state of the trajectory is used, not the goal region. Both losses get the same steps. The dataset files do not change.
* **Safety margins** in `../Generators/config.py` (`GOAL_MARGIN`, `POLE_TRACK_MARGIN`, `POLE_REST_MARGIN`; 0 = off): the expert no longer
  plans exactly onto the border of the goal region, the end of the track or the terminal speed limit. The dataset in this package was made
  with the default settings. **Older datasets, and any dataset after a change there, have to be generated again.**

The presets were tuned with 1000 trajectories only.

## Seed

`SEED` in `config.py` (or the environment variable `SEED`) fixes the random choices of a training run: initial weights, train / test split and
batch order. The default `None` gives a different network every time, so a normal training run is not repeatable. Set a number, e.g.
`SEED = 0`, to get the same run again on the same machine and library versions. `train_ablation.py` sets the seeds itself (`ABLATION_SEEDS`).

## PIBC vs BC comparison

```bash
python make_test_set.py
python train_ablation.py
python compare_losses.py
```

Run them in this order, after the training dataset exists. Each one also takes model names, e.g. `python compare_losses.py unicycle`.

| Script | What it does | Output |
|---|---|---|
| `make_test_set.py` | Draws 200 new start states per model (`TEST_STARTS`, `TEST_SEED`) and lets the experts solve them. Needs `../Generators` and its solvers. Goal, track and rest margins are 0 here, so the expert cost is that of the original problem. | `../Datasets/Test` |
| `train_ablation.py` | Trains 40 networks: 4 models x 2 losses x 5 seeds. Per seed both losses get the same split, initial weights, batches and preset. | `../Networks/Ablation/<N> Ablation` |
| `compare_losses.py` | Drives all networks from the test starts with the true dynamics, scores the rollouts and compares PIBC with BC pair by pair. Trains nothing. | `../Comparison/<N> Trained` |

**`train_ablation.py` skips networks that already exist.** This allows an interrupted run to continue. After a change of the data, a margin or a
preset, delete `../Networks/Ablation/<N> Ablation` first, otherwise the old networks are compared again. It does not touch `Networks/Trained`.

The multi-step unroll is what makes PIBC work; comparing single next states (K = 1) is not enough. BC and preset K: five seeds, held-out
starts. K = 1: one seed, on the separate start states used for tuning.

| Success rate | BC | PIBC, K = 1 | PIBC, preset K |
|---|---|---|---|
| Unicycle (K = 6) | 0.2% | 0% | 96.2% |
| Cart-pole (K = 16) | 15.7% | 17% | 94.9% |

How the comparison is scored and what the result files contain: `../Comparison/README.md`. What the network folders contain:
`../Networks/README.md`.

## Files

* `config.py` - one file: common settings (split, normalisation, optimiser, ONNX, GIF, evaluation, paths, comparison), then the
  training preset and the loss weights of every model.
* `systems.py` - one registry for all models: CSV and ONNX names, state / control keys, usable `STATUS` values, the true physics
  (works on torch tensors and numpy arrays alike), loss weights, horizon and the closed-loop success criteria.
* `dataset.py` - splits the trajectories, removes pauses, adds the standing-still end, selects the route, cuts windows (start state, K controls, K following
  states) and normalises.
* `make_test_set.py`, `train_ablation.py`, `compare_losses.py` - the PIBC vs BC comparison (see above).
* `utils.py` - CSV loading, the two losses, training and evaluation loops, ONNX export, the closed-loop rollout with ONNX Runtime.
* `plots.py` - plots and GIFs (path plots for Simple / Unicycle / Docking, snapshots and time histories for the cart-pole).
* `pipeline.py` - `run_training(name)` and `run_prediction(name)`; the `train_*.py` / `predict_*.py` scripts only call them.
* `Arch/` - the networks: every model uses the same layout (hidden widths 256-512-256-128-64, ReLU, z-score normalisation folded
  into the exported file); only the input and output sizes differ.
* `progress.py` - progress bars (unchanged).

## What the predict scripts do

1. Print a **closed-loop evaluation**: from the start state of `EVAL_ROLLOUTS` random dataset trajectories the network drives with
   the exact physics (float64) and the share of runs meeting each criterion is printed. (Many of these starts were used for training; use
   `compare_losses.py` for held-out starts.)
   Simple / Unicycle: must enter the goal region and stay in it until the last step, and must never enter an obstacle or leave the board.
   Docking: must be in the goal region at the last step, slower than `VDOCK`, and must never enter an obstacle or leave the board.
   Cart-pole: at the last step in the goal range and at rest, upright (terminal limits); never beyond `THMAX`; stays on the track.
2. Save a rollout GIF in `../Rollouts/<N> rollout/<PIBC or BC>` (the next run replaces it) and show the plots (true solver trajectory in black, network in red).

Obstacles are checked at the time steps, like in the solvers, not between them.

## Requirements

`torch`, `onnx`, `onnxruntime`, `numpy`, `pandas`, `matplotlib`, `Pillow` (GIFs), `tqdm`.
