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
`python predict_docking.py`. The dataset size (`DATASET_SIZE` in `config.py`) selects the dataset folder, the output folder
`Networks/<DATASET_SIZE> Trained` and the training preset.

## The loss (physics-informed behavioural cloning)

The network only predicts the control. The next state is computed from that control with the **true** physics of the model
(unicycle with exact cos / sin, cart-pole with the full nonlinear equations; `systems.py`) and compared with the next state of
the dataset, as a z-score normalised error. Nothing the solvers needed to approximate (heading bins, linearised pole) enters the
loss or the rollouts, so the network produces controls that can be applied to the continuous system as they are. There is no plain
behavioural-cloning loss on the controls anywhere. With a rollout horizon K > 1 the network is fed its own predicted states K times
during training.

## Files

* `config.py` - one file: common settings (split, normalisation, optimiser, ONNX, GIF, evaluation, paths, presets), then the
  loss weights and rollout horizon of every model.
* `systems.py` - one registry for all models: CSV and ONNX names, state / control keys, usable `STATUS` values, the true physics
  (works on torch tensors and numpy arrays alike), loss weights, horizon and the closed-loop success criteria.
* `dataset.py` - cuts trajectories into windows (start state, K controls, K following states), splits and normalises.
* `utils.py` - CSV loading, the loss, training and evaluation loops, ONNX export, the closed-loop rollout with ONNX Runtime.
* `plots.py` - plots and GIFs (path plots for Simple / Unicycle / Docking, snapshots and time histories for the cart-pole).
* `pipeline.py` - `run_training(name)` and `run_prediction(name)`; the `train_*.py` / `predict_*.py` scripts only call them.
* `Arch/` - the networks: every model uses the same layout (hidden widths 256-512-256-128-64, ReLU, z-score normalisation folded
  into the exported file); only the input and output sizes differ.
* `progress.py` - progress bars (unchanged).

## What the predict scripts do

1. Print a **closed-loop evaluation**: from the start state of `EVAL_ROLLOUTS` random dataset trajectories the network drives with
   the exact physics (float64) and the share of runs meeting each criterion is printed.
   Simple / Unicycle: reaches the goal region, never enters an obstacle. Docking: additionally docks softly (final speed within
   `VDOCK`). Cart-pole: reaches the goal range, rests upright (|v|, |theta|, |omega| within the terminal limits), the pole never leans
   beyond `THMAX`, stays on the track.
2. Save a rollout GIF next to the ONNX file and show the plots (true solver trajectory in black, network in red).

Note that the start states are those of dataset trajectories, which the network was trained on.

## Choosing the horizon

Docking and cart-pole are second-order systems: with forward Euler the position / angle update uses the current velocity, so a
control changes them one step later. With a horizon of 1 the loss only sees the velocity update (the thrust or force in disguise);
with K > 1 the position and angle errors caused by the control count. `config.py` therefore has `DOCK_ROLLOUT_HORIZON = 4` and
`POLE_ROLLOUT_HORIZON = 8` (Simple and Unicycle keep `ROLLOUT_HORIZON = 1`).

These defaults come from short trials and are **not conclusive**: 100 trajectories, one seed, closed loop from the training start states.

| Trial | K = 1 | K = 4 | K = 8 |
|---|---|---|---|
| Docking, 100 epochs: runs that never enter an obstacle (all reach the goal and dock softly) | 70% | 88% | 54% |
| Cart-pole, 60 epochs: reaches the goal range | 65% | 100% | 100% |
| Cart-pole: pole never beyond THMAX | 97% | 100% | 100% |
| Cart-pole: rests upright at the end | 55% | 0% | 9% |
| Cart-pole: all criteria met | 21% | 0% | 3% |

Re-tune on your real dataset sizes. Loss weights on v, theta and omega (up to 20x) did not change the cart-pole result.

## Known limitations seen in the trials

* **The cart-pole expert is bang-off-bang** (100 kN impulses, long coasting), the usual result of an L1 effort cost. A network
  trained on few trajectories learns a smoothed force (about 58 kN peak in the trials), so the cart arrives late and still moving
  (about 2.2 m/s at the end, limit 0.1) although the pole stays within its limit. More data and epochs should help; if not, a smoother
  expert objective in `Generators/` is the lever.
* The ONNX check prints the absolute difference between ONNX and PyTorch outputs; for the cart-pole the force is of order 1e5 N, so
  1.6e-2 N is a relative error of about 1e-7 (float32 precision).
* No validation split, early stopping or learning-rate schedule is used (`PATIENCE` / `SCHEDULER` in the presets are not read), and
  the train / test split is over windows, not trajectories. These are unchanged from the original scripts.

## Requirements

`torch`, `onnx`, `onnxruntime`, `numpy`, `pandas`, `matplotlib`, `Pillow` (GIFs), `tqdm`.
