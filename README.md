# Trajectory

A research codebase for **trajectory planning with formal methods (SMT / MILP)**, **neural-network imitation learning** and
**formal verification of the learned controllers**. Four motion models are studied:

- a **Simple** model: a point that is steered directly by its velocity (kinematic single integrator),
- a **Unicycle** model: a robot that drives forward with speed `v` and turns with angular velocity `ω`,
- a **Docking** model: a chaser spacecraft that approaches a target in orbit (2D Clohessy–Wiltshire relative motion), steered
  by its thrust acceleration (second-order, linear), and
- a **Cart-pole** model: an inverted pendulum on a cart that is carried along a track while the pole is kept upright
  (second-order, nonlinear, unstable).

The formal verification currently covers the Simple and Unicycle models only.

The idea in one sentence: an optimiser (the *expert*) plans collision-free trajectories from many start points, a neural
network learns to imitate that expert (`state → control`), and the learned network is then **verified** in closed loop with
Marabou and, if it is unsafe, **fine-tuned with counterexamples (CEGIS)**.

---

## Project Structure

```text
Codebase/                                 # repository root
│
├── Controllers/                          # Single-instance solvers (quick checks, formulation tuning; see its README)
│   ├── config.py                         #   constants: common section, then one block per model
│   ├── common.py                         #   solver wrapper, obstacle constraints, L1 helper, LQR gain, plots, GIFs
│   ├── checks.py                         #   independent checker: replays the dynamics, re-checks every constraint and the cost
│   ├── smt_simple.py                     #   Z3 (SMT) planner, Simple model
│   ├── milp_unicycle.py                  #   PuLP (MILP) planner, Unicycle model
│   ├── milp_docking.py                   #   PuLP (MILP) planner, Docking model
│   └── milp_cartpole.py                  #   PuLP planner, Cart-pole model (LP, or MILP with angle bins)
│
├── Generators/                           # Batch dataset generators (parallel, many start points; see its README)
│   ├── config.py                         #   common section, one block per model, start-state ranges, file paths
│   ├── common.py                         #   start-state sampling, solver wrapper, obstacle / L1 helpers, parallel run + CSV writing
│   ├── simple.py                         #   writes "Simple Model Result.csv"
│   ├── unicycle.py                       #   writes "Unicycle Model Result.csv"
│   ├── docking.py                        #   writes "Docking Model Result.csv"
│   ├── cartpole.py                       #   writes "Cartpole Model Result.csv"
│   └── progress.py                       #   live progress bar used by the generators
│
├── Datasets/                             # Data (see Datasets/README.md)
│   ├── Schemas/                          #   header-only CSVs that define the column layout of the datasets
│   ├── Results/<N> Trajectories/         #   generated expert datasets (created by Generators, not stored in git)
│   └── Counterexamples/<N> Trajectories/ #   unsafe trajectories found by the verifier
│
├── Neural Networks/                      # Imitation learning (see its README)
│   ├── config.py                         #   common settings, per-model loss weights / horizons, per-dataset-size presets
│   ├── systems.py                        #   registry of the four models: keys, TRUE physics, loss weights, success criteria
│   ├── dataset.py                        #   CSV -> training windows -> PyTorch data loaders
│   ├── utils.py                          #   loss, training / evaluation loops, ONNX export, closed-loop rollout
│   ├── plots.py                          #   plots and GIFs
│   ├── pipeline.py                       #   the shared training and prediction routines
│   ├── progress.py                       #   live progress bar (same file as in Generators/)
│   ├── train_<model>.py                  #   trains the network of a model and exports <Model>.onnx (simple, unicycle, docking, cartpole)
│   ├── train_all.py                      #   runs the four trainings in parallel
│   ├── predict_<model>.py                #   closed-loop rollout vs. the expert trajectory + closed-loop evaluation
│   └── Arch/                             #   network architectures
│       ├── base.py                       #     NormalizedNet (z-score normalisation + ONNX folding), controller_mlp (layer layout)
│       ├── simple_net.py                 #     SimpleNet   (2 -> ... -> 2)
│       ├── unicycle_net.py               #     UnicycleNet (3 -> ... -> 2)
│       ├── docking_net.py                #     DockingNet  (4 -> ... -> 2)
│       └── cartpole_net.py               #     CartpoleNet (4 -> ... -> 1)
│
├── Networks/<N> Trained/                 # Trained networks (ONNX), one folder per dataset size
│   ├── Simple.onnx   (+ Simple.onnx.data in the older folders)
│   ├── Unicycle.onnx
│   ├── Docking.onnx
│   └── Cartpole.onnx
│
├── Verification/                         # Formal verification (Marabou) and CEGIS fine-tuning (Simple and Unicycle only; see its own README)
│   ├── config.py                         #   constraint switches, tolerances, start-cell grid, Marabou and CEGIS settings
│   ├── constraints.py                    #   the safety constraints, defined once
│   ├── utils.py                          #   environment from the CSV, ONNX reader, exact rollout, counterexample I/O
│   ├── marabou_encoder.py                #   closed-loop encoding for Marabou
│   ├── verifier.py                       #   cell-by-cell verification, SAFE / UNSAFE / UNKNOWN
│   ├── cegis.py                          #   counterexample-guided fine-tuning loop
│   ├── verify_simple.py / verify_unicycle.py   # entry points: verification
│   ├── cegis_simple.py  / cegis_unicycle.py    # entry points: CEGIS
│   ├── selftest.py                       #   Marabou-free consistency test of the encoding
│   └── Results/<N> Trained/              #   per-cell verification tables (created on run)
│
├── Experiments/                          # Stand-alone side studies (not part of the main pipeline)
│   ├── config.py                         #   constants of the experiments
│   ├── milp_simple.py                    #   MILP with half-space obstacles (rectangles, circles, polygons)
│   ├── milp_fixed_unicycle.py            #   unicycle MILP from one random start point
│   ├── smt_unicycle.py                   #   unicycle SMT model with heading bins (angles in degrees)
│   ├── rl_unicycle.py                    #   tabular Q-learning unicycle with an animated rollout
│   └── unicycle_trajectory.gif           #   example output of rl_unicycle.py
│
├── Instructions.md / Prompt.md           # Design brief / prompt that specified the Verification module
└── README.md
```

> Every script imports its neighbours with plain `from config import ...`, so **run each script from inside its own
> folder** (e.g. `cd "Neural Networks"` and then `python train_simple.py`).

---

## Models

### Simple model
A point that moves freely in 2D and is controlled by its velocity `(vx, vy)`:

```
x' = x + vx · dt        y' = y + vy · dt        |vx|, |vy| ≤ VMAX
```
The network takes the state `(x, y)` and predicts the control `(vx, vy)`. The expert encoding is exact (linear).

### Unicycle model
A robot with speed `v ∈ [0, VMAX]` and turn rate `ω ∈ [WMIN, WMAX]`:

```
x' = x + v · cos(θ) · dt      y' = y + v · sin(θ) · dt      θ' = θ + ω · dt
```
The network takes the state `(x, y, θ)` and predicts the control `(v, ω)`.

### Docking model
A chaser spacecraft approaches a target on a circular orbit. `(x, y)` is the chaser position in the rotating frame of the target
(`x` radial, `y` along the orbit), `(ax, ay)` the thrust acceleration, `n = sqrt(μ/R³)` the orbit rate of the target
(about 0.00113 rad/s at 400 km altitude). SI units, textbook constants (`μ = 3.986004418·10¹⁴ m³/s²`, Earth radius 6.371·10⁶ m):

```
x' = x + vx · dt                         y' = y + vy · dt
vx' = vx + (3n²·x + 2n·vy + ax) · dt     vy' = vy + (−2n·vx + ay) · dt        |ax|, |ay| ≤ AMAX,  |vx|, |vy| ≤ VMAX
```
The chaser must end in the goal region with a small speed (*soft docking*, `|vx|, |vy| ≤ VDOCK`, held for the last `HOLD` states) and
keep `MARGIN` away from the obstacles (keep-out zones). The objective is the fuel (L1 norm of the thrust, i.e. the total Δv) plus a
small L1 distance to the goal centre. The network takes `(x, y, vx, vy)` and predicts `(ax, ay)`. The equations are linear, so the
expert encoding is **exact**.

### Cart-pole model (inverted pendulum on a cart, *balance while transporting*)
A cart (mass `M`) moves along a track `x ∈ [0, 100]` m; a pole of length `l` with tip mass `m` is hinged on it, `θ` is the pole angle
from upright and `F` the force on the cart. SI units:

```
x' = x + v · dt                                θ' = θ + ω · dt
v' = v + dt · (F + m·sin θ·(l·ω² − g·cos θ)) / (M + m·sin² θ)
ω' = ω + dt · (−F·cos θ − m·l·ω²·sin θ·cos θ + (M+m)·g·sin θ) / (l·(M + m·sin² θ))
```
The cart starts in the start range with the pole tilted (`TH0`) and possibly already moving (`V0`), must be carried to the goal range
and end at rest with the pole upright, and the pole must never lean beyond `THMAX`. The upright position is unstable, so the controller
has to catch the pole first. The network takes `(x, v, θ, ω)` and predicts `F`. There are no obstacles; starts at the very left of the track
with the pole leaning left and little speed are infeasible by physics (the cart cannot first move left) and are stored as `Infeasible` rows.

> **Approximations in the experts.** `cos` and `sin` cannot be used in an MILP, so the unicycle expert (`Generators/unicycle.py`,
> `Controllers/milp_unicycle.py`) cuts the heading into bins of width `DTHETA` (45°) and uses the cos / sin of the bin centre.
> The cart-pole expert linearises the pendulum around the centre of the angle bin `θ` lies in (one bin = the small-angle model,
> a pure LP; `POLE_THETA_BINS > 1` gives a MILP) and, because the upright is unstable, optimises over a pre-stabilised force
> `F = v_c − K·s` (a change of variables, same optimum). The generated trajectories are therefore only approximately consistent with
> the exact dynamics (the Simple and Docking experts are exact). The neural-network training, the prediction scripts and the
> verifier all use the **exact** dynamics.

### Planning problem (Simple, Unicycle, Docking)
A 100 × 100 workspace. The robot starts anywhere in the start region `(0, 0, 10, 10)`, must end in the goal region
`(90, 90, 100, 100)` and must stay at least `MARGIN` away from eight rectangular obstacles. Regions are always written
`(x_min, y_min, x_max, y_max)`. The path length that is minimised is the *Manhattan* length `Σ(|Δx| + |Δy|)` (Docking: fuel plus a small
distance term, see above). The cart-pole uses the x-ranges of the same two regions as its track layout.

---

## Pipeline

```
Controllers / Experiments            (single-instance solvers for testing and tuning)
        │
        ▼
Generators ──► Datasets/Results/<N> Trajectories/*.csv ──► Neural Networks (train) ──► Networks/<N> Trained/*.onnx
                                                                                          │            │
                                                                       Neural Networks (predict)   Verification (Marabou)
                                                                                                       │
                                                                          SAFE ◄── UNSAFE ──► counterexamples ──► CEGIS
                                                                                                                    │
                                                                                      Networks/<N> Trained/<Model>_CEGIS.onnx
```

1. **Controllers** – standalone single-run solvers for quick verification and tuning of the expert formulation.
2. **Experiments** – extended single-run variants (half-space obstacles, fixed start point, SMT unicycle, reinforcement learning).
3. **Generators** – parallelised batch solvers that write thousands of trajectories to CSV (one row per start point).
4. **Neural Networks** – physics-informed behavioural cloning: the network predicts the control, the **true** dynamics turn it into
   the next state, and the loss compares that state with the next state of the expert trajectory (for the second-order Docking and
   Cart-pole models over a rollout horizon of several steps).
5. **Verification** – closed-loop formal verification of the trained network with Marabou, and CEGIS fine-tuning if it is unsafe.

---

## Dependencies

Python 3.11 is recommended (the verification module was developed with it).

```bash
# expert solvers, data and training
pip install z3-solver "pulp<4" highspy numpy pandas matplotlib tqdm torch onnx onnxruntime pillow
# optional: colours of the progress bar in older Windows consoles
pip install colorama
# verification / CEGIS only
pip install maraboupy
```

| Package               | Purpose                                                                       |
| --------------------- | ----------------------------------------------------------------------------- |
| `z3-solver`           | SMT solver (Z3) for the Simple-model planner and the SMT unicycle experiment  |
| `pulp<4`, `highspy`   | MILP modelling (PuLP 4.x changed the `LpVariable` API and breaks the scripts); HiGHS is tried first, CBC (bundled with PuLP) is the fallback |
| `scipy` (optional)    | Riccati solver for the cart-pole pre-stabilisation gain (a plain iteration is used without it) |
| `torch`               | Training and fine-tuning of the neural networks                               |
| `onnx`, `onnxruntime` | Export, reading and executing the trained networks                            |
| `numpy`, `pandas`     | Arrays and CSV I/O                                                            |
| `matplotlib`, `pillow`| Plots and rollout GIFs (Pillow writes the GIFs)                               |
| `tqdm`                | Base of the live progress bar in `progress.py`                                |
| `maraboupy`           | Marabou verifier (only needed in `Verification/`, not for `selftest.py`)      |

---

## Usage

### 1. Run a single controller (quick test)
```bash
cd Controllers
python smt_simple.py
python milp_unicycle.py
python milp_docking.py
python milp_cartpole.py
```
Each script solves one problem, prints the result and an independent check (`checks.py` replays the dynamics and re-verifies every
constraint and the cost), shows a plot, saves a PNG and a GIF to `Controllers/Outputs/` and prints a timing summary. Settings are in
`Controllers/config.py`; see `Controllers/README.md`.

### 2. Generate a dataset
```bash
cd Generators
python simple.py
python unicycle.py
python docking.py
python cartpole.py
```
The number of start points is `MAX_INSTANCES` in `Generators/config.py` (it also names the output folder).
Results are written to `Datasets/Results/<MAX_INSTANCES> Trajectories/<Model> Model Result.csv`.
`NUM_WORKERS` (default: all CPU cores) controls the parallelism; lower it on a weak machine. `SOLVER_TIME_LIMIT` (60 s) bounds one
instance of the PuLP based models; a trajectory found when the limit is hit is stored with `STATUS = Feasible`. Measured time per
instance on one core: Simple 0.05 s, Unicycle 0.5 s, Docking 1.6 s, Cart-pole 0.07 s; a result file takes about 7 KB per docking row
and 12 KB per cart-pole row.

### 3. Train a neural network
```bash
cd "Neural Networks"
python train_simple.py
python train_unicycle.py
python train_docking.py
python train_cartpole.py
python train_all.py          # all four at once, in parallel
```
Set `DATASET_SIZE` in `Neural Networks/config.py` to the size of the dataset you generated. It selects the dataset folder,
the output folder (`Networks/<N> Trained/`) and the hyper-parameter preset:

| Dataset size | Batch | Learning rate | Epochs |
| ------------ | ----- | ------------- | ------ |
| 10           | 32    | 1e-4          | 350    |
| 100          | 64    | 3e-4          | 250    |
| 1000         | 128   | 5e-4          | 150    |
| 10000        | 256   | 1e-3          | 100    |
| 100000       | 512   | 2e-3          | 60     |

The rollout horizon (how many steps the network is unrolled through the physics during training) is 1 for Simple and Unicycle, and
`DOCK_ROLLOUT_HORIZON = 4` / `POLE_ROLLOUT_HORIZON = 8` for the second-order models (see `Neural Networks/README.md`, *Choosing the horizon*).

(`BATCH_SIZE`, `LR` and `EPOCHS` of `TRAINING_PRESETS` are used. The `PATIENCE` and `SCHEDULER` entries are listed in the
config but are not implemented by the training loop, which uses plain Adam.)

### 4. Run inference
```bash
cd "Neural Networks"
python predict_simple.py
python predict_unicycle.py
python predict_docking.py
python predict_cartpole.py
```
A random trajectory is taken from the dataset; the network drives the system in closed loop from the same start state. The
predicted motion is compared with the expert's (plots) and an animation `<Model>_rollout.gif` is saved next to the model. Before the
plots, a closed-loop evaluation prints the share of `EVAL_ROLLOUTS` random dataset trajectories that the network completes
(goal reached, no collision, soft docking, pole kept upright and on the track, ...).

### 5. Verify a network and fine-tune it
```bash
cd Verification
pip install maraboupy
python selftest.py            # checks the encoding without Marabou
python verify_simple.py       # SAFE / UNSAFE / UNKNOWN
python verify_unicycle.py
python cegis_simple.py        # fine-tune with counterexamples until SAFE
python cegis_unicycle.py
```
No script takes arguments; everything is set in `Verification/config.py`. See [`Verification/README.md`](Verification/README.md)
for how the verification works, the safety constraints, the outputs and the CEGIS loss.

### 6. Experiments
```bash
cd Experiments
python milp_simple.py
python milp_fixed_unicycle.py
python smt_unicycle.py
python rl_unicycle.py [--save-gif]
```

---

## Dataset Schema

The generators write one **row per start point**. The column layout is defined by the header-only files in
`Datasets/Schemas/`; each column is explained in [`Datasets/Schemas/README.md`](Datasets/Schemas/README.md) and the
counterexample files in [`Datasets/Counterexamples/README.md`](Datasets/Counterexamples/README.md). In short:

### Simple model
| Column                                                    | Description                                                                                 |
| --------------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| `BOUND`                                                   | Time horizon in seconds                                                                     |
| `DT`                                                      | Time step                                                                                   |
| `VMIN` / `VMAX`                                           | Velocity bounds (per axis)                                                                  |
| `MARGIN`                                                  | Obstacle clearance margin                                                                   |
| `START` / `GOAL`                                          | Start and goal regions `(x1, y1, x2, y2)`                                                   |
| `OBSTACLES`                                               | List of obstacle rectangles                                                                 |
| `OPTIMIZE`                                                | Whether the path length was minimised                                                       |
| `STATUS`                                                  | `SAT` or `UNSAT`                                                                            |
| `TOTAL STEPS`                                             | Number of time steps `T`                                                                    |
| `LENGTH`                                                  | Total (Manhattan) path length                                                               |
| `BUILD TIME (ms)` / `SOLVE TIME (ms)` / `TOTAL TIME (ms)` | Timing breakdown                                                                            |
| `DATA POINTS`                                             | Per-step data `[{t, x, y, vx, vy}, ...]` (stored as text; `None` controls at the last step) |

### Unicycle model
Same as above, plus:

| Column            | Description                                                                        |
| ----------------- | ---------------------------------------------------------------------------------- |
| `WMIN` / `WMAX`   | Angular velocity bounds (rad/s)                                                    |
| `THMIN` / `THMAX` | Heading bounds (rad)                                                               |
| `DTHETA`          | Width of the heading bins used by the MILP approximation (rad)                     |
| `SOLVER`          | Solver that produced the row (`HiGHS` or `CBC`; `Marabou` in counterexample files) |
| `STATUS`          | PuLP status (`Optimal`, `Infeasible`, ...) instead of `SAT` / `UNSAT`              |
| `DATA POINTS`     | Per-step data `[{t, x, y, v, omega, theta}, ...]`                                  |

### Docking model
Same idea (see `Datasets/Schemas/README.md` for every column), with SI units and these differences:

| Column                    | Description                                                                              |
| ------------------------- | ---------------------------------------------------------------------------------------- |
| `ORBIT RATE`              | Orbit rate `n` of the target in rad/s                                                    |
| `AMIN` / `AMAX`           | Thrust bounds per axis (m/s²)                                                            |
| `VMIN` / `VMAX`, `VDOCK`  | Relative-speed bounds per axis and the soft-docking speed limit (m/s)                    |
| `V0MIN` / `V0MAX`, `HOLD`, `W_DIST` | Range of the initial velocity, number of final states that must satisfy the docking condition, weight of the distance term |
| `FUEL` / `COST`           | Total Δv (m/s) and the optimised objective (fuel + `W_DIST` · distance)                  |
| `STATUS`, `SOLVER`        | `Optimal`, `Feasible` (time limit), `Infeasible`, `Not Solved`; `HiGHS` or `CBC`         |
| `DATA POINTS`             | `[{t, x, y, vx, vy, ax, ay}, ...]`                                                       |

### Cart-pole model
No `MARGIN` / `OBSTACLES`; `START` / `GOAL` are x-ranges `(x_min, x_max)`. Additional columns: `CART MASS`, `POLE MASS`, `POLE LENGTH`,
`GRAVITY`, `FMIN` / `FMAX` (force), `VMIN` / `VMAX` (cart speed), `WMIN` / `WMAX` (pole rate), `THMIN` / `THMAX` (pole angle),
`THETA BINS`, the start-state ranges `V0MIN` ... `W0MAX`, the terminal limits `TERM V` / `TERM TH` / `TERM W`, `HOLD`, the objective weights
`W_EFFORT` / `W_DIST` / `W_TILT`, `COST`; `DATA POINTS` = `[{t, x, v, theta, omega, F}, ...]`.

---

## Notes

- **Datasets are not stored here.** The generated `Datasets/Results/` CSVs are large (up to 100 000 trajectories);
  generate them with the scripts in `Generators/`, or host them separately (Git LFS, a release asset, a data registry).
  GitHub rejects single files above 100 MB.
- **ONNX external data.** `Simple.onnx` in the folders for 10 – 10000 trajectories stores its weights in `Simple.onnx.data`
  (older exporter); keep the two files next to each other. The newer `Unicycle.onnx` files and
  `100000 Trained/Simple.onnx` are self-contained (the current export in `Neural Networks/utils.py`); the matching
  `Unicycle.onnx.data` files in the older folders are left-overs and are not read by the `.onnx` file.
- **Matching sizes.** `DATASET_SIZE` in `Neural Networks/config.py` and in `Verification/config.py`, and `MAX_INSTANCES` in
  `Generators/config.py`, must agree so that the scripts find the right dataset and network folders.
- The batch / training / verification entry scripts (`Generators/`, `Neural Networks/train_*`, `predict_*`, `Verification/verify_*`, `cegis_*`) use `if __name__ == "__main__":` guards, which makes them safe for `multiprocessing` on Windows. The single-run scripts in `Controllers/` and `Experiments/` (except `rl_unicycle.py`) execute immediately when started and are meant to be run directly, not imported.
- Paths are built with `os.path`, so the code runs on Windows, Linux and macOS.
- The constants of the planning problem exist in three places that are **not linked**: `Controllers/config.py`,
  `Generators/config.py` and `Experiments/config.py`. The verifier reads none of them; it reads the problem from the
  first row of the dataset CSV, so it always checks what the network was trained for. `Controllers/config.py` and
  `Generators/config.py` use the same names and values for everything they share (only `SOLVER_TIME_LIMIT` differs: 600 s for one
  interactive run, 60 s per instance in a batch).

### Known limitations
- The unicycle expert data uses the binned (approximate) `cos` / `sin`, and the cart-pole expert data the linearised pendulum; see *Models*.
- The experts enforce the obstacle margin at the **sampled states** only. With long steps a straight segment between two states can
  clip an obstacle corner (about 0.5 units for a Unicycle plan; none for the Simple, Docking and Cart-pole plans checked).
  `Controllers/checks.py` reports this.
- The formal verification (`Verification/`) is not yet available for the Docking and Cart-pole models.
- The Unicycle dataset in the repository records `MARGIN = 2`, while `Generators/config.py` says 2.5; regenerate the dataset for a consistent setting.
- Cart-pole: the expert force is bang-off-bang (the usual result of an L1 effort cost) and a network trained on few trajectories learns a
  smoothed version, so it can arrive late and still moving; see `Neural Networks/README.md`.
- `Experiments/smt_unicycle.py`: the helper `angle_based_expr` is given `x[t]` as base for both the `x` and the `y` update, so the
  `y` constraint reads `y[t+1] == x[t] + v·sin(θ)·dt`. Check this before relying on that experiment.
- `Experiments/milp_simple.py`: for circles and polygons the half-space normals are not normalised, so `MARGIN` is not an exact
  Euclidean distance there (it is for rectangles). Circles are approximated by an inscribed 8-gon.
- Several configuration entries and helpers are kept for reference but are currently unused: `PATIENCE` / `SCHEDULER`,
  `MAX_OBSTACLES` / `encode_obstacles`, `ROLLOUT_STEPS` / `build_*_sequences` (all in `Neural Networks`).
