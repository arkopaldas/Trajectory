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

Two ways of training the network are compared: **PIBC** (*physics-informed behavioural cloning*, the default: the predicted control is
sent through the true dynamics and the resulting next state is compared with the expert's) and plain **BC** (*behavioural cloning*: the
predicted control is compared with the expert's control). See [Results](#results-pibc-vs-bc).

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
│   ├── config.py                         #   common section (margins, path length, routes), one block per model, start-state ranges, file paths
│   ├── common.py                         #   start-state sampling, solver wrapper, obstacle / L1 helpers, parallel run + CSV writing
│   ├── routes.py                         #   gives every start position its route through the obstacles (`python routes.py` prints them)
│   ├── recovery.py                       #   extra trajectories that lead back onto a route, "<Model> Model Recovery.csv" (runs automatically)
│   ├── simple.py                         #   writes "Simple Model Result.csv"
│   ├── unicycle.py                       #   writes "Unicycle Model Result.csv"
│   ├── docking.py                        #   writes "Docking Model Result.csv"
│   ├── cartpole.py                       #   writes "Cartpole Model Result.csv"
│   ├── generate.py                       #   runs the four generators at the same time
│   └── progress.py                       #   live progress bar used by the generators
│
├── Datasets/                             # Data (see Datasets/README.md)
│   ├── Schemas/                          #   header-only CSVs that define the column layout of the datasets
│   ├── Results/<N> Trajectories/         #   generated expert datasets (created by Generators, not stored in git)
│   ├── Test/                             #   200 separate start states per model, only for comparing networks (make_test_set.py)
│   └── Counterexamples/<N> Trajectories/ #   unsafe trajectories found by the verifier
│
├── Neural Networks/                      # Imitation learning (see its README)
│   ├── config.py                         #   loss switch, seed, paths, comparison settings, one training preset and the loss weights per model
│   ├── systems.py                        #   registry of the four models: keys, TRUE physics, loss weights, success criteria
│   ├── dataset.py                        #   CSV (+ recovery CSV) -> training windows -> batches
│   ├── utils.py                          #   the two losses (PIBC, BC), training / evaluation loops, ONNX export, closed-loop rollout
│   ├── plots.py                          #   plots and GIFs
│   ├── pipeline.py                       #   the shared training and prediction routines
│   ├── progress.py                       #   live progress bar (same file as in Generators/)
│   ├── train_<model>.py                  #   trains the network of a model and exports <Model>.onnx (simple, unicycle, docking, cartpole)
│   ├── train_all.py                      #   runs the four trainings in parallel
│   ├── predict_<model>.py                #   closed-loop rollout vs. the expert trajectory + closed-loop evaluation
│   ├── make_test_set.py                  #   comparison, step 1: new start states, solved by the experts
│   ├── train_ablation.py                 #   comparison, step 2: 40 networks (4 models x 2 losses x 5 seeds)
│   ├── compare_losses.py                 #   comparison, step 3: tables and figures, PIBC vs BC
│   └── Arch/                             #   network architectures
│       ├── base.py                       #     NormalizedNet (z-score normalisation + ONNX folding), controller_mlp (layer layout)
│       ├── simple_net.py                 #     SimpleNet   (2 -> ... -> 2)
│       ├── unicycle_net.py               #     UnicycleNet (3 -> ... -> 2)
│       ├── docking_net.py                #     DockingNet  (4 -> ... -> 2)
│       └── cartpole_net.py               #     CartpoleNet (4 -> ... -> 1)
│
├── Networks/                             # Trained networks (ONNX, self-contained; see its README)
│   ├── Trained/<N> Trained/PIBC, BC/     #   one network per model and loss: Simple, Unicycle, Docking, Cartpole .onnx
│   └── Ablation/<N> Ablation/PIBC, BC/   #   networks of the comparison, one folder "seed <k>" per seed, with training logs
│
├── Rollouts/<N> rollout/PIBC, BC/        # Closed-loop rollouts as GIFs (created by predict_<model>.py)
├── Comparison/<N> Trained/               # Tables and figures of the PIBC vs BC comparison (see Comparison/README.md)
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
> folder** (e.g. `cd "Neural Networks"` and then `python train_simple.py`). `<N>` is the number of trajectories of the dataset.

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
The network takes the state `(x, y, θ)` and predicts the control `(v, ω)`. The start heading is drawn at random; if it points away from the
first move, the expert turns on the spot first.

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
`(x_min, y_min, x_max, y_max)`. The cart-pole uses the x-ranges of the same two regions as its track layout.

**Objective.** The path length that is minimised is the *Manhattan* (L1) length `Σ(|Δx| + |Δy|)` (Docking: fuel plus a small distance term, see
above). The generators add a small L1 term for the distance that is still left at every step (`PATH_W_DIST`), because many different paths have
the same L1 length and a network cannot learn from a different choice at every start. For the Unicycle there is also a small penalty for
passing an obstacle closer than necessary (`ROUTE_CLEARANCE`). `PATH_LENGTH = "euclidean"` minimises the driven distance instead; it is
much slower to solve. The planners in `Controllers/` minimise the plain L1 length.

**Different starts, different routes** (generators only). The start region is cut into `ROUTE_COUNT = 4` diagonal strips. Every strip gets
its own route around the obstacles, at most 10% longer than the shortest one (`ROUTE_DETOUR`). The same start always gives the same route.
The network is not told about routes, obstacles, start or goal; it only sees the trajectories.

**Recovery trajectories** (generators only). A network never drives exactly along the expert's path. Extra trajectories therefore start next to the
normal ones and show the way back (`RECOVERY`, one per normal trajectory). The Unicycle gets as many again that start close to the border
between two strips (`BORDER_STARTS`). They are used for training only.

**Margins** (`Generators/config.py`, 0 = off):

| Setting | Default | Keeps the expert away from | Models |
| --- | --- | --- | --- |
| `MARGIN` | 2.5 | the obstacles | Simple, Unicycle, Docking |
| `GOAL_MARGIN` | 2.5 | the border of the goal region at the end | Simple, Unicycle |
| `POLE_TRACK_MARGIN` | 1.0 m | the ends of the track | Cart-pole |
| `POLE_REST_MARGIN` | 0.9 (fraction) | the limits for speed, angle and pole rate at the end | Cart-pole |

After a change of any of these settings, generate the dataset and train again.

---

## Pipeline

```
Controllers / Experiments            (single-instance solvers for testing and tuning)

Generators ──► Datasets/Results/<N> Trajectories/*.csv ──► Neural Networks (train, PIBC or BC) ──► Networks/Trained/<N> Trained/<PIBC or BC>/*.onnx
                                                                                                        │                    │
                                                                                          Neural Networks (predict)   Verification (Marabou)
                                                                                                        │                    │
                                                                                     Rollouts/<N> rollout/*.gif    SAFE ◄────┴────► UNSAFE
                                                                                                                                     │
                                                                                                                     counterexamples ──► CEGIS ──► <Model>_CEGIS.onnx

PIBC vs BC:  make_test_set.py ──► Datasets/Test ──► train_ablation.py ──► Networks/Ablation ──► compare_losses.py ──► Comparison/<N> Trained
```

1. **Controllers** – standalone single-run solvers for quick verification and tuning of the expert formulation.
2. **Experiments** – extended single-run variants (half-space obstacles, fixed start point, SMT unicycle, reinforcement learning).
3. **Generators** – parallelised batch solvers that write thousands of trajectories to CSV (one row per start point), plus the recovery trajectories.
4. **Neural Networks** – physics-informed behavioural cloning (PIBC): the network predicts the control, the **true** dynamics turn it into
   the next state, and the loss compares that state with the next state of the expert trajectory. This is repeated from the network's own
   predicted states over a horizon of several steps. Plain behavioural cloning (BC) can be selected instead for comparison.
5. **Verification** – closed-loop formal verification of the trained network with Marabou, and CEGIS fine-tuning if it is unsafe
   (needs changes before it works with the current folders, see [Verify a network](#6-verify-a-network-and-fine-tune-it)).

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
python generate.py           # all four at the same time
```
The number of start points is `MAX_INSTANCES` in `Generators/config.py` (it also names the output folder).
Results are written to `Datasets/Results/<MAX_INSTANCES> Trajectories/<Model> Model Result.csv`, the recovery trajectories of Simple, Unicycle
and Docking to `<Model> Model Recovery.csv` in the same folder. `SEED` makes the start states repeatable (`None` = different every run).
`NUM_WORKERS` (default: all CPU cores) controls the parallelism; lower it on a weak machine. `SOLVER_TIME_LIMIT` (60 s) bounds one
instance of the PuLP based models; a trajectory found when the limit is hit is stored with `STATUS = Feasible`.

Measured for the 1000-trajectory datasets:

| Model | Solve time per trajectory (one core) | Trajectories solved | Size per row |
| --- | --- | --- | --- |
| Simple | 0.03 s | 1000 + 1000 recovery | 2 KB |
| Unicycle | about 2 to 3.5 s | 1000 + 2000 recovery | 3 KB |
| Docking | 0.5 s | 1000 + 1000 recovery | 7 KB |
| Cart-pole | 0.07 s | 1000 | 12 KB |

Most of the Unicycle's time goes into the two small extra terms of its objective: with `PATH_W_DIST = 0` and `ROUTE_CLEARANCE = 0` (plain L1) it takes
about 0.2 s, but a test network trained on that data was safe from only 28% of the starts. `ROUTE_CLEARANCE = 0` alone roughly halves the time.

### 3. Train a neural network
```bash
cd "Neural Networks"
python train_simple.py
python train_unicycle.py
python train_docking.py
python train_cartpole.py
python train_all.py          # all four at once, in parallel
```
Set `DATASET_SIZE` in `Neural Networks/config.py` to the size of the dataset you generated. It selects the dataset folder and the output
folder (`Networks/Trained/<N> Trained/<PIBC or BC>/`). The recovery file is used automatically if it exists.

**Loss.** `LOSS_TYPE` in `config.py` is `"pibc"` (default) or `"bc"`; the environment variable of the same name overrides it, e.g.
`LOSS_TYPE=bc python train_unicycle.py`. Neither loss knows the obstacles, the start, the goal or the bounds.

**Seed.** `SEED = None` (default) gives a different network every time. Set a number to repeat a run exactly.

**Presets.** Each model has one preset in `MODEL_PRESETS`, used by both losses; only the loss weights differ:

| Model | Horizon K | Batch | Peak learning rate | Gradient clip | Updates | Standing-still steps at the end |
| --- | --- | --- | --- | --- | --- | --- |
| Simple | 4 | 512 | 3e-3 | 1.0 | 15000 | 0 |
| Unicycle | 6 | 256 | 2e-3 | 0.1 | 50000 | 6 |
| Docking | 4 | 256 | 3e-3 | 1.0 | 15000 | 0 |
| Cart-pole | 16 | 128 | 1e-3 | 1.0 | 5000 | 0 |

* The **horizon** is the number of consecutive steps the network is unrolled through the physics (PIBC) or whose controls are compared (BC).
* The **learning rate** warms up over the first 10% of the updates and then decays to zero.
* The **standing-still steps** (`END_HOLD`) teach the Unicycle to stop in the goal instead of driving through it.
* Training stops with an error if the loss is no longer a number; lower `LR` or `CLIP` in that case.

The presets were tuned with 1000 trajectories; other dataset sizes are untested. A PIBC training takes about 45 minutes for the Unicycle and 8 to 15
minutes for the others (one CPU core each, four trainings at a time). Details: `Neural Networks/README.md`.

### 4. Run inference
```bash
cd "Neural Networks"
python predict_simple.py
python predict_unicycle.py
python predict_docking.py
python predict_cartpole.py
```
A random trajectory is taken from the dataset; the network drives the system in closed loop from the same start state. The
predicted motion is compared with the expert's (plots) and an animation is saved as `Rollouts/<N> rollout/<PIBC or BC>/<Model>_rollout.gif`.
`LOSS_TYPE` selects which network is used. Before the
plots, a closed-loop evaluation prints the share of `EVAL_ROLLOUTS` random dataset trajectories that the network completes
(goal reached, no collision, soft docking, pole kept upright and on the track, ...). Simple and Unicycle must also stay in the goal region until
the last step. Many of these starts were used for training; for unseen starts use the comparison below.

### 5. Compare PIBC and BC
```bash
cd "Neural Networks"
python make_test_set.py       # 200 new start states per model, solved by the experts -> Datasets/Test
python train_ablation.py      # 40 networks: 4 models x 2 losses x 5 seeds (several hours on 4 cores) -> Networks/Ablation
python compare_losses.py      # tables and figures -> Comparison/<N> Trained
```
Each script also takes model names, e.g. `python compare_losses.py unicycle`. For one seed both losses get the same data split, initial weights
and batches, so only the loss differs. `train_ablation.py` **skips networks that already exist**: delete `Networks/Ablation/<N> Ablation` after a
change of the data or a preset. How the runs are scored: [`Comparison/README.md`](Comparison/README.md).

### 6. Verify a network and fine-tune it
```bash
cd Verification
pip install maraboupy
python selftest.py            # checks the encoding without Marabou
python verify_simple.py       # SAFE / UNSAFE / UNKNOWN
python verify_unicycle.py
python cegis_simple.py        # fine-tune with counterexamples until SAFE
python cegis_unicycle.py
```
> **The Verification folder has not been updated yet for the current training code and folders.**
> * **Verification:** set `NETWORK_PATH` in `Verification/config.py` to `../Networks/Trained/<N> Trained/PIBC`, i.e.
>   `os.path.join(BASE_DIR, "..", "Networks", "Trained", f"{DATASET_SIZE} Trained", "PIBC") + os.sep`. With that change `selftest.py` passes on
>   the current Simple and Unicycle networks. The Marabou runs themselves have not been repeated on them.
> * **CEGIS does not run at the moment.** `cegis.py` calls `build_simple_dataset` / `build_unicycle_dataset`, which no longer exist in
>   `Neural Networks/dataset.py`, and passes `dt` where `utils.py` now expects the dictionary of model constants.

No script takes arguments; everything is set in `Verification/config.py`. See [`Verification/README.md`](Verification/README.md)
for how the verification works, the safety constraints, the outputs and the CEGIS loss.

### 7. Experiments
```bash
cd Experiments
python milp_simple.py
python milp_fixed_unicycle.py
python smt_unicycle.py
python rl_unicycle.py [--save-gif]
```

---

## Results (PIBC vs BC)

Share of 200 unseen start states from which the network reaches the goal safely on the **true** dynamics (Cart-pole: 187, the other 13 have no
expert solution). 1000 training trajectories, mean of 5 seeds:

| Model | Expert data | PIBC | BC | PIBC, single seeds |
| --- | --- | --- | --- | --- |
| Simple | exact, linear | 98.9% | 99.4% | 98.5 to 99.0% |
| Docking | exact, linear | 96.4% | 96.6% | 95.5 to 97.5% |
| Unicycle | approximated, nonlinear | 96.2% | 0.2% | 94.5 to 98.0% |
| Cart-pole | approximated, nonlinear | 94.9% | 15.7% | 94.7 to 95.2% |

PIBC is far better where the expert data only approximates the true dynamics. On Simple and Docking there is no clear difference in success.
Every PIBC network of Simple, Unicycle and Docking uses all four routes. All metrics, figures and confidence intervals are in `Comparison/<N> Trained/`.

---

## Dataset Schema

The generators write one **row per start point**. The recovery files and the test set have the same columns. The column layout is defined by the header-only files in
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
| `LENGTH`                                                  | Total path length, Manhattan by default (`PATH_LENGTH`)                                     |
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
- **Older networks.** Networks from before the PIBC / BC split lie directly in `Networks/<N> Trained/`. The current scripts neither read nor
  overwrite them. If such a folder contains a `Simple.onnx.data`, keep it next to its `Simple.onnx` (older exporter); newer files are self-contained.
- **Matching sizes.** `DATASET_SIZE` in `Neural Networks/config.py` and in `Verification/config.py`, and `MAX_INSTANCES` in
  `Generators/config.py`, must agree so that the scripts find the right dataset and network folders. The environment variables `DATASET_SIZE`
  and `MAX_INSTANCES` override the two configs outside `Verification/`.
- The batch / training / verification entry scripts (`Generators/`, `Neural Networks/train_*`, `predict_*`, `Verification/verify_*`, `cegis_*`) use `if __name__ == "__main__":` guards, which makes them safe for `multiprocessing` on Windows. The single-run scripts in `Controllers/` and `Experiments/` (except `rl_unicycle.py`) execute immediately when started and are meant to be run directly, not imported.
- Paths are built with `os.path`, so the code runs on Windows, Linux and macOS.
- The constants of the planning problem exist in three places that are **not linked**: `Controllers/config.py`,
  `Generators/config.py` and `Experiments/config.py`. The verifier reads none of them; it reads the problem from the
  first row of the dataset CSV, so it always checks what the network was trained for. `Controllers/config.py` and
  `Generators/config.py` use the same names and values for everything they share (only `SOLVER_TIME_LIMIT` differs: 600 s for one
  interactive run, 60 s per instance in a batch). The routes, recovery trajectories and all margins except `MARGIN` exist only in the generators.

### Known limitations
- The unicycle expert data uses the binned (approximate) `cos` / `sin`, and the cart-pole expert data the linearised pendulum; see *Models*.
- The experts enforce the obstacle margin at the **sampled states** only, and the networks are also scored only there. With long steps a straight
  segment between two states can clip an obstacle corner: about a third of the 1000 Simple plans do, by at most 0.6 units; none of the
  Unicycle and Docking plans do. In `Controllers/` it happens for the Unicycle plan, which has no extra clearance; `Controllers/checks.py` reports it.
- Nothing forces the networks to respect the **control limits**. With PIBC the Unicycle exceeds its speed limit in 30% of the steps (mostly by very
  little), Simple in 25%, Docking in 9% and the Cart-pole in 3%.
- Most remaining failures of the Unicycle, Simple and Docking networks end in an obstacle, and almost all of them start
  within 1 unit of the border between two routes.
- The formal verification (`Verification/`) is not yet available for the Docking and Cart-pole models, and CEGIS has to be adapted to the current
  training code (see *Usage*, step 6).
- Datasets made before the routes and the new margins existed do not match the current presets; generate them again before training.
- Cart-pole: the expert force is bang-off-bang (the usual result of an L1 effort cost) and the network learns a smoothed version. The remaining
  failures leave the track.
- `Experiments/smt_unicycle.py`: the helper `angle_based_expr` is given `x[t]` as base for both the `x` and the `y` update, so the
  `y` constraint reads `y[t+1] == x[t] + v·sin(θ)·dt`. Check this before relying on that experiment.
- `Experiments/milp_simple.py`: for circles and polygons the half-space normals are not normalised, so `MARGIN` is not an exact
  Euclidean distance there (it is for rectangles). Circles are approximated by an inscribed 8-gon.
- Several configuration entries and helpers are kept for reference but are currently unused: `MAX_OBSTACLES` /
  `encode_obstacles` (in `Neural Networks`).
