# PIBC update

Learns a controller for four systems (Simple, Unicycle, Docking, Cart-pole) from expert trajectories, and compares two training losses:
PIBC (physics-informed behavioural cloning, the default) and BC (plain behavioural cloning).

## What is in the package

| Folder | What it is | Made by |
|---|---|---|
| `Generators/` | **Code.** Experts that solve the control problem from many start states and write the datasets. | |
| `Neural Networks/` | **Code.** Training, prediction and the PIBC vs BC comparison. | |
| `Datasets/Schemas/` | **Input.** Column layout of the datasets; the generators need it. | |
| `Datasets/Results/1000 Trajectories/` | Output: the training data (1000 start states per system). | `Generators/*.py` |
| `Datasets/Test/` | Output: 200 separate start states per system, used only to compare the networks. | `Neural Networks/make_test_set.py` |
| `Networks/Trained/1000 Trained/` | Output: one network per system and loss, in `PIBC/` and `BC/`. | `Neural Networks/train_*.py` |
| `Networks/Ablation/1000 Ablation/` | Output: the 40 networks of the comparison, in `PIBC/` and `BC/`. | `Neural Networks/train_ablation.py` |
| `Rollouts/1000 rollout/` | Output: closed-loop rollouts as GIFs, in `PIBC/` and `BC/`. | `Neural Networks/predict_*.py` |
| `Comparison/1000 Trained/` | Output: tables and figures of the comparison. | `Neural Networks/compare_losses.py` |

The 1000 in the folder names is the dataset size; another `DATASET_SIZE` gets its own folders. All paths are set in
`Neural Networks/config.py` and `Generators/config.py`.

Every folder except `Datasets/` has its own README; the dataset columns are described in `Datasets/Schemas/README.md`. Keep the folders next
to each other, the scripts find each other by relative paths. `Controllers/` and `Verification/` are not included. `Verification/config.py`
still points to the old network folder; to use it with this layout, change `NETWORK_PATH` there to `Networks/Trained/<N> Trained/PIBC`.

## How to run it

Only want to look at the results? Nothing has to be run: open `Comparison/1000 Trained/`.

**Normal use** (one network per system):

```bash
cd Generators
python generate.py            # 1. datasets of all four systems (or python simple.py, python unicycle.py, ...)
cd "../Neural Networks"
python train_all.py           # 2. train all four (or python train_simple.py, ...)
python predict_unicycle.py    # 3. closed-loop check, plots and GIF of one system
```

**PIBC vs BC comparison** (after step 1):

```bash
cd "Neural Networks"
python make_test_set.py       # 200 new start states per system, solved by the experts
python train_ablation.py      # 40 networks: 4 systems x 2 losses x 5 seeds (a few hours on 4 CPU cores)
python compare_losses.py      # tables and figures -> Comparison/1000 Trained
```

`train_ablation.py` **skips networks that already exist.** After changing the data, a margin or a training preset, delete the folder
`Networks/Ablation/1000 Ablation` first, otherwise the old networks are compared again.

## Settings you are most likely to change

| Setting | File | Meaning |
|---|---|---|
| `LOSS_TYPE` | `Neural Networks/config.py` | `"pibc"` (default) or `"bc"` |
| `DATASET_SIZE` | `Neural Networks/config.py` | which dataset to train on (default 1000) |
| `SEED` | `Neural Networks/config.py` | `None` = every training run is different, a number = repeatable (see below) |
| `MODEL_PRESETS` | `Neural Networks/config.py` | horizon, batch size, learning rate, updates per system |
| `END_HOLD` (in `MODEL_PRESETS`) | `Neural Networks/config.py` | standing-still steps added to the end of each training trajectory, so that the network learns to stop (Unicycle 6, others 0) |
| `MAX_INSTANCES` | `Generators/config.py` | number of trajectories to generate (default 1000) |
| `ROUTE_COUNT` | `Generators/config.py` | number of different routes through the obstacles; the start position decides which one (default 4, 1 = one route, 0 = no rule) |
| `ROUTE_DETOUR` | `Generators/config.py` | how much longer than the shortest route another route may be (1.10 = 10%) |
| `PATH_LENGTH` | `Generators/config.py` | what Simple and Unicycle minimise: `"manhattan"` (L1, default, fast to solve) or `"euclidean"` (driven distance; more than ten times slower for Simple and for the Unicycle without its extra terms) |
| `RECOVERY` | `Generators/config.py` | extra trajectories that show how to get back onto a route, per system (1 = one per normal trajectory, 0 = none) |
| `BORDER_STARTS` | `Generators/config.py` | extra trajectories that start close to the border between two routes, per system (Unicycle 1, others 0) |
| `PATH_W_DIST` | `Generators/config.py` | small extra cost for the distance still left (also L1). Without it and `ROUTE_CLEARANCE` the Unicycle solves about ten times faster (0.2 s instead of 2.3 s), but picks a different one of many equally long paths for every start |
| `ROUTE_CLEARANCE` | `Generators/config.py` | extra distance the Unicycle expert keeps from obstacles where there is room, 0 = off (solves in about half the time; one test network was 94% safe instead of 96.5%) |
| `MARGIN`, `GOAL_MARGIN`, `POLE_TRACK_MARGIN`, `POLE_REST_MARGIN` | `Generators/config.py` | safety margins of the expert, 0 = none |

After changing anything in `Generators/config.py`: generate the datasets again, then train again.

## Different starts, different routes

One network drives Simple, Unicycle and Docking along up to four routes. Which one it takes depends only on the start state; the same start always
gives the same path. How it works (details in `Generators/routes.py` and `Generators/recovery.py`):

1. The generator looks for short, clearly different routes and gives each strip of the start region its own route.
2. The expert solves the shortest path (L1: |dx| + |dy|) on that route. The assigned route is what keeps the path from taking long detours.
3. Extra trajectories start next to the expert's paths and show how to get back. Without them, starts near the border between two strips end in
   the obstacle between the two routes. The Unicycle also gets extra trajectories that start close to such a border (`BORDER_STARTS`).

The networks still get trajectories only. The cart-pole moves along a line, so it has no routes; its data and networks are unchanged.

## What is a seed?

Training uses random numbers: the initial weights, which trajectories are held back for testing, and the order of the batches. A seed is
the number that starts the random generator. The same seed gives the same random choices, a different seed gives a different network.
It is not a quality setting; no seed is better in general.

* **Normal training** has `SEED = None`: a new random network every time, so a run cannot be repeated exactly. Set a number to change that.
* **The comparison** trains with seeds 0 to 4, because one run can be lucky or unlucky. PIBC and BC with the same seed get the same data
  split, initial weights and batches, so only the loss differs. The results are averaged over the five seeds. Report that average; do not
  pick the seed with the best test score.
* The generators have their own `SEED`, for the start states.

## Results (1000 trajectories, mean of 5 seeds)

Share of the test starts from which the network reaches the goal safely, driven by the true dynamics. Simple and Unicycle must also stay in
the goal until the end of the run; passing through it does not count:

| System | Expert's data | PIBC | BC | PIBC, single seeds |
|---|---|---|---|---|
| Simple | exact, linear | 98.9% | 99.4% | 98.5 to 99.0% |
| Docking | exact, linear | 96.4% | 96.6% | 95.5 to 97.5% |
| Unicycle | approximated, nonlinear | 96.2% | 0.2% | 94.5 to 98.0% |
| Cart-pole | approximated, nonlinear | 94.9% | 15.7% | 94.7 to 95.2% |

PIBC is far better where the data is approximated. On Simple and Docking there is no clear difference in success; on Simple the PIBC paths are
a little shorter (136 against 140 driven).

* **Routes:** every PIBC network of Simple, Unicycle and Docking uses all four routes (`Comparison/1000 Trained/routes.csv`).
* **Driven distance** of the successful PIBC runs, compared with the version that drove one or two routes: Unicycle 137 instead of 162,
  Docking 135 instead of 130, Simple 136 in both. Docking is longer because it now also uses the outer routes.
* **Success** of that version on the same kind of test: Unicycle 97.0%, Simple 100%, Docking 92.7%.
* **Control limits:** nothing forces the networks to respect them. The Unicycle exceeds its speed limit in 30% of the steps with PIBC (BC: 33%),
  Simple in 25% (BC: 13%), Docking in 9% (BC: 7%). For the Unicycle with PIBC most of these are tiny: in about 4% of the steps the excess is
  more than 5% of the speed range. The turn rate stays within its limits.

The presets were tuned for PIBC with 1000 trajectories, on start states that are not part of the test; other dataset sizes are untested.
