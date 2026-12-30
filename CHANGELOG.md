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
python train_ablation.py      # 40 networks: 4 systems x 2 losses x 5 seeds (about an hour on 4 CPU cores)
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
| `MARGIN`, `GOAL_MARGIN`, `POLE_TRACK_MARGIN`, `POLE_REST_MARGIN` | `Generators/config.py` | safety margins of the expert, 0 = none |

After changing a margin: generate the datasets again, then train again.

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

| System | Expert's data | PIBC | BC |
|---|---|---|---|
| Simple | exact, linear | 100% | 100% |
| Docking | exact, linear | 92.7% | 96.4% |
| Unicycle | approximated, nonlinear | 98.6% | 0% |
| Cart-pole | approximated, nonlinear | 94.9% | 15.7% |

The Unicycle networks also exceed the control limits (speed, turn rate) more often with PIBC than with BC: 16.7% against 5.6% of the steps.

PIBC is far better where the data is approximated, equal on Simple, slightly worse on Docking. The presets were tuned for PIBC with
1000 trajectories; other dataset sizes are untested. The number of Docking updates was doubled after a first look at the test results, so the
Docking test is slightly less independent than the others.
