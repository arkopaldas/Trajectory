# Generators

Batch dataset generators: each script draws many random start states, solves the planning problem from every one of them
with the expert solver (in parallel) and writes one CSV row per trajectory to
`Datasets/Results/<MAX_INSTANCES> Trajectories/<Model> Model Result.csv`. The column layout comes from the schema CSV in
`Datasets/Schemas` (documented in that folder's README).

| Script | Model | Start state | Expert | Output file |
|---|---|---|---|---|
| `simple.py` | Simple | (x, y) | Z3 SMT | `Simple Model Result.csv` |
| `unicycle.py` | Unicycle | (x, y, theta) | MILP, heading bins | `Unicycle Model Result.csv` |
| `docking.py` | 2D docking, Clohessy-Wiltshire | (x, y, vx, vy) | MILP | `Docking Model Result.csv` |
| `cartpole.py` | Inverted pendulum on a cart | (x, v, theta, omega) | LP, or MILP with angle bins | `Cartpole Model Result.csv` |

Run from this folder, for example `python docking.py`. The size of the dataset is `MAX_INSTANCES` in `config.py`
(10, 100, 1000, 10000 or 100000 trajectories).

## Shared files

* `config.py` - one file. Section 1 is common (regions, obstacles, safety margins, horizons, number of instances, workers, solver
  limit, constants), then one block per model (`SIMPLE_*`, `UNICYCLE_*`, `DOCK_*`, `POLE_*`, including the ranges the start
  states are drawn from), then the input / output paths. Names and values match `Controllers/config.py` of the
  project, except the goal, track and rest margins, which exist only here.
* `common.py` - start-state sampling (`generate_points`, fast grid-based version that returns the same points as the old
  O(n^2) rejection loop), solver wrapper, big-M obstacle constraints, L1 helper, LQR gain, and `run_generation`
  (parallel solving and CSV writing). Each generator only contains its own model.
* `routes.py` - decides which way around the obstacles the expert takes from which start (Simple, Unicycle, Docking). `python routes.py` prints the
  routes in use.
* `recovery.py` - extra trajectories that start next to the normal ones (`RECOVERY`) or in the start region close to the border between two
  routes (`BORDER_STARTS`), written to `<Model> Model Recovery.csv` in the same folder. Runs
  automatically after the normal dataset; `python recovery.py unicycle` repeats it for one model.
* `progress.py` - progress bar (unchanged).

## Notes

* **Safety margins** are plain numbers in section 1 of `config.py`; edit them there. 0 = no margin for that limit. The CSV always stores
  the true limits. Generate the dataset and train again after a change.

  | Setting | Default | Keeps the expert away from | Models |
  |---|---|---|---|
  | `MARGIN` | 2.5 | the obstacles | Simple, Unicycle, Docking |
  | `GOAL_MARGIN` | 2.5 (below 5) | the border of the goal region at the end | Simple, Unicycle |
  | `POLE_TRACK_MARGIN` | 1.0 m | the ends of the track | Cart-pole |
  | `POLE_REST_MARGIN` | 0.9 (fraction, below 1) | the terminal speed, angle and rate limits | Cart-pole |

  The last three set to 0 give the datasets of the version before these margins existed.
* **Start heading of the Unicycle**: drawn at random (`UNICYCLE_RANDOM_HEADING`). If it points away from the first move, the expert first turns on the spot.
* **Routes**: `ROUTE_COUNT` (4) routes, none longer than `ROUTE_DETOUR` (1.10) times the shortest; routes that pass the same corner but part later
  keep `ROUTE_LANE` (4.0) apart. `ROUTE_COUNT = 0`, `PATH_W_DIST = 0`, `RECOVERY = {}`, `BORDER_STARTS = {}`, `ROUTE_CLEARANCE = 0` and `UNICYCLE_RANDOM_HEADING = False` give the
  experts of the earlier version. With `ROUTE_COUNT = 0` and `"euclidean"` the Unicycle takes minutes instead of seconds per trajectory.
* `SEED`, `MAX_INSTANCES` and `OUTPUT_FOLDER` (full path) can be set as environment variables. `PLANNING_MARGINS=0` is used by
  `../Neural Networks/make_test_set.py`: it sets the last three margins to 0 and
  switches `RECOVERY`, `BORDER_STARTS` and `ROUTE_CLEARANCE` off for that run only.
* `STATUS` of the PuLP based models is `Optimal`, `Feasible` (the per-instance time limit `SOLVER_TIME_LIMIT` was hit; the
  trajectory satisfies every constraint but may not be optimal), `Infeasible` or `Not Solved`. The neural-network training keeps
  `Optimal` and `Feasible` rows.
* Each worker process runs its solver with one thread. `NUM_WORKERS` defaults to the number of CPU cores.
* `SEED` in `config.py` makes the start states reproducible (`None` = different every run). It is separate from the training seed in
  `../Neural Networks/config.py`.
* Size of the result files: about 7 KB per docking row and 12 KB per cart-pole row, i.e. roughly 0.7 GB and 1.2 GB for 100000 trajectories.
* Measured time per instance on one core (HiGHS): Simple 0.05 s, Unicycle 0.5 s, Docking 1.6 s, Cartpole 0.07 s.
* The generators stop with an error if the schema CSV and the values they produce do not have the same columns.

## Requirements

`numpy`, `pandas`, `tqdm`, `pulp<4` (the classic `LpVariable(lowBound=...)` API; pulp 4.x breaks it), `highspy` (HiGHS; otherwise
the HiGHS command-line program or CBC is used), `z3-solver` (Simple), `scipy` (optional, for the cart-pole LQR gain).
