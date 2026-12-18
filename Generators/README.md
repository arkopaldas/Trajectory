# Generators

Batch dataset generators: each script draws many random start states, solves the planning problem from every one of them
with the expert solver (in parallel) and writes one CSV row per trajectory to
`Datasets/Results/<MAX_INSTANCES> Trajectories/<Model> Model Result.csv`. The column layout comes from the schema CSV in
`Datasets/Schemas` (documented in that folder's README).

| Script | Model | Start state | Expert | Output file |
|---|---|---|---|---|
| `simple.py` | Simple | (x, y) | Z3 SMT | `Simple Model Result.csv` |
| `unicycle.py` | Unicycle | (x, y) | MILP, heading bins | `Unicycle Model Result.csv` |
| `docking.py` | 2D docking, Clohessy-Wiltshire | (x, y, vx, vy) | MILP | `Docking Model Result.csv` |
| `cartpole.py` | Inverted pendulum on a cart | (x, v, theta, omega) | LP, or MILP with angle bins | `Cartpole Model Result.csv` |

Run from this folder, for example `python docking.py`. The size of the dataset is `MAX_INSTANCES` in `config.py`
(10, 100, 1000, 10000 or 100000 trajectories).

## Shared files

* `config.py` - one file. Section 1 is common (regions, obstacles, margin, horizons, number of instances, workers, solver
  limit, constants), then one block per model (`SIMPLE_*`, `UNICYCLE_*`, `DOCK_*`, `POLE_*`, including the ranges the start
  states are drawn from), then the input / output paths. Names and values match `../Controllers/config.py`.
* `common.py` - start-state sampling (`generate_points`, fast grid-based version that returns the same points as the old
  O(n^2) rejection loop), solver wrapper, big-M obstacle constraints, L1 helper, LQR gain, and `run_generation`
  (parallel solving and CSV writing). Each generator only contains its own model.
* `progress.py` - progress bar (unchanged).

## Notes

* `STATUS` of the PuLP based models is `Optimal`, `Feasible` (the per-instance time limit `SOLVER_TIME_LIMIT` was hit; the
  trajectory satisfies every constraint but may not be optimal), `Infeasible` or `Not Solved`. The neural-network training keeps
  `Optimal` and `Feasible` rows.
* Each worker process runs its solver with one thread. `NUM_WORKERS` defaults to the number of CPU cores.
* `SEED` in `config.py` makes the start states reproducible (`None` = different every run).
* Size of the result files: about 7 KB per docking row and 12 KB per cart-pole row, i.e. roughly 0.7 GB and 1.2 GB for 100000 trajectories.
* Measured time per instance on one core (HiGHS): Simple 0.05 s, Unicycle 0.5 s, Docking 1.6 s, Cartpole 0.07 s.
* The generators stop with an error if the schema CSV and the values they produce do not have the same columns.

## Requirements

`numpy`, `pandas`, `tqdm`, `pulp<4` (the classic `LpVariable(lowBound=...)` API; pulp 4.x breaks it), `highspy` (HiGHS; otherwise
the HiGHS command-line program or CBC is used), `z3-solver` (Simple), `scipy` (optional, for the cart-pole LQR gain).
