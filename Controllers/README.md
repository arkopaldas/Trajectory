# Controllers

Single-instance planners: each script solves **one** trajectory-planning problem, checks the result independently,
plots it and saves a PNG and a GIF. Use them to check and tune a formulation before running the batch generators in
`../Generators`.

| Script | Model | State -> control | Solver |
|---|---|---|---|
| `smt_simple.py` | Simple (point steered by its velocity) | (x, y) -> (vx, vy) | Z3 SMT |
| `milp_unicycle.py` | Unicycle (non-holonomic) | (x, y, theta) -> (v, omega) | MILP, heading bins |
| `milp_docking.py` | 2D docking, Clohessy-Wiltshire | (x, y, vx, vy) -> (ax, ay) | MILP |
| `milp_cartpole.py` | Inverted pendulum on a cart, balance while transporting | (x, v, theta, omega) -> F | LP, or MILP with angle bins |

Run any of them from this folder: `python milp_docking.py`.

## Shared files (used by every model)

* `config.py` - one file. Section 1 is **common** (workspace, regions, obstacles, margin, solver and output settings,
  physical constants); then one block per model (`SIMPLE_*`, `UNICYCLE_*`, `DOCK_*`, `POLE_*`).
  Older names changed: `SMT_*` -> `SIMPLE_*`, `MILP_*` -> `UNICYCLE_*` (the names `Generators/config.py` uses). The horizons `TIME_BOUND` (Simple, 60 s), `UNICYCLE_TIME_BOUND` (70 s, so T = 24), `DOCK_TIME_BOUND` and `POLE_TIME_BOUND` sit together in the common section.
  For Simple and Unicycle every constant is identical to `Generators/config.py`.
* `common.py` - solver wrapper (HiGHS -> HiGHS CLI -> CBC, honest `Feasible (time limit)` status), big-M obstacle
  constraints, L1 helper, LQR gain, board drawing, static path figure, GIF writer, timing summary.
* `checks.py` - independent checker per model. It replays the dynamics with plain numpy from the returned states and
  controls and re-checks every constraint and the cost (`PASS` / `FAIL`); `INFO` lines give extra facts (for example the
  gap between a planner's approximation and the true dynamics).

## Settings worth knowing

* `SHOW_PLOT`, `SAVE_OUTPUTS`, `MAKE_GIF`, `OUTPUT_DIR`, `GIF_FPS`, `SOLVER_TIME_LIMIT` in `config.py` control output and time limits.
* `DOCK_HOLD` / `POLE_HOLD`: the terminal condition must hold for the last N states, so the plan arrives and waits
  instead of braking on the final step (a time-independent controller cannot imitate that).
* `POLE_THETA_BINS = 1` makes the cart-pole an LP (about 0.04 s); `> 1` makes it a MILP with angle bins (more accurate, seconds).
* Docking and cart-pole use SI units implicitly and textbook constants (g = 9.8, Earth's mu and radius).

## Requirements

`numpy`, `matplotlib`, `Pillow` (GIFs), `pulp<4` (the classic `LpVariable(lowBound=...)` API; pulp 4.x breaks it),
`highspy` (HiGHS; otherwise CBC is used, much slower on the docking MILP), `z3-solver` (Simple), `scipy` (optional).

## Note on the obstacle margin

Every solver enforces the margin at the **sampled states**. With long steps a straight segment between two states can
clip an obstacle corner (about 0.7 units for the Unicycle plan, none for the Simple, Docking and Cart-pole plans). The
checker reports this as an `INFO` line.
