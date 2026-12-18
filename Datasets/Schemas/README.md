# Schemas

Header-only CSV files that define the **column layout** of the expert datasets. They contain no data rows.

| File                               | Model    | Columns |
| ---------------------------------- | -------- | ------- |
| `Simple Model Dataset Schema.csv`  | Simple   | 16      |
| `Unicycle Model Dataset Schema.csv`| Unicycle | 22      |
| `Docking Model Dataset Schema.csv` | Docking  | 26      |
| `Cartpole Model Dataset Schema.csv`| Cartpole | 39      |

## How they are used

`Generators/simple.py`, `unicycle.py`, `docking.py` and `cartpole.py` read the schema with `pandas.read_csv`, add one row per generated
trajectory and write the result to `Datasets/Results/<N> Trajectories/<Model> Model Result.csv`. The schema therefore fixes
the **name and the order of the columns** of every result file (and of the counterexample files, which reuse the same columns).
Do not rename or reorder the columns without changing the generators, `Neural Networks/` and `Verification/`, which access them by name.
(The generators check that the columns of the schema and the values they produce are the same set and stop with an error otherwise.)

> **Why the CSV files have no comments.** CSV has no comment syntax, and the generators load these files with a plain
> `pd.read_csv`; a comment line would be read as the header and break the pipeline. The documentation for the columns lives here instead.

## Simple model (`Simple Model Dataset Schema.csv`)

Column order:
`BOUND, DT, VMIN, VMAX, MARGIN, START, GOAL, OBSTACLES, OPTIMIZE, STATUS, TOTAL STEPS, LENGTH, BUILD TIME (ms), SOLVE TIME (ms), TOTAL TIME (ms), DATA POINTS`

| Column | Type | Meaning | Default (`Generators/config.py`) |
| --- | --- | --- | --- |
| `BOUND` | float | Planning horizon in seconds. The number of steps is `ceil(BOUND / DT)`. | `60.0` |
| `DT` | float | Length of one time step in seconds. | `2.5` |
| `VMIN`, `VMAX` | float | Lower / upper bound of the velocity of **each axis** (`vx`, `vy`). | `-2.5`, `2.5` |
| `MARGIN` | float | Clearance kept around every obstacle: the obstacle rectangle is inflated by this distance on every side. | `2.5` |
| `START` | text, box | The **start region** `(x_min, y_min, x_max, y_max)` from which the start points were drawn. It is the same in every row; the actual start point of a row is the first entry of `DATA POINTS`. | `(0, 0, 10, 10)` |
| `GOAL` | text, box | The goal region the trajectory has to end in. | `(90, 90, 100, 100)` |
| `OBSTACLES` | text, list of boxes | Rectangular obstacles `(x_min, y_min, x_max, y_max)`; there are 8. | see `Generators/config.py` |
| `OPTIMIZE` | bool | `True`: the path length was minimised; `False`: any feasible trajectory. | `True` |
| `STATUS` | text | Solver outcome: `SAT` (trajectory found) or `UNSAT` (none). `COUNTEREXAMPLE` in the counterexample files. | `SAT` / `UNSAT` |
| `TOTAL STEPS` | int | Number of time steps `T` of the trajectory. | `24` |
| `LENGTH` | float | Total path length `sum(abs(dx) + abs(dy))` over all steps (Manhattan length, not Euclidean). Empty for `UNSAT`. | |
| `BUILD TIME (ms)` | float | Time to build the solver model. | |
| `SOLVE TIME (ms)` | float | Time spent in the solver. | |
| `TOTAL TIME (ms)` | float | Build + solve time. | |
| `DATA POINTS` | text, list of dicts | The trajectory: `[{t, x, y, vx, vy}, ...]` with `T + 1` entries. `vx`, `vy` of the last entry are `None`. Empty list for `UNSAT`. | |

Dynamics of the Simple model: `x' = x + vx * DT`, `y' = y + vy * DT`.

## Unicycle model (`Unicycle Model Dataset Schema.csv`)

Column order:
`BOUND, DT, VMIN, VMAX, WMIN, WMAX, THMIN, THMAX, DTHETA, MARGIN, START, GOAL, OBSTACLES, OPTIMIZE, STATUS, SOLVER, TOTAL STEPS, LENGTH, BUILD TIME (ms), SOLVE TIME (ms), TOTAL TIME (ms), DATA POINTS`

The columns `BOUND`, `DT`, `VMIN`, `VMAX`, `MARGIN`, `START`, `GOAL`, `OBSTACLES`, `OPTIMIZE`, `TOTAL STEPS`, `LENGTH`, the three timing
columns and `DATA POINTS` mean the same as above, except for the following.

| Column | Type | Meaning | Default (`Generators/config.py`) |
| --- | --- | --- | --- |
| `BOUND` | float | Planning horizon in seconds (longer than for the Simple model). | `70.0` |
| `DT` | float | Time step in seconds. | `3.0` |
| `VMIN`, `VMAX` | float | Bounds of the forward speed `v` (no reversing). | `0.0`, `3.0` |
| `WMIN`, `WMAX` | float | Bounds of the turn rate `omega` in **rad/s**. | `-pi/2`, `pi/2` (-90 / +90 deg/s) |
| `THMIN`, `THMAX` | float | Range of the heading `theta` in **rad**; also the range of start headings used by the verifier. | `-0.3927`, `1.9635` (-22.5 / 112.5 deg) |
| `DTHETA` | float | Width of one heading bin in **rad**. The MILP replaces `cos(theta)` / `sin(theta)` by the value at the centre of the bin that contains `theta`, so the expert trajectories are an **approximation** of the exact unicycle. | `0.7854` (45 deg, i.e. 3 bins) |
| `STATUS` | text | The PuLP status string: `Optimal`, `Infeasible`, `Not Solved`, ... (`Optimal` / `Feasible` rows contain a trajectory). `COUNTEREXAMPLE` in counterexample files. | |
| `SOLVER` | text | Solver that produced the row: `HiGHS`, or `CBC` if HiGHS failed. `Marabou` in counterexample files. | |
| `DATA POINTS` | text, list of dicts | `[{t, x, y, v, omega, theta}, ...]` with `T + 1` entries; `v`, `omega` of the last entry are `None`. | |

Dynamics of the Unicycle model (exact, as used by the network training and the verifier):
`x' = x + v * cos(theta) * DT`, `y' = y + v * sin(theta) * DT`, `theta' = theta + omega * DT` (heading wrapped to `[-pi, pi]`
in training and verification).

## Docking model (`Docking Model Dataset Schema.csv`)

A chaser spacecraft approaches a target on a circular orbit (2D, Clohessy-Wiltshire relative motion). SI units (metres, seconds, radians).

Column order:
`BOUND, DT, ORBIT RATE, AMIN, AMAX, VMIN, VMAX, VDOCK, V0MIN, V0MAX, HOLD, W_DIST, MARGIN, START, GOAL, OBSTACLES, OPTIMIZE, STATUS, SOLVER, TOTAL STEPS, FUEL, COST, BUILD TIME (ms), SOLVE TIME (ms), TOTAL TIME (ms), DATA POINTS`

The columns `BOUND`, `DT`, `MARGIN`, `START`, `GOAL`, `OBSTACLES`, `OPTIMIZE`, `STATUS`, `SOLVER`, `TOTAL STEPS`, the three timing columns
and `DATA POINTS` mean the same as in the Unicycle schema, except for the following.

| Column | Type | Meaning | Default (`Generators/config.py`) |
| --- | --- | --- | --- |
| `BOUND` | float | Planning horizon in seconds. | `240.0` |
| `DT` | float | Time step in seconds. | `5.0` |
| `ORBIT RATE` | float | Orbit rate `n = sqrt(mu / R^3)` of the target in **rad/s** (circular orbit at 400 km altitude). | `0.001133` |
| `AMIN`, `AMAX` | float | Bounds of the thrust acceleration of **each axis** (`ax`, `ay`) in m/s^2. | `-0.05`, `0.05` |
| `VMIN`, `VMAX` | float | Bounds of the relative velocity of **each axis** (`vx`, `vy`) in m/s. | `-1.0`, `1.0` |
| `VDOCK` | float | Soft-docking limit: in the last `HOLD` states `abs(vx)` and `abs(vy)` are at most this value (m/s). | `0.05` |
| `V0MIN`, `V0MAX` | float | Range the initial velocity of each axis was drawn from (m/s). `0.0`, `0.0` means every trajectory starts at rest. | `0.0`, `0.0` |
| `HOLD` | int | The docking condition (inside the goal region, speed within `VDOCK`) holds in the last `HOLD` states, so the chaser arrives and stays instead of braking on the final step. | `5` |
| `W_DIST` | float | Weight of the distance term of the objective. | `0.01` |
| `START` | text, box | The start region the start positions were drawn from; the actual start state of a row is the first entry of `DATA POINTS`. | `(0, 0, 10, 10)` |
| `STATUS` | text | `Optimal`, `Feasible` (time limit reached, constraints satisfied but possibly not optimal), `Infeasible`, `Not Solved`. `Optimal` / `Feasible` rows contain a trajectory. | |
| `FUEL` | float | Total delta-v `DT * sum(abs(ax) + abs(ay))` in m/s. Empty if there is no trajectory. | |
| `COST` | float | Optimised objective: `FUEL + W_DIST * sum(abs(x - xg) + abs(y - yg))` over all states, where `(xg, yg)` is the centre of the goal region (L1 terms only). Empty if there is no trajectory. | |
| `DATA POINTS` | text, list of dicts | `[{t, x, y, vx, vy, ax, ay}, ...]` with `T + 1` entries. State = `(x, y, vx, vy)`, control = `(ax, ay)`; `ax`, `ay` of the last entry are `None`. | |

Dynamics of the Docking model (Clohessy-Wiltshire, forward Euler; the expert uses exactly these equations, there is no approximation):
`x' = x + vx * DT`, `y' = y + vy * DT`, `vx' = vx + (3 n^2 x + 2 n vy + ax) * DT`, `vy' = vy + (-2 n vx + ay) * DT`
with `n = ORBIT RATE`. `x` is the radial and `y` the along-track direction of the target's rotating frame.

## Cartpole model (`Cartpole Model Dataset Schema.csv`)

An inverted pendulum on a cart that moves along a 1D track, task *balance while transporting*: carry the cart from the start range to the goal range while keeping the pole
upright, at rest and upright at the end. SI units (metres, seconds, radians, kilograms, newtons). The cart-pole has no obstacles, so there are no `MARGIN` and `OBSTACLES` columns.

Column order:
`BOUND, DT, CART MASS, POLE MASS, POLE LENGTH, GRAVITY, FMIN, FMAX, VMIN, VMAX, WMIN, WMAX, THMIN, THMAX, THETA BINS, V0MIN, V0MAX, TH0MIN, TH0MAX, W0MIN, W0MAX, TERM V, TERM TH, TERM W, HOLD, W_EFFORT, W_DIST, W_TILT, START, GOAL, OPTIMIZE, STATUS, SOLVER, TOTAL STEPS, COST, BUILD TIME (ms), SOLVE TIME (ms), TOTAL TIME (ms), DATA POINTS`

| Column | Type | Meaning | Default (`Generators/config.py`) |
| --- | --- | --- | --- |
| `BOUND` | float | Planning horizon in seconds. | `24.0` |
| `DT` | float | Time step in seconds. | `0.25` |
| `CART MASS`, `POLE MASS` | float | Mass of the cart `M` and of the pole tip `m` in kg. | `10000.0`, `1000.0` |
| `POLE LENGTH` | float | Pole length `l` in m. (Not to be confused with `LENGTH`, the path length of the other schemas.) | `20.0` |
| `GRAVITY` | float | Gravitational acceleration `g` in m/s^2. | `9.8` |
| `FMIN`, `FMAX` | float | Bounds of the force `F` on the cart in N (the control). | `-100000.0`, `100000.0` |
| `VMIN`, `VMAX` | float | Bounds of the cart speed `v` in m/s. | `-8.0`, `8.0` |
| `WMIN`, `WMAX` | float | Bounds of the pole angular rate `omega` in rad/s. **A state bound here**, whereas it is the turn-rate control in the Unicycle schema. | `-1.0`, `1.0` |
| `THMIN`, `THMAX` | float | Bounds of the pole angle `theta` in rad, measured from upright (`theta > 0` leans towards `+x`). The pole must never lean further (safety). | `-0.3`, `0.3` |
| `THETA BINS` | int | Number of angle bins of the expert's linearisation. `1` = one linearisation around upright (a pure LP); more bins = MILP. The expert is an **approximation** of the true cart-pole; the network training uses the true dynamics. | `1` |
| `V0MIN`, `V0MAX` | float | Range the initial cart speed was drawn from (m/s). | `0.0`, `3.0` |
| `TH0MIN`, `TH0MAX` | float | Range the initial pole angle was drawn from (rad). A tilted start means the pole has to be caught before the cart can travel. | `-0.2`, `0.2` |
| `W0MIN`, `W0MAX` | float | Range the initial pole angular rate was drawn from (rad/s). | `0.0`, `0.0` |
| `TERM V`, `TERM TH`, `TERM W` | float | Terminal condition (for the last `HOLD` states): `abs(v)`, `abs(theta)`, `abs(omega)` are at most these values. | `0.1`, `0.02`, `0.05` |
| `HOLD` | int | Number of final states the terminal condition has to hold for (arrive and wait, do not brake on the last step). | `12` |
| `W_EFFORT`, `W_DIST`, `W_TILT` | float | Weights of the three objective terms (see `COST`). | `1.0`, `1.0`, `1.0` |
| `START` | text, range | The **x-range** `(x_min, x_max)` the start position was drawn from (a 1D range, not a box). | `(0, 10)` |
| `GOAL` | text, range | The x-range the cart has to end in. | `(90, 100)` |
| `STATUS` | text | `Optimal`, `Feasible` (time limit), `Infeasible`, `Not Solved`. Some starts are infeasible by physics: at the very left of the track with the pole leaning left and little speed the cart cannot first move left to catch it. | |
| `COST` | float | Optimised objective: `W_EFFORT * sum(abs(F)) / FMAX + W_DIST * sum(abs(x - xg)) / track_length + W_TILT * sum(abs(theta)) / THMAX`, with `xg` the centre of `GOAL` (three dimensionless L1 terms). Empty if there is no trajectory. | |
| `DATA POINTS` | text, list of dicts | `[{t, x, v, theta, omega, F}, ...]` with `T + 1` entries. State = `(x, v, theta, omega)`, control = `F`; `F` of the last entry is `None`. | |

True dynamics of the Cartpole model (forward Euler; used by the network training):
`x' = x + v * DT`, `theta' = theta + omega * DT`,
`v' = v + DT * (F + m sin(theta) (l omega^2 - g cos(theta))) / (M + m sin^2(theta))`,
`omega' = omega + DT * (-F cos(theta) - m l omega^2 sin(theta) cos(theta) + (M + m) g sin(theta)) / (l (M + m sin^2(theta)))`.
The expert linearises this around the centre of the angle bin `theta` lies in (with one bin: `v' = v + DT (F - m g theta) / M`,
`omega' = omega + DT ((M + m) g theta - F) / (M l)`), so the stored trajectories differ slightly from the true dynamics
(about 0.01 in `v` and 0.003 in `omega` per step).

## Differences between the schemas

- Unicycle adds `WMIN`, `WMAX`, `THMIN`, `THMAX`, `DTHETA` (turn rate, heading range, heading bins) and `SOLVER` to the Simple schema.
- The `STATUS` values differ because the experts use different solvers: Z3 (`SAT` / `UNSAT`) for Simple and PuLP (`Optimal`, `Feasible`, `Infeasible`, ...) for the others.
- The control and state keys inside `DATA POINTS` differ: `vx`, `vy` (Simple); `v`, `omega`, `theta` (Unicycle); `vx`, `vy`, `ax`, `ay` (Docking); `v`, `theta`, `omega`, `F` (Cartpole).
- The optimised value is `LENGTH` (Manhattan path length) for Simple and Unicycle, `FUEL` and `COST` for Docking and `COST` for Cartpole.
- The new models store their bounds as `MIN` / `MAX` pairs as well (`AMIN`/`AMAX`, `FMIN`/`FMAX`, ...). The meaning of a name depends on the schema:
  `VMIN`/`VMAX` bound the control `v` of the Unicycle but a state (the relative velocity / cart speed) in Docking and Cartpole, and `WMIN`/`WMAX` bound the turn-rate
  control of the Unicycle but the pole angular rate (a state) of the Cartpole.
- Docking and Cartpole datasets also store the ranges of the start states (`V0MIN`/`V0MAX`, `TH0MIN`/`TH0MAX`, ...), because their start states have more components than a position.
