"""Single-instance MILP planner for the UNICYCLE model (forward speed v and turn rate omega).

True model:   x' = x + v cos(theta) dt,   y' = y + v sin(theta) dt,   theta' = theta + omega dt
MILP model:   cos(theta) and sin(theta) cannot be used in a linear program, so the heading is cut into bins of width
              DTHETA. In each step exactly one bin is selected (binary s) and the bin-centre cos/sin is used.
              The step is therefore only an APPROXIMATION of the true dynamics, which is why the datasets produced
              from this formulation have approximate headings (the neural-network training and the verifier use
              the true dynamics instead).
Problem:      start in START_REGION, end in GOAL_REGION, keep MARGIN away from every obstacle, respect the control
              and heading bounds, minimise the (Manhattan) path length if OPTIMIZE.
Solver:       PuLP with HiGHS (preferred) and CBC as fallback (see common.py).

Run:          python milp_unicycle.py      (shows a matplotlib figure, saves a PNG and a GIF to Outputs/, prints an
              independent constraint check and a timing summary)
Related:      Generators/unicycle.py is the same formulation wrapped in a function for many start points.
"""
import math
import time
import pulp
import numpy as np

# Problem constants come from the local config.py.
from config import (
    OPTIMIZE, MARGIN, START_REGION, GOAL_REGION, OBSTACLES, SOLVER_TIME_LIMIT,
    UNICYCLE_TIME_BOUND as TIME_BOUND, UNICYCLE_DT as DT, UNICYCLE_T as T, UNICYCLE_DTHETA as DTHETA,
    UNICYCLE_VMIN as VMIN, UNICYCLE_VMAX as VMAX,
    UNICYCLE_WMIN as WMIN, UNICYCLE_WMAX as WMAX,
    UNICYCLE_THMIN as THMIN, UNICYCLE_THMAX as THMAX
)
# Shared helpers (solver, obstacle constraints, L1 helper, plotting, timing) and the independent checker.
from common import (solve_problem, add_obstacle_avoidance, add_abs, plot_board_path, animate_board, print_timing)
from checks import check_unicycle, print_report

# Wall-clock start, used for the timing summary at the bottom of the script.
start_time = time.time()

# Heading bins: the centre of every bin of width DTHETA between THMIN and THMAX, and the cos/sin evaluated once at
# every centre. K is the number of bins (3 with the default settings: 0, 45 and 90 degrees).
theta_mids = [THMIN + DTHETA/2.0 + i*DTHETA for i in range(int((THMAX - THMIN) / DTHETA))]
cos_table = {mid: math.cos(mid) for mid in theta_mids}
sin_table = {mid: math.sin(mid) for mid in theta_mids}
K = len(theta_mids)

# Big-M constants for the 'either-or' (disjunctive) constraints below. They only have to be larger than any value
# the constrained expression can take: the workspace size for x and y, one full turn for theta.
Mx = max(GOAL_REGION[2], START_REGION[2])
My = max(GOAL_REGION[3], START_REGION[3])
Mtheta = 2 * math.pi

# ---- Decision variables ----
prob = pulp.LpProblem("MILP_Path_Planner", pulp.LpMinimize)

# x_t, y_t: positions (t = 0..T) inside the workspace [0, goal x2] x [0, goal y2].
# v_t, omega_t: controls (t = 0..T-1). theta_t: heading (t = 0..T), not wrapped here.
x = {t: pulp.LpVariable(f"x_{t}", lowBound=0.0, upBound=GOAL_REGION[2]) for t in range(T+1)}
y = {t: pulp.LpVariable(f"y_{t}", lowBound=0.0, upBound=GOAL_REGION[3]) for t in range(T+1)}
v = {t: pulp.LpVariable(f"v_{t}", lowBound=VMIN, upBound=VMAX) for t in range(T)}
omega = {t: pulp.LpVariable(f"omega_{t}", lowBound=WMIN, upBound=WMAX) for t in range(T)}
theta = {t: pulp.LpVariable(f"theta_{t}", lowBound=THMIN, upBound=THMAX) for t in range(T+1)}

# s[t,k] = 1 when the heading at step t lies in bin k (exactly one bin per step).
# u[t,k] = v[t] when bin k is selected and 0 otherwise. This is how the product v * cos(theta_bin) stays linear.
s = {(t,k): pulp.LpVariable(f"s_{t}_{k}", cat="Binary") for t in range(T) for k in range(K)}
u = {(t,k): pulp.LpVariable(f"u_{t}_{k}", lowBound=VMIN, upBound=VMAX) for t in range(T) for k in range(K)}

# adx_t, ady_t >= |x_(t+1) - x_t| and |y_(t+1) - y_t|; they are only used for the objective.
adx = {t: pulp.LpVariable(f"adx_{t}", lowBound=0.0) for t in range(T)}
ady = {t: pulp.LpVariable(f"ady_{t}", lowBound=0.0) for t in range(T)}

# ---- Boundary conditions ----
sx1, sy1, sx2, sy2 = START_REGION
gx1, gy1, gx2, gy2 = GOAL_REGION
prob += x[0] >= sx1
prob += x[0] <= sx2
prob += y[0] >= sy1
prob += y[0] <= sy2

# The last state must lie in the goal region.
prob += x[T] >= gx1
prob += x[T] <= gx2
prob += y[T] >= gy1
prob += y[T] <= gy2

# ---- Per-step constraints ----
for t in range(T+1):
    # Workspace box and heading limits for every state.
    prob += x[t] >= START_REGION[0]
    prob += x[t] <= GOAL_REGION[2]
    prob += y[t] >= START_REGION[1]
    prob += y[t] <= GOAL_REGION[3]
    prob += theta[t] >= THMIN
    prob += theta[t] <= THMAX

    # Obstacle avoidance (big-M, see common.add_obstacle_avoidance): the point must be left of, right of, below or above
    # every obstacle by at least MARGIN.
    add_obstacle_avoidance(prob, t, x[t], y[t], OBSTACLES, MARGIN, Mx, My)

    # Controls exist for t = 0..T-1 only.
    if t < T:
        # Control bounds.
        prob += v[t] >= VMIN
        prob += v[t] <= VMAX
        prob += omega[t] >= WMIN
        prob += omega[t] <= WMAX
        # Heading-bin selection: exactly one bin is active, and theta[t] has to lie inside the selected bin's interval
        # (the two theta constraints are relaxed by Mtheta for all bins that are not selected).
        prob += pulp.lpSum([s[(t,k)] for k in range(K)]) == 1
        for k, mid in enumerate(theta_mids):
            lower = mid - DTHETA/2.0
            upper = mid + DTHETA/2.0
            prob += theta[t] >= lower - Mtheta*(1 - s[(t,k)])
            prob += theta[t] <= upper + Mtheta*(1 - s[(t,k)])
            # u[t,k] is forced to 0 unless bin k is selected, in which case it equals v[t] (four linear 'if s then u = v' bounds).
            prob += u[(t,k)] <= VMAX * s[(t,k)]
            prob += u[(t,k)] >= VMIN * s[(t,k)]
            prob += u[(t,k)] <= v[t] - VMIN * (1 - s[(t,k)])
            prob += u[(t,k)] >= v[t] - VMAX * (1 - s[(t,k)])
        # Position update using the cos/sin of the SELECTED bin centre (only one u[t,k] is non-zero). Approximate!
        prob += x[t+1] == x[t] + pulp.lpSum([u[(t,k)] * cos_table[theta_mids[k]] * DT for k in range(K)])
        prob += y[t+1] == y[t] + pulp.lpSum([u[(t,k)] * sin_table[theta_mids[k]] * DT for k in range(K)])
        # Heading update (exact and linear in omega).
        prob += theta[t+1] == theta[t] + omega[t] * DT
        # Absolute step lengths for the objective (same trick as the 'linearizer' in smt_simple.py).
        add_abs(prob, adx[t], x[t+1] - x[t])
        add_abs(prob, ady[t], y[t+1] - y[t])

# ---- Objective ----
# Minimise the summed Manhattan path length, or (OPTIMIZE False) just look for any feasible solution.
if OPTIMIZE:
    prob += pulp.lpSum([adx[t] + ady[t] for t in range(T)])
else:
    prob += 0

# ---- Solve ----
solve_start = time.time()
used_solver, status = solve_problem(prob, SOLVER_TIME_LIMIT)
solve_end = time.time()

# ---- Report ----
print("Solver used:", used_solver)
print("Solver status:", status)

# A solution exists: print the path length, check it independently and plot the path with the environment.
if status in ("Optimal", "Feasible (time limit)") and pulp.value(x[0]) is not None:
    X = np.array([[pulp.value(x[t]), pulp.value(y[t]), pulp.value(theta[t])] for t in range(T+1)])
    U = np.array([[pulp.value(v[t]), pulp.value(omega[t])] for t in range(T)])
    total_length = sum((pulp.value(adx[t]) + pulp.value(ady[t])) for t in range(T))
    print(f"Trajectory found with length ≈ {total_length:.6f}")
    print(f"Total steps (T) = {T}, total time = {T*DT}")

    # Independent check of the returned trajectory (replays the bin model, re-checks every constraint, compares with
    # the true unicycle).
    print_report(check_unicycle(X, U, DT, START_REGION, GOAL_REGION, OBSTACLES, MARGIN, VMIN, VMAX, WMIN, WMAX,
                                THMIN, THMAX, DTHETA, reported_cost=total_length if OPTIMIZE else None),
                 "Unicycle: independent check")

    # Figure (path on the board, small arrows = heading) and GIF (the unicycle drives along the path).
    animate_board("unicycle_milp.gif", X[:, :2], START_REGION, GOAL_REGION, OBSTACLES, MARGIN,
                  title=lambda frame: f"Unicycle  t = {frame*DT:.1f} s   heading = {math.degrees(X[frame, 2]):+.0f} deg",
                  heading=X[:, 2])
    plot_board_path("unicycle_milp.png", X[:, :2], START_REGION, GOAL_REGION, OBSTACLES, MARGIN,
                    title=f"MILP Trajectory (solver={used_solver}, dt={DT}, T={T}, margin={MARGIN})", heading=X[:, 2])
else:
    print("No valid trajectory found (solver status:", status, ")")

# ---- Timing summary (build / solve / total) ----
print_timing(start_time, solve_start, solve_end)
