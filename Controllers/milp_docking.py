"""Single-instance MILP planner for the 2D DOCKING model (chaser spacecraft, Clohessy-Wiltshire relative motion).

True model:   x' = x + vx dt,   y' = y + vy dt
              vx' = vx + (3 n^2 x + 2 n vy + ax) dt,   vy' = vy + (-2 n vx + ay) dt     (forward Euler)
              (x, y) is the chaser position in the rotating frame of the target (x radial, y along the orbit), (vx, vy)
              its relative velocity, (ax, ay) the thrust acceleration, n the orbit rate of the target.
MILP model:   the same equations. They are LINEAR, so unlike the unicycle there is no approximation here; the only
              non-convex part of the problem is the obstacle avoidance, which needs binary variables.
Problem:      start in START_REGION (initial velocity DOCK_V0), end in GOAL_REGION with a small speed (soft docking, held for
              the last DOCK_HOLD states),
              keep MARGIN away from every obstacle (keep-out zones), respect thrust and speed limits, and minimise
              the fuel (L1 norm of the thrust, i.e. delta-v) plus a small L1 distance-to-goal term if OPTIMIZE.
Solver:       PuLP with HiGHS (preferred) and CBC as fallback (see common.py).

Run:          python milp_docking.py      (shows a matplotlib figure, saves a PNG and a GIF to Outputs/, prints an
              independent constraint check and a timing summary)
Related:      Generators/docking.py is the same formulation wrapped in a function for many start points.
"""
import math
import time
import pulp
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# Problem constants come from the local config.py.
from config import (
    OPTIMIZE, MARGIN, START_REGION, GOAL_REGION, OBSTACLES, SOLVER_TIME_LIMIT,
    DOCK_N as N_ORBIT, DOCK_DT as DT, DOCK_T as T,
    DOCK_AMAX as AMAX, DOCK_VMAX as VMAX, DOCK_VDOCK as VDOCK, DOCK_V0 as V0, DOCK_W_DIST as W_DIST,
    DOCK_HOLD as HOLD
)
from common import (solve_problem, add_obstacle_avoidance, add_abs, draw_environment, animate_board,
                    finish_figure, print_timing)
from checks import check_docking, print_report

# Wall-clock start, used for the timing summary at the bottom of the script.
start_time = time.time()

sx1, sy1, sx2, sy2 = START_REGION
gx1, gy1, gx2, gy2 = GOAL_REGION
# The goal centre is where the distance term of the objective pulls the chaser to.
GX, GY = (gx1 + gx2) / 2.0, (gy1 + gy2) / 2.0

# Big-M constants for the obstacle 'either-or' constraints: larger than any coordinate inside the board.
Mx = max(GOAL_REGION[2], START_REGION[2])
My = max(GOAL_REGION[3], START_REGION[3])

# ---- Decision variables ----
prob = pulp.LpProblem("MILP_Docking_Planner", pulp.LpMinimize)

# x_t, y_t: position and vx_t, vy_t: velocity (t = 0..T). ax_t, ay_t: thrust (t = 0..T-1).
x = {t: pulp.LpVariable(f"x_{t}", lowBound=0.0, upBound=GOAL_REGION[2]) for t in range(T+1)}
y = {t: pulp.LpVariable(f"y_{t}", lowBound=0.0, upBound=GOAL_REGION[3]) for t in range(T+1)}
vx = {t: pulp.LpVariable(f"vx_{t}", lowBound=-VMAX, upBound=VMAX) for t in range(T+1)}
vy = {t: pulp.LpVariable(f"vy_{t}", lowBound=-VMAX, upBound=VMAX) for t in range(T+1)}
ax = {t: pulp.LpVariable(f"ax_{t}", lowBound=-AMAX, upBound=AMAX) for t in range(T)}
ay = {t: pulp.LpVariable(f"ay_{t}", lowBound=-AMAX, upBound=AMAX) for t in range(T)}

# Helper variables for the L1 objective: cx_t >= |ax_t|, cy_t >= |ay_t| (fuel) and
# dx_t >= |x_t - GX|, dy_t >= |y_t - GY| (distance to the goal centre).
cx = {t: pulp.LpVariable(f"cx_{t}", lowBound=0.0) for t in range(T)}
cy = {t: pulp.LpVariable(f"cy_{t}", lowBound=0.0) for t in range(T)}
dx = {t: pulp.LpVariable(f"dx_{t}", lowBound=0.0) for t in range(T+1)}
dy = {t: pulp.LpVariable(f"dy_{t}", lowBound=0.0) for t in range(T+1)}

# ---- Boundary conditions ----
# Start anywhere in the start region (the solver picks the best point), with the configured initial velocity.
prob += x[0] >= sx1
prob += x[0] <= sx2
prob += y[0] >= sy1
prob += y[0] <= sy2
prob += vx[0] == V0[0]
prob += vy[0] == V0[1]

# Soft docking: the last HOLD states lie in the goal region AND the chaser is almost at rest (it docks and stays docked).
for t in range(T - HOLD + 1, T+1):
    prob += x[t] >= gx1
    prob += x[t] <= gx2
    prob += y[t] >= gy1
    prob += y[t] <= gy2
    prob += vx[t] >= -VDOCK
    prob += vx[t] <= VDOCK
    prob += vy[t] >= -VDOCK
    prob += vy[t] <= VDOCK

# ---- Per-step constraints ----
for t in range(T+1):
    # Workspace box for every state.
    prob += x[t] >= START_REGION[0]
    prob += x[t] <= GOAL_REGION[2]
    prob += y[t] >= START_REGION[1]
    prob += y[t] <= GOAL_REGION[3]

    # Obstacle avoidance (big-M, see common.add_obstacle_avoidance): the chaser must be left of, right of, below or above
    # every keep-out zone by at least MARGIN.
    add_obstacle_avoidance(prob, t, x[t], y[t], OBSTACLES, MARGIN, Mx, My)

    # Distance to the goal centre (only used by the objective).
    add_abs(prob, dx[t], x[t] - GX)
    add_abs(prob, dy[t], y[t] - GY)

    # Controls exist for t = 0..T-1 only.
    if t < T:
        # Forward-Euler dynamics (all linear). The positions advance with the CURRENT velocity, the velocities with the
        # gravity-gradient term 3 n^2 x, the Coriolis coupling 2 n v of the other axis and the thrust.
        prob += x[t+1] == x[t] + vx[t] * DT
        prob += y[t+1] == y[t] + vy[t] * DT
        prob += vx[t+1] == vx[t] + (3 * N_ORBIT**2 * x[t] + 2 * N_ORBIT * vy[t] + ax[t]) * DT
        prob += vy[t+1] == vy[t] + (-2 * N_ORBIT * vx[t] + ay[t]) * DT
        # Absolute thrust values for the fuel term.
        add_abs(prob, cx[t], ax[t])
        add_abs(prob, cy[t], ay[t])

# ---- Objective ----
# Fuel (total delta-v in m/s) + W_DIST * L1 distance to the goal centre, or (OPTIMIZE False) any feasible trajectory.
if OPTIMIZE:
    prob += (DT * pulp.lpSum([cx[t] + cy[t] for t in range(T)])
             + W_DIST * pulp.lpSum([dx[t] + dy[t] for t in range(T+1)]))
else:
    prob += 0

# ---- Solve ----
solve_start = time.time()
used_solver, status = solve_problem(prob, SOLVER_TIME_LIMIT)
solve_end = time.time()

# ---- Report ----
print("Solver used:", used_solver)
print("Solver status:", status)

if status in ("Optimal", "Feasible (time limit)") and pulp.value(x[0]) is not None:
    X = np.array([[pulp.value(x[t]), pulp.value(y[t]), pulp.value(vx[t]), pulp.value(vy[t])] for t in range(T+1)])
    U = np.array([[pulp.value(ax[t]), pulp.value(ay[t])] for t in range(T)])
    objective = pulp.value(prob.objective)
    fuel = DT * np.abs(U).sum()
    in_goal = [t for t in range(T+1) if gx1 <= X[t, 0] <= gx2 and gy1 <= X[t, 1] <= gy2]
    print(f"Trajectory found, objective = {objective:.6f} (fuel delta-v {fuel:.4f} m/s)")
    print(f"Total steps (T) = {T}, total time = {T*DT} s, orbit rate n = {N_ORBIT:.6f} rad/s")
    print(f"Start = ({X[0,0]:.2f}, {X[0,1]:.2f}); first inside the goal region at step {in_goal[0]} "
          f"(t = {in_goal[0]*DT:.0f} s)" if in_goal else "Never reaches the goal region")

    # Independent check of the returned trajectory (replays the dynamics, re-checks every constraint).
    print_report(check_docking(X, U, DT, N_ORBIT, START_REGION, GOAL_REGION, OBSTACLES, MARGIN, AMAX, VMAX, VDOCK, V0,
                               W_DIST, reported_cost=objective if OPTIMIZE else None, hold=HOLD),
                 "Docking: independent check")

    # ---- Figure: board with the path (left), thrust and speed over time (right) ----
    times = np.arange(T+1) * DT
    fig = plt.figure(figsize=(12, 6))
    grid = GridSpec(2, 2, width_ratios=[1.15, 1], figure=fig)
    ax_map = fig.add_subplot(grid[:, 0])
    draw_environment(ax_map, START_REGION, GOAL_REGION, OBSTACLES, MARGIN)
    ax_map.plot(X[:, 0], X[:, 1], color='black', linewidth=1, zorder=2)
    points = ax_map.scatter(X[:, 0], X[:, 1], c=times, cmap='viridis', s=14, zorder=3)
    fig.colorbar(points, ax=ax_map, fraction=0.046, pad=0.02, label="time [s]")
    ax_map.set_xlabel("x radial [m]")
    ax_map.set_ylabel("y along-track [m]")
    ax_map.set_title(f"MILP docking trajectory (solver={used_solver}, dt={DT}, T={T}, margin={MARGIN})")

    ax_thrust = fig.add_subplot(grid[0, 1])
    ax_thrust.step(times[:-1], U[:, 0], where='post', label="ax")
    ax_thrust.step(times[:-1], U[:, 1], where='post', label="ay")
    ax_thrust.axhline(AMAX, color='gray', linestyle='--', linewidth=0.8)
    ax_thrust.axhline(-AMAX, color='gray', linestyle='--', linewidth=0.8)
    ax_thrust.set_ylabel("thrust [m/s²]")
    ax_thrust.legend(loc="upper right")
    ax_thrust.grid(alpha=0.3)

    ax_speed = fig.add_subplot(grid[1, 1], sharex=ax_thrust)
    ax_speed.plot(times, X[:, 2], label="vx")
    ax_speed.plot(times, X[:, 3], label="vy")
    ax_speed.axhline(VMAX, color='gray', linestyle='--', linewidth=0.8)
    ax_speed.axhline(-VMAX, color='gray', linestyle='--', linewidth=0.8)
    ax_speed.set_xlabel("time [s]")
    ax_speed.set_ylabel("velocity [m/s]")
    ax_speed.legend(loc="upper right")
    ax_speed.grid(alpha=0.3)
    fig.tight_layout()

    # ---- GIF: the chaser flies along the path, the arrow is the thrust acceleration (AMAX = 10 m on the board) ----
    animate_board("docking_milp.gif", X[:, :2], START_REGION, GOAL_REGION, OBSTACLES, MARGIN,
                  title=lambda frame: f"Docking  t = {frame*DT:.0f} s   speed = {math.hypot(X[frame, 2], X[frame, 3]):.2f} m/s",
                  arrows=200 * U)

    finish_figure(fig, "docking_milp.png")
else:
    print("No valid trajectory found (solver status:", status, ")")

# ---- Timing summary (build / solve / total) ----
print_timing(start_time, solve_start, solve_end)
