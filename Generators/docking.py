"""Batch dataset generator for the DOCKING model (chaser spacecraft, Clohessy-Wiltshire relative motion).

What it does
    1. Draws MAX_INSTANCES random start states inside START_REGION (generate_points). The position is drawn from
       START_REGION; the initial velocity of each axis from [-DOCK_V0MAX, DOCK_V0MAX] (0 = starts at rest).
    2. Solves the docking problem from each start state as a MILP (docking_solver), in parallel on NUM_WORKERS
       processes. HiGHS is tried first (time limit SOLVER_TIME_LIMIT per instance); if it is not available, CBC is used
       (much slower for this problem, install the 'highspy' package).
    3. Writes one CSV row per start state (status, solver used, fuel, cost, timings and the trajectory).

Model used in the MILP (EXACT, there is no approximation; see Controllers/milp_docking.py for the same formulation in
stand-alone form with plots):
    x' = x + vx*dt,  y' = y + vy*dt,  vx' = vx + (3 n^2 x + 2 n vy + ax)*dt,  vy' = vy + (-2 n vx + ay)*dt
    (x, y): chaser position in the rotating frame of the target (x radial, y along the orbit), (vx, vy): relative
    velocity, (ax, ay): thrust acceleration, n: orbit rate of the target.
Problem: start at the given state, end in GOAL_REGION with a speed of at most VDOCK per axis (soft docking, held for the last
    HOLD states), keep MARGIN away from every obstacle (keep-out zones), thrust |ax|, |ay| <= AMAX, speed |vx|, |vy| <= VMAX.
    Objective (if OPTIMIZE): FUEL (= DT * sum(|ax| + |ay|), the total delta-v) + W_DIST * L1 distance to the goal centre.

Inputs : the schema CSV (INPUT_FILE, header only, from Datasets/Schemas) and the constants in config.py.
Output : Datasets/Results/<MAX_INSTANCES> Trajectories/Docking Model Result.csv
Run    : python docking.py         (from inside the Generators folder)

Row format: STATUS is "Optimal", "Feasible" (time limit reached), "Infeasible" or "Not Solved". DATA POINTS = str(list of
dicts) with keys t, x, y, vx, vy, ax, ay; ax and ay of the last point are None. Infeasible rows have no DATA POINTS.
The state of the neural network is (x, y, vx, vy) and its control is (ax, ay).
"""
import math
import time
import pulp

from config import (
    OPTIMIZE, MARGIN, DOCK_TIME_BOUND as TIME_BOUND, MAX_INSTANCES, EPSILON, SEED, NUM_WORKERS, SOLVER_TIME_LIMIT,
    START_REGION, GOAL_REGION, OBSTACLES,
    DOCK_DT as DT, DOCK_T as T, DOCK_N as N_ORBIT, DOCK_AMAX as AMAX, DOCK_VMAX as VMAX, DOCK_VDOCK as VDOCK,
    DOCK_V0MAX as V0MAX, DOCK_HOLD as HOLD, DOCK_W_DIST as W_DIST,
    INPUT_FILE_DOCKING as INPUT_FILE, OUTPUT_FILE_DOCKING as OUTPUT_FILE
)
from common import box_ranges, generate_points, run_generation, solve_problem, add_obstacle_avoidance, add_abs, value
from routes import plan_route

# Worker entry point for multiprocessing.Pool: unpacks (index, (x, y, vx, vy)), solves from that start state and returns
# (index, result_dict) so the results can be re-ordered after imap_unordered.
def solve_instance(args):
    i, item = args
    result = docking_solver(
        time_bound=TIME_BOUND,
        dt=DT,
        n_orbit=N_ORBIT,
        amax=AMAX,
        vmax=VMAX,
        vdock=VDOCK,
        hold=HOLD,
        w_dist=W_DIST,
        margin=MARGIN,
        start=item,
        goal=GOAL_REGION,
        obstacles=OBSTACLES,
        optimize=OPTIMIZE
    )
    return (i, result)

# Same for a recovery trajectory (recovery.py): the start state and the route are given.
def solve_recovery(args):
    i, (state, route, _) = args
    return (i, docking_solver(TIME_BOUND, DT, N_ORBIT, AMAX, VMAX, VDOCK, HOLD, W_DIST, MARGIN, state, GOAL_REGION, OBSTACLES, OPTIMIZE,
                              route))

# Builds and solves the MILP for ONE start state (x0, y0, vx0, vy0) and returns a dict with one entry per CSV column.
# Timings are in milliseconds: build = model construction, solve = solver call, total = both.
def docking_solver(time_bound, dt, n_orbit, amax, vmax, vdock, hold, w_dist, margin, start, goal, obstacles, optimize=True, route=None):
    start_time = time.time()
    T_local = math.ceil(time_bound / dt)

    # Workspace box: from the lower-left corner of the start region to the upper-right corner of the goal region.
    x_low, y_low = START_REGION[0], START_REGION[1]
    gx1, gy1, gx2, gy2 = goal
    # The distance term of the objective pulls the chaser to the goal centre.
    GX, GY = (gx1 + gx2) / 2.0, (gy1 + gy2) / 2.0
    # Big-M constants for the obstacle constraints: larger than any coordinate inside the workspace.
    Mx = gx2
    My = gy2

    # The route that belongs to this start (None = free choice), unless one is given.
    route = route or plan_route(start[0], start[1])

    prob = pulp.LpProblem("MILP_Docking_Planner", pulp.LpMinimize)

    # Variables: x, y, vx, vy for t = 0..T; thrust ax, ay for t = 0..T-1. The variable bounds already encode the board and the
    # speed / thrust limits. cx, cy >= |ax|, |ay| (fuel) and dx, dy >= |x - GX|, |y - GY| (distance) only serve the objective.
    x = {t: pulp.LpVariable(f"x_{t}", lowBound=x_low, upBound=gx2) for t in range(T_local+1)}
    y = {t: pulp.LpVariable(f"y_{t}", lowBound=y_low, upBound=gy2) for t in range(T_local+1)}
    vx = {t: pulp.LpVariable(f"vx_{t}", lowBound=-vmax, upBound=vmax) for t in range(T_local+1)}
    vy = {t: pulp.LpVariable(f"vy_{t}", lowBound=-vmax, upBound=vmax) for t in range(T_local+1)}
    ax = {t: pulp.LpVariable(f"ax_{t}", lowBound=-amax, upBound=amax) for t in range(T_local)}
    ay = {t: pulp.LpVariable(f"ay_{t}", lowBound=-amax, upBound=amax) for t in range(T_local)}
    cx = {t: pulp.LpVariable(f"cx_{t}", lowBound=0.0) for t in range(T_local)}
    cy = {t: pulp.LpVariable(f"cy_{t}", lowBound=0.0) for t in range(T_local)}
    dx = {t: pulp.LpVariable(f"dx_{t}", lowBound=0.0) for t in range(T_local+1)}
    dy = {t: pulp.LpVariable(f"dy_{t}", lowBound=0.0) for t in range(T_local+1)}

    # Initial state: fixed to the start state of this instance.
    prob += x[0] == start[0]
    prob += y[0] == start[1]
    prob += vx[0] == start[2]
    prob += vy[0] == start[3]

    # Soft docking: the last `hold` states lie in the goal region AND the chaser is almost at rest (it docks and stays docked).
    for t in range(T_local - hold + 1, T_local+1):
        prob += x[t] >= gx1
        prob += x[t] <= gx2
        prob += y[t] >= gy1
        prob += y[t] <= gy2
        prob += vx[t] >= -vdock
        prob += vx[t] <= vdock
        prob += vy[t] >= -vdock
        prob += vy[t] <= vdock

    # Per-step constraints.
    for t in range(T_local+1):
        # Obstacle avoidance (big-M, see common.add_obstacle_avoidance): left of / right of / below / above every keep-out zone
        # by at least `margin`.
        add_obstacle_avoidance(prob, t, x[t], y[t], obstacles, margin, Mx, My, route)
        # Distance to the goal centre (only used by the objective).
        add_abs(prob, dx[t], x[t] - GX)
        add_abs(prob, dy[t], y[t] - GY)

        # Controls exist for t = 0..T-1 only.
        if t < T_local:
            # Forward-Euler dynamics (all linear): positions advance with the current velocity; the velocities with the
            # gravity-gradient term 3 n^2 x, the Coriolis coupling 2 n v of the other axis and the thrust.
            prob += x[t+1] == x[t] + vx[t] * dt
            prob += y[t+1] == y[t] + vy[t] * dt
            prob += vx[t+1] == vx[t] + (3 * n_orbit**2 * x[t] + 2 * n_orbit * vy[t] + ax[t]) * dt
            prob += vy[t+1] == vy[t] + (-2 * n_orbit * vx[t] + ay[t]) * dt
            # Absolute thrust values for the fuel term.
            add_abs(prob, cx[t], ax[t])
            add_abs(prob, cy[t], ay[t])

    # Objective: fuel (total delta-v) + w_dist * L1 distance to the goal centre, or (optimize False) feasibility only.
    if optimize:
        prob += (dt * pulp.lpSum([cx[t] + cy[t] for t in range(T_local)])
                 + w_dist * pulp.lpSum([dx[t] + dy[t] for t in range(T_local+1)]))
    else:
        prob += 0

    # Model construction is finished; everything after this is solver time.
    build_end = time.time()
    build_time_ms = (build_end - start_time) * 1000
    # Solve (HiGHS, else CBC; see common.solve_problem). The solver that was actually used is stored in the SOLVER column.
    used_solver, status = solve_problem(prob, SOLVER_TIME_LIMIT)

    solve_end = time.time()
    solve_time_ms = (solve_end - build_end) * 1000
    total_time_ms = (solve_end - start_time) * 1000

    # If a solution exists, read the states and the thrust out of the model. FUEL and COST are recomputed from the values
    # (so they are also right when optimize is False): COST = FUEL + w_dist * sum over all states of |x - GX| + |y - GY|.
    if status in ("Optimal", "Feasible") and pulp.value(x[0]) is not None:
        thrust = [(value(ax[t]), value(ay[t])) for t in range(T_local)]
        fuel = dt * sum(abs(a) + abs(b) for a, b in thrust)
        distance = sum(abs(value(x[t]) - GX) + abs(value(y[t]) - GY) for t in range(T_local+1))
        cost = fuel + w_dist * distance
        # Per-step records (t, x, y, vx, vy, ax, ay). ax and ay of the last state are None (no control after the end).
        data_points = [{
            "t": t,
            "x": value(x[t]),
            "y": value(y[t]),
            "vx": value(vx[t]),
            "vy": value(vy[t]),
            "ax": thrust[t][0] if t < T_local else None,
            "ay": thrust[t][1] if t < T_local else None
        } for t in range(T_local+1)]
    else:
        fuel = None
        cost = None
        data_points = []
    # One value per CSV column. NOTE: START / GOAL / OBSTACLES store the global regions from config (START is the whole start
    # region); the actual start state of an instance is the first entry of DATA POINTS.
    return {
        "BOUND": time_bound,
        "DT": dt,
        "ORBIT RATE": n_orbit,
        "AMIN": -amax,
        "AMAX": amax,
        "VMIN": -vmax,
        "VMAX": vmax,
        "VDOCK": vdock,
        "V0MIN": -V0MAX,
        "V0MAX": V0MAX,
        "HOLD": hold,
        "W_DIST": w_dist,
        "MARGIN": margin,
        "START": str(START_REGION),
        "GOAL": str(GOAL_REGION),
        "OBSTACLES": str(OBSTACLES),
        "OPTIMIZE": optimize,
        "STATUS": status,
        "SOLVER": used_solver,
        "TOTAL STEPS": T_local,
        "FUEL": fuel,
        "COST": cost,
        "BUILD TIME (ms)": build_time_ms,
        "SOLVE TIME (ms)": solve_time_ms,
        "TOTAL TIME (ms)": total_time_ms,
        "DATA POINTS": str(data_points),
    }

# ---- Main: generate start states, solve in parallel, write the CSV ----
if __name__ == "__main__":
    # One start state (x, y, vx, vy) per instance; the enumerate index becomes the CSV row number.
    initial_states = generate_points(box_ranges(START_REGION) + [(-V0MAX, V0MAX), (-V0MAX, V0MAX)],
                                     MAX_INSTANCES, EPSILON, seed=SEED)
    run_generation(solve_instance, initial_states, INPUT_FILE, OUTPUT_FILE, NUM_WORKERS)
    # Imported here because recovery.py itself imports this file.
    from recovery import run_recovery
    run_recovery("docking", solve_recovery, INPUT_FILE, OUTPUT_FILE)
