"""Batch dataset generator for the SIMPLE model (velocity-controlled point).

What it does
    1. Draws MAX_INSTANCES random start points inside START_REGION (generate_points).
    2. Solves the planning problem from each start point with the Z3 SMT optimiser (simple_solver), in parallel on
       NUM_WORKERS processes. The encoding is exact: x' = x + vx*dt, y' = y + vy*dt, |vx|,|vy| <= DT.
    3. Writes one CSV row per start point (status, path length, timings and the whole trajectory) to OUTPUT_FILE.

Inputs : the schema CSV (INPUT_FILE, header only, from Datasets/Schemas) and the constants in config.py.
Output : Datasets/Results/<MAX_INSTANCES> Trajectories/Simple Model Result.csv
         (read later by Neural Networks/train_simple.py and Verification/verify_simple.py)
Run    : python simple.py          (from inside the Generators folder, because config / common / progress are imported locally)
Related: Controllers/smt_simple.py is the same model for ONE start region, with plots and an independent check.

Row format (see Datasets/Schemas/README.md for the column-by-column description):
    STATUS = "SAT" (trajectory found) or "UNSAT" (none exists / none within the horizon).
    DATA POINTS = str(list of dicts) with keys t, x, y, vx, vy; vx / vy of the last point are None (no control after
    the final state). Use ast.literal_eval (or common.parser) to turn the string back into Python objects.
"""
import math
import time
from z3 import *

from config import (
    OPTIMIZE, MARGIN, GOAL_MARGIN, TIME_BOUND, MAX_INSTANCES, EPSILON, SEED, NUM_WORKERS,
    START_REGION, GOAL_REGION, OBSTACLES,
    PATH_LENGTH, PATH_W_DIST,
    SIMPLE_DT as DT, SIMPLE_T as T, SIMPLE_VMIN as VMIN, SIMPLE_VMAX as VMAX,
    INPUT_FILE_SIMPLE as INPUT_FILE, OUTPUT_FILE_SIMPLE as OUTPUT_FILE
)
from common import box_ranges, generate_points, run_generation
from routes import plan_route

# Z3 condition: the point (x, y) lies inside the closed rectangle rect = (x1, y1, x2, y2).
def inside_rect(x, y, rect):
    x1, y1, x2, y2 = rect
    return And(x >= x1, x <= x2, y >= y1, y <= y2)

# Z3 condition: (x, y) is outside the rectangle inflated by `margin` on every side (left of / right of / below / above).
def outside_rect(x, y, rect, margin=0.0):
    x1, y1, x2, y2 = rect
    return Or(x < x1 - margin, x > x2 + margin, y < y1 - margin, y > y2 + margin)

# Z3 condition with a route (routes.plan_route): left of or above the obstacle (side "1"), below or right of it (side "0").
def on_side(x, y, rect, side, margin):
    x1, y1, x2, y2 = rect
    return Or(x <= x1 - margin, y >= y2 + margin) if side == "1" else Or(y <= y1 - margin, x >= x2 + margin)

# Reads the value of a Z3 variable from a model as a plain Python number (Z3 stores exact rationals).
def get_val(model, var):
    val = model.evaluate(var, model_completion=True)
    if val is None:
        return None
    if val.is_int():
        return val.as_long()
    return float(val.as_fraction())

# Encodes |expr| for the minimisation: a fresh real variable with var >= expr, var >= -expr and var >= 0.
def linearizer(opt, expr, prefix, step):
    var = Real(f"{prefix}_{step}")
    opt.add(var >= expr)
    opt.add(var >= -expr)
    opt.add(var >= 0)
    return var

# Euclidean length of a step from |dx| and |dy|, as a linear problem: the longest projection onto a few directions between 0 and 90 deg.
# With a direction every 22.5 deg the value is at most 2% too small.
def euclidean(opt, adx, ady, step, directions=4):
    var = Real(f"len_{step}")
    for k in range(directions + 1):
        angle = k * math.pi / 2 / directions
        opt.add(var >= round(math.cos(angle), 4) * adx + round(math.sin(angle), 4) * ady)
    return var

# Worker entry point for multiprocessing.Pool: unpacks (index, (x, y)), solves that start point and returns
# (index, result_dict). The start 'region' passed to the solver is degenerate (x, y, x, y), i.e. a single fixed point.
# The index is returned so results can be put back in order, because imap_unordered finishes in random order.
def solve_instance(args):
    i, item = args
    result = simple_solver(
        time_bound=TIME_BOUND,
        dt=DT,
        vmin=VMIN,
        vmax=VMAX,
        margin=MARGIN,
        start=(item[0], item[1], item[0], item[1]),
        goal=GOAL_REGION,
        obstacles=OBSTACLES,
        optimize=OPTIMIZE
    )
    return (i, result)

# Same for a recovery trajectory (recovery.py): the start state and the route are given.
def solve_recovery(args):
    i, (state, route, _) = args
    return (i, simple_solver(TIME_BOUND, DT, VMIN, VMAX, MARGIN, (state[0], state[1], state[0], state[1]), GOAL_REGION, OBSTACLES, OPTIMIZE, route))

# Builds and solves the SMT problem for ONE start region and returns a dict with one entry per CSV column.
# Build/solve/total timings are measured in milliseconds. The encoding is the same as in Controllers/smt_simple.py.
def simple_solver(time_bound, dt, vmin, vmax, margin, start, goal, obstacles, optimize=True, route=None):
    start_time = time.time()
    # Number of time steps (horizon / step size, rounded up).
    T_local = math.ceil(time_bound / dt)

    # Variables: positions x_0..x_T, y_0..y_T and velocities vx_0..vx_(T-1), vy_0..vy_(T-1).
    opt = Optimize()

    x = [Real(f"x_{t}") for t in range(T_local+1)]
    y = [Real(f"y_{t}") for t in range(T_local+1)]
    vx = [Real(f"vx_{t}") for t in range(T_local)]
    vy = [Real(f"vy_{t}") for t in range(T_local)]

    # Start inside the (single-point) start region, end inside the goal region (GOAL_MARGIN away from its border).
    gx1, gy1, gx2, gy2 = goal
    target = (gx1 + GOAL_MARGIN, gy1 + GOAL_MARGIN, gx2 - GOAL_MARGIN, gy2 - GOAL_MARGIN)
    opt.add(inside_rect(x[0], y[0], start))
    opt.add(inside_rect(x[T_local], y[T_local], target))

    step_lengths = []
    # The route that belongs to this start (None = free choice), unless one is given.
    route = route or plan_route(start[0], start[1])
    # For every state: stay in the workspace box and outside the inflated obstacles. For every control: respect the
    # velocity bounds and the dynamics. Also collect the per-step path length |dx| + |dy| for the objective.
    for t in range(T_local+1):
        opt.add(x[t] >= start[0], x[t] <= goal[2])
        opt.add(y[t] >= start[1], y[t] <= goal[3])
        for k, rect in enumerate(obstacles):
            opt.add(outside_rect(x[t], y[t], rect, margin) if route is None else on_side(x[t], y[t], rect, *route[k]))
        if t < T_local:
            opt.add(vx[t] >= vmin, vx[t] <= vmax)
            opt.add(vy[t] >= vmin, vy[t] <= vmax)
            opt.add(x[t+1] == x[t] + vx[t] * dt)
            opt.add(y[t+1] == y[t] + vy[t] * dt)
            adx, ady = linearizer(opt, x[t+1] - x[t], "adx", t), linearizer(opt, y[t+1] - y[t], "ady", t)
            if PATH_LENGTH == "euclidean":
                step_lengths.append(euclidean(opt, adx, ady, t))
            else:
                step_lengths.append(adx + ady)

    # Objective: minimise the total path length (config.PATH_LENGTH) when optimize is True. The small second term (distance left to the far
    # corner of the goal region, also Manhattan) keeps the point moving without pauses.
    total_path_length = Sum(step_lengths)
    if optimize:
        opt.minimize(total_path_length + PATH_W_DIST * Sum([(gx2 - x[t]) + (gy2 - y[t]) for t in range(1, T_local+1)]))

    # Solve and time it (the 'build time' is everything before this point).
    solve_start = time.time()
    result = opt.check()
    solve_end = time.time()

    end_time = time.time()
    build_time_ms = (solve_start - start_time) * 1000
    solve_time_ms = (solve_end - solve_start) * 1000
    total_time_ms = (end_time - start_time) * 1000

    # SAT: read the trajectory and controls out of the model and store them as a list of per-step dicts (t, x, y, vx, vy).
    # The last state has no control, hence None for vx / vy.
    if result == sat:
        model = opt.model()
        trajectory = [(get_val(model, x[t]), get_val(model, y[t])) for t in range(T_local+1)]
        velocities = [(get_val(model, vx[t]), get_val(model, vy[t])) for t in range(T_local)]
        if PATH_LENGTH == "euclidean":
            trajectory_length = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(trajectory, trajectory[1:]))
        else:
            trajectory_length = get_val(model, total_path_length)
        data_points = [{
            "t": t,
            "x": trajectory[t][0],
            "y": trajectory[t][1],
            "vx": velocities[t][0] if t < T_local else None,
            "vy": velocities[t][1] if t < T_local else None
        } for t in range(T_local+1)]
        status = "SAT"
    else:
        trajectory_length = None
        data_points = []
        status = "UNSAT"

    # One value per CSV column. NOTE: START / GOAL / OBSTACLES store the global regions from config (START is the whole start
    # region, not the individual start point); the real start point of this instance is the first entry of DATA POINTS.
    return {
        "BOUND": time_bound,
        "DT": dt,
        "VMIN": vmin,
        "VMAX": vmax,
        "MARGIN": margin,
        "START": str(START_REGION),
        "GOAL": str(GOAL_REGION),
        "OBSTACLES": str(OBSTACLES),
        "OPTIMIZE": optimize,
        "STATUS": status,
        "TOTAL STEPS": T_local,
        "LENGTH": trajectory_length,
        "BUILD TIME (ms)": build_time_ms,
        "SOLVE TIME (ms)": solve_time_ms,
        "TOTAL TIME (ms)": total_time_ms,
        "DATA POINTS": str(data_points),
    }

# ---- Main: generate start points, solve in parallel, write the CSV ----
if __name__ == "__main__":
    # One start point per instance. The enumerate index becomes the CSV row number.
    initial_points = generate_points(box_ranges(START_REGION), MAX_INSTANCES, EPSILON, seed=SEED)
    run_generation(solve_instance, initial_points, INPUT_FILE, OUTPUT_FILE, NUM_WORKERS)
    # Imported here because recovery.py itself imports this file.
    from recovery import run_recovery
    run_recovery("simple", solve_recovery, INPUT_FILE, OUTPUT_FILE)
