"""Helpers shared by ALL generators in this folder (dependency file, not meant to be run).

Start states
    parser                  text cell (e.g. DATA POINTS) -> Python object
    box_ranges              (x_min, y_min, x_max, y_max) region -> [(x_min, x_max), (y_min, y_max)]
    generate_points         random start states with a minimum distance between any two of them
Modelling (PuLP models: unicycle, docking, cart-pole)
    solve_problem           run a PuLP problem with the best available solver and report an honest status
    add_obstacle_avoidance  big-M 'left / right / below / above' constraints for one state and every obstacle
    value                   pulp.value without negative zeros
    add_abs                 L1 helper: forces aux >= |expr| (used by every objective)
    dlqr                    discrete-time LQR gain (pre-stabilises the unstable cart-pole)
Running a generator
    run_generation          solve all start states in parallel and write the result CSV

Every generator (simple.py, unicycle.py, docking.py, cartpole.py) only contains its own model: a solver function that
returns one dict per CSV column, and a few lines in __main__ that call generate_points and run_generation.
"""
import os
import ast
import math
import time
import random
import itertools
import pandas as pd
import pulp
from multiprocessing import Pool

from progress import progress


# ======================================================================================================================
# Start states
# ======================================================================================================================
# Turns a cell that holds a Python literal stored as text (e.g. the DATA POINTS column) back into an object.
# Returns None for empty or malformed cells. (Helper for analysis code; not used by the generators themselves.)
def parser(s):
    if pd.isna(s):
        return None
    try:
        val = ast.literal_eval(s)
        return val
    except (ValueError, SyntaxError):
        return None


# A 2D region (x_min, y_min, x_max, y_max) as the list of per-axis ranges that generate_points expects.
def box_ranges(region):
    xmin, ymin, xmax, ymax = region
    return [(xmin, xmax), (ymin, ymax)]


# Rejection sampling of start states: draw uniform random states in the box given by `ranges` (one (low, high) pair per
# coordinate) and keep a state only if it is at least `offset` away from every state kept so far, so that no two instances
# start (almost) at the same place. Gives up after `attempts` draws and then returns fewer than `n` states (a message is
# printed). Returns a list of tuples, one value per range.
# Distances are measured in the units of the FIRST range: every other coordinate is scaled so that its range counts as long
# as the first one (for the 10 x 10 start region this is the plain Euclidean distance), and a coordinate with a zero-width
# range (a fixed start value) does not take part in the distance.
# Instead of comparing every candidate with all kept states (O(n^2), slow for 100000 states) the kept states are filed in a
# grid whose cells are `offset` wide, and only the neighbouring cells are searched. The accepted states are exactly the
# ones the plain O(n^2) check accepts.
def generate_points(ranges, n, offset, attempts=1000000, seed=None):
    if seed is not None:
        random.seed(seed)
    reference = ranges[0][1] - ranges[0][0]
    scale = [reference / (high - low) if high > low else 0.0 for low, high in ranges]
    active = [i for i, f in enumerate(scale) if f > 0.0]
    neighbours = list(itertools.product((-1, 0, 1), repeat=len(active)))
    grid = {}
    points = []
    check = 0
    while len(points) < n and check <= attempts:
        state = tuple(random.uniform(low, high) for low, high in ranges)
        scaled = [state[i] * scale[i] for i in active]
        if offset > 0:
            cell = tuple(int(math.floor(c / offset)) for c in scaled)
            far_enough = True
            for step in neighbours:
                for other in grid.get(tuple(a + b for a, b in zip(cell, step)), ()):
                    if math.dist(scaled, other) < offset:
                        far_enough = False
                        break
                if not far_enough:
                    break
        else:
            far_enough = True
        if far_enough:
            points.append(state)
            if offset > 0:
                grid.setdefault(cell, []).append(scaled)
        check = check + 1
    if len(points) < n:
        print(f"Could only place {len(points)} points. Try reducing n, offset, or region size.")
    return points


# ======================================================================================================================
# Modelling
# ======================================================================================================================
def solve_problem(prob, time_limit=None):
    """Solve a PuLP problem with ONE thread (the generators already run one process per core). Returns (solver, status).

    Solver order: HiGHS through its Python interface (needs the 'highspy' package), then the HiGHS command-line program, then
    the CBC solver that ships with PuLP. solver is 'HiGHS' or 'CBC' (the value stored in the SOLVER column).
    status is 'Optimal', 'Feasible', 'Infeasible', 'Unbounded' or 'Not Solved' (the value stored in the STATUS column;
    the neural-network training keeps the rows with 'Optimal' or 'Feasible').

    PuLP reports 'Optimal' even when a solver stopped on its time limit with a feasible but unproven solution; a run that used
    (almost) the whole time limit is therefore stored as 'Feasible': it satisfies every constraint but may not be the cheapest.
    """
    candidates = [
        ("HiGHS", lambda: pulp.HiGHS(msg=False, timeLimit=time_limit, threads=1)),
        ("HiGHS", lambda: pulp.HiGHS_CMD(msg=False, timeLimit=time_limit, threads=1)),
        ("CBC", lambda: pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit, threads=1)),
    ]
    last_error = None
    for name, make in candidates:
        try:
            solver = make()
            if not solver.available():
                continue
            t0 = time.time()
            prob.solve(solver)
            elapsed = time.time() - t0
        except Exception as error:  # solver missing / crashed: try the next one
            last_error = error
            continue
        status = pulp.LpStatus[prob.status]
        if status == "Optimal" and time_limit is not None and elapsed >= 0.98 * time_limit:
            status = "Feasible"
        return name, status
    raise RuntimeError(f"No MILP solver could be run (last error: {last_error}). Install 'highspy' or CBC.")


MAX_ROUTE_MARGIN = 25.0  # larger than any margin + clearance of a route

def add_obstacle_avoidance(prob, t, x_t, y_t, obstacles, margin, big_mx, big_my, route=None, clearance=0.0):
    """Keep the point (x_t, y_t) at the step t outside every obstacle inflated by `margin` (big-M constraints).

    For each obstacle four binaries b1..b4 are created and exactly one of them must be 0 (their sum is 3). A binary
    equal to 0 switches ON the constraint it belongs to, a binary equal to 1 relaxes it by the big-M. So the point must
    be (b1) left of, (b2) right of, (b3) below or (b4) above the obstacle, in each case by at least `margin`.
    big_mx / big_my only have to exceed the coordinate range of the workspace.

    With a route (routes.plan_route: one (side, margin) per obstacle) only two sides are allowed: left or above for side "1", below or
    right for side "0". One binary is enough then, which also makes the problem much easier to solve.

    clearance (only with a route) asks for that much extra distance, but softly: the returned list holds, per obstacle, by how much the
    extra distance is missed (0 .. clearance). The caller adds these values to the objective.
    """
    missed = []
    if route is not None:
        for (x1, y1, x2, y2), (side, m) in zip(obstacles, route):
            b = pulp.LpVariable(f"obs_{t}_{x1}_{y1}_{x2}_{y2}_b", cat="Binary")
            if clearance > 0:
                miss = pulp.LpVariable(f"miss_{t}_{x1}_{y1}_{x2}_{y2}", lowBound=0.0, upBound=clearance)
                missed.append(miss)
                m = m + clearance - miss
            # The big-M terms cover the largest possible margin.
            wide_x, wide_y = big_mx + 2 * MAX_ROUTE_MARGIN, big_my + 2 * MAX_ROUTE_MARGIN
            if side == "1":
                prob += x_t <= x1 - m + wide_x * b
                prob += y_t >= y2 + m - wide_y * (1 - b)
            else:
                prob += y_t <= y1 - m + wide_y * b
                prob += x_t >= x2 + m - wide_x * (1 - b)
        return missed
    for (x1, y1, x2, y2) in obstacles:
        b1 = pulp.LpVariable(f"obs_{t}_{x1}_{y1}_{x2}_{y2}_b1", cat="Binary")
        b2 = pulp.LpVariable(f"obs_{t}_{x1}_{y1}_{x2}_{y2}_b2", cat="Binary")
        b3 = pulp.LpVariable(f"obs_{t}_{x1}_{y1}_{x2}_{y2}_b3", cat="Binary")
        b4 = pulp.LpVariable(f"obs_{t}_{x1}_{y1}_{x2}_{y2}_b4", cat="Binary")
        # Exactly one of the four 'sides' is enforced.
        prob += b1 + b2 + b3 + b4 == 3
        prob += x_t <= (x1 - margin) + big_mx * b1
        prob += x_t >= (x2 + margin) - big_mx * b2
        prob += y_t <= (y1 - margin) + big_my * b3
        prob += y_t >= (y2 + margin) - big_my * b4


def value(var):
    """pulp.value as a plain float without negative zeros (-0.0 becomes 0.0); None stays None."""
    result = pulp.value(var)
    return None if result is None else result + 0.0


def add_abs(prob, aux, expr):
    """L1 helper: aux >= expr and aux >= -expr. Minimising aux then drives it to |expr| (aux needs lowBound 0)."""
    prob += aux >= expr
    prob += aux >= -expr


def dlqr(A, B, Q, R):
    """Discrete-time LQR gain K (u = -K s) for s' = A s + B u, i.e. the minimiser of sum(s'Qs + u'Ru).

    Uses scipy's Riccati solver when scipy is installed and a plain Riccati iteration otherwise.
    """
    import numpy as np
    try:
        from scipy.linalg import solve_discrete_are
        P = solve_discrete_are(A, B, Q, R)
    except ImportError:
        P = Q.copy()
        for _ in range(200000):
            K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
            P_next = Q + A.T @ P @ (A - B @ K)
            done = np.max(np.abs(P_next - P)) < 1e-12 * max(1.0, np.max(np.abs(P)))
            P = P_next
            if done:
                break
    return np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)


# ======================================================================================================================
# Running a generator
# ======================================================================================================================
# Solves every start state in parallel and writes the result CSV.
#   solve_instance : worker function (top level of the generator script) mapping (index, start_state) to
#                    (index, row_dict), where row_dict has one entry per CSV column
#   points         : the start states from generate_points
#   input_file     : the schema CSV (header only, from Datasets/Schemas); it fixes the column order of the result file
#   output_file    : the result CSV; its folder is created if needed
# imap_unordered hands results back as soon as any worker finishes one (chunksize=1 because individual solves can differ a
# lot in duration); the index restores the original order, so row i of the CSV belongs to start state i.
def run_generation(solve_instance, points, input_file, output_file, num_workers):
    schema = pd.read_csv(input_file)
    columns = list(schema.columns)

    inputs = list(enumerate(points))
    results = []
    with Pool(processes=num_workers) as pool:
        for result in progress(pool.imap_unordered(solve_instance, inputs, chunksize=1), total=len(inputs), desc=f"Solving Instances using {num_workers} workers"):
            results.append(result)
    print(f"\nAll instances are solved !")

    results.sort(key=lambda item: item[0])
    rows = [row for _, row in results]
    # The generator and its schema CSV have to describe the same columns, otherwise values would be dropped silently.
    if rows:
        missing = [c for c in columns if c not in rows[0]]
        extra = [c for c in rows[0] if c not in columns]
        if missing or extra:
            raise ValueError(f"Schema {os.path.basename(input_file)} and generator disagree. "
                             f"Columns without a value: {missing}; values without a column: {extra}")

    df = pd.DataFrame(rows, columns=columns)
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    df.to_csv(output_file, index=False)
    print(f"\nAll results are saved to successfully ^_^ !\n")
