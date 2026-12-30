"""Batch dataset generator for the UNICYCLE model (forward speed v, turn rate omega).

What it does
    1. Draws MAX_INSTANCES random start points inside START_REGION, with a random heading (generate_points).
    2. Solves the planning problem from each start point as a MILP (unicycle_solver), in parallel on NUM_WORKERS
       processes. HiGHS is tried first (time limit SOLVER_TIME_LIMIT per instance); if it is not available, CBC is used.
    3. Writes one CSV row per start point (status, solver used, path length, timings and the trajectory).

Model used in the MILP (APPROXIMATE, see Controllers/milp_unicycle.py for the same formulation in stand-alone form):
    x' = x + v*cos(theta_bin)*dt, y' = y + v*sin(theta_bin)*dt, theta' = theta + omega*dt
    where theta_bin is the centre of the heading bin that theta lies in (bins of width DTHETA).
    The trajectories are therefore only approximately consistent with the exact unicycle equations.

Inputs : the schema CSV (INPUT_FILE, header only, from Datasets/Schemas) and the constants in config.py.
Output : Datasets/Results/<MAX_INSTANCES> Trajectories/Unicycle Model Result.csv
         (read later by Neural Networks/train_unicycle.py and Verification/verify_unicycle.py)
Run    : python unicycle.py        (from inside the Generators folder)
Related: Controllers/milp_unicycle.py is the same model for ONE start region, with plots and an independent check.

Row format: STATUS is "Optimal", "Feasible" (time limit reached), "Infeasible" or "Not Solved". DATA POINTS = str(list of
dicts) with keys t, x, y, v, omega, theta; v and omega of the last point are None. Infeasible rows have no DATA POINTS.
"""
import math
import time
import pulp

from config import (
    OPTIMIZE, MARGIN, GOAL_MARGIN, UNICYCLE_TIME_BOUND as TIME_BOUND, MAX_INSTANCES, EPSILON, SEED, NUM_WORKERS, SOLVER_TIME_LIMIT,
    START_REGION, GOAL_REGION, OBSTACLES,
    UNICYCLE_DT as DT, UNICYCLE_T as T, UNICYCLE_DTHETA as DTHETA,
    UNICYCLE_VMIN as VMIN, UNICYCLE_VMAX as VMAX,
    UNICYCLE_WMIN as WMIN, UNICYCLE_WMAX as WMAX,
    UNICYCLE_THMIN as THMIN, UNICYCLE_THMAX as THMAX, UNICYCLE_RANDOM_HEADING as RANDOM_HEADING,
    PATH_LENGTH, PATH_W_DIST, ROUTE_CLEARANCE, ROUTE_CLEARANCE_COST,
    INPUT_FILE_UNICYCLE as INPUT_FILE, OUTPUT_FILE_UNICYCLE as OUTPUT_FILE
)
from common import box_ranges, generate_points, run_generation, solve_problem, add_obstacle_avoidance, add_abs
from routes import plan_route

# Heading bins, computed once per process: centre of each bin of width DTHETA between THMIN and THMAX, plus the
# cos / sin of every centre. K = number of bins.
theta_mids = [THMIN + DTHETA/2.0 + i*DTHETA for i in range(int((THMAX - THMIN) / DTHETA))]
cos_table = {mid: math.cos(mid) for mid in theta_mids}
sin_table = {mid: math.sin(mid) for mid in theta_mids}
K = len(theta_mids)

# Worker entry point for multiprocessing.Pool: unpacks (index, (x, y) or (x, y, heading)), solves from that point (degenerate start
# region x, y, x, y) and returns (index, result_dict) so the results can be re-ordered after imap_unordered.
def solve_instance(args):
    i, item = args
    result = unicycle_solver(
        time_bound=TIME_BOUND,
        dt=DT,
        vmin=VMIN,
        vmax=VMAX,
        wmin=WMIN,
        wmax=WMAX,
        thmin=THMIN,
        thmax=THMAX,
        dth=DTHETA,
        margin=MARGIN,
        start=(item[0], item[1], item[0], item[1]),
        goal=GOAL_REGION,
        obstacles=OBSTACLES,
        optimize=OPTIMIZE,
        heading=item[2] if RANDOM_HEADING else None
    )
    return (i, result)

# Same for a recovery trajectory (recovery.py): the start state and the route are given.
def solve_recovery(args):
    i, (state, route, on_the_way) = args
    return (i, unicycle_solver(TIME_BOUND, DT, VMIN, VMAX, WMIN, WMAX, THMIN, THMAX, DTHETA, MARGIN,
                               (state[0], state[1], state[0], state[1]), GOAL_REGION, OBSTACLES, OPTIMIZE, route, state[2], on_the_way))

# Gives a solved trajectory another start heading. The MILP picks the start heading freely; turning costs no distance, so with a given
# heading the shortest path is the same after a turn on the spot: a step with v = 0 is put in front, and the last step, at which the
# unicycle waits in the goal, is dropped. Driving off in a wrong direction instead would leave the strip of the start region (a step is up
# to 9 units long) and end up on the route of another strip. No extra step is needed if the heading is within HEADING_TOLERANCE of the
# direction of the first move. (Not of the solver's own heading: that one can be half a bin away from the direction it drives in.)
HEADING_TOLERANCE = DTHETA / 4.0

def start_with_heading(heading, trajectory, velocities, omegas, thetas, dt):
    first = next((t for t, v in enumerate(velocities) if v > 1e-6), 0)
    (x0, y0), (x1, y1) = trajectory[first], trajectory[first + 1]
    if abs(heading - math.atan2(y1 - y0, x1 - x0)) <= HEADING_TOLERANCE:
        return trajectory, velocities, [(thetas[1] - heading) / dt] + omegas[1:], [heading] + thetas[1:]
    if velocities[-1] > 1e-6:
        return trajectory, velocities, omegas, thetas     # no waiting step to drop: keep the heading of the solver
    return (trajectory[:1] + trajectory[:-1], [0.0] + velocities[:-1], [(thetas[0] - heading) / dt] + omegas[:-1],
            [heading] + thetas[:-1])

# Builds and solves the MILP for ONE start region and returns a dict with one entry per CSV column.
# Timings are in milliseconds: build = model construction, solve = solver call, total = both.
def unicycle_solver(time_bound, dt, vmin, vmax, wmin, wmax, thmin, thmax, dth, margin, start, goal, obstacles, optimize=True, route=None, heading=None, driving=False):
    start_time = time.time()
    T_local = math.ceil(time_bound / dt)

    # Big-M constants for the disjunctive obstacle constraints (workspace size) and for the heading-bin constraints (2*pi).
    Mx = max(goal[2], start[2])
    My = max(goal[3], start[3])
    Mtheta = 2 * math.pi

    # The route that belongs to this start (None = free choice), unless one is given.
    route = route or plan_route(start[0], start[1])

    prob = pulp.LpProblem("MILP_Path_Planner", pulp.LpMinimize)

    # Variables: x, y, theta for t = 0..T; v, omega for t = 0..T-1.
    # s[t,k] (binary): heading at step t lies in bin k. u[t,k]: equals v[t] if bin k is active, else 0 (keeps v*cos linear).
    # adx, ady: |dx|, |dy| of each step, used only by the objective. Variable bounds already encode the v / omega / theta limits.
    x = {t: pulp.LpVariable(f"x_{t}", lowBound=0.0, upBound=goal[2]) for t in range(T_local+1)}
    y = {t: pulp.LpVariable(f"y_{t}", lowBound=0.0, upBound=goal[3]) for t in range(T_local+1)}
    v = {t: pulp.LpVariable(f"v_{t}", lowBound=vmin, upBound=vmax) for t in range(T_local)}
    omega = {t: pulp.LpVariable(f"omega_{t}", lowBound=wmin, upBound=wmax) for t in range(T_local)}
    theta = {t: pulp.LpVariable(f"theta_{t}", lowBound=thmin, upBound=thmax) for t in range(T_local+1)}
    s = {(t,k): pulp.LpVariable(f"s_{t}_{k}", cat="Binary") for t in range(T_local) for k in range(K)}
    u = {(t,k): pulp.LpVariable(f"u_{t}_{k}", lowBound=vmin, upBound=vmax) for t in range(T_local) for k in range(K)}
    adx = {t: pulp.LpVariable(f"adx_{t}", lowBound=0.0) for t in range(T_local)}
    ady = {t: pulp.LpVariable(f"ady_{t}", lowBound=0.0) for t in range(T_local)}

    # Boundary conditions: start inside the start region, end inside the goal region (GOAL_MARGIN away from its border).
    sx1, sy1, sx2, sy2 = start
    gx1, gy1, gx2, gy2 = goal

    prob += x[0] >= sx1
    prob += x[0] <= sx2
    prob += y[0] >= sy1
    prob += y[0] <= sy2
    # driving: a recovery trajectory starts on the way, so the unicycle goes on with the heading it has.
    if driving and heading is not None:
        prob += theta[0] == heading

    prob += x[T_local] >= gx1 + GOAL_MARGIN
    prob += x[T_local] <= gx2 - GOAL_MARGIN
    prob += y[T_local] >= gy1 + GOAL_MARGIN
    prob += y[T_local] <= gy2 - GOAL_MARGIN

    missed = []  # by how much the extra distance ROUTE_CLEARANCE is missed (only used by the objective)
    # Per-step constraints: workspace box, obstacle avoidance and (for t < T) the dynamics.
    for t in range(T_local+1):
        prob += x[t] >= 0.0
        prob += x[t] <= goal[2]
        prob += y[t] >= 0.0
        prob += y[t] <= goal[3]
        # Obstacle avoidance (big-M, see common.add_obstacle_avoidance): left of / right of / below / above every obstacle
        # by at least `margin`.
        missed += add_obstacle_avoidance(prob, t, x[t], y[t], obstacles, margin, Mx, My, route, ROUTE_CLEARANCE) or []

        # Dynamics. Exactly one heading bin is selected; theta must lie in that bin's interval (relaxed for the other bins);
        # u[t,k] is tied to v[t] for the selected bin and to 0 otherwise.
        if t < T_local:
            prob += pulp.lpSum([s[(t,k)] for k in range(K)]) == 1
            for k, mid in enumerate(theta_mids):
                lower = mid - dth/2.0
                upper = mid + dth/2.0
                prob += theta[t] >= lower - Mtheta*(1 - s[(t,k)])
                prob += theta[t] <= upper + Mtheta*(1 - s[(t,k)])
                prob += u[(t,k)] <= vmax * s[(t,k)]
                prob += u[(t,k)] >= vmin * s[(t,k)]
                prob += u[(t,k)] <= v[t] - vmin * (1 - s[(t,k)])
                prob += u[(t,k)] >= v[t] - vmax * (1 - s[(t,k)])

            # Position update with the cos / sin of the selected bin centre, and the exact heading update.
            prob += x[t+1] == x[t] + pulp.lpSum([u[(t,k)] * cos_table[theta_mids[k]] * dt for k in range(K)])
            prob += y[t+1] == y[t] + pulp.lpSum([u[(t,k)] * sin_table[theta_mids[k]] * dt for k in range(K)])
            prob += theta[t+1] == theta[t] + omega[t] * dt
            # Absolute step lengths for the objective.
            add_abs(prob, adx[t], x[t+1] - x[t])
            add_abs(prob, ady[t], y[t+1] - y[t])

    # Objective: minimise the path length (config.PATH_LENGTH), or (optimize False) a constant 0 objective = feasibility only.
    # "manhattan": |dx| + |dy| of all steps. "euclidean": the driven distance of a unicycle is the sum of v * dt. The small second term is the distance left to the far corner of the goal
    # region at every step; the unicycle only moves right and up, so no absolute values are needed.
    if optimize:
        step_lengths = [v[t] * dt if PATH_LENGTH == "euclidean" else adx[t] + ady[t] for t in range(T_local)]
        prob += (pulp.lpSum(step_lengths)
                 + PATH_W_DIST * pulp.lpSum([(gx2 - x[t]) + (gy2 - y[t]) for t in range(1, T_local+1)])
                 + ROUTE_CLEARANCE_COST * pulp.lpSum(missed))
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

    # If a solution exists, read trajectory, controls and headings out of the model.
    if status in ("Optimal", "Feasible") and pulp.value(x[0]) is not None:
        trajectory = [(pulp.value(x[t]), pulp.value(y[t])) for t in range(T_local+1)]
        velocities = [pulp.value(v[t]) for t in range(T_local)]
        omegas = [pulp.value(omega[t]) for t in range(T_local)]
        thetas = [pulp.value(theta[t]) for t in range(T_local+1)]
        if PATH_LENGTH == "euclidean":
            total_length = sum(v_t * dt for v_t in velocities)
        else:
            total_length = sum(abs(b[0] - a[0]) + abs(b[1] - a[1]) for a, b in zip(trajectory, trajectory[1:]))
        if heading is not None and not driving:
            trajectory, velocities, omegas, thetas = start_with_heading(heading, trajectory, velocities, omegas, thetas, dt)
        # Per-step records (t, x, y, v, omega, theta). v and omega of the last state are None (no control after the end).
        data_points = [{
            "t": t,
            "x": trajectory[t][0],
            "y": trajectory[t][1],
            "v": velocities[t] if t < T_local else None,
            "omega": omegas[t] if t < T_local else None,
            "theta": thetas[t] if t < T_local+1 else None
        } for t in range(T_local+1)]
    else:
        total_length = None
        data_points = []
    # One value per CSV column. NOTE: START / GOAL / OBSTACLES store the global regions from config (START is the whole start
    # region); the actual start point of an instance is the first entry of DATA POINTS.
    return {
        "BOUND": time_bound,
        "DT": dt,
        "VMIN": vmin,
        "VMAX": vmax,
        "WMIN": wmin,
        "WMAX": wmax,
        "THMIN": thmin,
        "THMAX": thmax,
        "DTHETA": dth,
        "MARGIN": margin,
        "START": str(START_REGION),
        "GOAL": str(GOAL_REGION),
        "OBSTACLES": str(OBSTACLES),
        "OPTIMIZE": optimize,
        "STATUS": status,
        "SOLVER": used_solver,
        "TOTAL STEPS": T_local,
        "LENGTH": total_length,
        "BUILD TIME (ms)": build_time_ms,
        "SOLVE TIME (ms)": solve_time_ms,
        "TOTAL TIME (ms)": total_time_ms,
        "DATA POINTS": str(data_points),
    }

# ---- Main: generate start points, solve in parallel, write the CSV ----
if __name__ == "__main__":
    # One start (x, y, heading) per instance; the enumerate index becomes the CSV row number.
    ranges = box_ranges(START_REGION) + ([(THMIN, THMAX)] if RANDOM_HEADING else [])
    initial_points = generate_points(ranges, MAX_INSTANCES, EPSILON, seed=SEED)
    run_generation(solve_instance, initial_points, INPUT_FILE, OUTPUT_FILE, NUM_WORKERS)
    # Imported here because recovery.py itself imports this file.
    from recovery import run_recovery
    run_recovery("unicycle", solve_recovery, INPUT_FILE, OUTPUT_FILE)
