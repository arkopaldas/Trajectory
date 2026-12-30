"""Batch dataset generator for the INVERTED PENDULUM ON A CART, task 'balance while transporting'.

What it does
    1. Draws MAX_INSTANCES random start states (x0, v0, theta0, omega0): x0 from the x-range of START_REGION, the other
       three from [POLE_V0MIN, POLE_V0MAX], [POLE_TH0MIN, POLE_TH0MAX] and [POLE_W0MIN, POLE_W0MAX] (generate_points).
    2. Solves the planning problem from each start state (cartpole_solver), in parallel on NUM_WORKERS processes. With
       POLE_THETA_BINS = 1 it is a pure LP (about 0.1 s per instance), with more bins a MILP. HiGHS is tried first (time limit
       SOLVER_TIME_LIMIT per instance); if it is not available, CBC is used.
    3. Writes one CSV row per start state (status, solver used, cost, timings and the trajectory).

Model used by the planner (APPROXIMATE, see Controllers/milp_cartpole.py for the same formulation in stand-alone form with
plots and a comparison with the true dynamics). The true cart-pole is
    x' = x + v dt,  th' = th + omega dt
    v'  = v + dt (F + m sin(th) (l w^2 - g cos(th))) / (M + m sin^2(th))
    w'  = w + dt (-F cos(th) - m l w^2 sin(th) cos(th) + (M + m) g sin(th)) / (l (M + m sin^2(th)))
and is linearised around the centre of the angle bin theta lies in (one bin around upright = small-angle model). The
neural-network training uses the TRUE model, so the stored trajectories are only approximately consistent with it
(one-step error below about 0.01 in v and 0.003 in omega).
The upright pole is unstable, which makes the plain LP ill-conditioned over 96 steps. The force is therefore written
F = v_c - K s with an LQR gain K and the solver optimises v_c (a change of variables; same trajectories, same optimum).
Problem: start at the given state, end (for the last HOLD states) in the goal x-range, at rest and upright, keep |theta| <= THMAX,
    stay on the track, |F| <= FMAX, |v| <= VMAX, |omega| <= WMAX. Objective (if OPTIMIZE): W_EFFORT * sum |F|/FMAX
    + W_DIST * sum |x - xg|/track_length + W_TILT * sum |theta|/THMAX (three dimensionless L1 terms).

Inputs : the schema CSV (INPUT_FILE, header only, from Datasets/Schemas) and the constants in config.py.
Output : Datasets/Results/<MAX_INSTANCES> Trajectories/Cartpole Model Result.csv
Run    : python cartpole.py        (from inside the Generators folder)

Row format: STATUS is "Optimal", "Feasible" (time limit reached), "Infeasible" or "Not Solved". Starts at the very left of the
track with the pole leaning left (and no speed) are infeasible: the cart cannot first move left to catch the pole.
DATA POINTS = str(list of dicts) with keys t, x, v, theta, omega, F; F of the last point is None. Infeasible rows have no
DATA POINTS. The state of the neural network is (x, v, theta, omega) and its control is F.
"""
import math
import time
import functools
import numpy as np
import pulp

from config import (
    OPTIMIZE, GRAVITY, START_REGION, GOAL_REGION, MAX_INSTANCES, EPSILON, SEED, NUM_WORKERS, SOLVER_TIME_LIMIT,
    POLE_TIME_BOUND as TIME_BOUND, POLE_DT as DT, POLE_T as T,
    POLE_M_CART as M_CART, POLE_M_POLE as M_POLE, POLE_LENGTH as LENGTH, POLE_FMAX as FMAX,
    POLE_VMAX as VMAX, POLE_WMAX as WMAX, POLE_THMAX as THMAX, POLE_THETA_BINS as BINS,
    POLE_V0MIN as V0MIN, POLE_V0MAX as V0MAX, POLE_TH0MIN as TH0MIN, POLE_TH0MAX as TH0MAX,
    POLE_W0MIN as W0MIN, POLE_W0MAX as W0MAX,
    POLE_TERM_V as TERM_V, POLE_TERM_TH as TERM_TH, POLE_TERM_W as TERM_W, POLE_HOLD as HOLD, POLE_TRACK_MARGIN as TRACK_MARGIN, POLE_REST_MARGIN as REST_MARGIN,
    POLE_W_EFFORT as W_EFFORT, POLE_W_DIST as W_DIST, POLE_W_TILT as W_TILT,
    INPUT_FILE_CARTPOLE as INPUT_FILE, OUTPUT_FILE_CARTPOLE as OUTPUT_FILE
)
from common import generate_points, run_generation, solve_problem, add_abs, dlqr, value

# The track runs from the left edge of the start region to the right edge of the goal region; only the x-ranges of the 2D
# regions matter for the cart.
TRACK = (START_REGION[0], GOAL_REGION[2])
START_X = (START_REGION[0], START_REGION[2])
GOAL_X = (GOAL_REGION[0], GOAL_REGION[2])

# Pre-stabilising LQR gain, computed once per process for a given set of constants (Bryson's rule for the weights, on the
# small-angle Euler model). Returns the four gains (x, v, theta, omega) as a tuple.
@functools.lru_cache(maxsize=None)
def prestabilising_gain(dt, M, m, l, g, fmax, vmax, wmax, thmax, track_length):
    A = np.array([[0, 1, 0, 0], [0, 0, -m * g / M, 0], [0, 0, 0, 1], [0, 0, (M + m) * g / (M * l), 0]], dtype=float)
    B = np.array([[0], [1 / M], [0], [-1 / (M * l)]], dtype=float)
    Ad, Bd = np.eye(4) + dt * A, dt * B
    Q = np.diag([1 / (track_length / 2) ** 2, 1 / vmax ** 2, 1 / thmax ** 2, 1 / wmax ** 2])
    R = np.array([[1 / fmax ** 2]])
    return tuple(float(k) for k in dlqr(Ad, Bd, Q, R).ravel())

# Worker entry point for multiprocessing.Pool: unpacks (index, (x0, v0, theta0, omega0)), solves from that start state and
# returns (index, result_dict) so the results can be re-ordered after imap_unordered.
def solve_instance(args):
    i, item = args
    result = cartpole_solver(
        time_bound=TIME_BOUND,
        dt=DT,
        cart_mass=M_CART,
        pole_mass=M_POLE,
        pole_length=LENGTH,
        gravity=GRAVITY,
        fmax=FMAX,
        vmax=VMAX,
        wmax=WMAX,
        thmax=THMAX,
        bins=BINS,
        term=(TERM_V, TERM_TH, TERM_W),
        hold=HOLD,
        weights=(W_EFFORT, W_DIST, W_TILT),
        track=TRACK,
        goal_x=GOAL_X,
        start=item,
        optimize=OPTIMIZE
    )
    return (i, result)

# Builds and solves the LP / MILP for ONE start state (x0, v0, theta0, omega0) and returns a dict with one entry per CSV column.
# Timings are in milliseconds: build = model construction, solve = solver call, total = both.
def cartpole_solver(time_bound, dt, cart_mass, pole_mass, pole_length, gravity, fmax, vmax, wmax, thmax, bins, term, hold,
                    weights, track, goal_x, start, optimize=True):
    start_time = time.time()
    T_local = math.ceil(time_bound / dt)
    M, m, L, G, K = cart_mass, pole_mass, pole_length, gravity, bins
    term_v, term_th, term_w = term
    w_effort, w_dist, w_tilt = weights
    track_length = track[1] - track[0]
    GX = (goal_x[0] + goal_x[1]) / 2.0   # the distance term of the objective pulls the cart to the goal centre

    # Angle bins: K equal bins between -thmax and +thmax, the numbers evaluated once per bin (like the unicycle's tables).
    width = 2.0 * thmax / K
    edges = [(-thmax + k * width, -thmax + (k + 1) * width) for k in range(K)]
    centres = [lo + width / 2.0 for lo, _ in edges]
    cos1 = [math.cos(c) for c in centres]
    sin1 = [math.sin(c) for c in centres]
    sin2 = [math.sin(2 * c) for c in centres]
    cos2 = [math.cos(2 * c) for c in centres]
    denom = [M + m * s * s for s in sin1]
    Kgain = prestabilising_gain(dt, M, m, L, G, fmax, vmax, wmax, thmax, track_length)

    prob = pulp.LpProblem("MILP_CartPole_Planner", pulp.LpMinimize)

    # State (t = 0..T): cart position x, cart speed v, pole angle th (from upright), pole rate w. The variable bounds already
    # encode the track, speed, tilt and rate limits.
    x = {t: pulp.LpVariable(f"x_{t}", lowBound=track[0], upBound=track[1]) for t in range(T_local+1)}
    v = {t: pulp.LpVariable(f"v_{t}", lowBound=-vmax, upBound=vmax) for t in range(T_local+1)}
    th = {t: pulp.LpVariable(f"th_{t}", lowBound=-thmax, upBound=thmax) for t in range(T_local+1)}
    w = {t: pulp.LpVariable(f"w_{t}", lowBound=-wmax, upBound=wmax) for t in range(T_local+1)}
    # vc_t: the free 'virtual' control (t = 0..T-1). The real force is F_t = vc_t - Kgain . state_t (a linear expression).
    vc = {t: pulp.LpVariable(f"vc_{t}") for t in range(T_local)}
    F = {t: vc[t] - (Kgain[0] * x[t] + Kgain[1] * v[t] + Kgain[2] * th[t] + Kgain[3] * w[t]) for t in range(T_local)}

    # Helper variables for the L1 objective: aF >= |F|, adx >= |x - GX|, ath >= |th|.
    aF = {t: pulp.LpVariable(f"aF_{t}", lowBound=0.0) for t in range(T_local)}
    adx = {t: pulp.LpVariable(f"adx_{t}", lowBound=0.0) for t in range(T_local+1)}
    ath = {t: pulp.LpVariable(f"ath_{t}", lowBound=0.0) for t in range(T_local+1)}

    # Angle-bin variables (only when K > 1): s[t,k] = 1 if th_t lies in bin k;
    # z[t,k] = th_t if bin k is selected else 0; u[t,k] = F_t if bin k is selected else 0 (same idea as u[t,k] in unicycle.py).
    if K > 1:
        s = {(t, k): pulp.LpVariable(f"s_{t}_{k}", cat="Binary") for t in range(T_local) for k in range(K)}
        z = {(t, k): pulp.LpVariable(f"z_{t}_{k}", lowBound=-thmax, upBound=thmax) for t in range(T_local) for k in range(K)}
        u = {(t, k): pulp.LpVariable(f"u_{t}_{k}", lowBound=-fmax, upBound=fmax) for t in range(T_local) for k in range(K)}

    # Planning margin at both ends of the track (config.POLE_TRACK_MARGIN).
    left = track[0] + min(TRACK_MARGIN, 0.5 * (start[0] - track[0]))
    for t in range(1, T_local+1):
        prob += x[t] >= left
        prob += x[t] <= track[1] - TRACK_MARGIN

    # Initial state: fixed to the start state of this instance.
    prob += x[0] == start[0]
    prob += v[0] == start[1]
    prob += th[0] == start[2]
    prob += w[0] == start[3]

    # Terminal condition, held for the last `hold` states: cart in the goal range, (almost) at rest (within 1 - REST_MARGIN times the limits) and upright.
    rest = round(1.0 - REST_MARGIN, 12)
    for t in range(T_local - hold + 1, T_local+1):
        prob += x[t] >= goal_x[0]
        prob += x[t] <= goal_x[1]
        prob += v[t] >= -term_v * rest
        prob += v[t] <= term_v * rest
        prob += th[t] >= -term_th * rest
        prob += th[t] <= term_th * rest
        prob += w[t] >= -term_w * rest
        prob += w[t] <= term_w * rest

    # Per-step constraints.
    for t in range(T_local+1):
        # Distance to the goal centre and absolute tilt (only used by the objective).
        add_abs(prob, adx[t], x[t] - GX)
        add_abs(prob, ath[t], th[t])

        # Controls exist for t = 0..T-1 only.
        if t < T_local:
            # Force limit and its absolute value for the objective.
            prob += F[t] <= fmax
            prob += F[t] >= -fmax
            add_abs(prob, aF[t], F[t])

            if K == 1:
                # One bin: the bin 'selector' is the constant 1 and the bin products are the variables themselves, so the
                # same formulas below produce plain linear expressions (no binary variable).
                s_t, z_t, u_t = {0: 1}, {0: th[t]}, {0: F[t]}
            else:
                # Exactly one bin is active; th_t is split into the bin-wise copies z (only the active one is non-zero) and
                # F_t into u.
                prob += pulp.lpSum([s[(t, k)] for k in range(K)]) == 1
                for k in range(K):
                    prob += z[(t, k)] >= edges[k][0] * s[(t, k)]
                    prob += z[(t, k)] <= edges[k][1] * s[(t, k)]
                    prob += u[(t, k)] >= -fmax * s[(t, k)]
                    prob += u[(t, k)] <= fmax * s[(t, k)]
                prob += pulp.lpSum([z[(t, k)] for k in range(K)]) == th[t]
                prob += pulp.lpSum([u[(t, k)] for k in range(K)]) == F[t]
                s_t = {k: s[(t, k)] for k in range(K)}
                z_t = {k: z[(t, k)] for k in range(K)}
                u_t = {k: u[(t, k)] for k in range(K)}

            # Linearised accelerations around the centre of the active bin (the true model with omega^2 terms dropped and the
            # denominator frozen). For the active bin k, (z - centre * s) is th - centre.
            acc = pulp.lpSum([(u_t[k] - 0.5 * m * G * (sin2[k] * s_t[k] + 2 * cos2[k] * (z_t[k] - centres[k] * s_t[k]))) / denom[k]
                              for k in range(K)])
            alpha = pulp.lpSum([(-cos1[k] * u_t[k] + (M + m) * G * (sin1[k] * s_t[k] + cos1[k] * (z_t[k] - centres[k] * s_t[k])))
                                / (L * denom[k]) for k in range(K)])

            # Forward-Euler update.
            prob += x[t+1] == x[t] + dt * v[t]
            prob += v[t+1] == v[t] + dt * acc
            prob += th[t+1] == th[t] + dt * w[t]
            prob += w[t+1] == w[t] + dt * alpha

    # Objective: three dimensionless L1 terms (control effort relative to the force limit, distance to the goal centre relative
    # to the track length, pole tilt relative to the tilt limit), or (optimize False) feasibility only.
    if optimize:
        prob += (w_effort * pulp.lpSum([aF[t] for t in range(T_local)]) / fmax
                 + w_dist * pulp.lpSum([adx[t] for t in range(T_local+1)]) / track_length
                 + w_tilt * pulp.lpSum([ath[t] for t in range(T_local+1)]) / thmax)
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

    # If a solution exists, read the states out of the model and recompute the force from them (F = vc - K s); the stored
    # control is the real force. COST is recomputed from the values (so it is also right when optimize is False).
    if status in ("Optimal", "Feasible") and pulp.value(x[0]) is not None:
        states = [(value(x[t]), value(v[t]), value(th[t]), value(w[t])) for t in range(T_local+1)]
        forces = [value(vc[t]) - sum(k * sv for k, sv in zip(Kgain, states[t])) + 0.0 for t in range(T_local)]
        cost = (w_effort * sum(abs(f) for f in forces) / fmax
                + w_dist * sum(abs(st[0] - GX) for st in states) / track_length
                + w_tilt * sum(abs(st[2]) for st in states) / thmax)
        # Per-step records (t, x, v, theta, omega, F). F of the last state is None (no control after the end).
        data_points = [{
            "t": t,
            "x": states[t][0],
            "v": states[t][1],
            "theta": states[t][2],
            "omega": states[t][3],
            "F": forces[t] if t < T_local else None
        } for t in range(T_local+1)]
    else:
        cost = None
        data_points = []
    # One value per CSV column. NOTE: START / GOAL store the x-ranges of the start and goal regions from config (the cart-pole
    # has no obstacles); the actual start state of an instance is the first entry of DATA POINTS.
    return {
        "BOUND": time_bound,
        "DT": dt,
        "CART MASS": M,
        "POLE MASS": m,
        "POLE LENGTH": L,
        "GRAVITY": G,
        "FMIN": -fmax,
        "FMAX": fmax,
        "VMIN": -vmax,
        "VMAX": vmax,
        "WMIN": -wmax,
        "WMAX": wmax,
        "THMIN": -thmax,
        "THMAX": thmax,
        "THETA BINS": K,
        "V0MIN": V0MIN,
        "V0MAX": V0MAX,
        "TH0MIN": TH0MIN,
        "TH0MAX": TH0MAX,
        "W0MIN": W0MIN,
        "W0MAX": W0MAX,
        "TERM V": term_v,
        "TERM TH": term_th,
        "TERM W": term_w,
        "HOLD": hold,
        "W_EFFORT": w_effort,
        "W_DIST": w_dist,
        "W_TILT": w_tilt,
        "START": str(START_X),
        "GOAL": str(tuple(goal_x)),
        "OPTIMIZE": optimize,
        "STATUS": status,
        "SOLVER": used_solver,
        "TOTAL STEPS": T_local,
        "COST": cost,
        "BUILD TIME (ms)": build_time_ms,
        "SOLVE TIME (ms)": solve_time_ms,
        "TOTAL TIME (ms)": total_time_ms,
        "DATA POINTS": str(data_points),
    }

# ---- Main: generate start states, solve in parallel, write the CSV ----
if __name__ == "__main__":
    # One start state (x0, v0, theta0, omega0) per instance; the enumerate index becomes the CSV row number.
    initial_states = generate_points([START_X, (V0MIN, V0MAX), (TH0MIN, TH0MAX), (W0MIN, W0MAX)],
                                     MAX_INSTANCES, EPSILON, seed=SEED)
    run_generation(solve_instance, initial_states, INPUT_FILE, OUTPUT_FILE, NUM_WORKERS)
