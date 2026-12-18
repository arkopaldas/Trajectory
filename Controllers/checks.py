"""Independent verification of the planners' output (dependency file, not meant to be run).

The solvers (Z3, HiGHS, CBC) return numbers for every variable. The functions below do NOT trust them: they take only
the states X and the controls U, replay the dynamics step by step with plain numpy and re-check every constraint and the
cost. A trajectory that passes has therefore been confirmed by code that shares nothing with the solver model except
the problem constants.

    check_simple(...)     Simple model     (point steered by its velocity)
    check_unicycle(...)   Unicycle model   (replays the heading-bin model, INFO line compares with the true unicycle)
    check_docking(...)    Docking model    (Clohessy-Wiltshire, thrust and speed limits, soft docking)
    check_cartpole(...)   Cart-pole model  (replays the angle-bin model, INFO lines compare with the TRUE nonlinear plant)
    print_report(rows)    prints PASS/FAIL/INFO lines and returns True if nothing failed

Every check returns a list of rows (name, passed, detail). passed is None for INFO rows (information only, never a failure).
"""
import math
import numpy as np


def print_report(rows, title="Independent check"):
    """Print the rows of a check and return True when no row failed."""
    print(f"\n--- {title} ---")
    ok = True
    for name, passed, detail in rows:
        tag = "INFO" if passed is None else ("PASS" if passed else "FAIL")
        ok = ok and (passed is not False)
        print(f"[{tag}] {name}" + (f": {detail}" if detail else ""))
    print(f"Result: {'ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED'}\n")
    return ok


# ======================================================================================================================
# Building blocks shared by the checkers of the 2D-board models (Simple, Unicycle, Docking)
# ======================================================================================================================
def _start_goal_rows(xy, start_region, goal_region, tol, hold=1):
    """Start point inside the start region; the last `hold` points inside the goal region."""
    sx1, sy1, sx2, sy2 = start_region
    gx1, gy1, gx2, gy2 = goal_region
    in_start = sx1 - tol <= xy[0, 0] <= sx2 + tol and sy1 - tol <= xy[0, 1] <= sy2 + tol
    tail = xy[-hold:]
    in_goal = bool(np.all((tail[:, 0] >= gx1 - tol) & (tail[:, 0] <= gx2 + tol) &
                          (tail[:, 1] >= gy1 - tol) & (tail[:, 1] <= gy2 + tol)))
    return [("Start inside start region", in_start, f"start ({xy[0, 0]:.2f}, {xy[0, 1]:.2f})"),
            (f"Last {hold} state(s) inside goal region", in_goal, f"end ({xy[-1, 0]:.2f}, {xy[-1, 1]:.2f})")]


def _board_row(xy, start_region, goal_region, tol):
    """Every point stays inside the workspace box (lower-left of the start region to upper-right of the goal region)."""
    ok = (xy[:, 0].min() >= start_region[0] - tol and xy[:, 0].max() <= goal_region[2] + tol and
          xy[:, 1].min() >= start_region[1] - tol and xy[:, 1].max() <= goal_region[3] + tol)
    return ("Stays on the board", bool(ok), "")


def _obstacle_rows(xy, obstacles, margin, tol):
    """(a) every state keeps the safety margin (this is what the solvers enforce: PASS/FAIL), (b) how far the straight
    segment between consecutive states enters a TRUE obstacle (PASS if never, otherwise an INFO line with the depth)."""
    worst = -np.inf
    for (x1, y1, x2, y2) in obstacles:
        # depth > 0 means the point is inside the inflated rectangle
        depth = np.minimum.reduce([xy[:, 0] - (x1 - margin), (x2 + margin) - xy[:, 0],
                                   xy[:, 1] - (y1 - margin), (y2 + margin) - xy[:, 1]])
        worst = max(worst, depth.max())
    # Deepest penetration of a straight segment into a TRUE obstacle (0 = none). The solvers only constrain the STATES,
    # so with long steps a segment can clip an obstacle corner although every state keeps the margin.
    clip = 0.0
    for t in range(len(xy) - 1):
        for f in np.linspace(0.0, 1.0, 101):
            px = xy[t, 0] + f * (xy[t + 1, 0] - xy[t, 0])
            py = xy[t, 1] + f * (xy[t + 1, 1] - xy[t, 1])
            for (x1, y1, x2, y2) in obstacles:
                clip = max(clip, min(px - x1, x2 - px, py - y1, y2 - py))
    rows = [("Keeps the safety margin from every obstacle (all states)", worst <= tol,
             f"deepest intrusion into an inflated obstacle {max(worst, 0):.2e}")]
    if clip <= tol:
        rows.append(("Straight segments between states never touch a true obstacle", True, ""))
    else:
        rows.append(("Straight segments between states vs true obstacles (margin is enforced at the states only)", None,
                     f"a segment clips an obstacle corner by {clip:.3f} units"))
    return rows


def _cost_row(cost, reported_cost, detail):
    """Compare the recomputed cost with the solver's objective (or just show it when no objective was optimised)."""
    if reported_cost is not None:
        return ("Cost matches the solver's objective", abs(cost - reported_cost) <= 1e-4 * max(1.0, abs(cost)),
                detail + f" (solver: {reported_cost:.4f})")
    return ("Cost", None, detail)


def _manhattan_length(xy):
    """Sum of |dx| + |dy| over all steps: the path length minimised by the Simple and Unicycle planners."""
    d = np.abs(np.diff(xy, axis=0))
    return float(d.sum())


# ======================================================================================================================
# Simple
# ======================================================================================================================
def check_simple(X, U, dt, start_region, goal_region, obstacles, margin, vmin, vmax, reported_cost=None, tol=1e-6):
    """X: (T+1, 2) positions, U: (T, 2) velocities."""
    X, U = np.asarray(X, float), np.asarray(U, float)
    rows = []
    replay = X[0] + np.vstack([np.zeros((1, 2)), np.cumsum(U * dt, axis=0)])
    err = np.abs(replay - X).max()
    rows.append(("Dynamics replay (x' = x + v dt)", err < tol, f"max position error {err:.2e}"))
    rows += _start_goal_rows(X, start_region, goal_region, tol)
    rows.append(_board_row(X, start_region, goal_region, tol))
    rows.append(("Velocity limits", U.min() >= vmin - tol and U.max() <= vmax + tol,
                 f"range [{U.min():.3f}, {U.max():.3f}], limits [{vmin}, {vmax}]"))
    rows += _obstacle_rows(X, obstacles, margin, tol)
    length = _manhattan_length(X)
    rows.append(_cost_row(length, reported_cost, f"Manhattan path length {length:.4f}"))
    return rows


# ======================================================================================================================
# Unicycle
# ======================================================================================================================
def check_unicycle(X, U, dt, start_region, goal_region, obstacles, margin, vmin, vmax, wmin, wmax,
                   thmin, thmax, dtheta, reported_cost=None, tol=1e-5):
    """X: (T+1, 3) states (x, y, theta), U: (T, 2) controls (v, omega)."""
    X, U = np.asarray(X, float), np.asarray(U, float)
    T = len(U)
    rows = []

    # 1. replay with the planner's model: the step uses cos/sin of the centre of the heading bin theta lies in.
    #    At a bin edge either neighbouring bin may have been chosen, so the best match over the bins containing theta counts.
    K = int(round((thmax - thmin) / dtheta))
    worst = 0.0
    for t in range(T):
        errs = []
        for k in range(K):
            lo = thmin + k * dtheta
            hi = lo + dtheta
            if lo - 1e-7 <= X[t, 2] <= hi + 1e-7:
                mid = lo + dtheta / 2.0
                nxt = np.array([X[t, 0] + U[t, 0] * math.cos(mid) * dt, X[t, 1] + U[t, 0] * math.sin(mid) * dt,
                                X[t, 2] + U[t, 1] * dt])
                errs.append(np.abs(nxt - X[t + 1]).max())
        worst = max(worst, min(errs) if errs else np.inf)
    rows.append((f"Dynamics replay (planner model, {K} heading bins)", worst < 1e-4, f"max one-step state error {worst:.2e}"))

    rows += _start_goal_rows(X[:, :2], start_region, goal_region, tol)
    rows.append(_board_row(X[:, :2], start_region, goal_region, tol))
    rows.append(("Speed limit v", U[:, 0].min() >= vmin - tol and U[:, 0].max() <= vmax + tol,
                 f"range [{U[:, 0].min():.3f}, {U[:, 0].max():.3f}], limits [{vmin:.3f}, {vmax:.3f}]"))
    rows.append(("Turn-rate limit omega", U[:, 1].min() >= wmin - tol and U[:, 1].max() <= wmax + tol,
                 f"range [{U[:, 1].min():.3f}, {U[:, 1].max():.3f}], limits [{wmin:.3f}, {wmax:.3f}]"))
    rows.append(("Heading limits", X[:, 2].min() >= thmin - tol and X[:, 2].max() <= thmax + tol,
                 f"range [{X[:, 2].min():.3f}, {X[:, 2].max():.3f}], limits [{thmin:.3f}, {thmax:.3f}]"))
    rows += _obstacle_rows(X[:, :2], obstacles, margin, tol)
    length = _manhattan_length(X[:, :2])
    rows.append(_cost_row(length, reported_cost, f"Manhattan path length {length:.4f}"))

    # INFO: the planner's bin approximation versus the TRUE unicycle, one step from each planned state. This is the gap
    # the neural-network training does not inherit (it always uses the true cos/sin).
    one_step = np.zeros(3)
    for t in range(T):
        true_next = np.array([X[t, 0] + U[t, 0] * math.cos(X[t, 2]) * dt, X[t, 1] + U[t, 0] * math.sin(X[t, 2]) * dt,
                              X[t, 2] + U[t, 1] * dt])
        one_step = np.maximum(one_step, np.abs(true_next - X[t + 1]))
    rows.append(("Plan vs TRUE unicycle, one step from each planned state (x, y, theta)", None,
                 "max error " + ", ".join(f"{e:.4f}" for e in one_step)))
    return rows


# ======================================================================================================================
# Docking
# ======================================================================================================================
def docking_step(s, a, dt, n):
    """One forward-Euler step of the Clohessy-Wiltshire model. s = (x, y, vx, vy), a = (ax, ay)."""
    x, y, vx, vy = s
    return np.array([x + vx * dt,
                     y + vy * dt,
                     vx + (3 * n * n * x + 2 * n * vy + a[0]) * dt,
                     vy + (-2 * n * vx + a[1]) * dt])


def docking_cost(X, U, dt, goal_region, w_dist):
    """Fuel (delta-v) + w_dist * L1 distance of every state to the goal-region centre."""
    gx, gy = (goal_region[0] + goal_region[2]) / 2.0, (goal_region[1] + goal_region[3]) / 2.0
    fuel = dt * np.abs(U).sum()
    dist = (np.abs(X[:, 0] - gx) + np.abs(X[:, 1] - gy)).sum()
    return fuel + w_dist * dist, fuel, dist


def check_docking(X, U, dt, n, start_region, goal_region, obstacles, margin, amax, vmax, vdock, v0,
                  w_dist, reported_cost=None, hold=1, tol=1e-5):
    """X: (T+1, 4) states, U: (T, 2) controls, hold: number of final states that must satisfy the docking condition."""
    X, U = np.asarray(X, float), np.asarray(U, float)
    T = len(U)
    rows = []

    # 1. dynamics: replay the controls from the first state and compare with the states the solver returned.
    Xr = [X[0]]
    for t in range(T):
        Xr.append(docking_step(Xr[-1], U[t], dt, n))
    err = np.abs(np.array(Xr) - X).max()
    rows.append(("Dynamics replay (Euler + Coriolis coupling)", err < tol, f"max state error {err:.2e}"))

    # 2. start, initial velocity, soft docking in the last `hold` states.
    rows += _start_goal_rows(X[:, :2], start_region, goal_region, tol, hold)
    rows.append(("Initial velocity as configured", abs(X[0, 2] - v0[0]) < tol and abs(X[0, 3] - v0[1]) < tol,
                 f"v0 ({X[0, 2]:.3f}, {X[0, 3]:.3f})"))
    rows.append((f"Soft docking: speed within limit in the last {hold} state(s)", bool(np.all(np.abs(X[-hold:, 2:]) <= vdock + tol)),
                 f"final |vx|={abs(X[-1, 2]):.4f}, |vy|={abs(X[-1, 3]):.4f}, limit {vdock}"))

    # 3. bounds and obstacles.
    rows.append(_board_row(X[:, :2], start_region, goal_region, tol))
    rows.append(("Speed limit |vx|,|vy| <= VMAX", np.abs(X[:, 2:]).max() <= vmax + tol,
                 f"max {np.abs(X[:, 2:]).max():.4f}, limit {vmax}"))
    rows.append(("Thrust limit |ax|,|ay| <= AMAX", np.abs(U).max() <= amax + tol,
                 f"max {np.abs(U).max():.4f}, limit {amax}"))
    rows += _obstacle_rows(X[:, :2], obstacles, margin, tol)

    # 4. cost.
    cost, fuel, dist = docking_cost(X, U, dt, goal_region, w_dist)
    rows.append(_cost_row(cost, reported_cost, f"fuel (delta-v) {fuel:.4f} m/s + {w_dist} * distance {dist:.1f} = {cost:.4f}"))
    return rows


# ======================================================================================================================
# Cart-pole
# ======================================================================================================================
def pole_true_step(s, F, dt, M, m, l, g):
    """One forward-Euler step of the TRUE nonlinear cart-pole. s = (x, v, theta, omega), theta from upright."""
    x, v, th, w = s
    sn, cs = math.sin(th), math.cos(th)
    d = M + m * sn * sn
    acc = (F + m * sn * (l * w * w - g * cs)) / d
    alpha = (-F * cs - m * l * w * w * sn * cs + (M + m) * g * sn) / (l * d)
    return np.array([x + dt * v, v + dt * acc, th + dt * w, w + dt * alpha])


def pole_bin_centres(thmax, bins):
    """Centres of `bins` equal bins covering [-thmax, thmax]."""
    width = 2.0 * thmax / bins
    return [-thmax + width * (k + 0.5) for k in range(bins)], width


def pole_planner_step(s, F, dt, M, m, l, g, thmax, bins, k):
    """One forward-Euler step of the PLANNER's model: the true model linearised around the centre of angle bin k
    (denominator frozen at its bin-centre value, omega^2 terms dropped). With a single bin this is the small-angle model
        x'' = (F - m g th) / M,        th'' = ((M + m) g th - F) / (M l)."""
    centres, _ = pole_bin_centres(thmax, bins)
    tk = centres[k]
    c, sn = math.cos(tk), math.sin(tk)
    d = M + m * sn * sn
    x, v, th, w = s
    sin_lin = sn + c * (th - tk)                                  # sin(th) around the bin centre
    sin2_lin = math.sin(2 * tk) + 2 * math.cos(2 * tk) * (th - tk)  # sin(2 th) around the bin centre
    acc = (F - 0.5 * m * g * sin2_lin) / d
    alpha = (-F * c + (M + m) * g * sin_lin) / (l * d)
    return np.array([x + dt * v, v + dt * acc, th + dt * w, w + dt * alpha])


def pole_cost(X, U, track_length, fmax, thmax, goal_x, w_effort, w_dist, w_tilt):
    """L1 cost: three dimensionless terms (control effort, distance to the goal centre, pole tilt)."""
    effort = np.abs(U).sum() / fmax
    dist = np.abs(X[:, 0] - goal_x).sum() / track_length
    tilt = np.abs(X[:, 2]).sum() / thmax
    return w_effort * effort + w_dist * dist + w_tilt * tilt, effort, dist, tilt


def check_cartpole(X, U, p, reported_cost=None, tol=1e-5):
    """X: (T+1, 4) states (x, v, theta, omega), U: (T,) forces, p: dict of problem constants with the keys
    dt, M, m, l, g, fmax, vmax, wmax, thmax, bins, x_lo, x_hi, start_x (lo, hi), goal_x (lo, hi), v0, th0, w0,
    term_v, term_th, term_w, hold, w_effort, w_dist, w_tilt."""
    X, U = np.asarray(X, float), np.asarray(U, float).ravel()
    T = len(U)
    rows = []
    dt, M, m, l, g = p["dt"], p["M"], p["m"], p["l"], p["g"]

    # 1. replay with the planner's (binned linear) model. At a bin edge either neighbouring bin may have been chosen,
    #    so the best match over all bins that contain theta (up to a small tolerance) is used.
    centres, width = pole_bin_centres(p["thmax"], p["bins"])
    worst = 0.0
    for t in range(T):
        errs = []
        for k in range(p["bins"]):
            lo, hi = -p["thmax"] + k * width, -p["thmax"] + (k + 1) * width
            if lo - 1e-7 <= X[t, 2] <= hi + 1e-7:
                nxt = pole_planner_step(X[t], U[t], dt, M, m, l, g, p["thmax"], p["bins"], k)
                errs.append(np.abs(nxt - X[t + 1]).max())
        worst = max(worst, min(errs) if errs else np.inf)
    rows.append((f"Dynamics replay (planner model, {p['bins']} angle bin(s))", worst < 1e-4,
                 f"max one-step state error {worst:.2e}"))

    # 2. initial and terminal conditions.
    sx = p["start_x"]
    ok0 = (sx[0] - tol <= X[0, 0] <= sx[1] + tol and abs(X[0, 1] - p["v0"]) < tol and
           abs(X[0, 2] - p["th0"]) < tol and abs(X[0, 3] - p["w0"]) < tol)
    rows.append(("Initial state as configured (x in start range)", ok0,
                 f"x0={X[0, 0]:.2f}, v0={X[0, 1]:.3f}, theta0={X[0, 2]:.3f}, omega0={X[0, 3]:.3f}"))
    gx = p["goal_x"]
    tail = X[-p["hold"]:]
    okT = bool(np.all((tail[:, 0] >= gx[0] - tol) & (tail[:, 0] <= gx[1] + tol) & (np.abs(tail[:, 1]) <= p["term_v"] + tol) &
                      (np.abs(tail[:, 2]) <= p["term_th"] + tol) & (np.abs(tail[:, 3]) <= p["term_w"] + tol)))
    rows.append((f"Terminal (last {p['hold']} states): in goal range, at rest, upright", okT,
                 f"final x={X[-1, 0]:.2f}, v={X[-1, 1]:.4f}, theta={X[-1, 2]:.4f}, omega={X[-1, 3]:.4f}"))

    # 3. bounds at every step.
    rows.append(("Track limits", X[:, 0].min() >= p["x_lo"] - tol and X[:, 0].max() <= p["x_hi"] + tol,
                 f"x in [{X[:, 0].min():.2f}, {X[:, 0].max():.2f}]"))
    rows.append(("Cart speed limit", np.abs(X[:, 1]).max() <= p["vmax"] + tol, f"max {np.abs(X[:, 1]).max():.3f}"))
    rows.append(("Pole must not fall: |theta| <= THMAX", np.abs(X[:, 2]).max() <= p["thmax"] + tol,
                 f"max {np.abs(X[:, 2]).max():.4f} rad, limit {p['thmax']}"))
    rows.append(("Pole rate limit", np.abs(X[:, 3]).max() <= p["wmax"] + tol, f"max {np.abs(X[:, 3]).max():.3f}"))
    rows.append(("Force limit", np.abs(U).max() <= p["fmax"] * (1 + 1e-7) + tol,
                 f"max {np.abs(U).max():.1f} N, limit {p['fmax']:.0f}"))

    # 4. cost.
    goal_centre = 0.5 * (gx[0] + gx[1])
    cost, effort, dist, tilt = pole_cost(X, U, p["x_hi"] - p["x_lo"], p["fmax"], p["thmax"], goal_centre,
                                         p["w_effort"], p["w_dist"], p["w_tilt"])
    rows.append(_cost_row(cost, reported_cost,
                          f"effort {effort:.3f} + distance {dist:.3f} + tilt {tilt:.3f} (weighted) = {cost:.4f}"))

    # 5. INFO: how well does the planner's approximation match the TRUE nonlinear cart-pole?
    #    (a) one step at a time from every planned state (what the PIBC loss sees), (b) the whole plan replayed open loop.
    one_step = np.zeros(4)
    for t in range(T):
        one_step = np.maximum(one_step, np.abs(pole_true_step(X[t], U[t], dt, M, m, l, g) - X[t + 1]))
    rows.append(("Plan vs TRUE nonlinear plant, one step from each planned state (x, v, theta, omega)", None,
                 "max error " + ", ".join(f"{e:.4f}" for e in one_step)))
    s = X[0].copy()
    peak = abs(s[2])
    for t in range(T):
        s = pole_true_step(s, U[t], dt, M, m, l, g)
        peak = max(peak, abs(s[2]))
        if peak > 10:
            break
    rows.append(("Open-loop replay of the forces on the TRUE plant (expected to diverge: the upright is unstable)", None,
                 f"final x={s[0]:.1f}, theta={s[2]:+.2f} rad, peak |theta|={peak:.2f} rad"))
    return rows
