"""Single-instance planner for the INVERTED PENDULUM ON A CART, task 'balance while transporting'.

True model:   x'  = x + v dt,   th' = th + omega dt                                  (forward Euler, theta from upright)
              v'  = v + dt (F + m sin(th) (l w^2 - g cos(th))) / (M + m sin^2(th))
              w'  = w + dt (-F cos(th) - m l w^2 sin(th) cos(th) + (M + m) g sin(th)) / (l (M + m sin^2(th)))
Planner:      sin, cos and the products with F and omega cannot be used in a linear program, so the model is
              LINEARISED around the centre th_k of the angle bin th lies in (denominator frozen, omega^2 terms dropped):
                  v' = v + dt (F - (m g / 2) sin2lin_k(th)) / D_k
                  w' = w + dt (-F cos(th_k) + (M + m) g sinlin_k(th)) / (l D_k)
              with D_k = M + m sin^2(th_k), sinlin_k(th) = sin(th_k) + cos(th_k)(th - th_k) and sin2lin_k likewise.
              POLE_THETA_BINS = 1 (default): one bin around upright = the small-angle model, a pure LP (no binaries).
              POLE_THETA_BINS > 1: one binary per bin and step selects the bin (MILP); F * cos(th_k) uses the same
              'u[t,k] = F if bin k is selected' trick as the unicycle. Either way the model is only an APPROXIMATION of the
              true dynamics (the neural-network training uses the true model); checks.py reports how large the gap is.
Pre-stabilisation: the upright is unstable (the pole grows by about exp(0.73 t) per second), which makes the plain LP
              numerically ill-conditioned over 96 steps. The force is therefore written F = v_c - K s, where K is an LQR
              gain and the solver optimises the new variable v_c. This is only a change of variables (the same set of
              trajectories and the same optimum), the stored force is F itself.
Problem:      start with the cart in the start range, pole tilted by POLE_TH0, end in the goal range at rest with the
              pole upright (held for the last POLE_HOLD states), keep |theta| <= THMAX at all times, respect the track, speed and force limits, minimise an
              L1 cost (control effort + distance to goal + pole tilt) if OPTIMIZE.
Solver:       PuLP with HiGHS (preferred) and CBC as fallback (see common.py).

Run:          python milp_cartpole.py      (shows a matplotlib figure, saves a PNG and a GIF to Outputs/, prints an
              independent constraint check and a timing summary)
Related:      Generators/cartpole.py is the same formulation wrapped in a function for many start states.
"""
import math
import time
import pulp
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# Problem constants come from the local config.py.
from config import (
    OPTIMIZE, START_REGION, GOAL_REGION, SOLVER_TIME_LIMIT, GRAVITY as G,
    POLE_M_CART as M, POLE_M_POLE as m, POLE_LENGTH as L, POLE_FMAX as FMAX,
    POLE_DT as DT, POLE_T as T, POLE_VMAX as VMAX, POLE_WMAX as WMAX, POLE_THMAX as THMAX,
    POLE_THETA_BINS as K, POLE_V0 as V0, POLE_TH0 as TH0, POLE_W0 as W0,
    POLE_TERM_V as TERM_V, POLE_TERM_TH as TERM_TH, POLE_TERM_W as TERM_W, POLE_HOLD as HOLD,
    POLE_W_EFFORT as W_EFFORT, POLE_W_DIST as W_DIST, POLE_W_TILT as W_TILT
)
from common import solve_problem, add_abs, dlqr, finish_figure, save_gif, print_timing
from checks import check_cartpole, print_report, pole_bin_centres

# Wall-clock start, used for the timing summary at the bottom of the script.
start_time = time.time()

# The track runs from the left edge of the start region to the right edge of the goal region; only the x-ranges of the
# 2D regions matter for the cart.
XLO, XHI = START_REGION[0], GOAL_REGION[2]
START_X = (START_REGION[0], START_REGION[2])
GOAL_X = (GOAL_REGION[0], GOAL_REGION[2])
GX = (GOAL_X[0] + GOAL_X[1]) / 2.0   # the distance term of the objective pulls the cart to the goal centre

# Angle bins: centres, edges and the numbers evaluated once per bin (cos/sin/denominator), like the unicycle's tables.
centres, width = pole_bin_centres(THMAX, K)
edges = [(-THMAX + k * width, -THMAX + (k + 1) * width) for k in range(K)]
cos1 = [math.cos(c) for c in centres]
sin1 = [math.sin(c) for c in centres]
sin2 = [math.sin(2 * c) for c in centres]
cos2 = [math.cos(2 * c) for c in centres]
denom = [M + m * s * s for s in sin1]

# ---- Pre-stabilising LQR gain (computed on the small-angle Euler model, Bryson's rule for the weights) ----
A_lin = np.array([[0, 1, 0, 0], [0, 0, -m * G / M, 0], [0, 0, 0, 1], [0, 0, (M + m) * G / (M * L), 0]], dtype=float)
B_lin = np.array([[0], [1 / M], [0], [-1 / (M * L)]], dtype=float)
Ad, Bd = np.eye(4) + DT * A_lin, DT * B_lin
Q_lqr = np.diag([1 / ((XHI - XLO) / 2) ** 2, 1 / VMAX ** 2, 1 / THMAX ** 2, 1 / WMAX ** 2])
R_lqr = np.array([[1 / FMAX ** 2]])
Kgain = dlqr(Ad, Bd, Q_lqr, R_lqr).ravel()
rho = max(abs(np.linalg.eigvals(Ad - Bd @ Kgain.reshape(1, 4))))
print(f"Open-loop unstable pole: {math.sqrt((M + m) * G / (M * L)):.3f} 1/s, "
      f"pre-stabilised closed-loop spectral radius: {rho:.4f}")

# ---- Decision variables ----
prob = pulp.LpProblem("MILP_CartPole_Planner", pulp.LpMinimize)

# State (t = 0..T): cart position x, cart speed v, pole angle th (from upright), pole rate w.
x = {t: pulp.LpVariable(f"x_{t}", lowBound=XLO, upBound=XHI) for t in range(T+1)}
v = {t: pulp.LpVariable(f"v_{t}", lowBound=-VMAX, upBound=VMAX) for t in range(T+1)}
th = {t: pulp.LpVariable(f"th_{t}", lowBound=-THMAX, upBound=THMAX) for t in range(T+1)}
w = {t: pulp.LpVariable(f"w_{t}", lowBound=-WMAX, upBound=WMAX) for t in range(T+1)}
# vc_t: the free 'virtual' control (t = 0..T-1). The real force is F_t = vc_t - Kgain . state_t (a linear expression).
vc = {t: pulp.LpVariable(f"vc_{t}") for t in range(T)}
F = {t: vc[t] - (Kgain[0] * x[t] + Kgain[1] * v[t] + Kgain[2] * th[t] + Kgain[3] * w[t]) for t in range(T)}

# Helper variables for the L1 objective: aF >= |F|, adx >= |x - GX|, ath >= |th|.
aF = {t: pulp.LpVariable(f"aF_{t}", lowBound=0.0) for t in range(T)}
adx = {t: pulp.LpVariable(f"adx_{t}", lowBound=0.0) for t in range(T+1)}
ath = {t: pulp.LpVariable(f"ath_{t}", lowBound=0.0) for t in range(T+1)}

# Angle-bin variables (only when K > 1): s[t,k] = 1 if th_t lies in bin k;
# z[t,k] = th_t if bin k is selected else 0; u[t,k] = F_t if bin k is selected else 0.
if K > 1:
    s = {(t, k): pulp.LpVariable(f"s_{t}_{k}", cat="Binary") for t in range(T) for k in range(K)}
    z = {(t, k): pulp.LpVariable(f"z_{t}_{k}", lowBound=-THMAX, upBound=THMAX) for t in range(T) for k in range(K)}
    u = {(t, k): pulp.LpVariable(f"u_{t}_{k}", lowBound=-FMAX, upBound=FMAX) for t in range(T) for k in range(K)}

# ---- Boundary conditions ----
# Initial state: the cart starts anywhere in the start range (the solver picks the best x), the rest is fixed.
prob += x[0] >= START_X[0]
prob += x[0] <= START_X[1]
prob += v[0] == V0
prob += th[0] == TH0
prob += w[0] == W0
# Terminal condition, held for the last HOLD states: cart in the goal range, (almost) at rest and upright.
for t in range(T - HOLD + 1, T+1):
    prob += x[t] >= GOAL_X[0]
    prob += x[t] <= GOAL_X[1]
    prob += v[t] >= -TERM_V
    prob += v[t] <= TERM_V
    prob += th[t] >= -TERM_TH
    prob += th[t] <= TERM_TH
    prob += w[t] >= -TERM_W
    prob += w[t] <= TERM_W

# ---- Per-step constraints ----
for t in range(T+1):
    # Distance to the goal centre and absolute tilt (only used by the objective).
    add_abs(prob, adx[t], x[t] - GX)
    add_abs(prob, ath[t], th[t])

    # Controls exist for t = 0..T-1 only.
    if t < T:
        # Force limit and its absolute value for the objective.
        prob += F[t] <= FMAX
        prob += F[t] >= -FMAX
        add_abs(prob, aF[t], F[t])

        if K == 1:
            # One bin: the bin 'selector' is the constant 1 and the bin products are the variables themselves,
            # so the same formulas below produce plain linear expressions (no binary variable).
            s_t, z_t, u_t = {0: 1}, {0: th[t]}, {0: F[t]}
        else:
            # Exactly one bin is active; th_t is split into the bin-wise copies z (only the active one is non-zero)
            # and F_t into u (same idea as u[t,k] in milp_unicycle.py).
            prob += pulp.lpSum([s[(t, k)] for k in range(K)]) == 1
            for k in range(K):
                prob += z[(t, k)] >= edges[k][0] * s[(t, k)]
                prob += z[(t, k)] <= edges[k][1] * s[(t, k)]
                prob += u[(t, k)] >= -FMAX * s[(t, k)]
                prob += u[(t, k)] <= FMAX * s[(t, k)]
            prob += pulp.lpSum([z[(t, k)] for k in range(K)]) == th[t]
            prob += pulp.lpSum([u[(t, k)] for k in range(K)]) == F[t]
            s_t = {k: s[(t, k)] for k in range(K)}
            z_t = {k: z[(t, k)] for k in range(K)}
            u_t = {k: u[(t, k)] for k in range(K)}

        # Linearised accelerations (see the module docstring). For the active bin k, (z - centre * s) is th - centre.
        acc = pulp.lpSum([(u_t[k] - 0.5 * m * G * (sin2[k] * s_t[k] + 2 * cos2[k] * (z_t[k] - centres[k] * s_t[k]))) / denom[k]
                          for k in range(K)])
        alpha = pulp.lpSum([(-cos1[k] * u_t[k] + (M + m) * G * (sin1[k] * s_t[k] + cos1[k] * (z_t[k] - centres[k] * s_t[k])))
                            / (L * denom[k]) for k in range(K)])

        # Forward-Euler update.
        prob += x[t+1] == x[t] + DT * v[t]
        prob += v[t+1] == v[t] + DT * acc
        prob += th[t+1] == th[t] + DT * w[t]
        prob += w[t+1] == w[t] + DT * alpha

# ---- Objective ----
# Three dimensionless L1 terms: control effort (|F| relative to the force limit), distance to the goal centre (relative to
# the track length) and pole tilt (relative to the tilt limit), or (OPTIMIZE False) any feasible trajectory.
if OPTIMIZE:
    prob += (W_EFFORT * pulp.lpSum([aF[t] for t in range(T)]) / FMAX
             + W_DIST * pulp.lpSum([adx[t] for t in range(T+1)]) / (XHI - XLO)
             + W_TILT * pulp.lpSum([ath[t] for t in range(T+1)]) / THMAX)
else:
    prob += 0

# ---- Solve ----
solve_start = time.time()
used_solver, status = solve_problem(prob, SOLVER_TIME_LIMIT)
solve_end = time.time()

# ---- Report ----
print("Solver used:", used_solver)
print("Solver status:", status, f"({'LP, no binary variables' if K == 1 else f'MILP, {K} angle bins'})")

if status in ("Optimal", "Feasible (time limit)") and pulp.value(x[0]) is not None:
    X = np.array([[pulp.value(x[t]), pulp.value(v[t]), pulp.value(th[t]), pulp.value(w[t])] for t in range(T+1)])
    # Recompute the force from the solved values (F = vc - K s), the stored control is the real force.
    U = np.array([pulp.value(vc[t]) - Kgain @ X[t] for t in range(T)])
    objective = pulp.value(prob.objective)
    arrived = [t for t in range(T+1) if GOAL_X[0] <= X[t, 0] <= GOAL_X[1]]
    print(f"Trajectory found, objective = {objective:.6f}")
    print(f"Total steps (T) = {T}, total time = {T*DT} s, pole length = {L} m, g = {G} m/s^2")
    print(f"Start x = {X[0,0]:.2f} m with tilt {TH0:+.3f} rad; first inside the goal range at step {arrived[0]} "
          f"(t = {arrived[0]*DT:.2f} s)" if arrived else "Never reaches the goal range")

    # Independent check of the returned trajectory (replays the model, re-checks every constraint, compares with the
    # true nonlinear cart-pole).
    params = dict(dt=DT, M=M, m=m, l=L, g=G, fmax=FMAX, vmax=VMAX, wmax=WMAX, thmax=THMAX, bins=K,
                  x_lo=XLO, x_hi=XHI, start_x=START_X, goal_x=GOAL_X, v0=V0, th0=TH0, w0=W0,
                  term_v=TERM_V, term_th=TERM_TH, term_w=TERM_W, hold=HOLD, w_effort=W_EFFORT, w_dist=W_DIST, w_tilt=W_TILT)
    print_report(check_cartpole(X, U, params, reported_cost=objective if OPTIMIZE else None),
                 "Cart-pole: independent check")

    # ---- Drawing helpers: cart (rectangle), pole (line) and tip mass (circle) ----
    CART_W, CART_H = 5.0, 2.5

    def draw_cart(axis, xc, theta, color="black", alpha=1.0, lw=1.5):
        axis.add_patch(plt.Rectangle((xc - CART_W / 2, 0), CART_W, CART_H, fill=False, edgecolor=color, alpha=alpha, lw=lw))
        base = (xc, CART_H)
        tip = (xc + L * math.sin(theta), CART_H + L * math.cos(theta))
        axis.plot([base[0], tip[0]], [base[1], tip[1]], color=color, alpha=alpha, lw=lw)
        axis.plot(tip[0], tip[1], 'o', color=color, alpha=alpha, markersize=5)

    def draw_track(axis):
        axis.axhline(0, color='gray', lw=2)
        axis.axvspan(START_X[0], START_X[1], color='green', alpha=0.2)
        axis.axvspan(GOAL_X[0], GOAL_X[1], color='blue', alpha=0.2)
        axis.set_xlim(XLO - 5, XHI + 5)
        axis.set_ylim(-3, CART_H + L + 3)
        axis.set_aspect('equal')
        axis.set_xlabel("track position x [m]")

    # ---- Figure: snapshots of the motion (top) and the time histories (bottom) ----
    times = np.arange(T+1) * DT
    fig = plt.figure(figsize=(13, 7))
    grid = GridSpec(2, 3, height_ratios=[1.1, 1], figure=fig)
    ax_snap = fig.add_subplot(grid[0, :])
    draw_track(ax_snap)
    snapshots = np.unique(np.linspace(0, T, 13).astype(int))
    colours = plt.cm.viridis(np.linspace(0, 1, len(snapshots)))
    for colour, k in zip(colours, snapshots):
        draw_cart(ax_snap, X[k, 0], X[k, 2], color=colour)
    ax_snap.set_title(f"{'LP' if K == 1 else 'MILP'} cart-pole 'balance while transporting' "
                      f"(solver={used_solver}, dt={DT}, T={T}, bins={K}); snapshots from dark (t=0) to yellow (t={T*DT:.0f} s)")

    ax_th = fig.add_subplot(grid[1, 0])
    ax_th.plot(times, X[:, 2], label="theta [rad]")
    ax_th.plot(times, X[:, 3], label="omega [rad/s]")
    ax_th.axhline(THMAX, color='gray', linestyle='--', linewidth=0.8)
    ax_th.axhline(-THMAX, color='gray', linestyle='--', linewidth=0.8)
    ax_th.set_xlabel("time [s]")
    ax_th.set_title("pole angle and rate (dashed: tilt limit)")
    ax_th.legend(loc="upper right")
    ax_th.grid(alpha=0.3)

    ax_x = fig.add_subplot(grid[1, 1])
    ax_x.plot(times, X[:, 0], color='tab:blue')
    ax_x.axhspan(GOAL_X[0], GOAL_X[1], color='blue', alpha=0.15)
    ax_x.set_xlabel("time [s]")
    ax_x.set_ylabel("x [m]", color='tab:blue')
    ax_v = ax_x.twinx()
    ax_v.plot(times, X[:, 1], color='tab:orange')
    ax_v.set_ylabel("v [m/s]", color='tab:orange')
    ax_x.set_title("cart position (blue band: goal) and speed")
    ax_x.grid(alpha=0.3)

    ax_f = fig.add_subplot(grid[1, 2])
    ax_f.step(times[:-1], U / 1000.0, where='post')
    ax_f.axhline(FMAX / 1000.0, color='gray', linestyle='--', linewidth=0.8)
    ax_f.axhline(-FMAX / 1000.0, color='gray', linestyle='--', linewidth=0.8)
    ax_f.set_xlabel("time [s]")
    ax_f.set_ylabel("force [kN]")
    ax_f.set_title("force on the cart (dashed: limit)")
    ax_f.grid(alpha=0.3)
    fig.tight_layout()

    # ---- GIF: the cart carries the pole along the track ----
    gif_fig, gif_ax = plt.subplots(figsize=(10, 3.4))

    def update(frame):
        gif_ax.clear()
        draw_track(gif_ax)
        draw_cart(gif_ax, X[frame, 0], X[frame, 2], lw=2.5)
        force_text = f"F = {U[frame]/1000:+.1f} kN" if frame < T else "F = -"
        gif_ax.set_title(f"Cart-pole  t = {frame*DT:.2f} s   theta = {math.degrees(X[frame, 2]):+.1f} deg   {force_text}")
        gif_ax.set_ylabel("height [m]")

    save_gif(gif_fig, update, T+1, "cartpole_milp.gif")
    plt.close(gif_fig)

    finish_figure(fig, "cartpole_milp.png")
else:
    print("No valid trajectory found (solver status:", status, ")")

# ---- Timing summary (build / solve / total) ----
print_timing(start_time, solve_start, solve_end)
