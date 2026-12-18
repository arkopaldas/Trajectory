"""Helpers shared by ALL planners in this folder (dependency file, not meant to be run).

Solving and modelling
    solve_problem          run a PuLP problem with the best available solver and report an honest status
    add_obstacle_avoidance big-M 'left / right / below / above' constraints for one state and every obstacle
    add_abs                L1 helper: forces aux >= |expr| (used by every objective)
    dlqr                   discrete-time LQR gain (pre-stabilises the unstable cart-pole)
Plotting and output
    draw_environment       obstacles (with margin), start region, goal region on a board axis
    plot_board_path        the standard 'path on the board' figure (Simple, Unicycle)
    animate_board          the standard GIF of a point moving on the board, optional heading / thrust arrows
    finish_figure          save and/or show a figure according to the output settings in config.py
    save_gif               render a matplotlib animation to a GIF file in OUTPUT_DIR
    print_timing           the 'Timing Summary' block used by every planner
"""
import os
import time
import math
import numpy as np
import pulp
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from config import SHOW_PLOT, SAVE_OUTPUTS, OUTPUT_DIR, MAKE_GIF, GIF_FPS


# ======================================================================================================================
# Solving and modelling
# ======================================================================================================================
def solve_problem(prob, time_limit=None):
    """Solve a PuLP problem. Returns (solver_name, status).

    Solver order: HiGHS through its Python interface (needs the 'highspy' package), then the HiGHS command-line
    program, then the CBC solver that ships with PuLP (fallback, much slower on the larger MILPs).
    status is one of 'Optimal', 'Feasible (time limit)', 'Infeasible', 'Unbounded' or 'Not Solved'.

    PuLP reports 'Optimal' even when a solver stopped on its time limit with a feasible but unproven solution, so a
    run that used (almost) the whole time limit is relabelled 'Feasible (time limit)'. Such a trajectory satisfies every
    constraint but may not be the cheapest one.
    """
    candidates = [
        ("HiGHS", lambda: pulp.HiGHS(msg=False, timeLimit=time_limit)),
        ("HiGHS_CMD", lambda: pulp.HiGHS_CMD(msg=False, timeLimit=time_limit)),
        ("CBC (fallback)", lambda: pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit)),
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
            status = "Feasible (time limit)"
        return name, status
    raise RuntimeError(f"No MILP solver could be run (last error: {last_error}). Install 'highspy' or CBC.")


def add_obstacle_avoidance(prob, t, x_t, y_t, obstacles, margin, big_mx, big_my):
    """Keep the point (x_t, y_t) at the step t outside every obstacle inflated by `margin` (big-M constraints).

    For each obstacle four binaries b1..b4 are created and exactly one of them must be 0 (their sum is 3). A binary
    equal to 0 switches ON the constraint it belongs to, a binary equal to 1 relaxes it by the big-M. So the point must
    be (b1) left of, (b2) right of, (b3) below or (b4) above the obstacle, in each case by at least `margin`.
    big_mx / big_my only have to exceed the coordinate range of the workspace.
    """
    for (x1, y1, x2, y2) in obstacles:
        b1 = pulp.LpVariable(f"obs_{t}_{x1}_{y1}_{x2}_{y2}_b1", cat="Binary")
        b2 = pulp.LpVariable(f"obs_{t}_{x1}_{y1}_{x2}_{y2}_b2", cat="Binary")
        b3 = pulp.LpVariable(f"obs_{t}_{x1}_{y1}_{x2}_{y2}_b3", cat="Binary")
        b4 = pulp.LpVariable(f"obs_{t}_{x1}_{y1}_{x2}_{y2}_b4", cat="Binary")
        # Exactly one of the four 'sides' is enforced.
        prob += b1 + b2 + b3 + b4 == 3
        prob += x_t <= (x1 - margin) + big_mx * (b1)
        prob += x_t >= (x2 + margin) - big_mx * (b2)
        prob += y_t <= (y1 - margin) + big_my * (b3)
        prob += y_t >= (y2 + margin) - big_my * (b4)


def add_abs(prob, aux, expr):
    """L1 helper: aux >= expr and aux >= -expr. Minimising aux then drives it to |expr| (aux needs lowBound 0)."""
    prob += aux >= expr
    prob += aux >= -expr


def dlqr(A, B, Q, R):
    """Discrete-time LQR gain K (u = -K s) for s' = A s + B u, i.e. the minimiser of sum(s'Qs + u'Ru).

    Uses scipy's Riccati solver when scipy is installed and a plain Riccati iteration otherwise.
    """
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
# Plotting and output
# ======================================================================================================================
def draw_environment(ax, start_region, goal_region, obstacles, margin):
    """Draw the board: obstacles (hatched = inflated by margin, solid = the obstacle itself), start region (green),
    goal region (blue). The axis limits run from the origin to the upper-right corner of the goal region."""
    for (x1, y1, x2, y2) in obstacles:
        ax.add_patch(plt.Rectangle((x1 - margin, y1 - margin), (x2 - x1) + 2 * margin, (y2 - y1) + 2 * margin,
                                   color='red', alpha=0.3, hatch="///"))
        ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, color='red', alpha=0.5))
    sx1, sy1, sx2, sy2 = start_region
    gx1, gy1, gx2, gy2 = goal_region
    ax.add_patch(plt.Rectangle((sx1, sy1), sx2 - sx1, sy2 - sy1, color='green', alpha=0.5))
    ax.add_patch(plt.Rectangle((gx1, gy1), gx2 - gx1, gy2 - gy1, color='blue', alpha=0.5))
    ax.set_xlim(0, goal_region[2])
    ax.set_ylim(0, goal_region[3])
    ax.set_aspect('equal')


def _heading_arrow(ax, x, y, theta, length=5.0):
    """Small arrow showing the heading theta of a unicycle at (x, y)."""
    ax.annotate("", xy=(x + length * math.cos(theta), y + length * math.sin(theta)), xytext=(x, y),
                arrowprops=dict(arrowstyle="->", color="red", linewidth=2))


def plot_board_path(filename, xy, start_region, goal_region, obstacles, margin, title, heading=None):
    """Standard result figure of the Simple and Unicycle planners: the path as black dots joined by a line.
    xy: (N, 2) positions, heading: optional (N,) headings drawn as small arrows every few steps."""
    fig, ax = plt.subplots(figsize=(6, 6))
    draw_environment(ax, start_region, goal_region, obstacles, margin)
    ax.plot(xy[:, 0], xy[:, 1], marker='o', color='black', linewidth=1, markersize=2)
    if heading is not None:
        for k in range(0, len(xy), 2):
            _heading_arrow(ax, xy[k, 0], xy[k, 1], heading[k], length=3.0)
    ax.set_title(title)
    finish_figure(fig, filename)


def animate_board(filename, xy, start_region, goal_region, obstacles, margin, title, heading=None, arrows=None):
    """Standard GIF: a point moves along xy (one frame per step) leaving a black trail.

    title:   function frame -> str, the title of that frame
    heading: optional (N,) heading drawn as a red arrow (unicycle)
    arrows:  optional (N-1, 2) vectors in board units drawn from the point as red arrows (docking thrust)
    """
    if not (SAVE_OUTPUTS and MAKE_GIF):
        return None
    fig, ax = plt.subplots(figsize=(6, 6))

    def update(frame):
        ax.clear()
        draw_environment(ax, start_region, goal_region, obstacles, margin)
        ax.plot(xy[:frame + 1, 0], xy[:frame + 1, 1], color='black', linewidth=1)
        ax.plot(xy[frame, 0], xy[frame, 1], 'o', color='orange', markersize=8, zorder=5)
        if heading is not None:
            _heading_arrow(ax, xy[frame, 0], xy[frame, 1], heading[frame])
        if arrows is not None and frame < len(arrows) and np.abs(arrows[frame]).max() > 1e-9:
            ax.annotate("", xy=(xy[frame, 0] + arrows[frame, 0], xy[frame, 1] + arrows[frame, 1]),
                        xytext=(xy[frame, 0], xy[frame, 1]),
                        arrowprops=dict(arrowstyle="->", color="red", linewidth=2))
        ax.set_title(title(frame))
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    path = save_gif(fig, update, len(xy), filename)
    plt.close(fig)
    return path


def finish_figure(fig, filename):
    """Save the figure to OUTPUT_DIR/filename (if SAVE_OUTPUTS) and open the window (if SHOW_PLOT)."""
    if SAVE_OUTPUTS:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        path = os.path.join(OUTPUT_DIR, filename)
        fig.savefig(path, dpi=130, bbox_inches="tight")
        print(f"Figure saved to {path}")
    if SHOW_PLOT:
        plt.show()


def save_gif(fig, update, n_frames, filename):
    """Render update(frame) for frame = 0..n_frames-1 into OUTPUT_DIR/filename (if SAVE_OUTPUTS and MAKE_GIF)."""
    if not (SAVE_OUTPUTS and MAKE_GIF):
        return None
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, filename)
    animation = FuncAnimation(fig, update, frames=n_frames, interval=1000.0 / GIF_FPS, blit=False)
    animation.save(path, writer=PillowWriter(fps=GIF_FPS), dpi=80)
    print(f"GIF saved to {path}")
    return path


def print_timing(start_time, solve_start, solve_end):
    """Model build / solve / total time in milliseconds (same format in every planner)."""
    end_time = time.time()
    print(f"\n--- Timing Summary ---")
    print(f"Model build time: {(solve_start - start_time) * 1000:.3f} ms")
    print(f"Solving time:     {(solve_end - solve_start) * 1000:.3f} ms")
    print(f"Total runtime:    {(end_time - start_time) * 1000:.3f} ms\n")
