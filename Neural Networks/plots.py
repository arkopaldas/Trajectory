"""Plots and GIFs of the neural-network scripts (dependency file, not meant to be run).

    plot_environment / plot_trajectory_and_field / animate_rollout   models that move on the 2D board
                                                                     (simple, unicycle, docking)
    plot_cartpole_rollout / animate_cartpole_rollout                 the cart-pole (cart on a track with a pole)
"""
import os
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation

import config
from progress import progress
from systems import SYSTEMS, wrap_angle

# --------------------------------------------------------------------------- plots
# Draws the start region (green), goal region (blue) and the rectangular obstacles (gray) into the current matplotlib axes.
def plot_environment(start, goal, obstacles):
    plt.gca().add_patch(plt.Rectangle((start[0], start[1]), start[2]-start[0], start[3]-start[1], color="green", alpha=0.5))
    plt.gca().add_patch(plt.Rectangle((goal[0], goal[1]), goal[2]-goal[0], goal[3]-goal[1], color="blue", alpha=0.5))
    for obs in obstacles:
        x1, y1, x2, y2 = obs
        plt.gca().add_patch(plt.Rectangle((x1, y1), x2-x1, y2-y1, color="gray", alpha=0.5))

# Two figures: (1) true vs predicted path, (2) the control vectors (as arrows in the plane) along both paths. The vector of a
# control comes from the registry (systems.py): the velocity for simple, the forward speed along the heading for the
# unicycle, the thrust acceleration for docking.
def plot_trajectory_and_field(true_pos, pred_pos, true_vel, pred_vel, start, goal, obstacles, model_type='simple'):
    control_xy = SYSTEMS[model_type]["control_xy"]
    true_vel_xy, pred_vel_xy = control_xy(true_pos, true_vel), control_xy(pred_pos, pred_vel)

    # Figure 1: the true and the predicted path in the workspace.
    plt.figure(figsize=(5, 5))
    plt.plot(true_pos[:, 0], true_pos[:, 1], 'k-', label="True Trajectory")
    plt.plot(pred_pos[:, 0], pred_pos[:, 1], 'r--', label="Predicted Trajectory")
    plot_environment(start, goal, obstacles)
    plt.title("Spatial Trajectory Evaluation Profile")
    plt.legend()
    plt.axis("equal")
    plt.grid(True)
    plt.show()

    plt.figure(figsize=(5, 5))
    # Figure 2: the 'velocity field' = control arrows along the true (black) and predicted (red) path.
    plt.quiver(true_pos[:, 0], true_pos[:, 1], true_vel_xy[:, 0], true_vel_xy[:, 1], color='black', alpha=0.25, label="True Field Vector")
    plt.quiver(pred_pos[:, 0], pred_pos[:, 1], pred_vel_xy[:, 0], pred_vel_xy[:, 1], color='red', alpha=0.25, label="Pred Field Vector")
    plot_environment(start, goal, obstacles)
    plt.title(SYSTEMS[model_type]["field_title"])
    plt.legend()
    plt.axis("equal")
    plt.grid(True)
    plt.show()

def _arrow_headings(pos, model_type):
    """Heading of the arrow at every path point. Unicycle: its theta. Simple: the direction of travel."""
    if model_type == 'unicycle':
        return np.asarray(pos[:, 2], dtype=float)
    delta = np.diff(pos[:, :2], axis=0)
    # Direction of travel of every segment; zero-length segments keep the previous direction (so the arrow does not flip).
    heads = np.arctan2(delta[:, 1], delta[:, 0])
    moved = np.hypot(delta[:, 0], delta[:, 1]) > 1e-9
    last = next((h for h, m in zip(heads, moved) if m), 0.0)   # standing still keeps the previous heading
    for i in range(len(heads)):
        if moved[i]:
            last = heads[i]
        heads[i] = last
    return np.append(heads, heads[-1])

def animate_rollout(pred_pos, start, goal, obstacles, path, model_type='simple'):
    """
    Save a GIF of an arrow driving along the predicted path (pred_pos: (T+1, d) array, the first two columns are x, y).
    The arrow follows theta for the unicycle and the direction of travel for the simple and the docking model.
    """
    pred_pos = np.asarray(pred_pos, dtype=float)
    heads = _arrow_headings(pred_pos, model_type)
    # Interpolate between two time steps (GIF_FRAMES_PER_STEP frames) so that the animation looks smooth; the heading is
    # interpolated along the shortest turn (wrap_angle).
    frames_per_step = max(1, int(config.GIF_FRAMES_PER_STEP))

    pts, ths = [], []
    for i in range(len(pred_pos) - 1):
        for f in range(frames_per_step):
            a = f / frames_per_step
            pts.append(pred_pos[i, :2] * (1 - a) + pred_pos[i + 1, :2] * a)
            ths.append(heads[i] + a * wrap_angle(heads[i + 1] - heads[i]))
    pts.append(pred_pos[-1, :2]); ths.append(heads[-1])
    pts, ths = np.array(pts), np.array(ths)
    steps = np.minimum(np.arange(len(pts)) / frames_per_step, len(pred_pos) - 1)
    # The last frame is repeated for GIF_HOLD_SECONDS so that the end of the path stays visible.
    hold = int(round(config.GIF_HOLD_SECONDS * config.GIF_FPS))
    frame_ids = list(range(len(pts))) + [len(pts) - 1] * hold

    corners = [(start[0], start[1]), (start[2], start[3]), (goal[0], goal[1]), (goal[2], goal[3])]
    corners += [(o[0], o[1]) for o in obstacles] + [(o[2], o[3]) for o in obstacles]
    # Axis limits: everything that has to be visible (start, goal, obstacles, path) plus a margin.
    allpts = np.vstack([np.array(corners, dtype=float), pred_pos[:, :2]])
    pad = max(config.GIF_ARROW_LENGTH, 0.05 * float(np.ptp(allpts, axis=0).max()))
    lo, hi = allpts.min(axis=0) - pad, allpts.max(axis=0) + pad

    L, W = config.GIF_ARROW_LENGTH, config.GIF_ARROW_WIDTH
    # Arrow (triangle) in its own coordinates, pointing along +x; arrow_xy rotates and moves it.
    local = np.array([[L * 0.65, 0.0], [-L * 0.35, W * 0.5], [-L * 0.35, -W * 0.5]])

    # Arrow polygon rotated by th and moved to p.
    def arrow_xy(p, th):
        c, s = np.cos(th), np.sin(th)
        return (np.array([[c, -s], [s, c]]) @ local.T).T + p

    fig, ax = plt.subplots(figsize=config.GIF_FIGSIZE)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal"); ax.grid(True, alpha=0.3)
    ax.add_patch(plt.Rectangle((start[0], start[1]), start[2]-start[0], start[3]-start[1], color="green", alpha=0.5))
    ax.add_patch(plt.Rectangle((goal[0], goal[1]), goal[2]-goal[0], goal[3]-goal[1], color="blue", alpha=0.5))
    for x1, y1, x2, y2 in obstacles:
        ax.add_patch(plt.Rectangle((x1, y1), x2-x1, y2-y1, color="gray", alpha=0.5))
    ax.plot(pred_pos[:, 0], pred_pos[:, 1], "r--", alpha=0.25, linewidth=1)
    trail, = ax.plot([], [], "r-", linewidth=1.8)
    robot = plt.Polygon(arrow_xy(pts[0], ths[0]), closed=True, color="crimson", zorder=5)
    ax.add_patch(robot)
    label = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", ha="left", fontsize=9,
                    bbox=dict(boxstyle="round", fc="white", alpha=0.8))
    ax.set_title("Predicted rollout")

    # Redraws frame k: trail, arrow and the text label.
    def update(k):
        trail.set_data(pts[:k + 1, 0], pts[:k + 1, 1])
        robot.set_xy(arrow_xy(pts[k], ths[k]))
        extra = ""
        if model_type == 'unicycle':
            extra = f"  heading={np.degrees(ths[k]):.0f}°"
        elif model_type == 'docking':
            speed = np.hypot(pred_pos[int(round(steps[k])), 2], pred_pos[int(round(steps[k])), 3])
            extra = f"  speed={speed:.2f} m/s"
        label.set_text(f"step {steps[k]:.1f}/{len(pred_pos) - 1}\npos=({pts[k, 0]:.1f}, {pts[k, 1]:.1f}){extra}")
        return trail, robot, label

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    # Render the frames into a GIF (Pillow writer) and show a progress bar while it is written.
    anim = animation.FuncAnimation(fig, lambda i: update(frame_ids[i]), frames=len(frame_ids), blit=False)
    bar = progress(total=len(frame_ids), desc="Rendering GIF", unit="frame")
    try:
        anim.save(path, writer=animation.PillowWriter(fps=config.GIF_FPS), dpi=config.GIF_DPI,
                  progress_callback=lambda i, n: bar.update(1))
    finally:
        bar.close()
        plt.close(fig)
    return path


# --------------------------------------------------------------------------- cart-pole
# Draws one cart (rectangle) with its pole (line) and tip mass (circle). xc = cart position, theta = pole angle from upright,
# length = pole length. The track is the x axis.
CART_W, CART_H = 5.0, 2.5

def _draw_cart(axis, xc, theta, length, color="black", alpha=1.0, lw=1.5):
    axis.add_patch(plt.Rectangle((xc - CART_W / 2, 0), CART_W, CART_H, fill=False, edgecolor=color, alpha=alpha, lw=lw))
    tip = (xc + length * math.sin(theta), CART_H + length * math.cos(theta))
    axis.plot([xc, tip[0]], [CART_H, tip[1]], color=color, alpha=alpha, lw=lw)
    axis.plot(tip[0], tip[1], 'o', color=color, alpha=alpha, markersize=5)

# Track with the start range (green) and the goal range (blue).
def _draw_track(axis, start_x, goal_x, track, length):
    axis.axhline(0, color='gray', lw=2)
    axis.axvspan(start_x[0], start_x[1], color='green', alpha=0.2)
    axis.axvspan(goal_x[0], goal_x[1], color='blue', alpha=0.2)
    axis.set_xlim(track[0] - 5, track[1] + 5)
    axis.set_ylim(-3, CART_H + length + 3)
    axis.set_aspect('equal')
    axis.set_xlabel("track position x [m]")

# Figure: snapshots of the PREDICTED motion (top) and true (black) vs predicted (red) time histories of the pole angle, of the
# cart position and speed and of the force (bottom). Arrays: states (T+1, 4) = (x, v, theta, omega), forces (T+1,) (the last
# one is padding). params = systems.params_from_row, thmax = tilt limit, fmax = force limit.
def plot_cartpole_rollout(true_states, pred_states, true_forces, pred_forces, params, start_x, goal_x, track, thmax, fmax):
    dt, length = params["dt"], params["l"]
    times = np.arange(len(true_states)) * dt
    fig = plt.figure(figsize=(13, 7))
    grid = fig.add_gridspec(2, 3, height_ratios=[1.1, 1])

    ax_snap = fig.add_subplot(grid[0, :])
    _draw_track(ax_snap, start_x, goal_x, track, length)
    snapshots = np.unique(np.linspace(0, len(pred_states) - 1, 13).astype(int))
    for colour, k in zip(plt.cm.viridis(np.linspace(0, 1, len(snapshots))), snapshots):
        _draw_cart(ax_snap, pred_states[k, 0], pred_states[k, 2], length, color=colour)
    ax_snap.set_title("Predicted rollout (snapshots from dark = start to yellow = end)")

    ax_th = fig.add_subplot(grid[1, 0])
    ax_th.plot(times, true_states[:, 2], 'k-', label="true")
    ax_th.plot(times, pred_states[:, 2], 'r--', label="predicted")
    ax_th.axhline(thmax, color='gray', linestyle='--', linewidth=0.8)
    ax_th.axhline(-thmax, color='gray', linestyle='--', linewidth=0.8)
    ax_th.set_title("pole angle [rad] (dashed: tilt limit)")
    ax_th.set_xlabel("time [s]")
    ax_th.legend(loc="upper right")
    ax_th.grid(alpha=0.3)

    ax_x = fig.add_subplot(grid[1, 1])
    ax_x.plot(times, true_states[:, 0], 'k-')
    ax_x.plot(times, pred_states[:, 0], 'r--')
    ax_x.axhspan(goal_x[0], goal_x[1], color='blue', alpha=0.15)
    ax_x.set_title("cart position [m] (blue band: goal)")
    ax_x.set_xlabel("time [s]")
    ax_x.grid(alpha=0.3)

    ax_f = fig.add_subplot(grid[1, 2])
    ax_f.step(times[:-1], np.asarray(true_forces)[:-1] / 1000.0, 'k-', where='post')
    ax_f.step(times[:-1], np.asarray(pred_forces)[:-1] / 1000.0, 'r--', where='post')
    ax_f.axhline(fmax / 1000.0, color='gray', linestyle='--', linewidth=0.8)
    ax_f.axhline(-fmax / 1000.0, color='gray', linestyle='--', linewidth=0.8)
    ax_f.set_title("force on the cart [kN] (dashed: limit)")
    ax_f.set_xlabel("time [s]")
    ax_f.grid(alpha=0.3)
    fig.tight_layout()
    plt.show()

# GIF of the cart carrying the pole along the PREDICTED states (T+1, 4); forces (T+1,) are only used for the label. Like
# animate_rollout, GIF_FRAMES_PER_STEP frames are interpolated between two steps and the last frame is held GIF_HOLD_SECONDS.
def animate_cartpole_rollout(pred_states, pred_forces, params, start_x, goal_x, track, path):
    pred_states = np.asarray(pred_states, dtype=float)
    dt, length = params["dt"], params["l"]
    frames_per_step = max(1, int(config.GIF_FRAMES_PER_STEP))
    xs, ths, steps = [], [], []
    for i in range(len(pred_states) - 1):
        for f in range(frames_per_step):
            a = f / frames_per_step
            xs.append(pred_states[i, 0] * (1 - a) + pred_states[i + 1, 0] * a)
            ths.append(pred_states[i, 2] * (1 - a) + pred_states[i + 1, 2] * a)
            steps.append(i + a)
    xs.append(pred_states[-1, 0]); ths.append(pred_states[-1, 2]); steps.append(len(pred_states) - 1)
    hold = int(round(config.GIF_HOLD_SECONDS * config.GIF_FPS))
    frame_ids = list(range(len(xs))) + [len(xs) - 1] * hold

    fig, ax = plt.subplots(figsize=config.POLE_GIF_FIGSIZE)

    def update(k):
        ax.clear()
        _draw_track(ax, start_x, goal_x, track, length)
        _draw_cart(ax, xs[k], ths[k], length, lw=2.5)
        step = int(min(steps[k], len(pred_forces) - 2))
        ax.set_title(f"Predicted rollout  t = {steps[k] * dt:.2f} s   theta = {math.degrees(ths[k]):+.1f} deg   "
                     f"F = {pred_forces[step] / 1000:+.1f} kN")
        ax.set_ylabel("height [m]")

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    anim = animation.FuncAnimation(fig, lambda i: update(frame_ids[i]), frames=len(frame_ids), blit=False)
    bar = progress(total=len(frame_ids), desc="Rendering GIF", unit="frame")
    try:
        anim.save(path, writer=animation.PillowWriter(fps=config.GIF_FPS), dpi=config.GIF_DPI,
                  progress_callback=lambda i, n: bar.update(1))
    finally:
        bar.close()
        plt.close(fig)
    return path
