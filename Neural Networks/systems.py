"""The four controlled systems in ONE place (dependency file, not meant to be run).

For every model the registry SYSTEMS holds what the rest of the folder needs to know: where the data is, which CSV keys form
the state and the control, which rows are usable, the TRUE physics (one forward-Euler step), the loss weights, the rollout
horizon and what counts as success when the trained network drives the system in closed loop.

    simple     state (x, y)               control (vx, vy)
    unicycle   state (x, y, theta)        control (v, omega)
    docking    state (x, y, vx, vy)       control (ax, ay)
    cartpole   state (x, v, theta, omega) control F

The physics here is the TRUE dynamics of each system (the unicycle with the exact cos / sin, the cart-pole with the full
nonlinear equations), not the approximation (heading bins, linearised pole) that the expert solvers had to use to stay
linear. The loss and the closed-loop rollouts use this physics, so the network is never trained on, and never has to
produce, anything that needs an approximation when it is applied.

Every physics function works on torch tensors (training: a whole batch at once) and on numpy arrays (rollouts with ONNX
Runtime) alike: the module that provides sin / cos / stack is passed in as `xp`, and the state axis is always the LAST one.
"""
import ast
import numpy as np
import torch

import config


# Converts a Python literal stored as text in the CSV (DATA POINTS, START, GOAL, OBSTACLES) back into a Python object.
def parse(obj):
    return ast.literal_eval(obj)


def wrap_angle(theta):
    """Wrap an angle (radians, numpy or torch) to [-pi, pi]. Used for training, evaluation and rollouts."""
    if torch.is_tensor(theta):
        return torch.atan2(torch.sin(theta), torch.cos(theta))
    return np.arctan2(np.sin(theta), np.cos(theta))


# ======================================================================================================================
# Physics: next = step(state, control, params, xp). state (..., d), control (..., c), params = params_from_row(row)
# ======================================================================================================================
# Simple: x' = x + vx dt, y' = y + vy dt.
def _simple_step(s, u, p, xp):
    return s + u * p["dt"]


# Unicycle: x' = x + v cos(theta) dt, y' = y + v sin(theta) dt, theta' = wrap(theta + omega dt). The exact kinematics,
# the same model the verifier encodes, so what is trained is what is later verified.
def _unicycle_step(s, u, p, xp):
    dt = p["dt"]
    x, y, th = s[..., 0], s[..., 1], s[..., 2]
    v, omega = u[..., 0], u[..., 1]
    return xp.stack([x + v * xp.cos(th) * dt, y + v * xp.sin(th) * dt, wrap_angle(th + omega * dt)], -1)


# Docking (Clohessy-Wiltshire relative motion, n = orbit rate):
#   x' = x + vx dt, y' = y + vy dt, vx' = vx + (3 n^2 x + 2 n vy + ax) dt, vy' = vy + (-2 n vx + ay) dt
def _docking_step(s, u, p, xp):
    dt, n = p["dt"], p["n"]
    x, y, vx, vy = s[..., 0], s[..., 1], s[..., 2], s[..., 3]
    ax, ay = u[..., 0], u[..., 1]
    return xp.stack([x + vx * dt,
                     y + vy * dt,
                     vx + (3 * n * n * x + 2 * n * vy + ax) * dt,
                     vy + (-2 * n * vx + ay) * dt], -1)


# Cart-pole, the TRUE nonlinear model (theta measured from upright, force F on the cart of mass M, point mass m on a
# massless pole of length l):
#   v' = v + dt (F + m sin(th) (l w^2 - g cos(th))) / (M + m sin^2(th))
#   w' = w + dt (-F cos(th) - m l w^2 sin(th) cos(th) + (M + m) g sin(th)) / (l (M + m sin^2(th)))
def _cartpole_step(s, u, p, xp):
    dt, M, m, l, g = p["dt"], p["M"], p["m"], p["l"], p["g"]
    x, v, th, w = s[..., 0], s[..., 1], s[..., 2], s[..., 3]
    F = u[..., 0]
    sn, cs = xp.sin(th), xp.cos(th)
    d = M + m * sn * sn
    acc = (F + m * sn * (l * w * w - g * cs)) / d
    alpha = (-F * cs - m * l * w * w * sn * cs + (M + m) * g * sn) / (l * d)
    return xp.stack([x + dt * v, v + dt * acc, th + dt * w, w + dt * alpha], -1)


# ======================================================================================================================
# Constants of a dataset (the same in every row, so the first row is enough)
# ======================================================================================================================
def _params_dt(row):
    return {"dt": float(row["DT"])}


def _params_docking(row):
    return {"dt": float(row["DT"]), "n": float(row["ORBIT RATE"])}


def _params_cartpole(row):
    return {"dt": float(row["DT"]), "M": float(row["CART MASS"]), "m": float(row["POLE MASS"]),
            "l": float(row["POLE LENGTH"]), "g": float(row["GRAVITY"])}


# ======================================================================================================================
# Closed-loop success: what happens when the network drives from a start state. states: (T+1, d) float array.
# Returns an ordered dict {criterion: True / False}. The criteria use the constants stored in the CSV row.
# ======================================================================================================================
def _inside(points, box):
    x1, y1, x2, y2 = box
    return (points[:, 0] >= x1) & (points[:, 0] <= x2) & (points[:, 1] >= y1) & (points[:, 1] <= y2)


# The board: from the lower-left corner of the start region to the upper-right corner of the goal region, as in the solvers.
def _on_board(row, points):
    start, goal = parse(row["START"]), parse(row["GOAL"])
    return bool(_inside(points, (start[0], start[1], goal[2], goal[3])).all())


def _hits(row, points):
    return any(_inside(points, o).any() for o in parse(row["OBSTACLES"]))


# Simple / unicycle: the point has to come to the goal region and STAY there: from the step at which it enters until the last step it is
# inside. Driving through the goal is a failure. Over the whole run it must not enter an obstacle (the true rectangle, without the
# safety margin) and must not leave the board.
def _reach_and_stay_outcome(row, states):
    inside = _inside(states[:, :2], parse(row["GOAL"]))
    stays = bool(inside.any() and inside[int(np.argmax(inside)):].all())
    return {"reaches the goal region and stays": stays, "never enters an obstacle": not _hits(row, states[:, :2]),
            "stays on the board": _on_board(row, states[:, :2])}


# Docking: the chaser has to be INSIDE the goal region at the end (it stops and stays there), and
# the final speed of each axis is within VDOCK (soft docking, the same condition the expert had to satisfy).
def _docking_outcome(row, states):
    points = states[:, :2]
    return {"reaches the goal region": bool(_inside(points[-1:], parse(row["GOAL"]))[0]),
            "never enters an obstacle": not _hits(row, points), "stays on the board": _on_board(row, points),
            "docks softly (speed within VDOCK)": bool(np.all(np.abs(states[-1, 2:4]) <= float(row["VDOCK"]) + 1e-9))}


def _cartpole_outcome(row, states):
    gx = parse(row["GOAL"])
    track = (parse(row["START"])[0], gx[1])
    x, v, th, w = states[-1]
    return {
        "reaches the goal range": bool(gx[0] <= x <= gx[1]),
        "rests upright (|v|, |theta|, |omega| within the terminal limits)":
            bool(abs(v) <= row["TERM V"] and abs(th) <= row["TERM TH"] and abs(w) <= row["TERM W"]),
        "pole never leans beyond THMAX": bool(np.abs(states[:, 2]).max() <= row["THMAX"]),
        "stays on the track": bool(states[:, 0].min() >= track[0] and states[:, 0].max() <= track[1]),
    }


# ======================================================================================================================
# The registry
# ======================================================================================================================
# kind: 'planar' = the motion is a path on the 2D board (plots, GIF with obstacles), 'cartpole' = time histories + cart GIF.
# pos_axes: state axes that are positions (their errors are reported relative to the workspace diagonal).
# angle_axes: state axes that are angles (their errors are wrapped to [-pi, pi]).
# control_xy: turns (state, control) into the vector drawn in the 'vector field' plot of planar models.
SYSTEMS = {
    "simple": dict(
        title="Simple", kind="planar",
        csv="Simple Model Result.csv", recovery_csv="Simple Model Recovery.csv", onnx="Simple.onnx", gif="Simple_rollout.gif",
        state_keys=("x", "y"), control_keys=("vx", "vy"),
        statuses=("SAT",), cost_col="LENGTH",
        pos_axes=(0, 1), angle_axes=(),
        axis_labels=("X Spatial Axis Deviation", "Y Spatial Axis Deviation"),
        loss_weights=config.PIBC_LOSS_WEIGHTS["simple"], horizon=config.MODEL_PRESETS["simple"]["HORIZON"],
        params=_params_dt, step=_simple_step, outcome=_reach_and_stay_outcome,
        control_xy=lambda s, u: u, field_title="Vector Resolution Velocity Field",
    ),
    "unicycle": dict(
        title="Unicycle", kind="planar",
        csv="Unicycle Model Result.csv", recovery_csv="Unicycle Model Recovery.csv", onnx="Unicycle.onnx", gif="Unicycle_rollout.gif",
        state_keys=("x", "y", "theta"), control_keys=("v", "omega"),
        statuses=("Optimal", "Feasible"), cost_col="LENGTH",
        pos_axes=(0, 1), angle_axes=(2,),
        axis_labels=("X Spatial Axis Deviation", "Y Spatial Axis Deviation", "θ Orientation Deviation"),
        loss_weights=config.PIBC_LOSS_WEIGHTS["unicycle"], horizon=config.MODEL_PRESETS["unicycle"]["HORIZON"],
        params=_params_dt, step=_unicycle_step, outcome=_reach_and_stay_outcome,
        # the forward speed v is drawn as an arrow along the heading theta
        control_xy=lambda s, u: np.stack([u[:, 0] * np.cos(s[:, 2]), u[:, 0] * np.sin(s[:, 2])], axis=1),
        field_title="Vector Resolution Velocity Field",
    ),
    "docking": dict(
        title="Docking", kind="planar",
        csv="Docking Model Result.csv", recovery_csv="Docking Model Recovery.csv", onnx="Docking.onnx", gif="Docking_rollout.gif",
        state_keys=("x", "y", "vx", "vy"), control_keys=("ax", "ay"),
        statuses=("Optimal", "Feasible"), cost_col="COST",
        pos_axes=(0, 1), angle_axes=(),
        axis_labels=("X Radial Deviation", "Y Along-track Deviation", "Vx Velocity Deviation", "Vy Velocity Deviation"),
        loss_weights=config.PIBC_LOSS_WEIGHTS["docking"], horizon=config.MODEL_PRESETS["docking"]["HORIZON"],
        params=_params_docking, step=_docking_step, outcome=_docking_outcome,
        control_xy=lambda s, u: u, field_title="Thrust Acceleration Field",
    ),
    "cartpole": dict(
        title="Cartpole", kind="cartpole",
        csv="Cartpole Model Result.csv", onnx="Cartpole.onnx", gif="Cartpole_rollout.gif",
        state_keys=("x", "v", "theta", "omega"), control_keys=("F",),
        statuses=("Optimal", "Feasible"), cost_col="COST",
        pos_axes=(0,), angle_axes=(),
        axis_labels=("X Track Position Deviation", "V Cart Speed Deviation", "θ Pole Angle Deviation", "ω Pole Rate Deviation"),
        loss_weights=config.PIBC_LOSS_WEIGHTS["cartpole"], horizon=config.MODEL_PRESETS["cartpole"]["HORIZON"],
        params=_params_cartpole, step=_cartpole_step, outcome=_cartpole_outcome,
        control_xy=None, field_title=None,
    ),
}
