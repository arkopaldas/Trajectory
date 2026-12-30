"""PIBC vs BC: how good are the closed-loop rollouts of the networks trained with the two losses?

Every network drives from the same held-out start states (make_test_set.py) with the TRUE dynamics. Nothing is clipped or corrected.
The networks come from train_ablation.py: one per loss and seed, trained on the same data with the same preset.

What is measured (per rollout)
  TASK        success = every criterion of the model is met (systems.py: reach the goal and stay, obstacles, board / track, soft docking, upright pole ...)
  COST        the expert's own objective, evaluated on the rollout and divided by the expert's cost from the same start state.
              1.0 = as good as the expert. (The expert solves an approximate model, so a value below 1 is possible.)
  SWC         success weighted by cost = success * min(1, expert cost / rollout cost); 0 for a failed run. The mean over all runs is ONE
              number for 'gets there safely and cheaply'. Same idea as SPL (success weighted by path length) in robot navigation.
  DISTANCE    how close the run comes to the goal region (0 = it gets there); also informative for a loss that always fails
  UNSAFE      share of the steps inside an obstacle or outside the board (cart-pole: off the track or beyond the tilt limit)
  DISTANCE DRIVEN and ROUTE   length of the path on the board, and the side on which every obstacle is passed
  CLEARANCE   smallest distance to an obstacle (cart-pole: largest pole angle), in the units of the model
  SMOOTHNESS  mean change of the control from one step to the next, relative to the allowed control range (lower = smoother)
  LIMITS      share of the steps at which a control leaves its allowed range (nothing in either loss forbids that)

How the comparison is kept fair
  * TASK, SWC, DISTANCE, UNSAFE and LIMITS use every start state. COST, DISTANCE DRIVEN, CLEARANCE and SMOOTHNESS use the starts at which BOTH networks of a seed succeed:
    otherwise a loss would look better because its hard runs failed and dropped out. The number of such pairs is printed.
  * The difference PIBC - BC is computed per seed and start state. Its 95% interval comes from a bootstrap that resamples seeds AND start
    states. If the interval contains 0, this test does not show a difference.

Output (folder Comparison/<DATASET_SIZE> Trained):
  summary.csv      one row per model and metric: PIBC, BC, difference, 95% interval, verdict
  success.csv      every success criterion per model and loss
  routes.csv       which routes the successful runs take, per model and loss
  rollouts.csv     one row per rollout with every metric
  <Model>.png      rollouts of both losses side by side;  Comparison.png  the main metrics of all models
Run:  python compare_losses.py              (all models that have networks and a test set)
      python compare_losses.py unicycle     (only this one)
"""
import os
import sys
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd

import config
from systems import SYSTEMS, parse
from utils import rollout_closed_loop

LOSSES = ("pibc", "bc")
LABEL = {"pibc": "PIBC", "bc": "BC"}
COLOR = {"pibc": "#1f77b4", "bc": "#d95f02"}
BOOTSTRAP = 4000

# metric: (name in the tables, True = higher is better, True = only on starts at which both losses succeed)
METRICS = {
    "success": ("Success rate", True, False),
    "swc": ("Success weighted by cost (SWC)", True, False),
    "distance": ("Closest distance to the goal region", False, False),
    "unsafe": ("Steps in an obstacle or out of bounds", False, False),
    "limits": ("Steps outside the control limits", False, False),
    "cost": ("Cost relative to the expert", False, True),
    "length": ("Driven distance", False, True),
    "clearance": ("Smallest obstacle clearance", True, True),
    "tilt": ("Largest pole angle (rad)", False, True),
    "smoothness": ("Control change per step", False, True),
}


# ----------------------------------------------------------------------------------------------------------- per model
def control_limits(name, row):
    if name == "simple":
        return np.array([[row["VMIN"], row["VMAX"]]] * 2, dtype=float)
    if name == "unicycle":
        return np.array([[row["VMIN"], row["VMAX"]], [row["WMIN"], row["WMAX"]]], dtype=float)
    if name == "docking":
        return np.array([[row["AMIN"], row["AMAX"]]] * 2, dtype=float)
    return np.array([[row["FMIN"], row["FMAX"]]], dtype=float)


def cost(name, row, states, controls):
    """The objective of the expert (../Generators) for a trajectory with states (T+1, d) and controls (T, c)."""
    if name in ("simple", "unicycle"):
        return float(np.abs(np.diff(states[:, :2], axis=0)).sum())   # Manhattan (L1) path length (PATH_LENGTH = "manhattan")
    goal = parse(row["GOAL"])
    if name == "docking":
        centre = np.array([goal[0] + goal[2], goal[1] + goal[3]]) / 2.0
        return float(row["DT"] * np.abs(controls).sum() + row["W_DIST"] * np.abs(states[:, :2] - centre).sum())
    track = goal[1] - parse(row["START"])[0]
    return float(row["W_EFFORT"] * np.abs(controls).sum() / row["FMAX"]
                 + row["W_DIST"] * np.abs(states[:, 0] - (goal[0] + goal[1]) / 2.0).sum() / track
                 + row["W_TILT"] * np.abs(states[:, 2]).sum() / row["THMAX"])


def route_of(row, points):
    """One digit per obstacle: 1 = the run passes it on its upper-left side, 0 = on its lower-right side (as in ../Generators/routes.py).
    Two runs with the same digits take the same way through the obstacles."""
    along, across = points[:, 0] + points[:, 1], points[:, 1] - points[:, 0]
    order = np.argsort(along)
    sides = ""
    for x1, y1, x2, y2 in parse(row["OBSTACLES"]):
        centre = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        sides += "1" if np.interp(sum(centre), along[order], across[order]) > centre[1] - centre[0] else "0"
    return sides


def obstacle_clearance(row, points):
    """Smallest Euclidean distance of the points to an obstacle rectangle (0 inside)."""
    best = np.inf
    for x1, y1, x2, y2 in parse(row["OBSTACLES"]):
        dx = np.maximum(np.maximum(x1 - points[:, 0], points[:, 0] - x2), 0.0)
        dy = np.maximum(np.maximum(y1 - points[:, 1], points[:, 1] - y2), 0.0)
        best = min(best, float(np.hypot(dx, dy).min()))
    return best


def measure(name, row, states, controls, expert_cost):
    """All metrics of one rollout. Returns (metrics, success criteria)."""
    criteria = SYSTEMS[name]["outcome"](row, states)
    success = bool(np.isfinite(states).all() and all(criteria.values()))
    limits = control_limits(name, row)
    span = limits[:, 1] - limits[:, 0]
    # 0.1% tolerance: the experts themselves touch their limits, a rounding error is not a violation.
    outside = (controls < limits[:, 0] - 1e-3 * span) | (controls > limits[:, 1] + 1e-3 * span)
    ratio = cost(name, row, states, controls) / expert_cost
    result = {
        "success": float(success),
        "swc": min(1.0, 1.0 / ratio) if success else 0.0,
        "distance": goal_distance(name, row, states),
        "unsafe": unsafe_share(name, row, states),
        "limits": float(outside.any(axis=1).mean()) if len(controls) else 0.0,
        "cost": ratio,
        "smoothness": float(np.mean(np.abs(np.diff(controls, axis=0)) / span)) if len(controls) > 1 else 0.0,
    }
    if name == "cartpole":
        result["tilt"] = float(np.abs(states[:, 2]).max())
    else:
        result["clearance"] = obstacle_clearance(row, states[:, :2])
        result["length"] = float(np.linalg.norm(np.diff(states[:, :2], axis=0), axis=1).sum())
        result["route"] = "r" + route_of(row, states[:, :2])      # the letter keeps the leading zeros when the CSV is opened
    return result, criteria


def goal_distance(name, row, states):
    """Smallest distance of the run to the goal region."""
    goal = parse(row["GOAL"])
    if name == "cartpole":
        return float(np.maximum(np.maximum(goal[0] - states[:, 0], states[:, 0] - goal[1]), 0.0).min())
    dx = np.maximum(np.maximum(goal[0] - states[:, 0], states[:, 0] - goal[2]), 0.0)
    dy = np.maximum(np.maximum(goal[1] - states[:, 1], states[:, 1] - goal[3]), 0.0)
    return float(np.hypot(dx, dy).min())


def unsafe_share(name, row, states):
    start, goal, x = parse(row["START"]), parse(row["GOAL"]), states[:, 0]
    if name == "cartpole":
        bad = (x < start[0]) | (x > goal[1]) | (np.abs(states[:, 2]) > row["THMAX"])
    else:
        y = states[:, 1]
        bad = (x < start[0]) | (x > goal[2]) | (y < start[1]) | (y > goal[3])
        for x1, y1, x2, y2 in parse(row["OBSTACLES"]):
            bad |= (x >= x1) & (x <= x2) & (y >= y1) & (y <= y2)
    return float(bad.mean())


def load_test_set(name):
    system = SYSTEMS[name]
    df = pd.read_csv(os.path.join(config.TEST_PATH, system["csv"]))
    df = df[df["STATUS"].isin(system["statuses"])].reset_index(drop=True)
    rows = [row for _, row in df.iterrows()]
    states, controls = [], []
    for row in rows:
        traj = parse(row["DATA POINTS"])
        states.append([[float(p[k]) for k in system["state_keys"]] for p in traj])
        controls.append([[float(p[k]) for k in system["control_keys"]] for p in traj[:-1]])
    return rows, np.array(states), np.array(controls)


def evaluate(name):
    """Drives every network from every test start. Returns (rollout table, criteria table, example rollouts of the first seed)."""
    system = SYSTEMS[name]
    rows, expert_states, expert_controls = load_test_set(name)
    params, steps = system["params"](rows[0]), expert_controls.shape[1]
    expert_cost = [cost(name, r, s, u) for r, s, u in zip(rows, expert_states, expert_controls)]
    records, criteria, examples = [], [], {}

    # Reference: what happens when the expert's own controls are applied open loop to the TRUE dynamics?
    s, replay = expert_states[:, 0], [expert_states[:, 0]]
    for t in range(steps):
        s = system["step"](s, expert_controls[:, t], params, np)
        replay.append(s)
    replay = np.stack(replay, axis=1)
    # Rounded, because the expert may end exactly on the border of the goal region.
    for i, row in enumerate(rows):
        criteria.append({"loss": "expert controls, open loop", "seed": 0, **system["outcome"](row, np.round(replay[i], 9))})

    for seed in config.ABLATION_SEEDS:
        paths = {loss: os.path.join(config.ablation_path(loss, seed), system["onnx"]) for loss in LOSSES}
        if not all(os.path.isfile(p) for p in paths.values()):
            print(f"[{system['title']}] seed {seed}: network missing, seed skipped")
            continue
        for loss, path in paths.items():
            states, controls = rollout_closed_loop(ort.InferenceSession(path), name, params, expert_states[:, 0], steps)
            examples.setdefault(loss, (states, controls))
            for i, row in enumerate(rows):
                metrics, passed = measure(name, row, states[i], controls[i], expert_cost[i])
                records.append({"model": name, "loss": loss, "seed": seed, "start": i, **metrics})
                criteria.append({"loss": loss, "seed": seed, **passed})
    return pd.DataFrame(records), pd.DataFrame(criteria), examples, rows, expert_states


# ----------------------------------------------------------------------------------------------------------- statistics
def paired_difference(table, metric, both_succeed):
    """PIBC and BC means, their difference, its 95% bootstrap interval, the number of pairs."""
    wide = table.pivot(index="seed", columns=["loss", "start"], values=metric)
    ok = table.pivot(index="seed", columns=["loss", "start"], values="success")
    a, b = wide["pibc"].to_numpy(), wide["bc"].to_numpy()                    # (seeds, starts)
    use = (ok["pibc"].to_numpy() * ok["bc"].to_numpy()) > 0 if both_succeed else np.ones_like(a, dtype=bool)
    pairs = int(use.sum())
    if pairs == 0:
        return np.nan, np.nan, np.nan, np.nan, np.nan, 0
    diff = np.where(use, a - b, 0.0)
    rng = np.random.default_rng(0)
    seeds, starts = a.shape
    draws = []
    for _ in range(BOOTSTRAP):
        i, j = rng.integers(seeds, size=seeds), rng.integers(starts, size=starts)
        count = use[np.ix_(i, j)].sum()
        if count:
            draws.append(diff[np.ix_(i, j)].sum() / count)
    low, high = np.percentile(draws, [2.5, 97.5])
    return a[use].mean(), b[use].mean(), a[use].mean() - b[use].mean(), low, high, pairs


def summarise(name, table):
    result = []
    for metric, (label, higher, both) in METRICS.items():
        if metric not in table:
            continue
        pibc, bc, diff, low, high, pairs = paired_difference(table, metric, both)
        if pairs == 0:
            verdict = "no start at which both succeed"
        elif low <= 0.0 <= high:
            verdict = "no clear difference"
        else:
            verdict = "PIBC better" if (diff > 0) == higher else "BC better"
        result.append({"model": SYSTEMS[name]["title"], "metric": label, "better": "higher" if higher else "lower", "PIBC": pibc,
                       "BC": bc, "PIBC - BC": diff, "95% low": low, "95% high": high, "pairs": pairs, "verdict": verdict})
    return result


def summarise_routes(name, table):
    """How many different routes do the successful runs of one network use, and how are the runs spread over them?"""
    good = table[table["success"] > 0]
    result = []
    for loss in LOSSES:
        for route, group in good[good["loss"] == loss].groupby("route"):
            result.append({"model": SYSTEMS[name]["title"], "policy": LABEL[loss], "route": route,
                           "networks that use it": group["seed"].nunique(),
                           "share of successful runs": len(group) / (good["loss"] == loss).sum(),
                           "mean distance": group["length"].mean()})
    return result


# ----------------------------------------------------------------------------------------------------------- figures
ROUTE_COLORS = ("#0072b2", "#009e73", "#e69f00", "#8b5fbf", "#56b4e9", "#8c6d31")


def plot_rollouts(name, examples, rows, expert_states, path, count=80):
    title = SYSTEMS[name]["title"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharex=True, sharey=True)
    panels = [("Expert (approximate model)", expert_states)] + [(LABEL[l], examples[l][0]) for l in LOSSES]
    # Successful runs get the colour of their route, failed runs are red.
    routes = [[route_of(rows[i], s[i][:, :2]) for i in range(len(rows))] if name != "cartpole" else [""] * len(rows) for _, s in panels]
    order = sorted({q for q, k in Counter(sum(routes, [])).most_common(len(ROUTE_COLORS))}, reverse=True)
    color = {q: ROUTE_COLORS[k] for k, q in enumerate(order)}
    for ax, (label, states), route in zip(axes, panels, routes):
        failures = 0
        for i in range(len(rows)):
            good = all(SYSTEMS[name]["outcome"](rows[i], states[i]).values())
            failures += not good
            if i >= count:
                continue
            s = states[i]
            style = dict(color=color.get(route[i], "0.4") if good else "#d00000", lw=0.8, alpha=0.7)
            if name == "cartpole":
                ax.plot(np.arange(len(s)) * rows[i]["DT"], s[:, 0], **style)
            else:
                ax.plot(s[:, 0], s[:, 1], **style)
                ax.plot(s[-1, 0], s[-1, 1], ".", ms=4, color="black", zorder=3)   # where the run ends
        ax.set_title(f"{label}: {100 * (1 - failures / len(rows)):.1f}% succeed")
        goal = parse(rows[0]["GOAL"])
        if name == "cartpole":
            ax.axhspan(*goal, color="tab:blue", alpha=0.15)
            ax.set(xlabel="time (s)", ylabel="cart position (m)", ylim=(-10, 110))
        else:
            for x1, y1, x2, y2 in parse(rows[0]["OBSTACLES"]):
                ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, color="0.6"))
            ax.add_patch(plt.Rectangle(goal[:2], goal[2] - goal[0], goal[3] - goal[1], color="tab:blue", alpha=0.25))
            ax.set(xlabel="x", ylabel="y", xlim=(-8, 108), ylim=(-8, 108), aspect="equal")
    fig.suptitle(f"{title}: closed-loop rollouts from held-out starts, first seed (red = failure, other colours = route, dot = end)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_summary(tables, path):
    """Success rate and SWC per model: bars = mean over the seeds, dots = the single seeds."""
    names = list(tables)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, metric in zip(axes, ("success", "swc")):
        for k, loss in enumerate(LOSSES):
            per_seed = [tables[n][tables[n]["loss"] == loss].groupby("seed")[metric].mean().to_numpy() for n in names]
            x = np.arange(len(names)) + (k - 0.5) * 0.38
            ax.bar(x, [v.mean() for v in per_seed], 0.36, color=COLOR[loss], alpha=0.75, label=LABEL[loss])
            for xi, values in zip(x, per_seed):
                ax.plot(np.full(len(values), xi), values, "o", color="black", ms=3.5, alpha=0.7)
        ax.set_xticks(range(len(names)), [SYSTEMS[n]["title"] for n in names])
        ax.set_ylim(0, 1.05)
        ax.set_title(METRICS[metric][0])
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("mean over held-out starts (dots: single seeds)")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    names = sys.argv[1:] or list(SYSTEMS)
    unknown = [n for n in names if n not in SYSTEMS]
    if unknown:
        raise SystemExit(f"Unknown model(s): {', '.join(unknown)}. Choose from: {', '.join(SYSTEMS)}")
    os.makedirs(config.COMPARISON_PATH, exist_ok=True)
    tables, summary, success, routes = {}, [], [], []
    for name in names:
        if not os.path.isfile(os.path.join(config.TEST_PATH, SYSTEMS[name]["csv"])):
            print(f"[{SYSTEMS[name]['title']}] no test set, run make_test_set.py {name}; skipped")
            continue
        table, criteria, examples, rows, expert_states = evaluate(name)
        if table.empty:
            print(f"[{SYSTEMS[name]['title']}] no networks, run train_ablation.py {name}; skipped")
            continue
        tables[name] = table
        summary += summarise(name, table)
        if "route" in table:
            routes += summarise_routes(name, table)
        for loss, group in criteria.groupby("loss", sort=False):
            shares = group.drop(columns=["loss", "seed"]).astype(float)
            success += [{"model": SYSTEMS[name]["title"], "policy": LABEL.get(loss, loss), "criterion": c, "share": shares[c].mean()}
                        for c in shares] + [{"model": SYSTEMS[name]["title"], "policy": LABEL.get(loss, loss),
                                             "criterion": "ALL criteria", "share": float((shares.min(axis=1) > 0).mean())}]
        plot_rollouts(name, examples, rows, np.round(expert_states, 9), os.path.join(config.COMPARISON_PATH, f"{SYSTEMS[name]['title']}.png"))
    if not tables:
        raise SystemExit("Nothing to compare.")
    summary, success = pd.DataFrame(summary), pd.DataFrame(success)
    summary.to_csv(os.path.join(config.COMPARISON_PATH, "summary.csv"), index=False)
    success.to_csv(os.path.join(config.COMPARISON_PATH, "success.csv"), index=False)
    if routes:
        pd.DataFrame(routes).to_csv(os.path.join(config.COMPARISON_PATH, "routes.csv"), index=False)
    pd.concat(tables.values()).to_csv(os.path.join(config.COMPARISON_PATH, "rollouts.csv"), index=False)
    plot_summary(tables, os.path.join(config.COMPARISON_PATH, "Comparison.png"))
    with pd.option_context("display.width", 200, "display.max_columns", None, "display.max_rows", None, "display.max_colwidth", 70):
        print("\n" + success.to_string(index=False, formatters={"share": "{:.1%}".format}))
        if routes:
            print("\n" + pd.DataFrame(routes).to_string(index=False, float_format="{:.3f}".format))
        print("\n" + summary.to_string(index=False, float_format="{:.3f}".format))
    print(f"\n[Comparison] Tables and figures -> {os.path.normpath(config.COMPARISON_PATH)}")
