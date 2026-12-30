"""Recovery trajectories: the expert drives from states NEXT TO its own paths (Simple, Unicycle, Docking).

A network never drives exactly along the expert's path, and a start near the border between two routes leads it between them. The normal
dataset does not show what to do there. So RECOVERY extra trajectories are solved per normal one: a random state of a random trajectory is
moved sideways by up to RECOVERY_DISTANCE and solved again, on the route of the nearest normal trajectory. The result shows the network how to
get back to a route and away from an obstacle. For models in BORDER_STARTS more trajectories start inside the start region, close to a border
between two strips. It contains trajectories only, in the same columns as the normal dataset.

Input : Datasets/Results/<MAX_INSTANCES> Trajectories/<Model> Model Result.csv
Output: Datasets/Results/<MAX_INSTANCES> Trajectories/<Model> Model Recovery.csv      (read by ../Neural Networks/dataset.py)
Run   : automatically at the end of simple.py, unicycle.py and docking.py, or on its own:  python recovery.py unicycle
"""
import ast
import importlib
import math
import os
import random
import sys

import numpy as np
import pandas as pd

from config import (BORDER_DISTANCE, BORDER_STARTS, GOAL_REGION, OBSTACLES, MARGIN, NUM_WORKERS, RECOVERY, RECOVERY_DISTANCE, SEED, START_REGION,
                    UNICYCLE_THMAX, UNICYCLE_THMIN)
from common import run_generation
from routes import border_distance, plan_route

STATE = {"simple": ("x", "y"), "unicycle": ("x", "y", "theta"), "docking": ("x", "y", "vx", "vy")}
MIN_CLEARANCE = 0.5  # closest a recovery start may be to an obstacle


def _relax(route, x, y):
    """The route's margins, reduced where the start itself is closer to the obstacle. None if the start is on the wrong side of one."""
    result = []
    for (side, margin), (x1, y1, x2, y2) in zip(route, OBSTACLES):
        room = max(x1 - x, y - y2) if side == "1" else max(y1 - y, x - x2)
        if room < MIN_CLEARANCE:
            return None
        result.append((side, margin if room >= margin else max(min(room, MARGIN), MIN_CLEARANCE)))
    return result


def recovery_starts(name, rows, count, rng):
    """[(state, route, True), ...]: random states of the trajectories, moved, each with the route of the nearest trajectory."""
    keys = STATE[name]
    paths = [np.array([[p[k] for k in keys] for p in ast.literal_eval(text)], dtype=float) for text in rows]
    routes = [plan_route(path[0, 0], path[0, 1]) for path in paths]
    points = np.concatenate([path[:, :2] for path in paths])
    owner = np.concatenate([[i] * len(path) for i, path in enumerate(paths)])
    result = []
    for _ in range(100 * count):
        if len(result) == count:
            break
        path = paths[rng.randrange(len(paths))]
        moving = np.nonzero(np.abs(np.diff(path[:, :2], axis=0)).max(axis=1) > 1e-6)[0]
        state = path[rng.randint(0, moving[-1])].copy()
        angle, distance = rng.uniform(0, 2 * math.pi), rng.uniform(0, RECOVERY_DISTANCE)
        x, y = state[0] + distance * math.cos(angle), state[1] + distance * math.sin(angle)
        if not (START_REGION[0] <= x <= GOAL_REGION[2] and START_REGION[1] <= y <= GOAL_REGION[3]):
            continue
        # Heading / velocity stay as they were; the route is that of the nearest state, so neighbouring starts never ask for different routes.
        nearest = int(np.argmin(((points - (x, y)) ** 2).sum(axis=1)))
        route = _relax(routes[owner[nearest]], x, y)
        if route is not None:
            # plain floats: numpy numbers would end up as 'np.float64(..)' in the CSV text
            result.append((tuple(float(q) for q in (x, y, *state[2:])), route, True))
    return result


def border_starts(name, count, rng):
    """[(state, route, False), ...]: start states close to a border between two strips (unicycle: random heading; docking: at rest)."""
    x1, y1, x2, y2 = START_REGION
    result = []
    for _ in range(1000 * count):
        if len(result) == count:
            break
        x, y = rng.uniform(x1, x2), rng.uniform(y1, y2)
        if border_distance(x, y) <= BORDER_DISTANCE:
            rest = {"simple": (), "unicycle": (rng.uniform(UNICYCLE_THMIN, UNICYCLE_THMAX),), "docking": (0.0, 0.0)}[name]
            result.append(((x, y, *rest), plan_route(x, y), False))
    return result


def run_recovery(name, solve_from, input_file, output_file):
    """Solves the recovery trajectories of one model. solve_from((index, (state, route, on the way))) -> (index, row) as in run_generation."""
    share = RECOVERY.get(name, 0)
    if share <= 0 and BORDER_STARTS.get(name, 0) <= 0 or plan_route(START_REGION[0], START_REGION[1]) is None:
        return
    df = pd.read_csv(output_file)
    rows = [text for text in df["DATA POINTS"] if len(text) > 2]
    starts = recovery_starts(name, rows, int(round(share * len(rows))), random.Random(SEED))
    starts += border_starts(name, int(round(BORDER_STARTS.get(name, 0) * len(rows))), random.Random(SEED))
    print(f"[Recovery] {len(starts)} extra trajectories")
    run_generation(solve_from, starts, input_file, output_file.replace("Result.csv", "Recovery.csv"), NUM_WORKERS)


if __name__ == "__main__":
    for name in sys.argv[1:] or list(STATE):
        model = importlib.import_module(name)
        run_recovery(name, model.solve_recovery, model.INPUT_FILE, model.OUTPUT_FILE)
