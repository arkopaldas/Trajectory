"""Generate (state, control) pairs from the controller in cart-pole.py.

Usage: python generate_data.py [--trajectories 100] [--out cartpole_data.csv]
Keep this file in the same folder as cart-pole.py.
"""
import argparse
import csv
import runpy
from pathlib import Path

import cvxpy as cp
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--trajectories", type=int, default=100)
parser.add_argument("--out", default="cartpole_data.csv")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

# Running the original file builds the problem (and repeats its 16-corner check).
ctrl = runpy.run_path(str(Path(__file__).with_name("cart-pole.py")))
problem, s, u, s0 = (ctrl[name] for name in ("problem", "s", "u", "s0"))
START, N = ctrl["START"], ctrl["N"]

rng = np.random.default_rng(args.seed)
solved = 0

with open(args.out, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["trajectory", "step", "x", "x_dot", "theta", "theta_dot", "u"])

    for i in range(args.trajectories):
        s0.value = rng.uniform(-START, START)
        problem.solve(solver=cp.CLARABEL)
        if problem.status != cp.OPTIMAL:
            print(f"trajectory {i} skipped: {problem.status}")
            continue

        # u_k is the input applied at state s_k (the final state has no input)
        for k in range(N):
            writer.writerow([i, k, *s.value[k], u.value[k, 0]])
        solved += 1

        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{args.trajectories} done", flush=True)

print(f"Wrote {solved * N} pairs from {solved} trajectories to {args.out}")
