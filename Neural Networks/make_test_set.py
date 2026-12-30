"""Creates the held-out test set for compare_losses.py: fresh random start states, solved by the experts of ../Generators.

The start states are drawn with their own seed (config.TEST_SEED) and are never used for training or tuning. The experts run with
the goal, track and rest margins of ../Generators/config.py at 0, i.e. they solve the original problem, so their cost is the reference the networks are measured against, and
starts for which the original problem has no solution are recognised (they are left out of the comparison).

Output: Datasets/Test/<Model> Model Result.csv
Run:    python make_test_set.py                     (all models)
        python make_test_set.py simple cartpole     (only these)
"""
import os
import subprocess
import sys

import config
from systems import SYSTEMS

if __name__ == "__main__":
    names = sys.argv[1:] or list(SYSTEMS)
    environment = dict(os.environ, SEED=str(config.TEST_SEED), MAX_INSTANCES=str(config.TEST_STARTS), PLANNING_MARGINS="0",
                       OUTPUT_FOLDER=config.TEST_PATH)
    folder = os.path.join(config.BASE_DIR, "..", "Generators")
    for name in names:
        if name not in SYSTEMS:
            raise SystemExit(f"Unknown model {name!r}. Choose from: {', '.join(SYSTEMS)}")
        print(f"[Test set] {SYSTEMS[name]['title']}: {config.TEST_STARTS} start states")
        subprocess.run([sys.executable, f"{name}.py"], cwd=folder, env=environment, check=True)
