"""Trains the networks for the PIBC vs BC comparison: every model, both losses, several random seeds.

For one seed both losses get the same data split, the same initial weights, the same batches and the same preset; only the loss differs.
Several seeds are needed because closed-loop results change from one training run to the next.

Output: Networks/Ablation/<DATASET_SIZE> Ablation/<PIBC or BC>/seed <k>/<Model>.onnx
Run:    python train_ablation.py                    (all models)
        python train_ablation.py unicycle           (only this one)
Networks that already exist are skipped, so an interrupted run can be continued. Delete the folder to start again.
"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import config
from systems import SYSTEMS


def train(job):
    name, loss_type, seed = job
    folder = config.ablation_path(loss_type, seed)
    label = f"{SYSTEMS[name]['title']} {loss_type.upper()} seed {seed}"
    if os.path.isfile(os.path.join(folder, SYSTEMS[name]["onnx"])):
        return f"[Ablation] {label}: exists, skipped", True
    os.makedirs(folder, exist_ok=True)
    environment = dict(os.environ, LOSS_TYPE=loss_type, SEED=str(seed), NETWORK_FOLDER=folder, PYTHONIOENCODING="utf-8")
    # The output of a run goes to a log file next to its network.
    with open(os.path.join(folder, f"{name}.log"), "w", encoding="utf-8") as log:
        code = subprocess.run([sys.executable, f"train_{name}.py"], cwd=config.BASE_DIR, env=environment, stdout=log,
                              stderr=subprocess.STDOUT).returncode
    return f"[Ablation] {label}: " + ("done" if code == 0 else f"FAILED, see {log.name}"), code == 0


if __name__ == "__main__":
    names = sys.argv[1:] or list(SYSTEMS)
    unknown = [n for n in names if n not in SYSTEMS]
    if unknown:
        raise SystemExit(f"Unknown model(s): {', '.join(unknown)}. Choose from: {', '.join(SYSTEMS)}")
    jobs = [(name, loss_type, seed) for name in names for seed in config.ABLATION_SEEDS for loss_type in ("pibc", "bc")]
    print(f"[Ablation] {len(jobs)} trainings, {config.ABLATION_WORKERS} at a time")
    failed = 0
    with ThreadPoolExecutor(config.ABLATION_WORKERS) as pool:
        for message, ok in pool.map(train, jobs):
            print(message, flush=True)
            failed += not ok
    raise SystemExit(1 if failed else 0)
