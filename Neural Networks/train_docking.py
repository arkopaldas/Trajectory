"""Trains the controller network for the Docking model and exports it as ONNX.

Same pipeline, with the docking data: 'Docking Model Result.csv' (made by Generators/docking.py), rows with status 'Optimal' or
'Feasible', states (x, y, vx, vy), controls (ax, ay). The physics in the loss is the Clohessy-Wiltshire model (exact, linear).
The rollout horizon is config.DOCK_ROLLOUT_HORIZON (> 1: the position only reacts to a thrust one step later).
Hyper-parameters come from config.TRAINING_PRESETS[config.DATASET_SIZE]; the training itself is in pipeline.run_training.
Output: 'Networks/<DATASET_SIZE> Trained/Docking.onnx' (normalisation folded in; raw state in, raw control out).

Run:  python train_docking.py     (from inside the Neural Networks folder)
"""
from pipeline import run_training

if __name__ == "__main__":
    run_training("docking")
