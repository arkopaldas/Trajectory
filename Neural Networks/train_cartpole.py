"""Trains the controller network for the Cartpole model and exports it as ONNX.

Same pipeline, with the cart-pole data: 'Cartpole Model Result.csv' (made by Generators/cartpole.py), rows with status
'Optimal' or 'Feasible', states (x, v, theta, omega), control F. The physics in the loss is the TRUE nonlinear cart-pole, not
the linearisation the expert needed. The rollout horizon is in config.MODEL_PRESETS (> 1: x and theta only react to a
force one step later).
Hyper-parameters come from config.MODEL_PRESETS, the loss from config.LOSS_TYPE; the training itself is in pipeline.run_training.
Output: 'Networks/Trained/<DATASET_SIZE> Trained/<PIBC or BC>/Cartpole.onnx' (normalisation folded in; raw state in, raw control out).

Run:  python train_cartpole.py     (from inside the Neural Networks folder)
"""
from pipeline import run_training

if __name__ == "__main__":
    run_training("cartpole")
