"""Trains the controller network for the Unicycle model and exports it as ONNX.

Same pipeline as train_simple.py, but with the unicycle data: 'Unicycle Model Result.csv' (made by Generators/unicycle.py),
rows with PuLP status 'Optimal' or 'Feasible', states (x, y, theta), controls (v, omega); the heading error is wrapped to
[-pi, pi] and weighted by config.PIBC_LOSS_WEIGHTS.
Hyper-parameters come from config.MODEL_PRESETS, the loss from config.LOSS_TYPE; the training itself is in pipeline.run_training.
Output: 'Networks/Trained/<DATASET_SIZE> Trained/<PIBC or BC>/Unicycle.onnx' (normalisation folded in; raw state in, raw control out).

Run:  python train_unicycle.py     (from inside the Neural Networks folder)
"""
from pipeline import run_training

if __name__ == "__main__":
    run_training("unicycle")
