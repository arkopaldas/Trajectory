"""Trains the controller network for the Simple model and exports it as ONNX.

Pipeline: read 'Simple Model Result.csv' (made by Generators/simple.py) -> keep the SAT rows -> cut windows
(dataset.py) -> split / normalise -> train SimpleNet with the state-space loss -> print test errors -> export.
State (x, y), control (vx, vy).
Hyper-parameters come from config.MODEL_PRESETS, the loss from config.LOSS_TYPE; the training itself is in pipeline.run_training.
Output: 'Networks/Trained/<DATASET_SIZE> Trained/<PIBC or BC>/Simple.onnx' (normalisation folded in; raw state in, raw control out).

Run:  python train_simple.py     (from inside the Neural Networks folder)
"""
from pipeline import run_training

if __name__ == "__main__":
    run_training("simple")
