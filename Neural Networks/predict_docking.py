"""Qualitative check of a trained Docking network on one random trajectory, plus a closed-loop evaluation.

Loads Docking.onnx, picks a random solved row of the dataset, starts from that trajectory's start state and lets the network
drive closed-loop with the exact physics, then compares with the solver's trajectory: saves a rollout GIF
('Rollouts/<DATASET_SIZE> rollout/<PIBC or BC>/Docking_rollout.gif') and shows the path and thrust-field plots. Before that it prints how many of
config.EVAL_ROLLOUTS random trajectories the network completes (goal reached, safe, ...).

Run:  python predict_docking.py   (from inside the Neural Networks folder)
"""
from pipeline import run_prediction

if __name__ == "__main__":
    run_prediction("docking")
