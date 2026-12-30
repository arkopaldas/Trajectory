"""Qualitative check of a trained Unicycle network on one random trajectory, plus a closed-loop evaluation.

Loads Unicycle.onnx, picks a random solved row of the dataset, starts from that trajectory's start state and lets the network
drive closed-loop with the exact physics, then compares with the solver's trajectory: saves a rollout GIF
('Rollouts/<DATASET_SIZE> rollout/<PIBC or BC>/Unicycle_rollout.gif') and shows the path and velocity-field plots. Before that it prints how many of
config.EVAL_ROLLOUTS random trajectories the network completes (goal reached, safe, ...).

Run:  python predict_unicycle.py   (from inside the Neural Networks folder)
"""
from pipeline import run_prediction

if __name__ == "__main__":
    run_prediction("unicycle")
