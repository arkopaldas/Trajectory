"""The training and the prediction routine of ALL models (dependency file, not meant to be run).

    run_training(name)     CSV -> usable rows -> windows -> split / normalise -> train with the state-space loss -> test errors
                           -> ONNX file in 'Networks/<DATASET_SIZE> Trained'
    run_prediction(name)   ONNX file -> closed-loop rollout from the start state of one random trajectory (GIF + plots)
                           and a closed-loop evaluation over many trajectories

`name` is a key of systems.SYSTEMS: 'simple', 'unicycle', 'docking' or 'cartpole'. Everything that differs between the models
(files, state and control keys, physics, loss weights, horizon, success criteria) is looked up there, so the train_<name>.py
and predict_<name>.py scripts are only a few lines each. Hyper-parameters come from config.TRAINING_PRESETS[config.DATASET_SIZE].
"""
import os
import numpy as np

import config
from systems import SYSTEMS, parse
from dataset import build_dataset, create_dataloaders
from Arch import SimpleNet, UnicycleNet, DockingNet, CartpoleNet
from utils import (set_seed, upload_csv, train_model, evaluate_model, export_onnx, data_scales,
                   rollout_closed_loop, closed_loop_summary)

# The network class of every model.
NETS = {"simple": SimpleNet, "unicycle": UnicycleNet, "docking": DockingNet, "cartpole": CartpoleNet}


# Reads the CSV of the model and keeps only the rows for which the expert solver found a trajectory (the status values that
# count as solved and a cost are listed in the registry; infeasible / UNSAT rows have no trajectory).
def load_solved_rows(system):
    df = upload_csv(system["csv"])
    df = df[df["STATUS"].isin(system["statuses"])].reset_index(drop=True)
    return df[df[system["cost_col"]].notna()].reset_index(drop=True)


def run_training(name):
    system = SYSTEMS[name]
    set_seed()
    # Load the dataset; the constants of the physics (time step, orbit rate, masses, ...) are the same in every row.
    df = load_solved_rows(system)
    params = system["params"](df.iloc[0])

    # Hyper-parameters for this dataset size (DATASET_SIZE must be a key of TRAINING_PRESETS).
    presets = config.TRAINING_PRESETS[config.DATASET_SIZE]

    # Training windows, plus the scales used only for reporting the errors as a percentage (see utils.data_scales).
    X, Y, N = build_dataset(df, name)
    scales = data_scales(N, name)
    title = system["title"]
    axes = ", ".join(f"{k} {s:.4f}" for k, s in zip(system["state_keys"], scales["axes"]))
    print(f"\n[{title} Net Setup] Position scale: {scales['pos']:.4f} | Axis scales: {axes}")
    print(f"[{title} Net Setup] Rollout horizon: {N.shape[1]} step(s) | "
          f"{'Angle wrapping: on | ' if system['angle_axes'] else ''}Z-score normalization: {'on' if config.NORMALIZE else 'off'}\n")

    # Split and normalise; stats (training split only) go into the model's normalisation buffers.
    train_loader, test_loader, stats = create_dataloaders(X, Y, N, batch_size=presets["BATCH_SIZE"])
    model = NETS[name]()
    model.set_normalization(**stats)

    # Train, then evaluate on the held-out test split.
    model = train_model(model, train_loader, model_type=name, params=params, scale=scales["pos"],
                        lr=presets["LR"], epochs=presets["EPOCHS"])
    evaluate_model(model, test_loader, model_type=name, params=params, scales=scales)

    # Export to ONNX (normalisation folded in). Loaded later by predict_<name>.py and by the verifier in ../Verification.
    os.makedirs(config.NETWORK_PATH, exist_ok=True)
    export_onnx(model, X.shape[1], os.path.join(config.NETWORK_PATH, system["onnx"]))
    print(f"\n[ONNX Generation] Export achieved successfully ^_^ !")


def run_prediction(name):
    import onnxruntime as ort
    import plots
    system = SYSTEMS[name]
    ONNX_PATH = os.path.join(config.NETWORK_PATH, system["onnx"])
    GIF_PATH = os.path.join(config.NETWORK_PATH, system["gif"])
    # Load the exported network with ONNX Runtime and read a random solved trajectory of the dataset.
    session = ort.InferenceSession(ONNX_PATH)
    df = load_solved_rows(system)
    row = df.iloc[np.random.randint(len(df))]
    params = system["params"](row)

    # Ground truth from the solver: states and the controls applied (None at the last point is replaced by 0).
    traj = parse(row["DATA POINTS"])
    true_states = np.array([[float(p[k]) for k in system["state_keys"]] for p in traj])
    true_controls = np.array([[float(0 if p[k] is None else p[k]) for k in system["control_keys"]] for p in traj])

    # Closed-loop rollout from the true start state: the network predicts the control, the TRUE physics gives the next state,
    # once per solver step. The predicted controls are padded so they have as many entries as states (the last point has none).
    states, controls = rollout_closed_loop(session, name, params, true_states[:1], len(traj) - 1)
    pred_states = states[0]
    pred_controls = np.vstack([controls[0], controls[0][-1:]])

    # Closed-loop evaluation over many trajectories (printed before the plots, which block until they are closed).
    closed_loop_summary(session, name, df, params, config.EVAL_ROLLOUTS)

    if system["kind"] == "planar":
        # Models that move on the 2D board: GIF of an arrow driving along the path, path and 'vector field' plots.
        start, goal, obstacles = parse(row["START"]), parse(row["GOAL"]), parse(row["OBSTACLES"])
        plots.animate_rollout(pred_states, start, goal, obstacles, GIF_PATH, model_type=name)
        print(f"[Rollout GIF] Saved -> {GIF_PATH}")
        plots.plot_trajectory_and_field(true_states, pred_states, true_controls, pred_controls, start, goal, obstacles,
                                        model_type=name)
    else:
        # Cart-pole: GIF of the cart carrying the pole, snapshots and time histories (x-ranges of start and goal, tilt and force limits).
        start_x, goal_x = parse(row["START"]), parse(row["GOAL"])
        track = (start_x[0], goal_x[1])
        plots.animate_cartpole_rollout(pred_states, pred_controls[:, 0], params, start_x, goal_x, track, GIF_PATH)
        print(f"[Rollout GIF] Saved -> {GIF_PATH}")
        plots.plot_cartpole_rollout(true_states, pred_states, true_controls[:, 0], pred_controls[:, 0], params,
                                    start_x, goal_x, track, row["THMAX"], row["FMAX"])
