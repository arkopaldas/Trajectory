"""The training and the prediction routine of ALL models (dependency file, not meant to be run).

    run_training(name)     CSV -> usable rows -> windows -> split / normalise -> train with the loss config.LOSS_TYPE -> test errors
                           -> ONNX file in config.NETWORK_PATH
    run_prediction(name)   ONNX file -> closed-loop rollout from the start state of one random trajectory (GIF + plots)
                           and a closed-loop evaluation over many trajectories

`name` is a key of systems.SYSTEMS: 'simple', 'unicycle', 'docking' or 'cartpole'. Everything that differs between the models
(files, state and control keys, physics, loss weights, horizon, success criteria) is looked up there, so the train_<name>.py
and predict_<name>.py scripts are only a few lines each. Hyper-parameters come from config.MODEL_PRESETS[name].
Networks go to 'Networks/Trained/<DATASET_SIZE> Trained/<PIBC or BC>', rollout GIFs to 'Rollouts/<DATASET_SIZE> rollout/<PIBC or BC>'.
"""
import os
import numpy as np

import config
from systems import SYSTEMS, parse
from dataset import prepare_data, WindowLoader
from Arch import SimpleNet, UnicycleNet, DockingNet, CartpoleNet
from utils import (set_seed, upload_csv, train_model, evaluate_model, export_onnx, data_scales,
                   rollout_closed_loop, closed_loop_summary)

# The network class of every model.
NETS = {"simple": SimpleNet, "unicycle": UnicycleNet, "docking": DockingNet, "cartpole": CartpoleNet}


# Reads the CSV of the model and keeps only the rows for which the expert solver found a trajectory (the status values that
# count as solved and a cost are listed in the registry; infeasible / UNSAT rows have no trajectory).
def load_solved_rows(system, csv="csv"):
    df = upload_csv(system[csv])
    df = df[df["STATUS"].isin(system["statuses"])].reset_index(drop=True)
    return df[df[system["cost_col"]].notna()].reset_index(drop=True)


def run_training(name):
    system = SYSTEMS[name]
    set_seed()
    # Load the dataset; the constants of the physics (time step, orbit rate, masses, ...) are the same in every row.
    df = load_solved_rows(system)
    params = system["params"](df.iloc[0])
    # Recovery trajectories (../Generators/recovery.py), if there are any for this model and dataset.
    has_recovery = "recovery_csv" in system and os.path.isfile(os.path.join(config.DATASET_PATH, system["recovery_csv"]))
    recovery = load_solved_rows(system, "recovery_csv") if has_recovery else None

    # The preset of the model, the same for both losses.
    preset = config.MODEL_PRESETS[name]
    title = system["title"]

    # Split over trajectories, drop pauses, select the route, cut windows. `scales` is only used to report errors in percent.
    train, test, stats, used = prepare_data(df, name, recovery)
    scales = data_scales(train[2], name)
    print(f"\n[{title} Net Setup] Loss: {config.LOSS_TYPE.upper()} | {used} trajectories used for training (dataset: {len(df)} + {0 if recovery is None else len(recovery)} recovery) | "
          f"{len(train[0])} windows of {train[2].shape[1]} step(s)")
    print(f"[{title} Net Setup] " + " | ".join(f"{key}: {value}" for key, value in preset.items()) + "\n")

    # The statistics (training trajectories only) go into the model's normalisation buffers.
    train_loader = WindowLoader(*train, preset["BATCH_SIZE"], shuffle=True)
    test_loader = WindowLoader(*test, preset["BATCH_SIZE"], shuffle=False)
    model = NETS[name]()
    model.set_normalization(**stats)

    # Train, then evaluate on the held-out test trajectories (all routes, so the error includes the routes that were not kept).
    model = train_model(model, train_loader, model_type=name, params=params, lr=preset["LR"], updates=preset["UPDATES"], clip=preset["CLIP"])
    evaluate_model(model, test_loader, model_type=name, params=params, scales=scales)

    # Export to ONNX (normalisation folded in). Loaded later by predict_<name>.py and by the verifier in ../Verification.
    os.makedirs(config.NETWORK_PATH, exist_ok=True)
    export_onnx(model, train[0].shape[1], os.path.join(config.NETWORK_PATH, system["onnx"]))
    print(f"\n[ONNX Generation] Export achieved successfully ^_^ !")


def run_prediction(name):
    import onnxruntime as ort
    import plots
    system = SYSTEMS[name]
    ONNX_PATH = os.path.join(config.NETWORK_PATH, system["onnx"])
    GIF_PATH = os.path.join(config.ROLLOUT_PATH, system["gif"])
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
