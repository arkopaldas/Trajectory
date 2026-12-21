"""Shared helpers for the neural-network scripts: loading the CSV, the loss, the training and evaluation loops, the ONNX
export and the closed-loop rollout with the exported network. (Plots and GIFs are in plots.py, the models themselves in
systems.py.)

Key idea: the network only predicts the CONTROL. The next state is computed from the control with the TRUE physics of the
model (systems.py), so the loss is measured in state space, as in the solver data. With a rollout horizon > 1 the network
is fed its own predicted states (rollout_states), which trains it to stay accurate over several steps. The same physics is
used when the trained network drives in closed loop (rollout_closed_loop), so nothing approximate enters the loss or the
rollouts.
"""
import os
import warnings
import torch
import numpy as np
import pandas as pd

import config
from progress import progress
from systems import SYSTEMS, parse, wrap_angle   # parse and wrap_angle are re-exported: other scripts import them from here

# Avoids 'too many open files' errors when the DataLoader uses several worker processes.
torch.multiprocessing.set_sharing_strategy('file_system')

# Sets the random seeds of torch and numpy when config.SEED is given (reproducible weights, split and batch order).
def set_seed():
    if config.SEED is not None:
        torch.manual_seed(config.SEED)
        np.random.seed(config.SEED)

# Flattens up to MAX_OBSTACLES obstacle rectangles into one fixed-length vector (zero padded). Not used at the moment.
def encode_obstacles(obstacles):
    vec = []
    for obs in obstacles[:config.MAX_OBSTACLES]:
        vec.extend(obs)
    while len(vec) < 4 * config.MAX_OBSTACLES:
        vec.extend([0, 0, 0, 0])
    return np.array(vec, dtype=np.float32)

# Reads '<DATASET_PATH>/<name>' in chunks (so a progress bar can show how much of the file has been read) and returns one
# dataframe. If no name is given, it is asked on the console.
def upload_csv(name=None):
    if name is None:
        name = input("Enter CSV filename: ")
    filepath = os.path.join(config.DATASET_PATH, name)
    file_size = os.path.getsize(filepath)
    chunks = []
    chunk_size = 50000
    with open(filepath, "rb") as f:
        with progress(total=file_size, unit="B", unit_scale=True, desc=f"Loading {name}") as pbar:
            last_pos = 0
            for chunk in pd.read_csv(f, chunksize=chunk_size):
                chunks.append(chunk)
                current_pos = f.tell()
                pbar.update(current_pos - last_pos)
                last_pos = current_pos
    return pd.concat(chunks, ignore_index=True)

# --------------------------------------------------------------------------- normalisation
def compute_normalization(X, Y, N):
    """
    Z-score statistics from TRAINING data only.
    X (n, d) start states, Y (n, K, 2) controls, N (n, K, d) following states.
    Input statistics cover every state the network sees (start states and the states it is fed back in multi-step mode).
    """
    d = X.shape[1]
    if not config.NORMALIZE:
        stats = dict(in_mean=np.zeros(d), in_std=np.ones(d), out_mean=np.zeros(Y.shape[-1]), out_std=np.ones(Y.shape[-1]))
    else:
        states = np.concatenate([X, N.reshape(-1, d)], axis=0)
        controls = Y.reshape(-1, Y.shape[-1])
        stats = dict(in_mean=states.mean(axis=0), in_std=np.maximum(states.std(axis=0), 1e-6),
                     out_mean=controls.mean(axis=0), out_std=np.maximum(controls.std(axis=0), 1e-6))
    return {k: np.asarray(v, dtype=np.float32) for k, v in stats.items()}

# --------------------------------------------------------------------------- physics and loss
# Applies the TRUE physics of the model to a batch of states and controls (torch tensors, state axis last).
# `params` holds the constants of the dataset (systems.params_from_row): dt for every model, plus n (docking) or M, m, l, g
# (cart-pole). The unicycle uses the exact cos / sin, the cart-pole the full nonlinear equations; this is the model the
# verifier encodes, so what is trained is what is later verified.
def compute_next_state(state, control, model_type, params):
    if model_type not in SYSTEMS:
        raise ValueError(f"Unknown Kinematic Definition: {model_type}")
    return SYSTEMS[model_type]["step"](state, control, params, torch)

def rollout_states(model, x0, model_type, params, steps):
    """Feed the network its own predicted state `steps` times. Returns (batch, steps, d). steps = 1 is single-step."""
    states = []
    s = x0
    for _ in range(steps):
        s = compute_next_state(s, model(s), model_type, params)
        states.append(s)
    return torch.stack(states, dim=1)

def state_error(pred, true, model_type):
    """pred - true per axis in physical units; the angle axes (unicycle heading) are wrapped to [-pi, pi]."""
    err = pred - true
    for axis in SYSTEMS[model_type]["angle_axes"]:
        err = torch.cat([err[..., :axis], wrap_angle(err[..., axis:axis + 1]), err[..., axis + 1:]], dim=-1)
    return err

def normalized_loss(err, state_std, model_type):
    """Mean squared z-score error per axis (error / state std), every axis weighted as the registry of the model says
    (all 1.0, except the unicycle heading which is weighted by config.LOSS_RATIO)."""
    per_axis = torch.mean((err / state_std) ** 2, dim=(0, 1))
    weights = torch.tensor(SYSTEMS[model_type]["loss_weights"], dtype=per_axis.dtype, device=per_axis.device)
    return torch.sum(per_axis * weights) / torch.sum(weights)

# Scales used only for REPORTING errors as a percentage. N (n, K, d) are the following states of the dataset.
#   pos: the size of the workspace the data covers (diagonal of the bounding box of the position axes; for the
#        one-dimensional cart-pole position simply its range)
#   axes: one scale per state axis = pos for position axes, the range covered by the data for every other axis
def data_scales(N, model_type):
    system = SYSTEMS[model_type]
    states = N.reshape(-1, N.shape[-1])
    ranges = states.max(axis=0) - states.min(axis=0)
    pos = float(np.sqrt(np.sum(ranges[list(system["pos_axes"])] ** 2)))
    axes = [pos if i in system["pos_axes"] else float(ranges[i]) for i in range(len(ranges))]
    return {"pos": pos, "axes": axes}

# --------------------------------------------------------------------------- training / evaluation
# Trains with Adam on the state-space loss. Per epoch it shows the z-score loss and the position RMSE as a percentage of
# `scale` (the workspace diagonal). lr / epochs default to config.LR / config.EPOCHS. disp='bar' uses the live progress bar,
# disp='print' prints one line per epoch. NOTE: no validation, early stopping or learning-rate schedule is applied.
def train_model(model, train_loader, model_type, params, scale, lr=None, epochs=None, disp="bar"):
    if lr is None:
        lr = config.LR
    if epochs is None:
        epochs = config.EPOCHS
    if disp not in ("bar", "print"):
        raise ValueError("disp must be 'bar' or 'print'")
    pos_axes = list(SYSTEMS[model_type]["pos_axes"])

    # Plain Adam, no weight decay and no learning-rate schedule.
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    batches = len(train_loader)
    # One progress bar for the whole training (units = batches); it is replaced by plain prints when disp='print'.
    bar = progress(total=epochs * batches, desc="Training", unit="batch") if disp == "bar" else None

    try:
        for epoch in range(epochs):
            # Training mode (enables training-time behaviour of layers; this network has none, but it keeps the code correct if some are added).
            model.train()
            total_loss, total_pos = 0.0, 0.0
            if bar is not None:
                bar.set_description(f"Training epoch {epoch + 1}/{epochs}", refresh=False)
            # xb = start states, yb = controls from the data (not needed: the loss compares STATES), nb = true following states.
            # The prediction is unrolled through the physics and compared with the data; gradients are clipped before the Adam step.
            for xb, yb, nb in train_loader:
                pred = rollout_states(model, xb, model_type, params, nb.shape[1])
                err = state_error(pred, nb, model_type)
                # The state error is divided by the state standard deviation (model.in_std), so all axes are on comparable scales.
                loss = normalized_loss(err, model.in_std, model_type)

                optimizer.zero_grad()
                loss.backward()
                # Gradient clipping, then the optimiser step.
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRADIENT_CLIP)
                optimizer.step()

                total_loss += loss.item()
                # Bookkeeping for the progress display: mean squared position error of this batch.
                total_pos += torch.mean(torch.sum(err[..., pos_axes] ** 2, dim=-1)).item()
                if bar is not None:
                    bar.update(1)

            avg_loss = total_loss / batches
            # Position RMSE of the epoch as a fraction of `scale` (the workspace diagonal).
            norm_rmse = np.sqrt(total_pos / batches) / scale
            if bar is not None:
                bar.set_postfix({"Loss(z)": f"{avg_loss:.4f}", "Pos RMSE": f"{norm_rmse*100:.2f}%"}, refresh=False)
            else:
                print(f"Epoch {epoch+1}/{epochs} -> Loss(z) = {avg_loss:.4f} | Normalized position RMSE = {norm_rmse:.4f} ({norm_rmse*100:.2f}%)")
    finally:
        if bar is not None:
            bar.close()
    return model

# Runs the model on the test split without gradients and prints the test loss and the RMSE of every state axis, as a
# percentage of the scales from data_scales. For multi-step horizons it also prints the position error per rollout step.
# Returns (predictions, ground truth) as 2-D arrays.
def evaluate_model(model, test_loader, model_type, params, scales):
    system = SYSTEMS[model_type]
    pos_axes = list(system["pos_axes"])
    # ---- evaluate_model: no gradients; the loss and the raw predictions are collected over the whole test split ----
    model.eval()
    total_loss = 0.0
    preds, true = [], []

    with torch.no_grad():
        for xb, yb, nb in test_loader:
            pred = rollout_states(model, xb, model_type, params, nb.shape[1])
            err = state_error(pred, nb, model_type)
            total_loss += normalized_loss(err, model.in_std, model_type).item()
            preds.append(pred.cpu().numpy())
            true.append(nb.cpu().numpy())

    preds, true = np.concatenate(preds), np.concatenate(true)          # (n, K, d)
    err = preds - true
    for axis in system["angle_axes"]:
        err[..., axis] = wrap_angle(err[..., axis])
    # RMSE per state axis and overall position RMSE (Euclidean), all in physical units.
    per_axis_rmse = np.sqrt(np.mean(err ** 2, axis=(0, 1)))
    pos_rmse = np.sqrt(np.mean(np.sum(err[..., pos_axes] ** 2, axis=-1)))
    avg_loss = total_loss / len(test_loader)

    print(f"\nTest Loss (z-score space) = {avg_loss:.4f}")
    print(f"Test Normalized RMSE = {pos_rmse/scales['pos']:.4f} ({pos_rmse/scales['pos']*100:.2f}%)")
    for i, label in enumerate(system["axis_labels"]):
        print(f"{label}: {per_axis_rmse[i]/scales['axes'][i]:.4f} ({per_axis_rmse[i]/scales['axes'][i]*100:.2f}%)")
    if err.shape[1] > 1:
        per_step = np.sqrt(np.mean(np.sum(err[..., pos_axes] ** 2, axis=-1), axis=0))
        print("Position RMSE per rollout step: " + "  ".join(f"{i+1}:{v:.3f}" for i, v in enumerate(per_step)))
    return preds.reshape(-1, preds.shape[-1]), true.reshape(-1, true.shape[-1])

def export_onnx(model, input_dim, path):
    """Export with the normalisation folded into the first/last layer: raw state in, raw control out."""
    model.eval()
    # Export the FOLDED network (normalisation merged into the first / last layer): it takes raw states and returns raw controls.
    folded = model.folded_network()
    device = next(model.parameters()).device
    # A dummy input only fixes the tensor shapes for tracing; the batch dimension is declared dynamic below.
    dummy_input = torch.randn(1, input_dim, device=device)
    # Settings shared by both exporters: constant folding, tensor names 'input' / 'output' (used by predict_*.py and the verifier).
    common = dict(export_params=True, do_constant_folding=True, input_names=['input'], output_names=['output'],
                  dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}})
    try:   # legacy exporter: a single self-contained .onnx file and it honours the requested opset
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.onnx.export(folded, dummy_input, path, opset_version=config.ONNX_OPSET, dynamo=False, **common)
    except (TypeError, RuntimeError, ValueError) as err:   # a future PyTorch without the legacy exporter
        print(f"[ONNX Generation] legacy exporter unavailable ({type(err).__name__}); using the default exporter, opset 18")
        torch.onnx.export(folded, dummy_input, path, opset_version=18, **common)
    try:   # sanity check: the ONNX file must reproduce the trained model on raw inputs
        # Sanity check (skipped if onnxruntime is not installed): the ONNX file must give the same controls as the PyTorch model.
        import onnxruntime as ort
        probe = (model.in_mean + model.in_std * torch.randn(16, input_dim, device=device)).detach()
        with torch.no_grad():
            expected = model(probe).cpu().numpy()
        got = ort.InferenceSession(path).run(['output'], {'input': probe.cpu().numpy().astype(np.float32)})[0]
        print(f"[ONNX Check] max |ONNX - PyTorch| on raw inputs = {np.max(np.abs(got - expected)):.2e}")
    except ImportError:
        pass

# --------------------------------------------------------------------------- closed-loop rollouts with the exported network
# The exported network (ONNX Runtime session) drives the system from `start_states` (B, d): every step it is asked for a
# control, and the next state follows from the TRUE physics in float64 (the network input is float32). All B runs advance
# together as one batch. Returns (states (B, steps+1, d), controls (B, steps, c)).
def rollout_closed_loop(session, model_type, params, start_states, steps):
    step = SYSTEMS[model_type]["step"]
    s = np.asarray(start_states, dtype=np.float64)
    states, controls = [s], []
    with np.errstate(all="ignore"):   # a diverging run may overflow; it simply counts as a failure
        for _ in range(steps):
            u = session.run(['output'], {'input': s.astype(np.float32)})[0].astype(np.float64)
            s = step(s, u, params, np)
            states.append(s)
            controls.append(u)
    return np.stack(states, axis=1), np.stack(controls, axis=1)

# Closed-loop evaluation: the network drives from the start state of `count` random trajectories of the dataset and the
# share of runs that satisfy each success criterion of the model (systems.py) is printed. Returns {criterion: share}.
def closed_loop_summary(session, model_type, df, params, count):
    system = SYSTEMS[model_type]
    pick = np.random.choice(len(df), size=min(count, len(df)), replace=False)
    rows = [df.iloc[i] for i in pick]
    trajs = [parse(row["DATA POINTS"]) for row in rows]
    starts = np.array([[float(traj[0][k]) for k in system["state_keys"]] for traj in trajs])
    steps = min(len(traj) for traj in trajs) - 1
    states, _ = rollout_closed_loop(session, model_type, params, starts, steps)

    outcomes = [system["outcome"](row, states[i]) for i, row in enumerate(rows)]
    shares = {name: float(np.mean([o[name] for o in outcomes])) for name in outcomes[0]}
    shares["all criteria met"] = float(np.mean([all(o.values()) for o in outcomes]))
    print(f"\n[Closed-loop evaluation] {len(rows)} rollouts of {steps} steps from dataset start states, exact physics")
    for name, share in shares.items():
        print(f"  {name}: {share*100:.1f}%")
    return shares
