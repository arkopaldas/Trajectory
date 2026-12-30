"""Turns the generated trajectory CSVs into PyTorch training data.

A trajectory is a list of states with the control that was applied at each step. The data is cut into WINDOWS:
    X[i] = a start state (d,), Y[i] = the K controls applied from it (K, c), N[i] = the K states that follow (K, d),
with K = the rollout horizon of the model (K = 1: plain single-step prediction). The state and control keys of every model
come from the registry in systems.py: d = 2 for the simple model (x, y), 3 for the unicycle (x, y, theta), 4 for docking
(x, y, vx, vy) and for the cart-pole (x, v, theta, omega); c = 2 controls, except 1 (the force F) for the cart-pole.
prepare_data does everything the training needs: it splits the TRAJECTORIES into train / test, removes pauses, keeps the largest
group of similar routes (config.ROUTE_KEEP of the model's preset) and cuts the windows. The same data is used by both losses.
"""
# Third-party imports.
import torch
import numpy as np

# Local modules (this folder): settings and helper functions.
import config
from systems import SYSTEMS, parse
from utils import compute_normalization

# Serves random batches of windows straight from memory. (torch's DataLoader with worker processes spends far more time on
# collecting single samples than the network needs for a training step.)
class WindowLoader:
    """
    Iterates over batches (X, Y, N) of float32 tensors:
      X  start states                     (batch, d)
      Y  the K controls applied from them (batch, K, c)
      N  the K states that follow         (batch, K, d)
    K = the horizon of the model. shuffle=True draws a new order in every pass.
    """
    def __init__(self, X, Y, N, batch_size, shuffle):
        self.data = [torch.as_tensor(a, dtype=torch.float32) for a in (X, Y, N)]
        self.batch_size, self.shuffle = batch_size, shuffle

    def __len__(self):
        return -(-len(self.data[0]) // self.batch_size)

    def __iter__(self):
        n = len(self.data[0])
        order = torch.randperm(n) if self.shuffle else torch.arange(n)
        for i in range(0, n, self.batch_size):
            pick = order[i:i + self.batch_size]
            yield tuple(a[pick] for a in self.data)

# --------------------------------------------------------------------------- trajectories
# The trajectories of a dataframe as a list of (states (T+1, d), controls (T+1, c)). The control of the final state is stored as
# None in the CSV and replaced by 0 (it is never used, because windows end before it).
def load_trajectories(df, name):
    system = SYSTEMS[name]
    result = []
    for text in df["DATA POINTS"]:
        traj = parse(text)
        states = np.array([[float(p[k]) for k in system["state_keys"]] for p in traj])
        controls = np.array([[float(0 if p[k] is None else p[k]) for k in system["control_keys"]] for p in traj])
        result.append((states, controls))
    return result

# Removes the steps at which the state does not change although it changes again later (the expert waits on the way). Standing
# still at the END of a trajectory is kept: that is how a network learns to stay where the expert stopped.
def drop_pauses(states, controls):
    still = np.abs(np.diff(states, axis=0)).max(axis=1) < 1e-6
    if still.all():
        return states, controls
    last_move = np.nonzero(~still)[0][-1]
    keep = np.ones(len(states), dtype=bool)
    keep[:-1] = ~(still & (np.arange(len(still)) < last_move))
    return states[keep], controls[keep]

# Appends `steps` standing-still steps to a trajectory: the last state is repeated and the control is 0. The expert of the unicycle
# arrives on its very last step, still driving, so its data shows how to reach the end point but not that the drive ends there, and a
# network drives on. Uses nothing but the last state of the trajectory itself. Only valid if control 0 really keeps the TRUE system at
# rest, which is checked.
def hold_at_end(states, controls, steps, name, params):
    if steps == 0:
        return states, controls
    last, zero = states[-1:], np.zeros((1, controls.shape[1]))
    if not np.allclose(SYSTEMS[name]["step"](last, zero, params, np), last, atol=1e-6):
        raise ValueError(f"END_HOLD must be 0 for {name}: this system does not stand still when the control is 0")
    # controls[-1] is the padding of the final state (already 0), so states and controls simply grow together.
    return np.concatenate([states, np.repeat(last, steps, axis=0)]), np.concatenate([controls, np.repeat(zero, steps, axis=0)])

# The path (position axes only) resampled at `points` equally spaced arc lengths, so that two paths can be compared
# independently of the speed at which they are driven.
def _resampled_path(states, axes, points=40):
    path = states[:, axes]
    length = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    grid = np.linspace(0.0, length[-1], points)
    return np.stack([np.interp(grid, length, path[:, j]) for j in range(path.shape[1])], axis=1)

# Indices of the trajectories that follow the most common route. The centre is the trajectory with the closest neighbours (the
# distance to its 5%-th nearest neighbour is the smallest: the densest spot of the dataset); the `keep` share of the
# trajectories that is nearest to it stays. Early points count less, because the start states differ anyway.
# Uses the trajectories only: obstacles, start region and goal region are never looked at.
MIN_ROUTES = 10             # never keep fewer trajectories than this
MAX_ROUTE_CANDIDATES = 2000  # candidates for the centre (keeps the distance matrix small for the large datasets)

def select_route(states_list, axes, keep):
    n = len(states_list)
    count = min(n, max(MIN_ROUTES, int(round(keep * n))))
    if count == n:
        return np.arange(n)
    paths = np.array([_resampled_path(s, axes) for s in states_list])
    weight = np.sqrt(np.linspace(0.0, 1.0, paths.shape[1]))
    weight = weight / weight.sum()
    distance = lambda path: np.sqrt((((paths - path) ** 2).sum(axis=-1) * weight).sum(axis=-1))
    candidates = np.linspace(0, n - 1, min(n, MAX_ROUTE_CANDIDATES)).astype(int)
    neighbour = max(1, int(0.05 * n))
    density = [np.partition(distance(paths[i]), neighbour)[neighbour] for i in candidates]
    centre = candidates[int(np.argmin(density))]
    return np.sort(np.argsort(distance(paths[centre]))[:count])

# Cuts trajectories into sliding windows of `horizon` steps. Returns numpy arrays (X, Y, N).
def cut_windows(trajectories, horizon):
    if horizon < 1:
        raise ValueError("The horizon must be >= 1")
    X, Y, N = [], [], []
    for states, controls in trajectories:
        # One window per start index i: X = state i, Y = controls i..i+K-1, N = states i+1..i+K.
        for i in range(len(states) - horizon):
            X.append(states[i])
            Y.append(controls[i:i + horizon])
            N.append(states[i + 1:i + 1 + horizon])
    if not X:
        raise ValueError(f"No trajectory has more than {horizon} step(s); lower the horizon in config.py")
    return np.array(X, dtype=np.float32), np.array(Y, dtype=np.float32), np.array(N, dtype=np.float32)

# Windows of all trajectories of a dataframe (no selection). `horizon` overrides the horizon of the model's preset.
def build_dataset(df, name, horizon=None):
    return cut_windows(load_trajectories(df, name), SYSTEMS[name]["horizon"] if horizon is None else horizon)

def prepare_data(df, name, recovery=None):
    """
    Dataframe -> (train windows, test windows, stats, number of training trajectories used).
    The split is over trajectories; pauses are removed (config.DROP_PAUSES) and the route is selected on the training part only.
    `recovery`: dataframe with the recovery trajectories (../Generators/recovery.py) or None. They are added to the training part.
    The z-score statistics come from the trajectories the network is trained on. Nothing here depends on LOSS_TYPE.
    """
    preset = config.MODEL_PRESETS[name]
    params = SYSTEMS[name]["params"](df.iloc[0])

    def cleaned(frame):
        trajectories = load_trajectories(frame, name)
        if config.DROP_PAUSES:
            trajectories = [drop_pauses(s, u) for s, u in trajectories]
        return [hold_at_end(s, u, preset["END_HOLD"], name, params) for s, u in trajectories]

    trajectories = cleaned(df)
    order = np.random.permutation(len(trajectories))
    split = max(1, int(config.TRAIN_RATIO * len(trajectories)))
    train = [trajectories[i] for i in order[:split]]
    test = [trajectories[i] for i in order[split:]] or train
    route = select_route([s for s, _ in train], list(SYSTEMS[name]["pos_axes"]), preset["ROUTE_KEEP"])
    train = [train[i] for i in route]
    if recovery is not None:
        train += cleaned(recovery)
    # Short trajectories (pauses removed) must still fill one window.
    horizon = min(preset["HORIZON"], max(len(s) for s, _ in train) - 1)
    train_windows, test_windows = cut_windows(train, horizon), cut_windows(test, horizon)
    # Statistics over single steps, not over windows (windows overlap and would count the middle of a trajectory K times).
    return train_windows, test_windows, compute_normalization(*cut_windows(train, 1)), len(train)

# Whole trajectories of the model `name` as arrays (T+1, d); trajectories shorter than config.ROLLOUT_STEPS are skipped.
# (Not used at the moment.)
def build_sequences(df, name):
    sequences = []
    for _, row in df.iterrows():
        traj = parse(row["DATA POINTS"])
        if len(traj) < config.ROLLOUT_STEPS:
            continue
        sequences.append(np.array([[float(p[k]) for k in SYSTEMS[name]["state_keys"]] for p in traj], dtype=np.float32))
    return sequences

def create_dataloaders(X, Y, N, batch_size=256):
    """Random split over windows. Returns (train_loader, test_loader, stats). Kept for ../Verification/cegis.py."""
    idx = np.random.permutation(len(X))
    X, Y, N = X[idx], Y[idx], N[idx]
    split = int(config.TRAIN_RATIO * len(X))
    stats = compute_normalization(X[:split], Y[:split], N[:split])
    return (WindowLoader(X[:split], Y[:split], N[:split], batch_size, shuffle=True),
            WindowLoader(X[split:], Y[split:], N[split:], batch_size, shuffle=False), stats)
