"""Train a neural network u = f(x, x_dot, theta, theta_dot) from cartpole_data.csv.

Usage: python train_nn.py      (keep cart-pole.py and the CSV in the same folder)
"""
import copy
import itertools
import runpy
from pathlib import Path

import numpy as np
import torch
from torch import nn

torch.manual_seed(0)
rng = np.random.default_rng(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
here = Path(__file__).parent

# Columns: trajectory, step, x, x_dot, theta, theta_dot, u
data = np.loadtxt(here / "cartpole_data.csv", delimiter=",", skiprows=1)
traj, X, y = data[:, 0], data[:, 2:6], data[:, 6]

# Split by trajectory so neighbouring time steps don't leak between sets
ids = rng.permutation(np.unique(traj))
n_test = n_val = max(1, len(ids) // 10)
test = np.isin(traj, ids[:n_test])
val = np.isin(traj, ids[n_test:n_test + n_val])
train = ~(test | val)

scale = X[train].std(axis=0)
X_t = torch.tensor(X / scale, dtype=torch.float32, device=device)
y_t = torch.tensor(y[:, None], dtype=torch.float32, device=device)

# Fully connected, ReLU, hidden widths 256-512-256-128-64
layers, width_in = [], 4
for width in (256, 512, 256, 128, 64):
    layers += [nn.Linear(width_in, width), nn.ReLU()]
    width_in = width
layers += [nn.Linear(width_in, 1), nn.Tanh()]      # keeps u in [-1, 1]
model = nn.Sequential(*layers).to(device)

EPOCHS = 100
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
loss_fn = nn.MSELoss()

X_train, y_train = X_t[train], y_t[train]


def mse(mask):
    with torch.no_grad():
        return loss_fn(model(X_t[mask]), y_t[mask]).item()


best, best_state = float("inf"), None
for epoch in range(EPOCHS):
    for batch in torch.randperm(len(X_train), device=device).split(512):
        opt.zero_grad()
        loss_fn(model(X_train[batch]), y_train[batch]).backward()
        opt.step()
    sched.step()

    v = mse(val)
    if v < best:
        best, best_state = v, copy.deepcopy(model.state_dict())
    if (epoch + 1) % 10 == 0:
        print(f"epoch {epoch + 1}: validation MSE {v:.2e}", flush=True)

model.load_state_dict(best_state)
print(f"test MSE {mse(test):.2e}")
torch.save({"model": model.state_dict(), "scale": scale}, here / "policy.pt")

# Closed-loop test: let the network drive the linear model from new start states
ctrl = runpy.run_path(str(here / "cart-pole.py"))
Ad, Bd, START, N = ctrl["Ad"], ctrl["Bd"], ctrl["START"], ctrl["N"]

corners = START * np.array(list(itertools.product([-1, 1], repeat=4)))
states = np.vstack([corners, rng.uniform(-START, START, size=(1000, 4))])
history = [states]
for k in range(N):
    with torch.no_grad():
        x_in = torch.tensor(states / scale, dtype=torch.float32, device=device)
        u = model(x_in).cpu().numpy()
    states = states @ Ad.T + u @ Bd.T
    history.append(states)
h = np.array(history)                                   # (N+1, starts, 4)

safe = ((np.abs(h[:, :, 2]) <= ctrl["THETA_MAX"]) &
        (np.abs(h[:, :, 0]) <= ctrl["X_MAX"])).all(axis=0)
tail = np.abs(h[ctrl["K_SETTLE"]:][:, :, ctrl["SETTLED"]]).max(axis=(0, 2))
print(f"\nclosed loop over {len(safe)} start states:")
print(f"  stayed within angle and track limits: {safe.mean():.1%}")
print(f"  met the 8-10 s settling spec:         {(safe & (tail <= ctrl['TOL'])).mean():.1%}")
print(f"  worst |x, theta, theta_dot| on 8-10 s: {tail.max():.2e}")
