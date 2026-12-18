import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Rectangle

# Constants from cart-pole.py
DT = 0.02
K_SETTLE = 400
TOL = 0.001
THETA_MAX_DEG = 12.0
X_MAX = 0.5
POLE_LEN = 0.41  # lp

df = pd.read_csv("cartpole_data.csv")
df["t"] = df["step"] * DT
df["theta_deg"] = np.rad2deg(df["theta"])

# --- 1. Static Summary Plot (all 100 trajectories + highlight Trajectory 0) ---
fig, axes = plt.subplots(3, 2, figsize=(12, 9))
fig.suptitle("Cart-Pole Dataset: 100 Optimal Trajectories (50,000 samples)", fontsize=14, fontweight="bold")

for tid, grp in df.groupby("trajectory"):
    alpha = 0.18
    lw = 0.8
    color = "steelblue"
    axes[0, 0].plot(grp["t"], grp["x"], color=color, alpha=alpha, lw=lw)
    axes[0, 1].plot(grp["t"], grp["x_dot"], color=color, alpha=alpha, lw=lw)
    axes[1, 0].plot(grp["t"], grp["theta_deg"], color=color, alpha=alpha, lw=lw)
    axes[1, 1].plot(grp["t"], grp["theta_dot"], color=color, alpha=alpha, lw=lw)
    axes[2, 0].plot(grp["t"], grp["u"], color=color, alpha=alpha, lw=lw)
    tail = grp[grp["step"] >= K_SETTLE]
    worst = np.abs(tail[["x", "theta", "theta_dot"]]).max(axis=1)
    axes[2, 1].plot(tail["t"], worst, color=color, alpha=alpha, lw=lw)

# Highlight trajectory 0
t0 = df[df["trajectory"] == 0]
axes[0, 0].plot(t0["t"], t0["x"], color="darkorange", lw=1.8, label="Trajectory 0")
axes[0, 1].plot(t0["t"], t0["x_dot"], color="darkorange", lw=1.8, label="Trajectory 0")
axes[1, 0].plot(t0["t"], t0["theta_deg"], color="darkorange", lw=1.8, label="Trajectory 0")
axes[1, 1].plot(t0["t"], t0["theta_dot"], color="darkorange", lw=1.8, label="Trajectory 0")
axes[2, 0].plot(t0["t"], t0["u"], color="darkorange", lw=1.8, label="Trajectory 0")
t0_tail = t0[t0["step"] >= K_SETTLE]
axes[2, 1].plot(
    t0_tail["t"],
    np.abs(t0_tail[["x", "theta", "theta_dot"]]).max(axis=1),
    color="darkorange",
    lw=1.8,
    label="Trajectory 0",
)

# Reference lines
for ax in (axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1], axes[2, 0]):
    ax.axvline(8.0, color="green", ls="--", lw=1.0, alpha=0.8, label="t_settle (8 s)")
axes[0, 0].axhline(X_MAX, color="red", ls=":", lw=1.0, label=f"±X_MAX ({X_MAX} m)")
axes[0, 0].axhline(-X_MAX, color="red", ls=":", lw=1.0)
axes[1, 0].axhline(THETA_MAX_DEG, color="red", ls=":", lw=1.0, label=f"±THETA_MAX ({THETA_MAX_DEG:.0f}°)")
axes[1, 0].axhline(-THETA_MAX_DEG, color="red", ls=":", lw=1.0)
axes[2, 0].axhline(1.0, color="red", ls=":", lw=1.0, label="±1 limit")
axes[2, 0].axhline(-1.0, color="red", ls=":", lw=1.0)
axes[2, 1].axhline(TOL, color="red", ls="--", lw=1.0, label=f"TOL = {TOL}")
axes[2, 1].set_yscale("log")

axes[0, 0].set_ylabel("x (m)")
axes[0, 1].set_ylabel("x_dot (m/s)")
axes[1, 0].set_ylabel("theta (deg)")
axes[1, 1].set_ylabel("theta_dot (rad/s)")
axes[2, 0].set_ylabel("u (control)")
axes[2, 0].set_xlabel("Time (s)")
axes[2, 1].set_ylabel("max |x, θ, θ̇|")
axes[2, 1].set_xlabel("Time (s) — Settling Window [8 s, 10 s]")

for ax in axes.flat:
    ax.grid(True, alpha=0.3)
axes[0, 0].legend(loc="upper right", fontsize=8)
axes[1, 0].legend(loc="upper right", fontsize=8)
axes[2, 0].legend(loc="upper right", fontsize=8)
axes[2, 1].legend(loc="upper right", fontsize=8)

plt.tight_layout()
plt.savefig("cartpole_dataset_plot.png", dpi=150)
plt.close(fig)
print("Saved cartpole_dataset_plot.png")

# --- 2. Animated GIF of Cart-Pole Balancing (Trajectory 0) ---
# Sample every 5 steps (0.1 s per frame) -> 100 frames over 10 s
anim_df = df[df["trajectory"] == 0].iloc[::5].reset_index(drop=True)

fig_a, (ax_sim, ax_u) = plt.subplots(2, 1, figsize=(8, 5.5), gridspec_kw={"height_ratios": [2.2, 1]})
fig_a.suptitle("Cart-Pole Optimal Balancing (Trajectory 0 from cartpole_data.csv)", fontsize=12, fontweight="bold")

# Top: Cart-pole animation
ax_sim.set_xlim(-0.55, 0.55)
ax_sim.set_ylim(-0.15, 0.58)
ax_sim.set_aspect("equal")
ax_sim.axhline(0, color="gray", lw=2)
ax_sim.axvline(-X_MAX, color="red", ls=":", lw=1.2)
ax_sim.axvline(X_MAX, color="red", ls=":", lw=1.2)
ax_sim.axvline(0, color="green", ls="--", lw=0.8, alpha=0.5)
ax_sim.set_xlabel("Track position x (m)")
ax_sim.set_ylabel("Height (m)")
ax_sim.grid(True, alpha=0.25)

cart_w, cart_h = 0.12, 0.06
cart_patch = Rectangle((-cart_w / 2, -cart_h / 2), cart_w, cart_h, fc="steelblue", ec="black", lw=1.2, zorder=3)
ax_sim.add_patch(cart_patch)
pole_line, = ax_sim.plot([], [], "o-", lw=4, color="darkorange", markersize=8, zorder=4)
info_text = ax_sim.text(
    0.02, 0.92, "",
    transform=ax_sim.transAxes,
    fontsize=9,
    verticalalignment="top",
    bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
)

# Bottom: Control u & normalized theta with moving cursor
ax_u.plot(t0["t"], t0["u"], color="tab:blue", lw=1.3, label="u (control)")
ax_u.plot(t0["t"], t0["theta_deg"] / 12.0, color="darkorange", lw=1.3, alpha=0.8, label="theta / 12°")
cursor_line = ax_u.axvline(0, color="black", lw=1.2, ls="--")
ax_u.axhline(1.0, color="red", ls=":", lw=0.8)
ax_u.axhline(-1.0, color="red", ls=":", lw=0.8)
ax_u.set_xlim(0, 10)
ax_u.set_ylim(-1.15, 1.15)
ax_u.set_xlabel("Time (s)")
ax_u.set_ylabel("Normalized value")
ax_u.legend(loc="upper right", fontsize=8)
ax_u.grid(True, alpha=0.3)

def init():
    pole_line.set_data([], [])
    info_text.set_text("")
    return cart_patch, pole_line, info_text, cursor_line

def update(frame):
    row = anim_df.iloc[frame]
    x = row["x"]
    theta = row["theta"]
    t = row["t"]
    u = row["u"]
    cart_patch.set_x(x - cart_w / 2)
    px = x + POLE_LEN * np.sin(theta)
    py = POLE_LEN * np.cos(theta)
    pole_line.set_data([x, px], [0, py])
    cursor_line.set_xdata([t, t])
    info_text.set_text(
        f"t = {t:4.2f} s   |   x = {x:+.3f} m   |   θ = {np.rad2deg(theta):+.2f}°   |   u = {u:+.3f}"
    )
    return cart_patch, pole_line, info_text, cursor_line

plt.tight_layout()
ani = animation.FuncAnimation(fig_a, update, frames=len(anim_df), init_func=init, blit=True, interval=100)
ani.save("cartpole_trajectory0.gif", writer="pillow", fps=10)
plt.close(fig_a)
print("Saved cartpole_trajectory0.gif")
