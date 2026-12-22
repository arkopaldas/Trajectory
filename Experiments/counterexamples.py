import ast
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import pandas as pd

plt.style.use("seaborn-v0_8-whitegrid")

# 1. Load the CSV
df = pd.read_csv("data.csv")

# Filter to unique trajectories based on rounded (x, y) coordinate sequences
seen_trajectories = set()
unique_rows = []

for idx, row in df.iterrows():
    points = ast.literal_eval(row["DATA POINTS"])
    # Create a hashable signature of the path (rounded to 4 decimals to catch float noise)
    signature = tuple((round(p["x"], 4), round(p["y"], 4)) for p in points)
    if signature not in seen_trajectories:
        seen_trajectories.add(signature)
        unique_rows.append(row)

df_unique = pd.DataFrame(unique_rows).reset_index(drop=True)
print(
    f"Filtered {len(df)} total rows down to {len(df_unique)} unique trajectories "
    f"({len(df) - len(df_unique)} duplicates removed)."
)

# Set up the 2D workspace figure
fig, ax = plt.subplots(figsize=(9.5, 8.5), dpi=150)
ax.set_facecolor("#FAFAFA")

# 2. Extract environment geometry from the first row
first_row = df_unique.iloc[0]
start_box = ast.literal_eval(first_row["START"])
goal_box = ast.literal_eval(first_row["GOAL"])
obstacles = ast.literal_eval(first_row["OBSTACLES"])
margin = float(first_row["MARGIN"])


# Helper to draw crisp bounding boxes
def draw_box(
    ax, box, facecolor, edgecolor, fill_alpha=0.2, linestyle="-", label=None, zorder=2
):
    xmin, ymin, xmax, ymax = box
    width, height = xmax - xmin, ymax - ymin

    if facecolor is not None:
        ax.add_patch(
            patches.Rectangle(
                (xmin, ymin),
                width,
                height,
                linewidth=0,
                facecolor=facecolor,
                alpha=fill_alpha,
                zorder=zorder,
            )
        )

    ax.add_patch(
        patches.Rectangle(
            (xmin, ymin),
            width,
            height,
            linewidth=1.5,
            edgecolor=edgecolor,
            facecolor="none",
            linestyle=linestyle,
            label=label,
            zorder=zorder + 0.1,
        )
    )


# Helper to check if a point hits an obstacle or enters its safety margin
def check_collision(x, y, obstacles, margin, eps=1e-6):
    in_obstacle = False
    in_margin = False
    for xmin, ymin, xmax, ymax in obstacles:
        if (xmin + eps) < x < (xmax - eps) and (ymin + eps) < y < (ymax - eps):
            in_obstacle = True
            break
        if (xmin - margin - eps) <= x <= (xmax + margin + eps) and (
            ymin - margin - eps
        ) <= y <= (ymax + margin + eps):
            in_margin = True
    return in_obstacle, in_margin


# Draw Start and Goal regions
draw_box(
    ax,
    start_box,
    facecolor="#2A9D8F",
    edgecolor="#2A9D8F",
    fill_alpha=0.18,
    label="Start Region",
)
draw_box(
    ax,
    goal_box,
    facecolor="#457B9D",
    edgecolor="#457B9D",
    fill_alpha=0.18,
    label="Goal Region",
)

# Draw Obstacles and Safety Margins
for i, obs in enumerate(obstacles):
    draw_box(
        ax,
        obs,
        facecolor="#E63946",
        edgecolor="#C1121F",
        fill_alpha=0.35,
        label="Obstacle" if i == 0 else None,
        zorder=3,
    )

    xmin, ymin, xmax, ymax = obs
    margin_box = (xmin - margin, ymin - margin, xmax + margin, ymax + margin)
    draw_box(
        ax,
        margin_box,
        facecolor=None,
        edgecolor="#E63946",
        linestyle="--",
        label="Safety Margin" if i == 0 else None,
        zorder=3,
    )

# 3. Parse unique trajectories and collect collision coordinates
obs_hits_x, obs_hits_y = [], []
margin_hits_x, margin_hits_y = [], []
final_step = 0

for idx, row in df_unique.iterrows():
    points = ast.literal_eval(row["DATA POINTS"])
    xs = [p["x"] for p in points]
    ys = [p["y"] for p in points]
    final_step = len(points) - 1

    for x, y in zip(xs, ys):
        hit_obs, hit_margin = check_collision(x, y, obstacles, margin)
        if hit_obs:
            obs_hits_x.append(x)
            obs_hits_y.append(y)
        elif hit_margin:
            margin_hits_x.append(x)
            margin_hits_y.append(y)

    # Plot trajectory path
    ax.plot(
        xs,
        ys,
        color="#2B2D42",
        alpha=0.30,
        linewidth=1.2,
        zorder=4,
    )

    # Start and End markers
    ax.scatter(
        xs[0],
        ys[0],
        color="#F4A261",
        edgecolors="#2B2D42",
        linewidths=0.6,
        s=30,
        zorder=5,
        label="Start (t=0)" if idx == 0 else None,
    )
    ax.scatter(
        xs[-1],
        ys[-1],
        color="#9B5DE5",
        edgecolors="#2B2D42",
        linewidths=0.6,
        s=30,
        zorder=5,
        label=f"End (t={final_step})" if idx == 0 else None,
    )

# 4. Highlight Collision Points on Top
if margin_hits_x:
    ax.scatter(
        margin_hits_x,
        margin_hits_y,
        color="#FFB703",
        edgecolors="#000000",
        linewidths=0.8,
        marker="^",
        s=65,
        zorder=6,
        label=f"Margin Breach ({len(margin_hits_x)} pts)",
    )

if obs_hits_x:
    ax.scatter(
        obs_hits_x,
        obs_hits_y,
        color="#D90429",
        edgecolors="white",
        linewidths=0.8,
        marker="X",
        s=85,
        zorder=7,
        label=f"Obstacle Collision ({len(obs_hits_x)} pts)",
    )

# 5. Formatting & Layout
ax.set_title(
    f"Unique Counterexample Trajectories ({len(df_unique)} unique runs, dt={first_row['DT']})",
    fontsize=13,
    fontweight="bold",
    pad=12,
    color="#1D3557",
)
ax.set_xlabel("X Position", fontsize=11, labelpad=8, color="#333333")
ax.set_ylabel("Y Position", fontsize=11, labelpad=8, color="#333333")

ax.set_xlim(-5, 105)
ax.set_ylim(-5, 105)
ax.set_aspect("equal", adjustable="box")

ax.set_axisbelow(True)
ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6, color="#CCCCCC")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.legend(
    loc="upper left",
    bbox_to_anchor=(1.02, 1),
    frameon=True,
    facecolor="white",
    edgecolor="#E0E0E0",
    fontsize=9.5,
)

plt.tight_layout()
plt.savefig("unique_trajectories.png", dpi=300, bbox_inches="tight")
plt.show()

