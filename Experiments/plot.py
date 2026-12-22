import ast
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import pandas as pd

# ==========================================
# 1. PLOT COUNTEREXAMPLE TRAJECTORIES
# ==========================================
try:
  df_ce = pd.read_csv("data.csv")
  fig, ax = plt.subplots(figsize=(9, 9))

  # Parse first row to extract environment boundaries, obstacles, and margin
  row = df_ce.iloc[0]
  start = ast.literal_eval(row["START"])
  goal = ast.literal_eval(row["GOAL"])
  obstacles = ast.literal_eval(row["OBSTACLES"])
  margin = row["MARGIN"]

  # Plot Start Region
  ax.add_patch(
      patches.Rectangle(
          (start[0], start[1]),
          start[2] - start[0],
          start[3] - start[1],
          linewidth=1.5,
          edgecolor="blue",
          facecolor="lightblue",
          alpha=0.5,
          label="Start Region",
      )
  )

  # Plot Goal Region
  ax.add_patch(
      patches.Rectangle(
          (goal[0], goal[1]),
          goal[2] - goal[0],
          goal[3] - goal[1],
          linewidth=1.5,
          edgecolor="green",
          facecolor="lightgreen",
          alpha=0.5,
          label="Goal Region",
      )
  )

  # Plot Obstacles and Inflated Margins
  for i, (ox1, oy1, ox2, oy2) in enumerate(obstacles):
    # Inflated safety margin box
    ax.add_patch(
        patches.Rectangle(
            (ox1 - margin, oy1 - margin),
            (ox2 - ox1) + 2 * margin,
            (oy2 - oy1) + 2 * margin,
            linewidth=1,
            edgecolor="orange",
            facecolor="orange",
            alpha=0.25,
            linestyle="--",
            label="Inflated Margin" if i == 0 else "",
        )
    )
    # Actual obstacle box
    ax.add_patch(
        patches.Rectangle(
            (ox1, oy1),
            ox2 - ox1,
            oy2 - oy1,
            linewidth=1,
            edgecolor="red",
            facecolor="red",
            alpha=0.6,
            label="Obstacle" if i == 0 else "",
        )
    )

  # Plot Counterexample Trajectories
  for idx, row in df_ce.iterrows():
    pts = ast.literal_eval(row["DATA POINTS"])
    xs = [p["x"] for p in pts if p["x"] is not None]
    ys = [p["y"] for p in pts if p["y"] is not None]
    ax.plot(xs, ys, marker="o", markersize=3, label=f"Counterexample #{idx+1}")
    ax.scatter(xs[0], ys[0], color="black", zorder=5)  # Mark start of rollout

  ax.set_xlim(-5, 105)
  ax.set_ylim(-5, 105)
  ax.set_xlabel("X Position", fontsize=12)
  ax.set_ylabel("Y Position", fontsize=12)
  ax.set_title(
      "Simple Model: Counterexample Trajectories & Environment", fontsize=14
  )
  ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
  ax.grid(True, linestyle=":")
  plt.tight_layout()

  plt.savefig("counterexample_plot.png", dpi=300)
  print("[Success] Saved 'counterexample_plot.png'")
  plt.show()

except FileNotFoundError:
  print("[Notice] 'Simple Model Counterexamples.csv' not found, skipping...")

# ==========================================
# 2. PLOT VERIFICATION REPORT METRICS
# ==========================================
try:
  df_ver = pd.read_csv("Simple Model Verification.csv")
  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

  cells = df_ver["CELL"]
  solve_times = df_ver["SOLVE TIME (s)"]
  queries = df_ver["MARABOU QUERIES"]

  # Solve Time per Cell
  ax1.bar(
      cells, solve_times, color="crimson", edgecolor="black", alpha=0.8
  )
  ax1.set_xlabel("Cell Index", fontsize=11)
  ax1.set_ylabel("Solve Time (seconds)", fontsize=11)
  ax1.set_title("Marabou Solve Time per Start Cell", fontsize=12)
  ax1.grid(True, linestyle=":", axis="y")

  # Queries per Cell
  ax2.bar(
      cells, queries, color="dodgerblue", edgecolor="black", alpha=0.8
  )
  ax2.set_xlabel("Cell Index", fontsize=11)
  ax2.set_ylabel("Number of Queries", fontsize=11)
  ax2.set_title("Marabou Queries per Start Cell", fontsize=12)
  ax2.grid(True, linestyle=":", axis="y")

  plt.tight_layout()
  plt.savefig("verification_plot.png", dpi=300)
  print("[Success] Saved 'plot.png'")
  plt.show()

except FileNotFoundError:
  print("[Notice] 'Simple Model Verification.csv' not found, skipping...")
