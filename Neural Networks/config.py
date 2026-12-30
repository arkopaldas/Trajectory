"""Settings for training and evaluating the neural-network controllers.

The networks imitate the optimal controllers that were produced by the solvers: given the current state they predict the
control. The physics (x' = x + v dt, ...) is applied to the prediction OUTSIDE the network, and the loss compares the
resulting next state with the next state in the dataset (physics-informed behavioural cloning, PIBC). For the ablation study
LOSS_TYPE = "bc" switches to plain behavioural cloning, which compares the predicted CONTROL with the control in the dataset.

    model      state -> control                              files
    simple     (x, y) -> (vx, vy)                            train_simple.py,   predict_simple.py
    unicycle   (x, y, theta) -> (v, omega)                   train_unicycle.py, predict_unicycle.py
    docking    (x, y, vx, vy) -> (ax, ay)                    train_docking.py,  predict_docking.py
    cartpole   (x, v, theta, omega) -> F                     train_cartpole.py, predict_cartpole.py

Everything is read from here by systems.py, dataset.py, utils.py, plots.py, pipeline.py and the train_*.py / predict_*.py
scripts. Change DATASET_SIZE to train on another dataset size (it selects the dataset folder and the output folder).

How this file is organised
    1. COMMON     what every model shares (data split, normalisation, optimiser, ONNX, GIF, evaluation, paths, presets)
    2. PER MODEL  training preset of every model (shared by both losses) and the loss weights of PIBC and of BC
"""
import os
import numpy as np

# =====================================================================================================================
# 1. COMMON
# =====================================================================================================================

# WHICH LOSS TRAINS THE NETWORK (the environment variable LOSS_TYPE overrides the value written here):
#   "pibc"  physics-informed behavioural cloning (default): the predicted control goes through the TRUE dynamics and the
#           resulting next state is compared with the next state in the dataset.
#   "bc"    plain behavioural cloning (ablation): the predicted control is compared with the control in the dataset.
# Everything else (data, data split, architecture, horizon, batch size, learning rate, number of updates) is the same for both;
# only the loss weights differ (section 2). Each loss has its own subfolder (PIBC / BC) for networks and rollouts, so nothing is overwritten.
LOSS_TYPE = os.getenv("LOSS_TYPE", "pibc").lower()
if LOSS_TYPE not in ("pibc", "bc"):
    raise ValueError(f"LOSS_TYPE must be 'pibc' or 'bc', not {LOSS_TYPE!r}")

# Maximum number of obstacles encoded by utils.encode_obstacles (currently NOT used by the pipeline: the networks see
# only the state, not the obstacles).
MAX_OBSTACLES = 10
# Fraction of the TRAJECTORIES used for training (the rest is the test split, no trajectory is in both).
TRAIN_RATIO = 0.9
# Maximum gradient norm used by ../Verification/cegis.py. The training scripts use CLIP in MODEL_PRESETS below.
GRADIENT_CLIP = 1.0
# Minimum trajectory length for the build_*_sequences helpers in dataset.py (these helpers are currently not used).
ROLLOUT_STEPS = 3  # minimum trajectory length for the build_*_sequences helpers
# Multiply degrees by this to get radians (not used by the other scripts at the moment).
DEG2RAD = np.pi / 180

# Seed for torch and numpy (initial weights, data split, batch order). None = different every run, an integer = reproducible.
SEED = int(os.environ["SEED"]) if os.getenv("SEED") else None

# Z-score normalisation of the network inputs (x, y, theta) and outputs (vx, vy / v, omega).
# Statistics come from the training split only and are folded into the exported ONNX, so the
# ONNX model still takes raw states and returns raw controls.
# True: inputs / outputs are z-score normalised inside the model; the statistics are folded into the exported ONNX file.
NORMALIZE = True

# Which dataset to use: the number of trajectories in 'Datasets/Results/<DATASET_SIZE> Trajectories'. Also selects
# the output folders (see Paths below).
# DATASET_SIZE = 1000
DATASET_SIZE = int(os.getenv("DATASET_SIZE", "1000"))
# CPU threads of one training process. The networks are small, so more threads do not help, and four trainings at once (train_all.py)
# that each start one thread per core slow each other down many times over.
TORCH_THREADS = max(1, (os.cpu_count() or 1) // 4)

# ONNX export (legacy exporter: one self-contained .onnx file, honours this opset)
# ONNX export: operator-set version of the exported model. The verifier (Marabou) supports the plain Gemm / Relu operators this produces.
ONNX_OPSET = 11

# Rollout GIF written by the predict_*.py scripts (an arrow driving along the predicted path)
# Rollout GIF written by the predict_*.py scripts (an arrow driving along the predicted path).
GIF_FPS = 20
GIF_FRAMES_PER_STEP = 5      # interpolated frames between two time steps
GIF_HOLD_SECONDS = 1.0       # the last frame is held this long
GIF_FIGSIZE = (6, 6)
GIF_DPI = 80
GIF_ARROW_LENGTH = 6.0       # arrow size in environment units
GIF_ARROW_WIDTH = 3.5
POLE_GIF_FIGSIZE = (10, 3.4)  # the cart-pole GIF is a wide strip (the track is 100 m long, the pole 20 m)

# Closed-loop evaluation written by the predict_*.py scripts: the network drives from the start state of this many random
# trajectories of the dataset (exact physics, one step per solver step) and the share of runs that reach the goal / stay
# safe is printed.
EVAL_ROLLOUTS = 100

# ---- Paths ---- ALL paths of the scripts in this folder are set here. <N> = DATASET_SIZE, <LOSS> = PIBC or BC.
#   DATASET_PATH     Datasets/Results/<N> Trajectories/                    training data (written by ../Generators)
#   TEST_PATH        Datasets/Test/                                        test starts of the comparison (make_test_set.py)
#   NETWORK_PATH     Networks/Trained/<N> Trained/<LOSS>/                  networks of train_*.py, used by predict_*.py
#   ablation_path()  Networks/Ablation/<N> Ablation/<LOSS>/seed <k>/       networks of train_ablation.py
#   ROLLOUT_PATH     Rollouts/<N> rollout/<LOSS>/                          rollout GIFs of predict_*.py
#   COMPARISON_PATH  Comparison/<N> Trained/                               tables and figures of compare_losses.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
DATASET_PATH = os.path.join(ROOT_DIR, "Datasets", "Results", f"{DATASET_SIZE} Trajectories") + os.sep
TEST_PATH = os.path.join(ROOT_DIR, "Datasets", "Test") + os.sep
# The environment variable NETWORK_FOLDER replaces this folder (used by train_ablation.py).
NETWORK_PATH = os.getenv("NETWORK_FOLDER",
                         os.path.join(ROOT_DIR, "Networks", "Trained", f"{DATASET_SIZE} Trained", LOSS_TYPE.upper()) + os.sep)
def ablation_path(loss_type, seed):
    return os.path.join(ROOT_DIR, "Networks", "Ablation", f"{DATASET_SIZE} Ablation", loss_type.upper(), f"seed {seed}")
ROLLOUT_PATH = os.path.join(ROOT_DIR, "Rollouts", f"{DATASET_SIZE} rollout", LOSS_TYPE.upper()) + os.sep
COMPARISON_PATH = os.path.join(ROOT_DIR, "Comparison", f"{DATASET_SIZE} Trained") + os.sep

# ---- PIBC vs BC comparison (make_test_set.py, train_ablation.py, compare_losses.py) ----
ABLATION_SEEDS = (0, 1, 2, 3, 4)                     # one network per loss and seed
ABLATION_WORKERS = max(1, (os.cpu_count() or 1) - 1) # trainings that run at the same time (one CPU thread each is enough)
TEST_STARTS = 200                                    # held-out start states per model
TEST_SEED = 2027                                     # seed of those start states (not used anywhere else)

# =====================================================================================================================
# 2. PER MODEL
# =====================================================================================================================
# One preset per model, used by BOTH losses:
#   HORIZON      K, the number of consecutive steps in a training window. PIBC unrolls the network K times through the true
#                dynamics (it is fed its own predicted states) and compares all K states. BC compares the K controls of the window.
#   BATCH_SIZE   windows per gradient update
#   LR           peak learning rate. It warms up over the first 10% of the updates and then decays to zero (one-cycle schedule).
#                The decay matters: with a constant rate the last updates keep moving the network, and in closed loop
#                that jitter is enough to clip an obstacle or to miss the goal.
#   CLIP         maximum gradient norm. The unicycle needs a small one: the network is fed its own predictions K times, and with 1.0 and
#                LR 3e-3 a few bad updates in a row made the loss explode in some runs.
#   UPDATES      number of gradient updates (not epochs, so the cost does not grow with the dataset)
#   ROUTE_KEEP   share of the training trajectories that is kept, chosen by route (dataset.select_route). 1.0 = keep everything; right
#                for the current datasets, where the start position decides the route. For datasets without assigned routes
#                (ROUTE_COUNT = 0 in ../Generators/config.py) use about 0.2: there the experts have many equally short routes, and a
#                network that averages over them drives between them, i.e. into an obstacle. Keeping the largest group of similar trajectories removes the conflict. The choice compares the
#                trajectories with each other only; it does not know the obstacles, the start or the goal.
#   END_HOLD     number of standing-still steps (last state repeated, control 0) that are appended to every training trajectory. The
#                unicycle expert may arrive on its very last step, still driving; without these steps the network never sees that the drive
#                ends there and overshoots the goal. 0 = off. Not needed for the others: the simple expert already waits at the end,
#                docking and cart-pole have to hold their final state (DOCK_HOLD, POLE_HOLD in ../Generators/config.py).
MODEL_PRESETS = {
    "simple":   {"HORIZON": 4, "BATCH_SIZE": 512, "LR": 3e-3, "CLIP": 1.0, "UPDATES": 15000, "ROUTE_KEEP": 1.0, "END_HOLD": 0},
    "unicycle": {"HORIZON": 6, "BATCH_SIZE": 256, "LR": 2e-3, "CLIP": 0.1, "UPDATES": 50000, "ROUTE_KEEP": 1.0, "END_HOLD": 6},
    "docking":  {"HORIZON": 4, "BATCH_SIZE": 256, "LR": 3e-3, "CLIP": 1.0, "UPDATES": 15000, "ROUTE_KEEP": 1.0, "END_HOLD": 0},
    "cartpole": {"HORIZON": 16, "BATCH_SIZE": 128, "LR": 1e-3, "CLIP": 1.0, "UPDATES": 5000, "ROUTE_KEEP": 1.0, "END_HOLD": 0},
}

# Weight of every state axis in the PIBC loss (errors are z-score normalised, so 1.0 already balances the axes).
PIBC_LOSS_WEIGHTS = {
    "simple":   (1.0, 1.0),              # x, y
    "unicycle": (1.0, 1.0, 0.001),       # x, y, theta. The planner moves along the centre of a 45 degree heading bin while the
                                         # stored theta can be 22.5 degrees off, so the stored theta is a poor target. With a
                                         # horizon > 1 the heading is learned from the positions it leads to.
    "docking":  (1.0, 1.0, 1.0, 1.0),    # x, y, vx, vy
    "cartpole": (1.0, 20.0, 20.0, 20.0), # x, v, theta, omega. Coming to rest on an unstable pole needs small speed and angle errors;
                                         # with equal weights the 100 m position range hides them.
}

# Weight of every control in the BC loss (also z-score normalised).
BC_LOSS_WEIGHTS = {
    "simple":   (1.0, 1.0),    # vx, vy
    "unicycle": (1.0, 1.0),    # v, omega
    "docking":  (1.0, 1.0),    # ax, ay
    "cartpole": (1.0,),        # F
}

# Pauses in the middle of a trajectory (the state does not change although the goal is not reached yet) are removed. The network
# sees only the state, so "wait here for three steps, then go" cannot be learned: it would become "drive slowly here".
DROP_PAUSES = True

# Batch size read by ../Verification/cegis.py (per dataset size). The training scripts use MODEL_PRESETS above.
TRAINING_PRESETS = {size: {"BATCH_SIZE": 256} for size in (10, 100, 1000, 10000, 100000)}
