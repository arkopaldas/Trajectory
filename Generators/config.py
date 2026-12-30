"""Settings for the BATCH dataset generators (one script per model).

    simple.py     SIMPLE model    (point steered by its velocity)           Z3 SMT solver
    unicycle.py   UNICYCLE model  (forward speed + turn rate)               MILP, heading bins
    docking.py    DOCKING model   (spacecraft, Clohessy-Wiltshire)          MILP
    cartpole.py   CARTPOLE model  (inverted pendulum on a cart)             LP, or MILP with angle bins

Everything the generators need is here: the planning problem (regions, obstacles, margin, horizon), the model
constants (time step, control and state bounds), the ranges the start states are drawn from and the input / output
file paths. The same constants (copied) are stored in every row of the generated CSV, so the dataset describes the
problem it was generated for; the verifier in ../Verification reads them back from the CSV.

The constants that the single-instance planners in ../Controllers also use (regions, obstacles, margin, horizons and the
model constants) have the same names and values there. The two config files are NOT linked, change both if you want the
same setting everywhere.

How this file is organised
    1. COMMON      what every model shares: regions, obstacles, margin, horizons, number of instances, workers, solver
                   limit, physical constants.
    2. One block per model (SIMPLE_*, UNICYCLE_*, DOCK_*, POLE_*): time step, bounds, model parameters and the ranges of
       the start states (generated datasets only).
    3. PATHS       schema (input) and result (output) file of every model.

Units: Simple and Unicycle use the abstract units of the 100 x 100 workspace, time in seconds, angles in radians.
The two newer models (docking and cart-pole) use SI units implicitly: metres, seconds, radians, kilograms and newtons,
with textbook values for the physical constants. The equations simply assume the values follow one unit system.
"""
# os: path handling; math: pi / ceil / sqrt; cpu_count: default number of parallel worker processes.
import os
import math
from multiprocessing import cpu_count

# =====================================================================================================================
# 1. COMMON
# =====================================================================================================================
# True: every instance minimises its objective (path length, fuel, ...). False: any feasible trajectory is accepted (faster).
OPTIMIZE = True

# ---- SAFETY MARGINS: how far inside each limit the expert plans. Change any of them here; 0 = no margin for that limit. ----
# A larger margin gives the network more room for small errors. The task itself does not change: the CSV stores the true regions and
# limits, and the networks are judged by them. After a change the dataset has to be generated and the network trained again.
#
# OBSTACLES (Simple, Unicycle, Docking): distance to every obstacle, in board units / m. Always part of the project.
MARGIN = 2.5
# GOAL REGION (Simple, Unicycle): distance of the last state to the border of the goal region, in board units. Must stay below half the
# width of the region (5). With 0 the paths end exactly on the corner (90, 90), and a small error of the network misses the goal.
GOAL_MARGIN = 2.5
# TRACK ENDS (Cart-pole): distance to both ends of the track, in m. Starts closer than twice this distance to the left end use half of
# their start distance instead (otherwise the pole could not be caught there). With 0 the plan may touch the end of the track.
POLE_TRACK_MARGIN = 1.0
# COMING TO REST (Cart-pole): a fraction from 0 to below 1, because speed, angle and angular rate have different units. The plan ends
# within (1 - POLE_REST_MARGIN) times the terminal limits POLE_TERM_V, POLE_TERM_TH and POLE_TERM_W: 0.9 = within 10% of them, 0 = the
# full limits (the plan then arrives with the highest speed that still counts as 'at rest').
POLE_REST_MARGIN = 0.9

# Not a setting: ../Neural Networks/make_test_set.py sets the environment variable PLANNING_MARGINS=0 to solve the original problem for
# its reference cost. That sets the last three margins to 0 for this one run, whatever is written above; MARGIN stays.
if os.getenv("PLANNING_MARGINS") == "0":
    GOAL_MARGIN = POLE_TRACK_MARGIN = POLE_REST_MARGIN = 0.0

# ---- PATH LENGTH AND ROUTES (Simple, Unicycle, Docking) ----
# PATH_LENGTH: what Simple and Unicycle minimise. "manhattan" = |dx| + |dy| (L1, fast to solve), "euclidean" = the distance that is really
# driven (more than ten times slower for simple, and for the unicycle without PATH_W_DIST and ROUTE_CLEARANCE). Every path that only goes right and up has the SAME Manhattan length; the assigned routes below keep the
# expert from taking long detours.
PATH_LENGTH = os.getenv("PATH_LENGTH", "manhattan")
# A small extra cost for the distance that is still left at every step (Simple, Unicycle; like DOCK_W_DIST for docking). The expert then drives
# without pauses and waits in the goal.
PATH_W_DIST = 0.05
# ROUTE_COUNT: number of different routes through the obstacles. The start region is cut into that many strips and each strip gets its own
# route (routes.py). 1 = one route for all starts, 0 = no rule, the expert takes whatever is cheapest from its own start (slow with the unicycle).
ROUTE_COUNT = int(os.getenv("ROUTE_COUNT", "4"))
# ROUTE_DETOUR: no route may be longer than this many times the shortest one.
ROUTE_DETOUR = 1.10
# ROUTE_LANE: distance between two routes that pass the same corner but part later, in board units / m.
ROUTE_LANE = 4.0
# ROUTE_CLEARANCE (Unicycle): extra distance to the obstacles on top of MARGIN, in board units, kept only where it costs little: every unit that is
# missed at a step costs as much as ROUTE_CLEARANCE_COST units of path. The unicycle moves up to 9 units per step, so a network cuts corners
# more easily than in the other models. In a narrow passage the path then runs along the middle. 0 = off.
ROUTE_CLEARANCE = 2.5
ROUTE_CLEARANCE_COST = 1.0
# RECOVERY: extra trajectories per normal one that start next to the expert's paths and show how to get back (recovery.py), per model. 0 = none.
# Needs ROUTE_COUNT >= 1. RECOVERY_DISTANCE: how far from the path they start at most, in board units / m.
RECOVERY = {"simple": 1, "unicycle": 1, "docking": 1}
RECOVERY_DISTANCE = 6.0
# BORDER_STARTS: extra trajectories per normal one that start inside the start region, at most BORDER_DISTANCE from the border between two
# strips. That is where a network has to decide between two routes, and where nearly all remaining failures of the unicycle begin.
BORDER_STARTS = {"simple": 0, "unicycle": 1, "docking": 0}
BORDER_DISTANCE = 1.0
if os.getenv("PLANNING_MARGINS") == "0":
    RECOVERY = BORDER_STARTS = {}
    ROUTE_CLEARANCE = 0.0

# Planning horizon in seconds for the simple model. Steps = ceil(TIME_BOUND / DT).
TIME_BOUND = 60.0
# The unicycle gets a longer horizon (it can only move forward, so it needs more steps to turn and reach the goal).
UNICYCLE_TIME_BOUND = 70.0
# Horizons of the two newer models (see their blocks below for the reasoning behind the time steps).
DOCK_TIME_BOUND = 240.0
POLE_TIME_BOUND = 24.0
DEG2RAD = math.pi / 180.0
# Number of start points (= trajectories = CSV rows) to generate. Also names the output folder '<N> Trajectories'.
# MAX_INSTANCES = 100000
MAX_INSTANCES = int(os.getenv("MAX_INSTANCES", "1000"))
# Minimum distance between two generated start points (see generate_points). Shrinks as the dataset grows so that
# the points still fit into the 10 x 10 start region.
EPSILON = 10 / MAX_INSTANCES
# Seed of the random start-state generator (None = a different dataset every run; an integer = reproducible start states).
SEED = int(os.environ["SEED"]) if os.getenv("SEED") else None
# Number of parallel solver processes. Lower it on a weak machine (each worker builds its own solver model, so RAM grows with it).
NUM_WORKERS = cpu_count()
# Wall-clock limit in seconds for ONE instance of the PuLP based models (unicycle, docking, cart-pole). If the limit is hit
# the best trajectory found so far is stored with STATUS 'Feasible' (it satisfies every constraint but may not be optimal).
SOLVER_TIME_LIMIT = 60

# Start / goal regions and obstacles as (x_min, y_min, x_max, y_max) boxes. The start region is where the random start
# points are drawn; every trajectory begins at one of them.
START_REGION = (0, 0, 10, 10)
GOAL_REGION = (90, 90, 100, 100)
if not 0.0 <= GOAL_MARGIN < min(GOAL_REGION[2] - GOAL_REGION[0], GOAL_REGION[3] - GOAL_REGION[1]) / 2:
    raise ValueError("GOAL_MARGIN must be at least 0 and below half the width of the goal region")
if not (0.0 <= POLE_REST_MARGIN < 1.0 and POLE_TRACK_MARGIN >= 0.0 and MARGIN >= 0.0):
    raise ValueError("Margins must not be negative, and POLE_REST_MARGIN must be below 1")
OBSTACLES = [
    (20.0, 20.0, 30.0, 30.0),
    (40.0, 20.0, 50.0, 30.0),
    (20.0, 40.0, 30.0, 50.0),
    (20.0, 70.0, 30.0, 80.0),
    (40.0, 60.0, 50.0, 70.0),
    (50.0, 40.0, 60.0, 50.0),
    (70.0, 30.0, 80.0, 40.0),
    (70.0, 10.0, 80.0, 20.0),
]

# Physical constants (SI, textbook values, used unchanged).
GRAVITY = 9.8                  # m/s^2, gravitational acceleration at the Earth's surface
EARTH_MU = 3.986004418e14      # m^3/s^2, standard gravitational parameter of the Earth
EARTH_RADIUS = 6.371e6         # m, mean radius of the Earth

# =====================================================================================================================
# 2a. SIMPLE model: velocity-controlled point, x' = x + vx dt, y' = y + vy dt. Velocity of each axis in [-DT, DT]
# =====================================================================================================================
SIMPLE_DT = 2.5
SIMPLE_T = math.ceil(TIME_BOUND / SIMPLE_DT)
SIMPLE_VMIN, SIMPLE_VMAX = -SIMPLE_DT, SIMPLE_DT

# =====================================================================================================================
# 2b. UNICYCLE model
# =====================================================================================================================
# DTHETA: width of one heading bin used by the MILP approximation of cos/sin. v in [0, DT], omega in [-90, 90] deg/s,
# heading kept within [-22.5, 112.5] deg (three 45-degree bins).
UNICYCLE_DT = 3.0
UNICYCLE_T = math.ceil(UNICYCLE_TIME_BOUND / UNICYCLE_DT)
UNICYCLE_DTHETA = 45 * DEG2RAD
UNICYCLE_VMIN, UNICYCLE_VMAX = 0.0, UNICYCLE_DT
UNICYCLE_WMIN, UNICYCLE_WMAX = -90.0 * DEG2RAD, 90.0 * DEG2RAD
UNICYCLE_THMIN, UNICYCLE_THMAX = -22.5 * DEG2RAD, 112.5 * DEG2RAD
# Start heading. True: drawn at random from the whole heading range, like the start position. False: the expert picks the heading it likes
# best, so nearly all starts have the same one and a network never learns to start with another.
UNICYCLE_RANDOM_HEADING = True

# =====================================================================================================================
# 2c. DOCKING model (2D spacecraft docking, Clohessy-Wiltshire relative motion)
# =====================================================================================================================
# A chaser spacecraft approaches a target that flies on a circular orbit. The position (x, y) is measured in the
# target's rotating frame (Hill / LVLH frame): x is radial (away from the Earth), y is along the orbit. The board is
# 100 m x 100 m. State = (x, y, vx, vy), control = thrust acceleration (ax, ay). Clohessy-Wiltshire dynamics:
#     x'' = 3 n^2 x + 2 n y' + ax          y'' = -2 n x' + ay
# discretised with FORWARD EULER (exactly like the other models). Because these equations are linear, the MILP uses
# them as they are: there is NO approximation (unlike the heading bins of the unicycle).
DOCK_ALTITUDE = 400e3                                  # m, altitude of the target's circular orbit
DOCK_ORBIT_RADIUS = EARTH_RADIUS + DOCK_ALTITUDE       # m, orbit radius R
DOCK_N = math.sqrt(EARTH_MU / DOCK_ORBIT_RADIUS ** 3)  # rad/s, orbit rate n = sqrt(mu / R^3) (about 0.00113)
# Planning horizon: T = ceil(TIME_BOUND / DT) steps of DT seconds. One step moves the chaser at most DOCK_VMAX * DT = 5 m
# per axis, and Euler differs from the continuous motion by at most 0.5 * AMAX * DT^2 = 0.6 m per step.
DOCK_DT = 5.0
DOCK_T = math.ceil(DOCK_TIME_BOUND / DOCK_DT)
DOCK_AMAX = 0.05               # m/s^2, thruster limit per axis: |ax|, |ay| <= AMAX
DOCK_VMAX = 1.0                # m/s, relative speed limit per axis: |vx|, |vy| <= VMAX (diagonal speed up to 1.41 m/s)
DOCK_VDOCK = 0.05              # m/s, soft-docking limit: in the last states |vx|, |vy| <= VDOCK (arrive slowly)
# Hold window: the docking condition (inside the goal region, speed <= VDOCK) must hold in the LAST DOCK_HOLD states
# (>= 1), not only in the very last one. Otherwise the cheapest plan may keep moving inside the goal region and brake
# on the final step, which no time-independent controller can imitate (it does not know which step is the last).
DOCK_HOLD = 5
# Objective (all terms L1, so the problem stays linear):  DT * sum(|ax| + |ay|)   (fuel, i.e. total delta-v in m/s)
#                                                    + W_DIST * sum(|x - xg| + |y - yg|)  (L1 distance to the goal centre).
# With W_DIST = 0 the cheapest trajectory uses the whole horizon (it flies as slowly as allowed). A small distance
# weight makes it fly purposefully and wait in the goal region, which is what a time-independent controller can copy.
DOCK_W_DIST = 0.01
# Start states (datasets only): the position is drawn from START_REGION. The initial velocity of each axis is drawn from
# [-DOCK_V0MAX, DOCK_V0MAX] (m/s); 0.0 = the chaser always starts at rest.
DOCK_V0MAX = 0.0

# =====================================================================================================================
# 2d. CARTPOLE model (inverted pendulum on a cart, 'balance while transporting')
# =====================================================================================================================
# The cart moves along a 1D track [0, 100] m (x). A pole of length l and point mass m at its tip is hinged on the cart;
# theta is the pole angle measured from UPRIGHT (theta > 0 leans towards +x). The cart must be driven from the start
# range to the goal range (x ranges of START_REGION / GOAL_REGION) while the pole is kept upright, and the controller
# also has to bring the pole upright first if it starts tilted. State = (x, v, theta, omega), control = force F on the cart.
#   true model:  x'' = (F + m sin(th) (l w^2 - g cos(th))) / (M + m sin^2(th))
#                th'' = (-F cos(th) - m l w^2 sin(th) cos(th) + (M + m) g sin(th)) / (l (M + m sin^2(th)))
#   planner:     the true model is not linear, so the planner uses a linearisation around the centre of the
#                angle bin theta lies in (the same idea as the heading bins of the unicycle, see POLE_THETA_BINS).
#                The neural-network training uses the TRUE model, never the approximation.
POLE_M_CART = 10000.0          # kg, cart mass M
POLE_M_POLE = 1000.0           # kg, pole (tip) mass m
POLE_LENGTH = 20.0             # m, pole length l
POLE_FMAX = 1.0e5              # N, force limit |F| <= FMAX
# Horizon: T = ceil(TIME_BOUND / DT) steps. The unstable pole grows by about exp(0.73 * t) per second, DT = 0.25 s
# keeps lambda * DT = 0.18, which is what makes forward Euler a faithful discretisation of this system.
POLE_DT = 0.25
POLE_T = math.ceil(POLE_TIME_BOUND / POLE_DT)
POLE_VMAX = 8.0                # m/s, cart speed limit
POLE_WMAX = 1.0                # rad/s, pole angular-rate limit
POLE_THMAX = 0.3               # rad (about 17 degrees), the pole must never lean further than this (safety)
# Number of equal angle bins between -THMAX and +THMAX. 1 = linearise once around upright (small-angle model): the
# problem is a pure LP (no binary variable at all). K > 1 = piecewise model with one binary per bin and step, solved as
# a MILP (the product F * cos(theta) uses the same 'u[t,k]' trick as the unicycle).
POLE_THETA_BINS = 1
# Terminal condition: the cart is in the x-range of GOAL_REGION, at rest and upright (|v|, |theta|, |omega| bounds).
POLE_TERM_V, POLE_TERM_TH, POLE_TERM_W = 0.1, 0.02, 0.05
# Hold window: the terminal condition must hold in the LAST POLE_HOLD states (>= 1), not only in the final one (same
# reason as DOCK_HOLD: the plan has to come to rest and wait, instead of braking on the very last step).
POLE_HOLD = 12
# (The margins POLE_TRACK_MARGIN and POLE_REST_MARGIN are in section 1, SAFETY MARGINS.)
# Objective (L1): W_EFFORT * sum |F|/FMAX  +  W_DIST * sum |x - xg| / track_length  +  W_TILT * sum |theta| / THMAX,
# i.e. three dimensionless terms. The distance term makes the cart go to the goal instead of using the whole horizon.
# (W_DIST = 1 arrives with margin to the speed and tilt limits; W_DIST >= 3 drives the plan into those limits.)
POLE_W_EFFORT = 1.0
POLE_W_DIST = 1.0
POLE_W_TILT = 1.0
# Start states (datasets only): x0 is drawn from the x-range of START_REGION; the other three components are drawn
# uniformly from these ranges. Starting tilted (TH0) means the controller has to catch the pole before it can travel, and a
# non-zero V0 means the cart is already moving. (Starts at the very left wall with the pole leaning left can be infeasible:
# the cart cannot first move left to catch it. Such rows get STATUS 'Infeasible', like UNSAT rows of the other models.)
POLE_V0MIN, POLE_V0MAX = 0.0, 3.0      # m/s
POLE_TH0MIN, POLE_TH0MAX = -0.2, 0.2   # rad
POLE_W0MIN, POLE_W0MAX = 0.0, 0.0      # rad/s

# =====================================================================================================================
# 3. PATHS (built with os.path so they work on Windows, Linux and macOS)
# =====================================================================================================================
# INPUT: the schema CSV (header only) from Datasets/Schemas; it defines the column order of the result file.
# OUTPUT: Datasets/Results/<MAX_INSTANCES> Trajectories/<Model> Model Result.csv
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_PATH = os.path.join(BASE_DIR, "..", "Datasets", "Schemas") + os.sep
# The environment variable OUTPUT_FOLDER (a full path) replaces the output folder; ../Neural Networks/make_test_set.py uses it for Datasets/Test.
OUTPUT_PATH = os.getenv("OUTPUT_FOLDER", os.path.join(BASE_DIR, "..", "Datasets", "Results", f"{MAX_INSTANCES} Trajectories")) + os.sep

INPUT_FILE_SIMPLE = os.path.join(INPUT_PATH, "Simple Model Dataset Schema.csv")
OUTPUT_FILE_SIMPLE = os.path.join(OUTPUT_PATH, "Simple Model Result.csv")

INPUT_FILE_UNICYCLE = os.path.join(INPUT_PATH, "Unicycle Model Dataset Schema.csv")
OUTPUT_FILE_UNICYCLE = os.path.join(OUTPUT_PATH, "Unicycle Model Result.csv")

INPUT_FILE_DOCKING = os.path.join(INPUT_PATH, "Docking Model Dataset Schema.csv")
OUTPUT_FILE_DOCKING = os.path.join(OUTPUT_PATH, "Docking Model Result.csv")

INPUT_FILE_CARTPOLE = os.path.join(INPUT_PATH, "Cartpole Model Dataset Schema.csv")
OUTPUT_FILE_CARTPOLE = os.path.join(OUTPUT_PATH, "Cartpole Model Result.csv")
