"""Constants for the SINGLE-INSTANCE planners in this folder (one script per model).

    smt_simple.py      SIMPLE model    (point steered by its velocity)           Z3 SMT solver
    milp_unicycle.py   UNICYCLE model  (forward speed + turn rate)               MILP, heading bins
    milp_docking.py    DOCKING model   (spacecraft, Clohessy-Wiltshire)          MILP
    milp_cartpole.py   CARTPOLE model  (inverted pendulum on a cart)             LP, or MILP with angle bins

These scripts solve ONE trajectory-planning problem (one start region, one goal region, a set of rectangular
obstacles) and plot the result. They are meant for quick checks and for tuning the formulation before the
batch generators in ../Generators are run. The bulk dataset generation has its own copy of these constants in
Generators/config.py (the two files are NOT linked, change both if you want the same setting everywhere). The constants
of the Simple and Unicycle models, the regions, the obstacles, the margin and the horizons are kept IDENTICAL to
Generators/config.py (same names, same values), so a plan checked here is the plan the generator produces.

How this file is organised
    1. COMMON      what every model shares: the 100 x 100 workspace, regions, obstacles, margin, solver and output
                   settings, physical constants. Change these once and all models follow.
    2. One block per model (SIMPLE_*, UNICYCLE_*, DOCK_*, POLE_*): time step, horizon, bounds and model parameters.

Units: Simple and Unicycle use the abstract units of the 100 x 100 workspace, time in seconds, angles in radians.
The two newer models (docking and cart-pole) use SI units implicitly: metres, seconds, radians, kilograms and newtons,
with textbook values for the physical constants. The equations simply assume the values follow one unit system.
"""
import math

# =====================================================================================================================
# 1. COMMON
# =====================================================================================================================
# ---- Optimisation ----
# True: minimise the objective of the model. False: accept any feasible trajectory (much faster, but not optimal).
OPTIMIZE = True
# Wall-clock limit for one solver call in seconds (None = no limit). If the limit is hit the best trajectory found so
# far is reported with the status 'Feasible (time limit)'. (Used by the PuLP based planners.)
SOLVER_TIME_LIMIT = 600

# ---- Workspace ----
# Clearance kept around every obstacle (the obstacle rectangle is inflated by this much).
MARGIN = 2.5
# Planning horizon in seconds for the simple model. Steps = ceil(TIME_BOUND / DT).
TIME_BOUND = 60.0
# The unicycle gets a longer horizon (it can only move forward, so it needs more steps to turn and reach the goal).
UNICYCLE_TIME_BOUND = 70.0
# Horizons of the two newer models (see their blocks below for the reasoning behind the time steps).
DOCK_TIME_BOUND = 240.0
POLE_TIME_BOUND = 24.0
# Regions are axis-aligned boxes written as (x_min, y_min, x_max, y_max).
# The robot starts anywhere inside START_REGION and must finish inside GOAL_REGION. The workspace box runs from the
# lower-left corner of START_REGION to the upper-right corner of GOAL_REGION.
START_REGION = (0, 0, 10, 10)
GOAL_REGION = (90, 90, 100, 100)
# Rectangular obstacles, each one (x_min, y_min, x_max, y_max). Same layout as the generators and the verifier use.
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

# ---- Output (read by common.py) ----
SHOW_PLOT = True        # open the matplotlib window at the end of a run
SAVE_OUTPUTS = True     # also write the figure (and the GIF) into OUTPUT_DIR
OUTPUT_DIR = "Outputs"  # folder (relative to the working directory) for the saved .png / .gif files
MAKE_GIF = True         # render an animated GIF of the solution (a few seconds, needs the Pillow package)
GIF_FPS = 10            # frames per second of the GIF (one frame per time step)

# ---- Constants ----
DEG2RAD = math.pi / 180.0      # multiply degrees by this factor to get radians
# Physical constants (SI, textbook values, used unchanged).
GRAVITY = 9.8                  # m/s^2, gravitational acceleration at the Earth's surface
EARTH_MU = 3.986004418e14      # m^3/s^2, standard gravitational parameter of the Earth
EARTH_RADIUS = 6.371e6         # m, mean radius of the Earth

# =====================================================================================================================
# 2a. SIMPLE model (solved with the Z3 SMT solver in smt_simple.py)
# =====================================================================================================================
# DT = length of one time step; T = number of steps (T = ceil(TIME_BOUND / DT)); the velocity of each axis is limited to
# [-DT, DT] (so one step can move at most DT * DT = 6.25 units per axis).
SIMPLE_DT = 2.5
SIMPLE_T = math.ceil(TIME_BOUND / SIMPLE_DT)
SIMPLE_VMIN, SIMPLE_VMAX = -SIMPLE_DT, SIMPLE_DT

# =====================================================================================================================
# 2b. UNICYCLE model (solved as a MILP in milp_unicycle.py)
# =====================================================================================================================
# DT = time step, T = number of steps.
# DTHETA = width of one heading bin: the MILP cannot evaluate cos/sin, so the heading range is cut into bins and the
# cos/sin of each bin centre is used (this is the approximation the neural-network training does NOT use).
# v in [0, DT] (forward only), omega in [-90, 90] deg/s, heading theta kept in [-22.5, 112.5] deg = three 45-degree bins.
# T = ceil(70 / 3) = 24 steps, like the generator and the unicycle dataset (BOUND 70).
UNICYCLE_DT = 3.0
UNICYCLE_T = math.ceil(UNICYCLE_TIME_BOUND / UNICYCLE_DT)
UNICYCLE_DTHETA = 45 * DEG2RAD
UNICYCLE_VMIN, UNICYCLE_VMAX = 0.0, UNICYCLE_DT
UNICYCLE_WMIN, UNICYCLE_WMAX = -90.0 * DEG2RAD, 90.0 * DEG2RAD
UNICYCLE_THMIN, UNICYCLE_THMAX = -22.5 * DEG2RAD, 112.5 * DEG2RAD

# =====================================================================================================================
# 2c. DOCKING model (2D spacecraft docking, solved as a MILP in milp_docking.py)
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
DOCK_V0 = (0.0, 0.0)           # m/s, initial relative velocity (the chaser starts at rest)
# Hold window: the docking condition (inside the goal region, speed <= VDOCK) must hold in the LAST DOCK_HOLD states
# (>= 1), not only in the very last one. Otherwise the cheapest plan may keep moving inside the goal region and brake
# on the final step, which no time-independent controller can imitate (it does not know which step is the last).
DOCK_HOLD = 5
# Objective (all terms L1, so the problem stays linear):  DT * sum(|ax| + |ay|)   (fuel, i.e. total delta-v in m/s)
#                                                    + W_DIST * sum(|x - xg| + |y - yg|)  (L1 distance to the goal centre).
# With W_DIST = 0 the cheapest trajectory uses the whole horizon (it flies as slowly as allowed). A small distance
# weight makes it fly purposefully and wait in the goal region, which is what a time-independent controller can copy.
DOCK_W_DIST = 0.01

# =====================================================================================================================
# 2d. CARTPOLE model (inverted pendulum on a cart, 'balance while transporting'; milp_cartpole.py)
# =====================================================================================================================
# The cart moves along a 1D track [0, 100] m (x). A pole of length l and point mass m at its tip is hinged on the cart;
# theta is the pole angle measured from UPRIGHT (theta > 0 leans towards +x). The cart must be driven from the start
# region to the goal region (x range of START_REGION / GOAL_REGION) while the pole is kept upright, and the controller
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
# Initial condition. The cart starts anywhere in the x-range of START_REGION (the solver picks the best x).
POLE_V0 = 0.0                  # m/s
POLE_TH0 = 0.1                 # rad, initial tilt (the controller has to catch the pole first)
POLE_W0 = 0.0                  # rad/s
# Terminal condition: the cart is in the x-range of GOAL_REGION, at rest and upright (|v|, |theta|, |omega| bounds).
POLE_TERM_V, POLE_TERM_TH, POLE_TERM_W = 0.1, 0.02, 0.05
# Hold window: the terminal condition must hold in the LAST POLE_HOLD states (>= 1), not only in the final one (same
# reason as DOCK_HOLD: the plan has to come to rest and wait, instead of braking on the very last step).
POLE_HOLD = 12
# Objective (L1): W_EFFORT * sum |F|/FMAX  +  W_DIST * sum |x - xg| / track_length  +  W_TILT * sum |theta| / THMAX,
# i.e. three dimensionless terms. The distance term makes the cart go to the goal instead of using the whole horizon.
# (W_DIST = 1 arrives with margin to the speed and tilt limits; W_DIST >= 3 drives the plan into those limits.)
POLE_W_EFFORT = 1.0
POLE_W_DIST = 1.0
POLE_W_TILT = 1.0
