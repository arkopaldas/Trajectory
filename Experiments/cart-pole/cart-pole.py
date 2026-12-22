import numpy as np
from scipy.signal import cont2discrete

# Step 1. Linearize the Cart-Pole Dynamics

# mp = mass of the pole
# lp = length of the pole
# I  = momentum inertia of the pendulum
# xacc  = The cart's acceleration magnitude
# mu  = It is the pendulum's rotational (angular) friction coefficient, i.e. the viscous damping at the pivot where the pole attaches to the cart.
# g  = Acceleration due to gravity.
 
mp, lp, I, xacc, mu, g = 0.08, 0.41, 10.5e-3, 2.0, 2.1e-3, 9.8
a = mp*lp*g/I
b = mp*lp*xacc/I
c = mu/I

A = np.array([[0,1,0,0],[0,0,0,0],[0,0,0,1],[0,0,a,-c]])
B = np.array([[0],[xacc],[0],[-b]])
Ad, Bd, *_ = cont2discrete((A, B, np.eye(4), np.zeros((4,1))), dt=0.02, method='zoh')
print(Ad, Bd, sep="\n")

#  Step 2. Frame an optimization problem to search for a sequence of states that satisfy:
#   i) The dynamics of cart-pole.  
#  ii) Begins from a start region and every state is a standing pole position with angle less than THETA_MAX
# iii) An objective function whose minimization implies a balanced pole.   

# Decision variables: states s_0..s_N and inputs u_0..u_{N-1}
#   s = [x, x_dot, theta, theta_dot], theta = 0 is upright, u is in [-1, 1]
#
#   minimize    sum_{k<N} (s_k' Q s_k + R u_k^2)  +  s_N' P s_N
#   subject to  s_{k+1} = Ad s_k + Bd u_k          (i)  dynamics
#               s_0 = given point of start region  (ii) start
#               |theta_k| <= THETA_MAX             (ii) pole stays standing
#               |x_k| <= X_MAX,  |u_k| <= 1        physical limits
#               |x_k|, |theta_k|, |theta_dot_k| <= TOL   for t in [8 s, 10 s]

import itertools
import cvxpy as cp
from scipy.linalg import solve_discrete_are

DT = 0.02
N = round(10 / DT)                        # 500 steps = 10 s
K_SETTLE = round(8 / DT)                  # step 400 = 8 s
TOL = 0.001
SETTLED = [0, 2, 3]                       # x, theta, theta_dot
THETA_MAX = np.deg2rad(12)
X_MAX = 0.5                               # m, assumed track half-length
START = np.array([0.1, 0.05, 0.1, 0.05])   # start region: |s_0| <= START

# The initial set is defined by (x1, x2, x3, x4 ) in  [-0.1, 0.1] x [-0.05, 0.05] x [-0.1, 0.1] x [-0.05, 0.05]

Q = np.diag([1.0, 0.1, 10.0, 0.1])        # (iii) penalize distance from upright, centered
R = np.array([[0.1]])                     #       and control effort
P = solve_discrete_are(Ad, Bd, Q, R)      # cost-to-go after step N (ignores the limits)
P = (P + P.T) / 2

s = cp.Variable((N + 1, 4))
u = cp.Variable((N, 1))
s0 = cp.Parameter(4)

cost = cp.quad_form(s[N], cp.psd_wrap(P))
for k in range(N):
    cost += cp.quad_form(s[k], Q) + cp.quad_form(u[k], R)

constraints = [
    s[0] == s0,
    s[1:] == s[:-1] @ Ad.T + u @ Bd.T,
    cp.abs(s[:, 2]) <= THETA_MAX,
    cp.abs(s[:, 0]) <= X_MAX,
    cp.abs(u) <= 1,
    cp.abs(s[K_SETTLE:, SETTLED]) <= TOL,     # settling requirement, k = 400..500
]
#Specification: After a settling time of 8 seconds the controller is able to stabilize the pendulum
#( (x3, x4) in [-0.001, 0.001]^2) in the middle of the rail (x1 in [↑0.001, 0.001]):
#for all t in [8s, 10s] : x1, x3, x4 in [-0.001, 0.001]^3

problem = cp.Problem(cp.Minimize(cost), constraints)

# The constraints are linear, so if all 16 corners of the start box are feasible,
# every start state inside the box is feasible too.
results = []
for signs in itertools.product([-1, 1], repeat=4):
    s0.value = START * np.array(signs)
    problem.solve(solver=cp.CLARABEL)
    if problem.status != cp.OPTIMAL:
        print("FAILED", s0.value, problem.status)
        continue
    results.append((np.abs(s.value[:, 2]).max(), np.abs(s.value[:, 0]).max(),
                    np.abs(u.value).max(), np.abs(s.value[K_SETTLE:, SETTLED]).max()))

r = np.array(results)
print(f"feasible corners: {len(r)}/16")
if len(r):
    print(f"max |theta| {np.rad2deg(r[:,0].max()):.2f} deg, max |x| {r[:,1].max():.3f} m, "
          f"max |u| {r[:,2].max():.3f}, max |x, theta, theta_dot| on 8-10 s {r[:,3].max():.2e}")

# Generate Data-points by sampling from the start region

