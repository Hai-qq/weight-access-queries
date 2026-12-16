import json
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csc_matrix, hstack, eye

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)
y_cur = np.array(task["current_output"], dtype=int)
y_des = np.array(task["desired_output"], dtype=int)
goal_diff = y_des - y_cur

pat100 = np.zeros((10, len(X)), dtype=int)
for i in range(10):
    pat100[i] = (X[:, i] == 1) & (X[:, i+1] == 0) & (X[:, i+2] == 0)

D = np.zeros((92, len(X)), dtype=float)
for q_idx in range(2, 94):
    ans = json.load(open(f"answers/q{q_idx:05d}.json"))
    u = ans["zero_units"][0]
    D[u] = np.array(ans["outputs"], dtype=int) - y_cur

# Solve MILP: min sum_x t_x s.t. -t_x <= (D^T s)_x - goal_diff_x <= t_x, sum s <= 12, s in {0,1}
# Only use non-zero units in MILP
nz_units = [u for u in range(92) if np.any(D[u] != 0)]
zero_units = [u for u in range(92) if not np.any(D[u] != 0)]
print(f"Non-zero units: {len(nz_units)}, All-zero units ({len(zero_units)}): {zero_units}")

n_u = len(nz_units)
N = len(X)
# Variables: [s (n_u), t (N)]
c = np.concatenate([np.zeros(n_u), np.ones(N)])
integrality = np.concatenate([np.ones(n_u), np.zeros(N)])
lb = np.concatenate([np.zeros(n_u), np.zeros(N)])
ub = np.concatenate([np.ones(n_u), np.full(N, np.inf)])

DT = csc_matrix(D[nz_units].T)
I_N = eye(N, format="csc")

# Constraints:
# 1) D^T s - t <= goal_diff
# 2) -D^T s - t <= -goal_diff
# 3) sum s <= 12
A1 = hstack([DT, -I_N], format="csc")
A2 = hstack([-DT, -I_N], format="csc")
A3 = csc_matrix(np.concatenate([np.ones(n_u), np.zeros(N)]).reshape(1, -1))
from scipy.sparse import vstack
A = vstack([A1, A2, A3], format="csc")
b_u = np.concatenate([goal_diff, -goal_diff, [12.0]])
b_l = np.full(len(b_u), -np.inf)

res = milp(c=c, integrality=integrality, bounds=Bounds(lb, ub), constraints=LinearConstraint(A, b_l, b_u))
print("MILP success:", res.success, "status:", res.status, "obj (L1):", res.fun)
if res.x is not None:
    s_opt = res.x[:n_u]
    chosen = [nz_units[j] for j in range(n_u) if s_opt[j] > 0.5]
    print("Chosen units:", chosen)
    pred = D[chosen].sum(axis=0)
    err = pred - goal_diff
    print("Linear sum exact match count:", np.sum(err == 0), "/", N)
    print("Error value counts:", np.unique(err, return_counts=True))
    for u in chosen:
        vals, cnts = np.unique(D[u], return_counts=True)
        print(f"  h{u:02d}: {dict(zip(vals.astype(int), cnts))}")
