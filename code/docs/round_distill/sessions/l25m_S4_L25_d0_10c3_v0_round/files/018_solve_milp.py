import json
import glob
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds, nnls

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=np.int32)
y_cur = np.array(task["current_output"], dtype=np.int32)
y_des = np.array(task["desired_output"], dtype=np.int32)
diff_target = (y_cur - y_des).astype(np.float64)

D = np.zeros((4096, 90), dtype=np.float64)
for path in sorted(glob.glob("answers/q*.json")):
    d = json.load(open(path))
    if len(d["zero_units"]) == 1:
        k = d["zero_units"][0]
        D[:, k] = y_cur - np.array(d["outputs"], dtype=np.int32)

# 1. Check ordinary least squares of diff_target on D
coef, residuals, rank, s = np.linalg.lstsq(D, diff_target, rcond=None)
pred = D @ coef
print(f"OLS R^2: {1 - np.sum((diff_target - pred)**2)/np.sum((diff_target - diff_target.mean())**2):.6f}, max err: {np.max(np.abs(diff_target - pred)):.4f}")
print("Top |coef| units in OLS:")
for k in np.argsort(-np.abs(coef))[:25]:
    if abs(coef[k]) > 0.05:
        print(f"  h{k:2d}: coef={coef[k]:+.4f}, nz={np.count_nonzero(D[:,k]):4d}, min={D[:,k].min():+.0f}, max={D[:,k].max():+.0f}")

# 2. Check nonnegative / bounded [0,1] LP relaxation or L1 minimization with s in {0,1}
# Minimize sum_i | (D s)_i - diff_target_i | subject to s_k in {0, 1}, sum s_k <= 12
# Wait: 4096 constraints is slightly large for exact MILP if slow, let's subsample or test speed!
# Actually, let's first try on a random subset of 400 inputs, or check if MILP on all 4096 is fast with scipy HiGHS.
# Better: first check correlation / L1 on 512 sampled inputs, or just run LP relaxation on 1000 inputs.
rng = np.random.default_rng(0)
idx = rng.choice(4096, size=400, replace=False)
Ds = D[idx]
ts = diff_target[idx]
m = len(idx)

# Variables: s (90 binary), e (m continuous >= 0)
# Constraints: Ds @ s - e <= ts  and  -Ds @ s - e <= -ts, sum(s) <= 12
from scipy.sparse import hstack, vstack, eye, csc_matrix, csr_matrix

n = 90
c = np.concatenate([np.zeros(n), np.ones(m)])
integrality = np.concatenate([np.ones(n), np.zeros(m)])
lb = np.zeros(n + m)
ub = np.concatenate([np.ones(n), np.full(m, np.inf)])

Ds_sp = csc_matrix(Ds)
I_m = eye(m, format="csc")
ones_n = csc_matrix(np.ones((1, n)))
zeros_m = csc_matrix((1, m))

A = vstack([
    hstack([Ds_sp, -I_m]),
    hstack([-Ds_sp, -I_m]),
    hstack([ones_n, zeros_m]),
], format="csc")

u_con = np.concatenate([ts, -ts, [12.0]])
l_con = np.full_like(u_con, -np.inf)

res = milp(c=c, integrality=integrality, bounds=Bounds(lb, ub), constraints=LinearConstraint(A, l_con, u_con))
print("\nMILP (400 pts, L1, <=12 units):", res.message, "status:", res.status)
if res.x is not None:
    s_sol = np.round(res.x[:n]).astype(int)
    chosen = np.where(s_sol == 1)[0].tolist()
    err_all = D[:, chosen].sum(axis=1) - diff_target
    print(f"Chosen ({len(chosen)}): {chosen}")
    print(f"On ALL 4096 pts: mean|err|={np.mean(np.abs(err_all)):.4f}, max|err|={np.max(np.abs(err_all)):.4f}, exact_0={np.sum(err_all == 0)}/4096, |err|<=1={np.sum(np.abs(err_all) <= 1)}/4096")
    vals, cnts = np.unique(err_all, return_counts=True)
    print("Error distribution:", dict(zip(vals.astype(int).tolist(), cnts.tolist())))
