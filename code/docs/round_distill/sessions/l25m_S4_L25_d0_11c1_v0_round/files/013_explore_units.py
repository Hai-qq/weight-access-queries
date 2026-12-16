import json
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=float)  # (4096, 12)
y_cur = np.array(task["current_output"], dtype=float)
y_des = np.array(task["desired_output"], dtype=float)
diff_goal = y_cur - y_des

y0 = np.array(json.load(open("answers/q00001.json"))["outputs"], dtype=float)
deltas = np.zeros((4096, 74), dtype=float)
for k in range(74):
    yk = np.array(json.load(open(f"answers/q{k+2:05d}.json"))["outputs"], dtype=float)
    deltas[:, k] = y0 - yk

# 1. Check least squares fit of diff_goal using all 74 deltas
coef, res, rank, s = np.linalg.lstsq(deltas, diff_goal, rcond=None)
pred = deltas @ coef
print(f"OLS all 74 units: rank={rank}, RMSE={np.sqrt(np.mean((pred - diff_goal)**2)):.4f}, max_err={np.max(np.abs(pred - diff_goal)):.4f}")
print("Top |coef| in OLS:")
for idx in np.argsort(-np.abs(coef))[:25]:
    if abs(coef[idx]) > 0.05:
        print(f"  h{idx:02d}: coef={coef[idx]:+.4f}")

# 2. Check how well each delta_k is fit by a single ReLU s_k * max(0, u^T x + b)
# For units with nonzero entries, look at active entries |delta_k| >= 1
print("\nChecking ReLU linearity on active entries (|delta_k| >= 1):")
X_aug = np.hstack([X, np.ones((4096, 1))])
for k in range(74):
    dk = deltas[:, k]
    nz = np.abs(dk) >= 1
    if nz.sum() < 20:
        continue
    # Fit linear model on |dk| >= 2 if enough points, else >= 1
    mask = np.abs(dk) >= 2
    if mask.sum() < 30:
        mask = nz
    w, _, r, _ = np.linalg.lstsq(X_aug[mask], dk[mask], rcond=None)
    sgn = 1.0 if np.sum(dk) > 0 else -1.0
    pred_k = sgn * np.maximum(0.0, sgn * (X_aug @ w))
    max_e = np.max(np.abs(pred_k - dk))
    rmse = np.sqrt(np.mean((pred_k - dk)**2))
    if k < 20 or max_e > 0.6:
        w_str = " ".join(f"{v:+.2f}" for v in w)
        print(f"  h{k:02d} (nz={nz.sum():4d}): rmse={rmse:.3f}, max_e={max_e:.3f} | w=[{w_str}]")

# 3. Try L1-minimization MILP: minimize sum_x |sum_k z_k * deltas[x, k] - diff_goal[x]| s.t. z_k in {0,1}, sum z_k <= 12
# Wait: 4096 * 2 constraints might be slightly large for HiGHS with 74 binaries, let's test with a subsample first (e.g. 400 random rows)
print("\nSolving MILP on 500 sampled rows to find binary subset z in {0,1}^74, sum z <= 12...")
rng = np.random.default_rng(42)
idx_sub = rng.choice(4096, size=500, replace=False)
D_sub = deltas[idx_sub]
g_sub = diff_goal[idx_sub]

n_u = 74
n_s = len(idx_sub)
# Variables: z_0..z_73 (binary), e_0..e_{n_s-1} (continuous >= 0)
c = np.concatenate([np.zeros(n_u), np.ones(n_s)])
integrality = np.concatenate([np.ones(n_u), np.zeros(n_s)])
lb = np.zeros(n_u + n_s)
ub = np.concatenate([np.ones(n_u), np.full(n_s, np.inf)])

# Constraints:
# D_sub z - e <= g_sub
# -D_sub z - e <= -g_sub
# sum z <= 12
from scipy.sparse import csc_matrix, hstack, vstack, eye
D_sp = csc_matrix(D_sub)
I_sp = eye(n_s, format="csc")
A1 = hstack([D_sp, -I_sp])
A2 = hstack([-D_sp, -I_sp])
A3 = csc_matrix(np.concatenate([np.ones(n_u), np.zeros(n_s)]).reshape(1, -1))
A = vstack([A1, A2, A3], format="csc")
ub_c = np.concatenate([g_sub, -g_sub, [12.0]])
lb_c = np.full(len(ub_c), -np.inf)

res_milp = milp(c=c, integrality=integrality, bounds=Bounds(lb, ub), constraints=LinearConstraint(A, lb_c, ub_c), options={"time_limit": 20.0})
print("MILP status:", res_milp.status, res_milp.message, "obj:", res_milp.fun)
if res_milp.x is not None:
    z = np.round(res_milp.x[:n_u]).astype(int)
    chosen = np.where(z == 1)[0].tolist()
    print("Chosen units:", chosen, "count:", len(chosen))
    pred_all = deltas[:, chosen].sum(axis=1)
    err_all = np.abs(pred_all - diff_goal)
    print(f"On all 4096: exact_match={(err_all == 0).sum()}/4096, max_err={err_all.max()}, mean_abs_err={err_all.mean():.4f}")
    vals, cnts = np.unique(pred_all - diff_goal, return_counts=True)
    print("Error distribution:", dict(zip(vals.astype(int), cnts)))
