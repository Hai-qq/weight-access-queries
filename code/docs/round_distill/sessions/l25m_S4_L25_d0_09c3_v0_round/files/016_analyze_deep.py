import json
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)
y_cur = np.array(task["current_output"], dtype=int)
y_des = np.array(task["desired_output"], dtype=int)
target_mask = np.array(task["target_mask"], dtype=bool)
diff_goal = y_des - y_cur

pat000 = np.array([((X[:, i] == 0) & (X[:, i+1] == 0) & (X[:, i+2] == 0)).astype(int) for i in range(10)])
pat010 = np.array([((X[:, i] == 0) & (X[:, i+1] == 1) & (X[:, i+2] == 0)).astype(int) for i in range(10)])
adj11  = np.array([((X[:, i] == 1) & (X[:, i+1] == 1)).astype(int) for i in range(11)])
pat100 = np.array([((X[:, i] == 1) & (X[:, i+1] == 0) & (X[:, i+2] == 0)).astype(int) for i in range(10)])
pat011 = np.array([((X[:, i] == 0) & (X[:, i+1] == 1) & (X[:, i+2] == 1)).astype(int) for i in range(10)])
pat001 = np.array([((X[:, i] == 0) & (X[:, i+1] == 0) & (X[:, i+2] == 1)).astype(int) for i in range(10)])

y0 = np.array(json.load(open("answers/q00001.json"))["outputs"], dtype=int)
deltas = np.array([np.array(json.load(open(f"answers/q{k+2:05d}.json"))["outputs"], dtype=int) - y0 for k in range(89)])

# 1. Inspect the top units correlated with diff_goal or any pat000 window
print("=== Units with highest correlation to diff_goal or any pat000 window ===")
for k in range(89):
    dk = deltas[k]
    if np.count_nonzero(dk) == 0:
        continue
    c_goal = np.corrcoef(dk, diff_goal)[0, 1]
    c_w = [np.corrcoef(dk, pat000[i])[0, 1] for i in range(10)]
    if abs(c_goal) > 0.25 or max(abs(c) for c in c_w) > 0.4:
        w_str = " ".join([f"w{i}:{c_w[i]:+.2f}" for i in range(10) if abs(c_w[i]) > 0.2])
        prot_nz = np.count_nonzero(dk[~target_mask])
        print(f"h{k:02d}: c_goal={c_goal:+.3f} nz={np.count_nonzero(dk):4d} prot_nz={prot_nz:4d} min={dk.min():+3d} max={dk.max():+3d} | {w_str}")

# 2. Check least squares fit of diff_goal using all 89 deltas
coef, res, rank, s = np.linalg.lstsq(deltas.T, diff_goal, rcond=None)
pred = deltas.T @ coef
print("\n=== Unconstrained OLS of diff_goal on all 89 deltas ===")
print(f"RMSE: {np.sqrt(np.mean((pred - diff_goal)**2)):.4f}, max_err: {np.max(np.abs(pred - diff_goal)):.4f}")
top_idx = np.argsort(-np.abs(coef))[:20]
for idx in top_idx:
    print(f"  h{idx:02d}: coef={coef[idx]:+.4f} nz={np.count_nonzero(deltas[idx]):4d} prot_nz={np.count_nonzero(deltas[idx][~target_mask]):4d}")

# 3. Check binary (0/1) subset matching via OLS / NNLS / MILP? Let's use scipy.optimize.milp!
from scipy.optimize import milp, LinearConstraint, Bounds

# Try minimizing L1 error of sum_{k} z_k * deltas[k] - diff_goal with z_k in {0, 1}, sum z_k <= 12
# Too many 4096 vars? Wait: 4096 rows -> 89 + 4096 vars is actually easy for HiGHS, or let's try L2 via OMP / LASSO / rounding first, and also check each unit's exact dependence on X!
print("\n=== Detailed look at units with prot_nz == 0 or small prot_nz (< 100) and positive values ===")
cands = [k for k in range(89) if np.count_nonzero(deltas[k]) > 0 and deltas[k].min() >= 0 and np.count_nonzero(deltas[k][~target_mask]) < 200]
print("Candidates (non-neg, prot_nz < 200):", cands)

# For each candidate, fit linear model on nonzero entries to see which x_i it depends on!
for k in cands:
    dk = deltas[k]
    nz = dk > 0
    # Compute correlation with each bit x_0..x_11
    bit_corrs = [np.corrcoef(dk, X[:, j])[0, 1] for j in range(12)]
    sig_bits = [(j, round(bit_corrs[j], 2)) for j in range(12) if abs(bit_corrs[j]) > 0.1]
    # Also OLS on active set
    A = np.column_stack([X[nz], np.ones(nz.sum())])
    w, _, _, _ = np.linalg.lstsq(A, dk[nz], rcond=None)
    err = np.max(np.abs(A @ w - dk[nz]))
    print(f"h{k:02d}: nz={nz.sum():4d} prot_nz={np.count_nonzero(dk[~target_mask]):3d} max={dk.max()} sig_bits={sig_bits}")
    print(f"     active OLS max_err={err:.3f} w={np.round(w, 2).tolist()}")
