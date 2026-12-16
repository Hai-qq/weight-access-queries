import json
import numpy as np
from pathlib import Path
from scipy.optimize import milp, LinearConstraint, Bounds

task = json.loads(Path("task.json").read_text())
X = np.array(task["inputs"], dtype=float)  # (4096, 12)
cur = np.array(task["current_output"], dtype=int)
des = np.array(task["desired_output"], dtype=int)
diff_goal = (cur - des).astype(float)  # pat_011

files = sorted(Path("answers").glob("q*.json"))
print(f"Loaded {len(files)} answer files.")

A_rows = []
D_rows = []
Y_rows = []
for f in files:
    p = json.loads(f.read_text())
    out = np.array(p["outputs"], dtype=float)
    row = np.zeros(90, dtype=float)
    for u in p["zero_units"]:
        row[u] = 1.0
    A_rows.append(row)
    Y_rows.append(out)
    D_rows.append(cur - out)

A = np.array(A_rows)  # (Q, 90)
D = np.array(D_rows)  # (Q, 4096)
Y = np.array(Y_rows)  # (Q, 4096)

# Solve [A, -1] @ [C; r^T] ≈ D
M = np.hstack([A, -np.ones((A.shape[0], 1))])
Theta, *_ = np.linalg.lstsq(M, D, rcond=None)
C = Theta[:90, :]   # (90, 4096)
r = Theta[90, :]    # (4096,)

# Check reconstruction error on ALL queries!
pred_Y = cur[None, :] + r[None, :] - A @ C
match_rate = np.mean(np.round(pred_Y) == Y)
max_abs_res = np.max(np.abs(pred_Y - Y))
print(f"Raw OLS reconstruction: exact rounded match = {match_rate:.6f} ({np.sum(np.round(pred_Y) != Y)} mismatches / {Y.size}), max |pred - Y| = {max_abs_res:.4f}")
print(f"r stats: min={r.min():.4f}, max={r.max():.4f}, std={r.std():.4f}")

# Check unit norms & signs & ranges
print("\nUnit summary from OLS C:")
for k in range(90):
    ck = C[k]
    print(f"h{k:2d}: min={ck.min():+6.3f} max={ck.max():+6.3f} mean={ck.mean():+6.3f} l2={np.linalg.norm(ck)/64:5.3f}")

# Check continuous OLS of diff_goal + r on C!
coef, *_ = np.linalg.lstsq(C.T, diff_goal + r, rcond=None)
pred_g = C.T @ coef
print("\nContinuous OLS (C.T @ coef ≈ diff_goal + r):")
print(f"  RMSE = {np.sqrt(np.mean((pred_g - (diff_goal + r))**2)):.6f}, max_err = {np.max(np.abs(pred_g - (diff_goal + r))):.6f}")
order = np.argsort(-np.abs(coef))
print("  Top 25 coefficients:")
for idx in order[:25]:
    print(f"    h{idx:2d}: coef = {coef[idx]:+8.4f}  (range [{C[idx].min():+6.2f}, {C[idx].max():+6.2f}])")

# Also check OLS of diff_goal (without r) on C!
coef2, *_ = np.linalg.lstsq(C.T, diff_goal, rcond=None)
pred_g2 = C.T @ coef2
print("\nContinuous OLS (C.T @ coef ≈ diff_goal):")
print(f"  RMSE = {np.sqrt(np.mean((pred_g2 - diff_goal)**2)):.6f}, max_err = {np.max(np.abs(pred_g2 - diff_goal)):.6f}")
order2 = np.argsort(-np.abs(coef2))
print("  Top 25 coefficients:")
for idx in order2[:25]:
    print(f"    h{idx:2d}: coef = {coef2[idx]:+8.4f}  (range [{C[idx].min():+6.2f}, {C[idx].max():+6.2f}])")

# Save C and r for fast downstream scripts
np.savez("ols_cr.npz", C=C, r=r)
