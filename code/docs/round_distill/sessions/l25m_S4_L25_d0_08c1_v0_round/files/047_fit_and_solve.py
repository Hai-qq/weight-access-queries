import json
import numpy as np
from scipy.optimize import least_squares, milp, LinearConstraint, Bounds

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=float)
y_curr = np.array(task["current_output"], dtype=int)
y_des = np.array(task["desired_output"], dtype=int)
diff_goal = (y_curr - y_des).astype(float)

data = np.load("recon.npz")
F_hat = data["F_hat"]     # (89, 4096)
eps_hat = data["eps_hat"] # (4096,)

A_X = np.column_stack([X, np.ones(len(X))])

# Fit single ReLU s_u * max(0, w^T x + b) to each F_hat[u]
F_relu = np.zeros_like(F_hat)
params = []
relu_errs = []

for u in range(89):
    f = F_hat[u]
    sign = 1.0 if np.mean(f) >= 0 else -1.0
    target = sign * f  # should be >= 0
    # Initialize with linear fit on points where target > 0.15 (or all points if always positive)
    mask = target > max(0.15, 0.15 * np.max(target))
    if mask.sum() < 20:
        mask = np.ones(len(X), dtype=bool)
    c0, _, _, _ = np.linalg.lstsq(A_X[mask], target[mask], rcond=None)
    # Refine with alternating least squares / scipy least_squares
    def res_fn(p):
        return np.maximum(0.0, A_X @ p) - target
    def jac_fn(p):
        z = A_X @ p
        return A_X * (z > 0)[:, None]
    opt = least_squares(res_fn, c0, jac=jac_fn, max_nfev=200)
    p = opt.x
    pred = sign * np.maximum(0.0, A_X @ p)
    err = np.std(f - pred)
    # Also try opposite sign just in case
    F_relu[u] = pred
    params.append((sign, p))
    relu_errs.append((err, u))

relu_errs.sort(reverse=True)
print("Top 15 ReLU fit std errors (should ALL be ~0.038 = OLS noise floor!):")
for err, u in relu_errs[:15]:
    print(f"  h{u:2d}: std_err={err:.4f}, range=[{F_relu[u].min():+.3f}, {F_relu[u].max():+.3f}]")
print(f"Median ReLU fit std_err: {np.median([e for e,_ in relu_errs]):.4f}")

# Check sum of F_relu vs y_curr + eps_hat!
sum_relu = F_relu.sum(axis=0)
c_bias = np.mean((y_curr + eps_hat) - sum_relu)
y_recon = sum_relu + c_bias
eps_from_relu = y_recon - y_curr
print(f"\nOutput bias c = {c_bias:.5f}")
print(f"std(eps_from_relu - eps_hat) = {np.std(eps_from_relu - eps_hat):.5f}")
print(f"eps_from_relu: min={eps_from_relu.min():.4f}, max={eps_from_relu.max():.4f}, std={eps_from_relu.std():.4f}")
print(f"Match round(y_recon) == y_curr: {np.mean(np.round(y_recon) == y_curr)*100:.3f}% ({np.sum(np.round(y_recon) == y_curr)}/4096)")

# Quick check: L1/L2 regression of diff_goal on F_relu!
coef_g, _, _, _ = np.linalg.lstsq(F_relu.T, diff_goal, rcond=None)
pred_g = F_relu.T @ coef_g
print(f"\nUnconstrained OLS of diff_goal on F_relu: max_err={np.max(np.abs(diff_goal - pred_g)):.4f}, std_err={np.std(diff_goal - pred_g):.4f}")
# Print units with |coef_g| > 0.1
print("Units with |coef_g| > 0.1 in OLS of diff_goal:")
for u in np.argsort(-np.abs(coef_g)):
    if abs(coef_g[u]) > 0.1:
        print(f"  h{u:2d}: coef={coef_g[u]:+.4f} | range=[{F_relu[u].min():+.3f}, {F_relu[u].max():+.3f}]")

# Also check OLS of (diff_goal + eps_from_relu) on F_relu!
target_exact = diff_goal + eps_from_relu
coef_e, _, _, _ = np.linalg.lstsq(F_relu.T, target_exact, rcond=None)
pred_e = F_relu.T @ coef_e
print(f"\nUnconstrained OLS of (diff_goal + eps) on F_relu: max_err={np.max(np.abs(target_exact - pred_e)):.4f}, std_err={np.std(target_exact - pred_e):.4f}")
print("Units with |coef_e| > 0.1 in OLS of (diff_goal + eps):")
for u in np.argsort(-np.abs(coef_e)):
    if abs(coef_e[u]) > 0.1:
        print(f"  h{u:2d}: coef={coef_e[u]:+.4f} | range=[{F_relu[u].min():+.3f}, {F_relu[u].max():+.3f}]")

np.savez("recon_relu.npz", F_relu=F_relu, eps_relu=eps_from_relu, c_bias=c_bias)
