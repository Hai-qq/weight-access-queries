import glob
import json
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=float)
y_curr = np.array(task["current_output"], dtype=int)
y_des = np.array(task["desired_output"], dtype=int)
target_mask = np.array(task["target_mask"], dtype=bool)
diff_goal = (y_curr - y_des).astype(float)

files = sorted(glob.glob("answers/q*.json"))
print(f"Loaded {len(files)} query results")

Q = len(files)
M = np.zeros((Q, 90), dtype=float)
D = np.zeros((Q, len(X)), dtype=float)

for r, fp in enumerate(files):
    q = json.load(open(fp))
    for u in q["zero_units"]:
        M[r, u] = 1.0
    M[r, 89] = -1.0
    D[r] = y_curr - np.array(q["outputs"], dtype=float)

# OLS solve
Theta, _, _, _ = np.linalg.lstsq(M, D, rcond=None)
F_hat = Theta[:89]   # (89, 4096)
eps_hat = Theta[89]  # (4096,)

R = M @ Theta - D
print(f"Residual stats: std={np.std(R):.4f}, max|R|={np.max(np.abs(R)):.4f}, p99.9={np.percentile(np.abs(R), 99.9):.4f}, frac(|R|>0.55)={np.mean(np.abs(R) > 0.55):.6f}")
print(f"eps_hat stats: min={eps_hat.min():.4f}, max={eps_hat.max():.4f}, mean={eps_hat.mean():.4f}, std={eps_hat.std():.4f}")

# Check sum of all F_hat vs y_curr + eps_hat
sum_F = F_hat.sum(axis=0)
diff_sum = (y_curr + eps_hat) - sum_F
print(f"(y_curr + eps_hat) - sum(F_hat): mean={diff_sum.mean():.4f} (output bias c!), std={diff_sum.std():.4f}, range=[{diff_sum.min():.4f}, {diff_sum.max():.4f}]")

# Check each unit's stats: min, max, mean, std, and linear-in-X R^2
A_X = np.column_stack([X, np.ones(len(X))])
print("\n=== Reconstructed F_hat[u] summary (sorted by nonlinearity = std of residual from linear-in-X) ===")
unit_info = []
for u in range(89):
    f = F_hat[u]
    c_lin, _, _, _ = np.linalg.lstsq(A_X, f, rcond=None)
    lin_res = f - A_X @ c_lin
    nonlin = float(np.std(lin_res))
    corr_g = float(np.corrcoef(f, diff_goal)[0, 1]) if np.std(f) > 1e-6 else 0.0
    unit_info.append((nonlin, u, f.min(), f.max(), f.mean(), f.std(), corr_g))

unit_info.sort(reverse=True)
for nonlin, u, mn, mx, mu, sd, cg in unit_info[:45]:
    print(f"h{u:2d}: nonlin={nonlin:.4f} | range=[{mn:+7.3f}, {mx:+7.3f}] mean={mu:+6.3f} std={sd:.3f} | corr_goal={cg:+.3f}")

print("... (bottom 44 units):")
for nonlin, u, mn, mx, mu, sd, cg in unit_info[45:]:
    print(f"h{u:2d}: nonlin={nonlin:.4f} | range=[{mn:+7.3f}, {mx:+7.3f}] mean={mu:+6.3f} std={sd:.3f} | corr_goal={cg:+.3f}")

# Save reconstructed arrays for further work
np.savez("recon.npz", F_hat=F_hat, eps_hat=eps_hat)
