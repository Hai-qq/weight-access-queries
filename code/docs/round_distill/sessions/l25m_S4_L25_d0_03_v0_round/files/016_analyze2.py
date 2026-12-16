import json
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds, lsq_linear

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

# 1. Least squares with bounds [0, 1] for s in R^92: D^T s ~= goal_diff
res = lsq_linear(D.T, goal_diff, bounds=(0, 1))
print("Continuous [0,1] LSQ residual norm:", np.linalg.norm(D.T @ res.x - goal_diff))
print("Max abs residual:", np.max(np.abs(D.T @ res.x - goal_diff)))
idx = np.argsort(-res.x)
print("Top units in continuous [0,1] LSQ:")
for u in idx[:25]:
    if res.x[u] > 0.05:
        print(f"  h{u:02d}: coef={res.x[u]:.4f}, nz={np.count_nonzero(D[u])}, min={D[u].min():.0f}, max={D[u].max():.0f}")

# 2. Try unconstrained least squares on non-zero units
nz_units = [u for u in range(92) if np.any(D[u] != 0)]
coef_unc, _, _, _ = np.linalg.lstsq(D[nz_units].T, goal_diff, rcond=None)
print("\nUnconstrained LSQ residual norm:", np.linalg.norm(D[nz_units].T @ coef_unc - goal_diff))
order = np.argsort(-np.abs(coef_unc))
print("Top units in unconstrained LSQ:")
for j in order[:25]:
    u = nz_units[j]
    if abs(coef_unc[j]) > 0.05:
        print(f"  h{u:02d}: coef={coef_unc[j]:+.4f}, nz={np.count_nonzero(D[u])}, min={D[u].min():.0f}, max={D[u].max():.0f}")

# 3. For each pat100[i], check which units are active primarily on pat100[i] or have strong overlap
print("\nPer pat100[i] analysis:")
for i in range(10):
    p = pat100[i].astype(bool)
    print(f"\n--- pat100[{i}] (x{i}=1, x{i+1}=0, x{i+2}=0, count=512) ---")
    scores = []
    for u in range(92):
        d = D[u]
        if not np.any(d): continue
        mean_in = d[p].mean()
        mean_out = d[~p].mean()
        diff = mean_in - mean_out
        scores.append((abs(diff), diff, u, mean_in, mean_out, (d[p]!=0).sum(), (d[~p]!=0).sum()))
    scores.sort(reverse=True)
    for _, diff, u, mi, mo, cin, cout in scores[:8]:
        print(f"  h{u:02d}: mean_in={mi:+.3f} (nz={cin:3d}/512), mean_out={mo:+.3f} (nz={cout:4d}/3584), diff={diff:+.3f}")
