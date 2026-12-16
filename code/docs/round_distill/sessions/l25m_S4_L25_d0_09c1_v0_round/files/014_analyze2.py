import json
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=np.int32)
curr = np.array(task["current_output"], dtype=np.int32)
des = np.array(task["desired_output"], dtype=np.int32)
goal = des - curr  # pat_000(x)

y0 = np.array(json.load(open("answers/q00001.json"))["outputs"], dtype=np.int32)
D = np.zeros((89, 4096), dtype=np.int32)
for u in range(89):
    yu = np.array(json.load(open(f"answers/q{u+2:05d}.json"))["outputs"], dtype=np.int32)
    D[u] = yu - y0

# Check least squares fit of goal on D.T
coef, _, _, _ = np.linalg.lstsq(D.T, goal, rcond=None)
pred = D.T @ coef
print("Unconstrained LSQ RMSE:", np.sqrt(np.mean((pred - goal)**2)), "max err:", np.max(np.abs(pred - goal)))
idx = np.argsort(-np.abs(coef))
print("Top 25 LSQ coefficients:")
for i in idx[:25]:
    print(f"  h{i:02d}: coef={coef[i]:+.4f}  nz={np.count_nonzero(D[i]):4d}  min={D[i].min():3d} max={D[i].max():3d}  corr={np.corrcoef(D[i], goal)[0,1] if D[i].std()>0 else 0:+.3f}")

# Check greedy selection with binary {0, 1} weights (up to 12 units)
selected = []
cur_sum = np.zeros(4096, dtype=np.float64)
print("\nGreedy binary subset selection (minimizing L2 to goal):")
for step in range(15):
    best_u = None
    best_err = np.inf
    for u in range(89):
        if u in selected:
            continue
        err = np.sum((cur_sum + D[u] - goal)**2)
        if err < best_err:
            best_err = err
            best_u = u
    selected.append(best_u)
    cur_sum += D[best_u]
    exact = np.sum(cur_sum == goal)
    maxe = np.max(np.abs(cur_sum - goal))
    print(f"  step {step+1:2d}: add h{best_u:02d} -> L2={np.sqrt(best_err/4096):.4f}, exact={exact}/4096, max_err={maxe:.1f}")

# Also check binary subset via L1-minimizing or L2-minimizing MILP? Let's first check linear regression of each unit's D[u] on X to understand what each unit computes!
print("\nInspecting top positive-corr units (h01, h08, h56, h83):")
for u in [1, 8, 56, 83]:
    # Fit D[u] on X where D[u] > 0
    pos = D[u] > 0
    A = np.hstack([X, np.ones((4096, 1))])
    w, _, _, _ = np.linalg.lstsq(A[pos], D[u][pos], rcond=None)
    pred_pos = np.maximum(0, A @ w)
    print(f"  h{u:02d} (nz={pos.sum()}): relu_fit RMSE={np.sqrt(np.mean((pred_pos - D[u])**2)):.4f}, max_err={np.max(np.abs(pred_pos - D[u])):.3f}")
    print("    w =", np.round(w, 2))
