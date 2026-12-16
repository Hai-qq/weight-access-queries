import json
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)
y_curr = np.array(task["current_output"], dtype=int)
y_des = np.array(task["desired_output"], dtype=int)
target_mask = np.array(task["target_mask"], dtype=bool)
diff_goal = y_curr - y_des

deltas = np.zeros((89, len(X)), dtype=int)
for u in range(89):
    q = json.load(open(f"answers/q{u+2:05d}.json"))
    deltas[u] = y_curr - np.array(q["outputs"], dtype=int)

# 1. Check correlation of each unit's delta with each input bit x0..x11
# and also check if delta != 0 is cleanly determined by a few bits or linear threshold
print("=== Checking input-bit dependence for ALL 89 units ===")
for u in range(89):
    d = deltas[u]
    nnz = np.count_nonzero(d)
    if nnz == 0:
        print(f"h{u:2d}: DEAD (0)")
        continue
    # For each bit i, check mean(x_i | d != 0)
    mask = (d != 0)
    bit_means = X[mask].mean(axis=0)
    # Find bits strongly skewed (==0, ==1, or far from 0.5)
    fixed = []
    for i in range(12):
        if bit_means[i] == 0.0:
            fixed.append(f"x{i}=0")
        elif bit_means[i] == 1.0:
            fixed.append(f"x{i}=1")
        elif abs(bit_means[i] - 0.5) > 0.15:
            fixed.append(f"x{i}:{bit_means[i]:.2f}")
    # Also check OLS of d on [1, X] restricted to mask
    A = np.column_stack([np.ones(mask.sum()), X[mask]])
    coef, _, _, _ = np.linalg.lstsq(A, d[mask], rcond=None)
    pred_m = A @ coef
    max_err = np.max(np.abs(d[mask] - pred_m))
    r2 = 1 - np.var(d[mask] - pred_m) / (np.var(d[mask]) + 1e-12)
    # Check correlation with diff_goal
    mean_goal = diff_goal[mask].mean()
    print(f"h{u:2d}: nnz={nnz:4d} [{d.min():3d},{d.max():2d}] goal_avg={mean_goal:.2f} | lin_err={max_err:.2f} | {', '.join(fixed)}")
