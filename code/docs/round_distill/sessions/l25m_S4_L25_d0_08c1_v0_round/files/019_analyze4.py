import json
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=float)
y_curr = np.array(task["current_output"], dtype=int)
y_des = np.array(task["desired_output"], dtype=int)
diff_goal = y_curr - y_des

deltas = np.zeros((89, len(X)), dtype=int)
for u in range(89):
    q = json.load(open(f"answers/q{u+2:05d}.json"))
    deltas[u] = y_curr - np.array(q["outputs"], dtype=int)

# Fit linear model on mask (|d| >= 1, or |d| >= 2 for big units)
print("=== Linear fits on big units (using |d| >= 2 to avoid boundary) ===")
residuals = []
for u in range(89):
    d = deltas[u]
    if np.max(np.abs(d)) >= 3:
        mask = np.abs(d) >= 2
        if mask.sum() < 20:
            mask = np.abs(d) >= 1
        A = np.column_stack([X[mask], np.ones(mask.sum())])
        coef, _, _, _ = np.linalg.lstsq(A, d[mask], rcond=None)
        w, b = coef[:12], coef[12]
        sign = 1 if d.max() > 0 else -1
        # predicted ReLU
        pred_full = sign * np.maximum(0.0, sign * (X @ w + b))
        err = pred_full - d
        print(f"\nh{u:2d} (sign={sign:+d}, mask={mask.sum()}):")
        print("  w =", np.round(w, 3), f" b = {b:.3f}")
        print(f"  max|pred - d| = {np.max(np.abs(err)):.3f}, std(err on mask) = {np.std(err[mask]):.3f}")
        residuals.append((u, mask, err))

# Check if residuals (pred_full - d) are CORRELATED across different big units!
# Remember: d = round(f_u - eps), so f_u - d ≈ eps!!
print("\n=== Correlation of (pred_u - d_u) across big units (should all estimate eps(x)!) ===")
for i in range(min(8, len(residuals))):
    u1, m1, e1 = residuals[i]
    row = []
    for j in range(min(8, len(residuals))):
        u2, m2, e2 = residuals[j]
        both = m1 & m2
        if both.sum() > 20:
            c = np.corrcoef(e1[both], e2[both])[0, 1]
            row.append(f"{c:+.2f}")
        else:
            row.append("  na ")
    print(f"h{u1:2d}: " + " ".join(row))
