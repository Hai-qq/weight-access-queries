import json
import numpy as np
from pathlib import Path

task = json.loads(Path("task.json").read_text())
X = np.array(task["inputs"], dtype=float)  # (4096, 12)
cur = np.array(task["current_output"], dtype=int)
des = np.array(task["desired_output"], dtype=int)
diff_goal = cur - des  # pat_011

base_out = np.array(json.loads(Path("answers/q00001.json").read_text())["outputs"], dtype=int)
deltas = np.zeros((90, 4096), dtype=float)
for k in range(90):
    p = json.loads(Path(f"answers/q{k+2:05d}.json").read_text())
    deltas[k] = base_out - np.array(p["outputs"], dtype=int)

# 1. Check sum of all deltas vs cur!
sum_deltas = deltas.sum(axis=0)
print("sum(deltas) - cur: min, max, mean, std:",
      (sum_deltas - cur).min(), (sum_deltas - cur).max(),
      (sum_deltas - cur).mean(), (sum_deltas - cur).std())

# 2. Fit ReLU / linear model to each unit where nz > 20
# On the active region (delta != 0), c_k(x) = a^T x + b is linear!
# Let's see how well linear regression on (delta != 0) fits delta, and what the weights look like!
print("\nUnits with max(|delta|) >= 2 or nz >= 500:")
X_aug = np.hstack([X, np.ones((4096, 1))])
for k in range(90):
    d = deltas[k]
    nz = int((d != 0).sum())
    max_abs = np.max(np.abs(d))
    if max_abs >= 2 or nz >= 500:
        mask = d != 0
        # fit linear on active region (Wait: for units with |d|>=2, fit on |d|>=2 or |d|>=1)
        coef, *_ = np.linalg.lstsq(X_aug[mask], d[mask], rcond=None)
        pred = X_aug @ coef
        sgn = 1.0 if d.sum() > 0 else -1.0
        relu_pred = sgn * np.maximum(0.0, sgn * pred)
        err = np.abs(np.round(relu_pred) - d)
        w_str = " ".join(f"{w:+5.2f}" for w in coef[:12])
        print(f"h{k:2d} ({'+' if sgn>0 else '-'}) nz={nz:4d} max={max_abs:.0f} fit_acc={(err==0).mean():.3f} | w=[{w_str}] b={coef[12]:+5.2f}")

# 3. Also check OLS and Lasso / NNLS / binary selection of deltas to approximate diff_goal!
coef_all, *_ = np.linalg.lstsq(deltas.T, diff_goal, rcond=None)
pred_all = deltas.T @ coef_all
print("\nOLS diff_goal ~ deltas: RMSE =", np.sqrt(np.mean((pred_all - diff_goal)**2)),
      "max_err =", np.max(np.abs(pred_all - diff_goal)))
top_idx = np.argsort(-np.abs(coef_all))[:25]
print("Top OLS coefficients:")
for idx in top_idx:
    print(f"  h{idx:2d}: coef={coef_all[idx]:+7.3f}, nz={int((deltas[idx]!=0).sum()):4d}, sum={deltas[idx].sum():+8.0f}")
