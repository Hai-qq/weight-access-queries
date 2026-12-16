import json
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=np.int32)
curr = np.array(task["current_output"], dtype=np.int32)
des = np.array(task["desired_output"], dtype=np.int32)
goal = (des - curr).astype(np.float64)

n_q = 410
A = np.zeros((n_q, 90), dtype=np.float64)
Y = np.zeros((n_q, 4096), dtype=np.float64)
y0 = np.array(json.load(open("answers/q00001.json"))["outputs"], dtype=np.float64)

for qid in range(1, n_q + 1):
    q = json.load(open(f"answers/q{qid:05d}.json"))
    for u in q["zero_units"]:
        A[qid - 1, u] = 1.0
    A[qid - 1, 89] = 1.0  # delta_0(x)
    Y[qid - 1] = np.array(q["outputs"], dtype=np.float64) - y0

# Solve OLS for all 4096 inputs simultaneously!
params, _, rank, svals = np.linalg.lstsq(A, Y, rcond=None)
print(f"Design matrix rank: {rank}, min/max singular values: {svals.min():.2f} / {svals.max():.2f}")

C = params[:89, :]  # (89, 4096) estimated real-valued c_u(x) = -w_u * h_u(x)
delta0 = params[89, :]  # (4096,) estimated fractional part y0_raw(x) - round(y0_raw(x))

pred = A @ params
resid = Y - pred
print(f"Residual RMSE: {np.sqrt(np.mean(resid**2)):.4f}, max |resid|: {np.max(np.abs(resid)):.4f}")
print(f"Fraction |resid| > 0.6: {np.mean(np.abs(resid) > 0.6):.6f}, > 0.7: {np.mean(np.abs(resid) > 0.7):.6f}, > 1.0: {np.mean(np.abs(resid) > 1.0):.6f}")
print(f"Rounded prediction exact match rate: {np.mean(np.round(pred) == Y):.6f}")
print(f"delta0 range: [{delta0.min():.4f}, {delta0.max():.4f}], std: {delta0.std():.4f}")

# Check which units have significant magnitude!
max_abs = np.max(np.abs(C), axis=1)
print("\nUnits with smallest max |c_u(x)|:")
for u in np.argsort(max_abs)[:15]:
    print(f"  h{u:02d}: max|c|={max_abs[u]:.4f}, min={C[u].min():+.4f}, max={C[u].max():+.4f}")

# Check unconstrained LSQ of goal on C.T!
coef, _, _, _ = np.linalg.lstsq(C.T, goal, rcond=None)
goal_pred = C.T @ coef
print(f"\nUnconstrained LSQ of goal on recovered C:")
print(f"  RMSE: {np.sqrt(np.mean((goal_pred - goal)**2)):.6f}, max err: {np.max(np.abs(goal_pred - goal)):.6f}")
idx = np.argsort(-np.abs(coef))
print("Top 25 LSQ coefficients on C:")
for i in idx[:25]:
    print(f"  h{i:02d}: coef={coef[i]:+.5f}  c_rng=[{C[i].min():+7.3f}, {C[i].max():+7.3f}]")
