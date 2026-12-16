import json
import numpy as np
import torch
from scipy.optimize import milp, LinearConstraint, Bounds

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=np.float64)
curr = np.array(task["current_output"], dtype=np.float64)
des = np.array(task["desired_output"], dtype=np.float64)
goal = des - curr

n_q = 410
A = np.zeros((n_q, 90), dtype=np.float64)
Y = np.zeros((n_q, 4096), dtype=np.float64)
y0 = np.array(json.load(open("answers/q00001.json"))["outputs"], dtype=np.float64)

for qid in range(1, n_q + 1):
    q = json.load(open(f"answers/q{qid:05d}.json"))
    for u in q["zero_units"]:
        A[qid - 1, u] = 1.0
    A[qid - 1, 89] = 1.0
    Y[qid - 1] = np.array(q["outputs"], dtype=np.float64) - y0

params, _, _, _ = np.linalg.lstsq(A, Y, rcond=None)
C_ols = params[:89, :]      # (89, 4096)
delta0_ols = params[89, :]  # (4096,)

# Fit exact signed ReLU s_u * ReLU(w_u @ x + b_u) to each row of C_ols using PyTorch LBFGS/Adam
X_t = torch.tensor(X, dtype=torch.float64)
X_aug = np.hstack([X, np.ones((4096, 1))])

C_relu = np.zeros_like(C_ols)
signs = np.zeros(89)
weights = np.zeros((89, 13))

for u in range(89):
    y_u = C_ols[u]
    # Determine sign: compare mean positive vs mean negative or max vs -min
    if np.max(y_u) >= -np.min(y_u):
        s = 1.0
        target = y_u
    else:
        s = -1.0
        target = -y_u
    # Check if dead unit (max < 0.05)
    # Initialize w via lstsq on target > 0.15
    mask = target > 0.15
    if mask.sum() >= 20:
        w_init, _, _, _ = np.linalg.lstsq(X_aug[mask], target[mask], rcond=None)
    else:
        w_init = np.zeros(13)
    
    w_param = torch.tensor(w_init, dtype=torch.float64, requires_grad=True)
    t_tensor = torch.tensor(target, dtype=torch.float64)
    
    # Optimize with Adam then LBFGS
    opt = torch.optim.Adam([w_param], lr=0.05)
    for _ in range(300):
        opt.zero_grad()
        pred = torch.relu(X_t @ w_param[:12] + w_param[12])
        loss = torch.mean((pred - t_tensor) ** 2)
        loss.backward()
        opt.step()
    opt2 = torch.optim.LBFGS([w_param], max_iter=100, line_search_fn="strong_wolfe")
    def closure():
        opt2.zero_grad()
        pred = torch.relu(X_t @ w_param[:12] + w_param[12])
        loss = torch.mean((pred - t_tensor) ** 2)
        loss.backward()
        return loss
    opt2.step(closure)
    
    with torch.no_grad():
        pred_u = s * torch.relu(X_t @ w_param[:12] + w_param[12]).numpy()
    rmse = np.sqrt(np.mean((pred_u - y_u) ** 2))
    # Also try opposite sign just in case (for near-zero units)
    if np.max(np.abs(pred_u)) < 0.1:
        pred_u_alt = np.zeros(4096)
        rmse_zero = np.sqrt(np.mean(y_u ** 2))
        if rmse_zero < rmse + 1e-4:
            pred_u = pred_u_alt
            rmse = rmse_zero
    C_relu[u] = pred_u
    signs[u] = s
    weights[u] = w_param.detach().numpy()

rmses = np.sqrt(np.mean((C_relu - C_ols)**2, axis=1))
print(f"ReLU fit to C_ols: median RMSE={np.median(rmses):.4f}, max RMSE={np.max(rmses):.4f}")
for u in np.argsort(-rmses)[:10]:
    print(f"  worst fit h{u:02d}: rmse={rmses[u]:.4f}, max|C_relu|={np.max(np.abs(C_relu[u])):.3f}, max|C_ols|={np.max(np.abs(C_ols[u])):.3f}")

print(f"Dead units (max|C_relu| < 0.05): {[u for u in range(89) if np.max(np.abs(C_relu[u])) < 0.05]}")

# Check how well C_relu + delta0_ols explains all 410 queries!
# Actually, refit delta0 given C_relu: delta0(x) = median or mean of (Y - A[:, :89] @ C_relu)
R_no_delta = Y - A[:, :89] @ C_relu
delta0_refit = np.mean(R_no_delta, axis=0)
pred_relu = A[:, :89] @ C_relu + delta0_refit[None, :]
resid_relu = Y - pred_relu
print(f"\nC_relu + delta0_refit across 410x4096 queries:")
print(f"  Residual RMSE: {np.sqrt(np.mean(resid_relu**2)):.4f}, max|resid|: {np.max(np.abs(resid_relu)):.4f}")
print(f"  Exact rounded match rate: {np.mean(np.round(pred_relu) == Y):.6f}")
print(f"  Fraction |resid| > 0.55: {np.mean(np.abs(resid_relu) > 0.55):.6f}")

# Check unconstrained LSQ of goal on C_relu.T!
nonzero_u = [u for u in range(89) if np.max(np.abs(C_relu[u])) >= 0.05]
coef, _, _, _ = np.linalg.lstsq(C_relu.T, goal, rcond=None)
goal_pred = C_relu.T @ coef
print(f"\nUnconstrained LSQ of goal on C_relu:")
print(f"  RMSE: {np.sqrt(np.mean((goal_pred - goal)**2)):.6f}, max err: {np.max(np.abs(goal_pred - goal)):.6f}")
idx = np.argsort(-np.abs(coef))
print("Top 25 LSQ coefficients on C_relu:")
for i in idx[:25]:
    print(f"  h{i:02d}: coef={coef[i]:+.5f}  c_rng=[{C_relu[i].min():+7.3f}, {C_relu[i].max():+7.3f}]")

# Save C_relu and delta0_refit for MILP solving
np.savez("recovered_model.npz", C_ols=C_ols, C_relu=C_relu, delta0_ols=delta0_ols, delta0_refit=delta0_refit, weights=weights, signs=signs)
