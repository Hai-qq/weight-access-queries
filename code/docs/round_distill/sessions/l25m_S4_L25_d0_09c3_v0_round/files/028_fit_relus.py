import json
import numpy as np
import torch
import torch.nn.functional as F

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=np.float32)
y_cur = np.array(task["current_output"], dtype=np.int64)
y_des = np.array(task["desired_output"], dtype=np.int64)
tmask = np.array(task["target_mask"], dtype=bool)
diff_goal = (y_des - y_cur).astype(np.float32)

y0 = np.array(json.load(open("answers/q00001.json"))["outputs"], dtype=np.int64)
deltas = np.array([np.array(json.load(open(f"answers/q{k+2:05d}.json"))["outputs"], dtype=np.int64) - y0 for k in range(89)], dtype=np.float32)

# Check if every unit has a single sign (all >= 0 or all <= 0)
signs = []
for k in range(89):
    mn, mx = deltas[k].min(), deltas[k].max()
    if mn < 0 and mx > 0:
        print(f"WARNING: unit h{k:02d} has BOTH positive and negative deltas! min={mn}, max={mx}")
    s = 1.0 if mx >= -mn else -1.0
    signs.append(s)
signs = np.array(signs, dtype=np.float32)
print("All units strictly single-signed:", all((deltas[k].min() >= 0) or (deltas[k].max() <= 0) for k in range(89)))

# Fit s_k * ReLU(X @ w_k + b_k) to deltas[k] for all 89 units simultaneously in PyTorch!
# Loss: deadzone loss for quantization error |pred - delta| <= 0.5, plus tiny MSE to center inside the quantization interval!
X_t = torch.tensor(X) # (4096, 12)
D_t = torch.tensor(deltas.T) # (4096, 89)
S_t = torch.tensor(signs) # (89,)
# Only work with magnitude M_t = |D_t| >= 0
M_t = torch.abs(D_t)

# Initialize using OLS on active entries or general OLS
W_init = np.zeros((12, 89), dtype=np.float32)
b_init = np.zeros(89, dtype=np.float32)
A_full = np.column_stack([X, np.ones(4096, dtype=np.float32)])
for k in range(89):
    mk = np.abs(deltas[k])
    nz = mk > 0
    if nz.sum() >= 20:
        # OLS on full or active
        w, _, _, _ = np.linalg.lstsq(A_full, mk, rcond=None)
        W_init[:, k] = w[:12]
        b_init[k] = w[12]

W = torch.tensor(W_init, requires_grad=True)
b = torch.tensor(b_init, requires_grad=True)

opt = torch.optim.Adam([W, b], lr=0.05)
for step in range(3000):
    opt.zero_grad()
    pred = F.relu(X_t @ W + b) # (4096, 89)
    # Quantization interval: if M_t == 0, pred in [0, 0.5]; if M_t > 0, pred in [M_t - 0.5, M_t + 0.5]
    # Note: since y(x) might have small eps(x), let's first minimize MSE, then switch to smooth deadzone!
    if step < 1000:
        loss = ((pred - M_t) ** 2).mean()
    else:
        # Deadzone width 0.48 + tiny MSE
        err = torch.abs(pred - M_t)
        dz = F.relu(err - 0.48) ** 2
        loss = dz.mean() + 0.005 * (err ** 2).mean()
    loss.backward()
    opt.step()

with torch.no_grad():
    pred_M = F.relu(X_t @ W + b).numpy() # (4096, 89)
    pred_F = pred_M * signs[None, :] # (4096, 89)
    round_err = np.abs(np.round(pred_F) - deltas.T)
    max_abs_err = np.max(np.abs(pred_F - deltas.T), axis=0)
    mismatch_cnt = np.sum(round_err > 0, axis=0)

print(f"ReLU fit summary across 89 units:")
print(f"  Units with 0 rounding mismatches: {np.sum(mismatch_cnt == 0)}/89")
print(f"  Median mismatch count: {np.median(mismatch_cnt):.1f}, Max mismatch count: {np.max(mismatch_cnt)}")
print(f"  Max |pred_F - delta| median: {np.median(max_abs_err):.3f}, max: {np.max(max_abs_err):.3f}")

# Print worst-fitting units
worst = np.argsort(-mismatch_cnt)[:15]
print("Worst-fitting units:")
for k in worst:
    print(f"  h{k:02d}: mismatches={mismatch_cnt[k]:4d} max_err={max_abs_err[k]:.3f} nz={np.count_nonzero(deltas[k]):4d}")

# Now test OLS of diff_goal on continuous pred_F!
coef, _, _, _ = np.linalg.lstsq(pred_F, diff_goal, rcond=None)
ols_pred = pred_F @ coef
print(f"\nOLS of diff_goal on continuous pred_F: RMSE={np.sqrt(np.mean((ols_pred - diff_goal)**2)):.4f}, max_err={np.max(np.abs(ols_pred - diff_goal)):.4f}")
for idx in np.argsort(-np.abs(coef))[:25]:
    print(f"  h{idx:02d}: coef={coef[idx]:+.4f} sign={signs[idx]:+.0f} max|F|={pred_M[:,idx].max():.2f} mismatches={mismatch_cnt[idx]:3d}")

# Save pred_F, W, b
np.savez("relu_fit.npz", pred_F=pred_F, W=W.detach().numpy(), b=b.detach().numpy(), signs=signs)
