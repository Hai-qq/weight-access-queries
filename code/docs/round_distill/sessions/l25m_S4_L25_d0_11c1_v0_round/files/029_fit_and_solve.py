import json
import numpy as np
from scipy.optimize import minimize, milp, LinearConstraint, Bounds
from scipy.sparse import csc_matrix, hstack, vstack, eye

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=np.float64)  # (4096, 12)
X_aug = np.hstack([X, np.ones((4096, 1))])       # (4096, 13)
y_cur = np.array(task["current_output"], dtype=np.float64)
y_des = np.array(task["desired_output"], dtype=np.float64)
diff_goal = y_cur - y_des

meta = json.load(open("dither1_meta.json"))
lines = [l.strip() for l in open("dither1_paths.txt") if l.strip().startswith("answers/")]
print(f"Loaded {len(lines)} query paths from dither1_paths.txt")

# Load all query outputs in this batch
batch_y = np.zeros((len(lines), 4096), dtype=np.int32)
for i, p in enumerate(lines):
    batch_y[i] = json.load(open(p))["outputs"]

M = len(meta["backgrounds"])
bg_q_idx = meta["bg_q_idx"]
unit_q_idx = meta["unit_q_idx"]

# Compute dithered estimates c_hat[x, k]
c_hat = np.zeros((4096, 74), dtype=np.float64)
c_min = np.full(74, 999)
c_max = np.full(74, -999)
for m in range(M):
    y_bg = batch_y[bg_q_idx[m]]
    bg_set = set(meta["backgrounds"][m])
    for k in range(74):
        y_other = batch_y[unit_q_idx[m][k]]
        if k in bg_set:
            d = y_other - y_bg  # y(B\{k}) - y(B)
        else:
            d = y_bg - y_other  # y(B) - y(B U {k})
        c_hat[:, k] += d
        c_min[k] = min(c_min[k], int(d.min()))
        c_max[k] = max(c_max[k], int(d.max()))

c_hat /= M

# Check signs
sign_violations = []
signs = np.zeros(74)
for k in range(74):
    if c_min[k] < 0 and c_max[k] > 0:
        sign_violations.append((k, int(c_min[k]), int(c_max[k])))
    signs[k] = 1.0 if np.sum(c_hat[:, k]) >= 0 else -1.0
print("Sign violations (should be empty):", sign_violations)
print("Zero-everywhere units after dithering:", [k for k in range(74) if np.all(c_hat[:, k] == 0)])

# Fit single ReLU s_k * max(0, X_aug @ w) to each unit k
W_fit = np.zeros((74, 13), dtype=np.float64)
C_fit = np.zeros((4096, 74), dtype=np.float64)
fit_rmses = np.zeros(74)

def fit_relu(t):
    # t >= 0, shape (4096,)
    if np.max(t) == 0:
        return np.zeros(13), np.zeros(4096)
    best_w = None
    best_loss = np.inf

    # Init 1: OLS on active points
    inits = []
    act = t > 0.25 * np.max(t)
    if act.sum() >= 15:
        w0, _, _, _ = np.linalg.lstsq(X_aug[act], t[act], rcond=None)
        inits.append(w0)
    act2 = t > 0
    if act2.sum() >= 15:
        w0, _, _, _ = np.linalg.lstsq(X_aug[act2], t[act2], rcond=None)
        inits.append(w0)
    # Init 3: OLS on all points
    w_all, _, _, _ = np.linalg.lstsq(X_aug, t, rcond=None)
    inits.append(w_all)
    # Random inits
    rng = np.random.default_rng(0)
    for _ in range(3):
        inits.append(rng.normal(0, 0.5, size=13))

    def loss_and_grad(w):
        z = X_aug @ w
        p = np.maximum(0.0, z)
        r = p - t
        loss = 0.5 * np.mean(r * r)
        g = (X_aug.T @ (r * (z > 0))) / len(t)
        return loss, g

    for w0 in inits:
        res = minimize(loss_and_grad, w0, jac=True, method="L-BFGS-B", options={"maxiter": 500, "ftol": 1e-13, "gtol": 1e-9})
        if res.fun < best_loss:
            best_loss = res.fun
            best_w = res.x
    pred = np.maximum(0.0, X_aug @ best_w)
    return best_w, pred

for k in range(74):
    t = signs[k] * c_hat[:, k]
    w, pred = fit_relu(t)
    W_fit[k] = w
    C_fit[:, k] = signs[k] * pred
    fit_rmses[k] = np.sqrt(np.mean((pred - t) ** 2))

print(f"\nReLU fit RMSE across 74 units: median={np.median(fit_rmses):.4f}, max={np.max(fit_rmses):.4f}")
for k in range(74):
    act_cnt = int(np.sum(np.abs(C_fit[:, k]) > 1e-3))
    max_val = float(np.max(np.abs(C_fit[:, k])))
    if fit_rmses[k] > 0.12 or k in [16, 27, 38, 52, 59, 72, 17, 19, 42]:
        print(f"  h{k:02d}: sgn={int(signs[k]):+d}, rmse={fit_rmses[k]:.4f}, max={max_val:.3f}, act={act_cnt:4d}")

# Self-consistency check: sum_k C_fit[:, k] + b_out vs y_cur
sum_all = C_fit.sum(axis=1)
b_out = np.mean(y_cur - sum_all)
y_recon = sum_all + b_out
err_recon = y_cur - y_recon
print(f"\nSelf-consistency check: b_out={b_out:.4f}, RMSE(y_cur - y_recon)={np.sqrt(np.mean(err_recon**2)):.4f}, max_abs_err={np.max(np.abs(err_recon)):.4f}")
print(f"Rounded reconstruction match with y_cur: {np.sum(np.round(y_recon) == y_cur)} / 4096")

# Also check on raw c_hat sum!
sum_raw = c_hat.sum(axis=1)
b_raw = np.mean(y_cur - sum_raw)
print(f"Raw c_hat sum check: b_raw={b_raw:.4f}, RMSE={np.sqrt(np.mean((y_cur - (sum_raw + b_raw))**2)):.4f}")

# Save fitted ReLUs for fast follow-up
np.savez("dither1_fit.npz", c_hat=c_hat, C_fit=C_fit, W_fit=W_fit, signs=signs, b_out=b_out, y_recon=y_recon)

# Now run OLS of diff_goal on C_fit!
coef, _, rank, sv = np.linalg.lstsq(C_fit, diff_goal, rcond=None)
pred_ols = C_fit @ coef
print(f"\nOLS(C_fit -> diff_goal): rank={rank}, RMSE={np.sqrt(np.mean((pred_ols - diff_goal)**2)):.5f}, max_err={np.max(np.abs(pred_ols - diff_goal)):.5f}")
print("Smallest singular values of C_fit:", np.round(sv[-10:], 4))
print("Units with |coef| > 0.1 in OLS(C_fit -> diff_goal):")
for idx in np.argsort(-np.abs(coef)):
    if abs(coef[idx]) > 0.1:
        print(f"  h{idx:02d}: coef={coef[idx]:+.4f} (sgn={int(signs[idx]):+d}, max={np.max(np.abs(C_fit[:,idx])):.3f})")

# Also check OLS against (diff_goal + (y_recon - y_cur))? No, exact desired is y_exact - diff_goal = y_cur + eps - diff_goal,
# so sum_{k in S} c_k(x) should equal diff_goal(x) (+ small tolerance)!
# Wait: what if we also check OLS of (y_recon - y_des) on C_fit? Wait y_recon - y_des = diff_goal + (y_recon - y_cur).
coef2, _, _, _ = np.linalg.lstsq(C_fit, y_recon - y_des, rcond=None)
pred_ols2 = C_fit @ coef2
print(f"\nOLS(C_fit -> y_recon - y_des): RMSE={np.sqrt(np.mean((pred_ols2 - (y_recon - y_des))**2)):.5f}, max_err={np.max(np.abs(pred_ols2 - (y_recon - y_des))):.5f}")

# Now solve L-inf MILP on C_fit!
# Minimize t s.t. |C_fit z - diff_goal| <= t, z in {0,1}^74, sum z <= 12
# First solve on 800 rows (or all 4096 rows if fast? Let's test 1000 rows first, then refine)
print("\nSolving L-inf MILP on C_fit (all 4096 rows)...")
n_u = 74
# Variables: z_0..z_73 (binary), t (continuous >= 0)
c_obj = np.zeros(n_u + 1)
c_obj[-1] = 1.0
integrality = np.zeros(n_u + 1)
integrality[:n_u] = 1
lb = np.zeros(n_u + 1)
ub = np.ones(n_u + 1)
ub[-1] = np.inf

# Constraints:
# C_fit z - t <= diff_goal
# -C_fit z - t <= -diff_goal
# sum z <= 12
C_sp = csc_matrix(C_fit)
ones_col = csc_matrix(np.ones((4096, 1)))
A1 = hstack([C_sp, -ones_col])
A2 = hstack([-C_sp, -ones_col])
A3 = csc_matrix(np.concatenate([np.ones(n_u), [0.0]]).reshape(1, -1))
A = vstack([A1, A2, A3], format="csc")
ub_c = np.concatenate([diff_goal, -diff_goal, [12.0]])
lb_c = np.full(len(ub_c), -np.inf)

res = milp(c=c_obj, integrality=integrality, bounds=Bounds(lb, ub), constraints=LinearConstraint(A, lb_c, ub_c), options={"time_limit": 30.0})
print("L-inf MILP status:", res.status, res.message, "max_err:", res.fun)
if res.x is not None:
    z = np.round(res.x[:n_u]).astype(int)
    chosen = np.where(z == 1)[0].tolist()
    print("L-inf MILP chosen units:", chosen, f"(count={len(chosen)})")
    pred_z = C_fit[:, chosen].sum(axis=1)
    print(f"  vs diff_goal: RMSE={np.sqrt(np.mean((pred_z - diff_goal)**2)):.4f}, max_err={np.max(np.abs(pred_z - diff_goal)):.4f}")
    y_after = y_recon - pred_z
    print(f"  predicted rounded accuracy vs y_des: {np.sum(np.round(y_after) == y_des)} / 4096")
