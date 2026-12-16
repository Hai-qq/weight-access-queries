import json
import numpy as np
import torch
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csc_matrix

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=np.float64)
curr = np.array(task["current_output"], dtype=np.float64)
des = np.array(task["desired_output"], dtype=np.float64)
goal = des - curr

data = np.load("recovered_model.npz")
C_ols = data["C_ols"]
C_relu = data["C_relu"].copy()
delta0_ols = data["delta0_ols"]
delta0_refit = data["delta0_refit"]

# First inspect the 8 units that had max|C_relu| < 0.05
print("=== Inspecting the 8 small/dead units in C_ols ===")
for u in [19, 24, 31, 49, 51, 68, 77, 81]:
    v = C_ols[u]
    # Check if there is structured signal vs pure noise (std ~ 0.054)
    # Fit linear regression on X to see R^2
    A_x = np.hstack([X, np.ones((4096, 1))])
    w, _, _, _ = np.linalg.lstsq(A_x, v, rcond=None)
    pred = A_x @ w
    # Check extreme tail counts
    pos_gt = np.sum(v > 0.2)
    neg_lt = np.sum(v < -0.2)
    print(f"h{u:02d}: std={v.std():.4f}, min={v.min():+.3f}, max={v.max():+.3f}, >0.2:{pos_gt:4d}, <-0.2:{neg_lt:4d}, lin_std={pred.std():.4f}")

# Refit those 8 units carefully using multi-start (both signs, small lr)
X_t = torch.tensor(X, dtype=torch.float64)
X_aug = np.hstack([X, np.ones((4096, 1))])

for u in [19, 24, 31, 49, 51, 68, 77, 81]:
    y_u = C_ols[u]
    best_rmse = np.sqrt(np.mean(y_u**2))
    best_pred = np.zeros(4096)
    for s in [1.0, -1.0]:
        target = s * y_u
        # Find top 32 inputs with largest target
        top_idx = np.argsort(-target)[:64]
        w_init, _, _, _ = np.linalg.lstsq(X_aug[top_idx], target[top_idx], rcond=None)
        # Also try linear fit shifted
        for init in [w_init, np.append(np.zeros(12), 0.1)]:
            w_p = torch.tensor(init, dtype=torch.float64, requires_grad=True)
            t_t = torch.tensor(target, dtype=torch.float64)
            opt = torch.optim.Adam([w_p], lr=0.01)
            for _ in range(500):
                opt.zero_grad()
                loss = torch.mean((torch.relu(X_t @ w_p[:12] + w_p[12]) - t_t)**2)
                loss.backward()
                opt.step()
            with torch.no_grad():
                p = s * torch.relu(X_t @ w_p[:12] + w_p[12]).numpy()
            rmse = np.sqrt(np.mean((p - y_u)**2))
            if rmse < best_rmse - 1e-4:
                best_rmse = rmse
                best_pred = p
    C_relu[u] = best_pred
    print(f"Refit h{u:02d}: rmse={best_rmse:.4f}, rng=[{best_pred.min():+.3f}, {best_pred.max():+.3f}]")

# Also check if any unit has non-ReLU residual!
for u in range(89):
    r = C_ols[u] - C_relu[u]
    if r.std() > 0.06:
        print(f"WARNING h{u:02d} residual std={r.std():.4f}, max={np.max(np.abs(r)):.4f}")

# Refit delta0 from all 410 queries using updated C_relu
n_q = 410
A = np.zeros((n_q, 89), dtype=np.float64)
Y = np.zeros((n_q, 4096), dtype=np.float64)
y0 = np.array(json.load(open("answers/q00001.json"))["outputs"], dtype=np.float64)
for qid in range(1, n_q + 1):
    q = json.load(open(f"answers/q{qid:05d}.json"))
    for u in q["zero_units"]:
        A[qid - 1, u] = 1.0
    Y[qid - 1] = np.array(q["outputs"], dtype=np.float64) - y0

R_no_delta = Y - A @ C_relu
delta0 = np.mean(R_no_delta, axis=0)
pred_all = A @ C_relu + delta0[None, :]
print(f"\nUpdated C_relu + delta0 exact match rate on 410 queries: {np.mean(np.round(pred_all) == Y):.6f}")
print(f"Updated residual RMSE: {np.sqrt(np.mean((Y - pred_all)**2)):.4f}, max|resid|: {np.max(np.abs(Y - pred_all)):.4f}")

# Now solve minimax MILP with cutting planes!
def solve_minimax(C_mat, target_vec, max_k=12, label="C_relu"):
    print(f"\n=== Solving Minimax MILP ({label}, max_k={max_k}) ===")
    # Start with 200 diverse points (including largest goal values and random)
    rng = np.random.RandomState(0)
    active = set(np.argsort(-target_vec)[:50].tolist())
    active.update(np.argsort(target_vec)[:30].tolist())
    active.update(rng.choice(4096, 120, replace=False).tolist())
    active = sorted(active)
    
    # Variables: z_0..z_88 (binary), t (continuous >= 0)
    c_obj = np.zeros(90)
    c_obj[89] = 1.0
    integrality = np.ones(90, dtype=int)
    integrality[89] = 0
    lb = np.zeros(90)
    ub = np.ones(90)
    ub[89] = np.inf
    bounds = Bounds(lb, ub)
    
    for it in range(30):
        m = len(active)
        # Constraints:
        # 1) sum z_u <= max_k
        # 2) C_mat[:, x]^T z - t <= target_vec[x]
        # 3) -C_mat[:, x]^T z - t <= -target_vec[x]
        M = np.zeros((1 + 2 * m, 90))
        u_rhs = np.zeros(1 + 2 * m)
        M[0, :89] = 1.0
        u_rhs[0] = max_k
        
        C_sub = C_mat[:, active].T  # (m, 89)
        t_sub = target_vec[active]
        
        M[1:1+m, :89] = C_sub
        M[1:1+m, 89] = -1.0
        u_rhs[1:1+m] = t_sub
        
        M[1+m:, :89] = -C_sub
        M[1+m:, 89] = -1.0
        u_rhs[1+m:] = -t_sub
        
        lc = LinearConstraint(M, -np.inf, u_rhs)
        res = milp(c=c_obj, integrality=integrality, bounds=bounds, constraints=lc, options={"time_limit": 30.0})
        if not res.success:
            print(f"  iter {it}: MILP status={res.status} msg={res.message}")
            if res.x is None:
                break
        z = np.round(res.x[:89]).astype(int)
        t_sub_opt = res.x[89]
        S = np.where(z == 1)[0].tolist()
        err_all = np.abs(C_mat[S].sum(axis=0) - target_vec)
        max_err_all = np.max(err_all)
        rmse_all = np.sqrt(np.mean(err_all**2))
        acc_all = np.mean(np.round(C_mat[S].sum(axis=0) + delta0) == goal)
        print(f"  iter {it:2d} (m={m:4d}): t_sub={t_sub_opt:.4f}, max_all={max_err_all:.4f}, rmse={rmse_all:.4f}, est_acc={acc_all:.5f}, |S|={len(S)} S={S}")
        if max_err_all <= t_sub_opt + 1e-4:
            print("  CONVERGED TO GLOBAL OPTIMUM!")
            return S
        # Add top 40 most violated points
        worst = np.argsort(-err_all)[:40]
        new_pts = [int(i) for i in worst if int(i) not in active]
        if not new_pts:
            print("  No new points to add.")
            return S
        active = sorted(active + new_pts)
    return S

S_relu = solve_minimax(C_relu, goal - delta0, max_k=12, label="C_relu vs goal-delta0")
print("Candidate S_relu:", S_relu)
