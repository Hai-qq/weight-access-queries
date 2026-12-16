import json
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csc_matrix, hstack, vstack

task = json.load(open("task.json"))
y_curr = np.array(task["current_output"], dtype=int)
y_des = np.array(task["desired_output"], dtype=int)
diff_goal = (y_curr - y_des).astype(float)

data = np.load("recon_relu.npz")
F_relu = data["F_relu"]       # (89, 4096)
eps_relu = data["eps_relu"]   # (4096,)
eps_hat = np.load("recon.npz")["eps_hat"]

# Wait: let's solve MILP using target = diff_goal + eps_relu (and also test with eps_hat!)
# Variables: z_0..z_88 in {0,1}, t >= 0 (index 89)
# Constraints:
#   sum(z) <= 12
#   F^T z - t <= target
#  -F^T z - t <= -target

def solve_for_target(target, name, max_k=12, time_limit=60.0):
    N = len(target)
    F_T = F_relu.T  # (4096, 89)
    # Build constraint matrix A for [z (89), t (1)]
    # Row 0: sum(z) <= max_k
    # Rows 1..N: F_T z - t <= target
    # Rows N+1..2N: -F_T z - t <= -target
    c = np.zeros(90)
    c[89] = 1.0  # minimize t
    
    integrality = np.ones(90, dtype=int)
    integrality[89] = 0
    
    lb = np.zeros(90)
    ub = np.ones(90)
    ub[89] = np.inf
    
    ones_z = np.ones((1, 89))
    zero_t = np.zeros((1, 1))
    row0 = np.hstack([ones_z, zero_t])
    
    minus_t = -np.ones((N, 1))
    block1 = np.hstack([F_T, minus_t])
    block2 = np.hstack([-F_T, minus_t])
    
    A = np.vstack([row0, block1, block2])
    u_vec = np.concatenate([[max_k], target, -target])
    l_vec = np.full_like(u_vec, -np.inf)
    
    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, l_vec, u_vec),
        options={"time_limit": time_limit, "disp": False},
    )
    print(f"\n=== MILP ({name}, max_k={max_k}) ===")
    print(f"status={res.status}, message={res.message}, success={res.success}")
    if res.x is not None:
        z = np.round(res.x[:89]).astype(int)
        t = res.x[89]
        units = np.where(z == 1)[0].tolist()
        pred = F_relu[units].sum(axis=0)
        err_exact = pred - target
        err_pure = pred - diff_goal
        # Simulated accuracy under F_relu + eps_relu
        y_sim = np.round(y_curr + eps_relu - pred).astype(int)
        acc = np.mean(y_sim == y_des)
        mismatches = int(np.sum(y_sim != y_des))
        print(f"Found {len(units)} units: {units}")
        print(f"Optimal t (max|F*z - target|) = {t:.5f}")
        print(f"max|F*z - diff_goal| = {np.max(np.abs(err_pure)):.5f}, std={np.std(err_pure):.5f}")
        print(f"Simulated match vs y_des: {acc*100:.3f}% (mismatches={mismatches}/4096)")
        return units, t
    return None, None

# First solve fast with L2-relaxed heuristic or directly with MILP!
# Let's try MILP directly with 30s time limit for both targets
u1, t1 = solve_for_target(diff_goal + eps_relu, "diff_goal + eps_relu", max_k=12, time_limit=30.0)
u2, t2 = solve_for_target(diff_goal, "diff_goal only", max_k=12, time_limit=30.0)
