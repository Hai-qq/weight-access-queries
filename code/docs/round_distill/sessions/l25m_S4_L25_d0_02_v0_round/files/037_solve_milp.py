import glob
import json
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csc_matrix, hstack, vstack


def solve_subset_milp(G, eps, goal, max_units=12, time_limit=60.0):
    """
    Find binary z in {0,1}^92 with sum(z) <= max_units minimizing
      t = max_x |eps(x) + sum_k G[k, x] * z_k - goal(x)|
    """
    n_units, n_inputs = G.shape
    # Variables: [z_0, ..., z_{91}, t]  (93 variables)
    c = np.zeros(n_units + 1)
    c[n_units] = 1.0  # minimize t
    # tiny tie-breaker on number of units? No, pure margin first (or 1e-6 * sum z)
    c[:n_units] = 1e-6

    integrality = np.ones(n_units + 1, dtype=int)
    integrality[n_units] = 0  # t is continuous

    lb = np.zeros(n_units + 1)
    ub = np.ones(n_units + 1)
    ub[n_units] = 5.0

    target = goal - eps  # we want G.T @ z ≈ target

    # Constraints:
    # 1) G.T @ z - t <= target
    # 2) -G.T @ z - t <= -target
    # 3) sum(z) <= max_units
    GT = G.T  # (4096, 92)
    ones_col = np.ones((n_inputs, 1))

    A1 = np.hstack([GT, -ones_col])
    A2 = np.hstack([-GT, -ones_col])
    A3 = np.hstack([np.ones((1, n_units)), np.zeros((1, 1))])

    A_mat = csc_matrix(np.vstack([A1, A2, A3]))
    u_vec = np.concatenate([target, -target, [float(max_units)]])
    l_vec = np.full_like(u_vec, -np.inf)

    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A_mat, l_vec, u_vec),
        options={"disp": True, "time_limit": time_limit},
    )
    if res.x is None:
        return None, None, res
    z = np.round(res.x[:n_units]).astype(int)
    t = res.x[n_units]
    units = np.where(z == 1)[0].tolist()
    return units, t, res


def main():
    task = json.load(open("task.json"))
    y_curr = np.array(task["current_output"], dtype=np.int64)
    y_des = np.array(task["desired_output"], dtype=np.int64)
    goal = (y_des - y_curr).astype(np.float64)

    ols = np.load("tomography_ols.npz")
    eps_est = ols["eps_est"]
    G_est = ols["G_est"]

    relu = np.load("relu_fit.npz")
    G_relu = relu["G_relu"]

    # Estimate eps from b_out_relu if constant!
    b_out_vec = y_curr + eps_est + G_relu.sum(axis=0)
    b_out_mean = float(np.mean(b_out_vec))
    eps_relu = b_out_mean - G_relu.sum(axis=0) - y_curr
    print(f"b_out_mean={b_out_mean:.5f}, std(b_out_vec)={b_out_vec.std():.5f}")
    print(f"eps_relu range=[{eps_relu.min():.4f}, {eps_relu.max():.4f}], max|eps_relu-eps_est|={np.max(np.abs(eps_relu-eps_est)):.4f}")

    # Use whichever eps looks cleaner (if b_out_vec.std() is tiny, eps_relu is way cleaner!)
    eps_use = eps_relu if b_out_vec.std() < 0.08 else eps_est
    print(f"Using {'eps_relu' if b_out_vec.std() < 0.08 else 'eps_est'} for MILP...")

    units, t, res = solve_subset_milp(G_relu, eps_use, goal, max_units=12, time_limit=60.0)
    print(f"\nMILP status={res.status} ({res.message})")
    print(f"Best subset ({len(units)} units): {units}")
    print(f"Max abs error t = {t:.5f}")
    if units is not None:
        pred = eps_use + G_relu[units].sum(axis=0)
        err = np.abs(pred - goal)
        acc = np.mean(np.round(pred) == goal)
        print(f"On G_relu: max_err={err.max():.5f}, RMSE={np.sqrt(np.mean(err**2)):.5f}, round_acc={acc*100:.2f}%")
        pred_ols = eps_est + G_est[units].sum(axis=0)
        acc_ols = np.mean(np.round(pred_ols) == goal)
        print(f"On G_est:  max_err={np.abs(pred_ols-goal).max():.5f}, round_acc={acc_ols*100:.2f}%")


if __name__ == "__main__":
    main()
