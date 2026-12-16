import glob
import json
import numpy as np


def main():
    task = json.load(open("task.json"))
    X = np.array(task["inputs"], dtype=np.float64)
    y_curr = np.array(task["current_output"], dtype=np.int64)
    y_des = np.array(task["desired_output"], dtype=np.int64)
    goal = (y_des - y_curr).astype(np.float64)

    files = sorted(glob.glob("answers/q*.json"))
    print(f"Loaded {len(files)} answer files.")

    M = len(files)
    A = np.zeros((M, 93), dtype=np.float64)
    A[:, 0] = 1.0
    Y = np.zeros((M, 4096), dtype=np.float64)

    for m, f in enumerate(files):
        d = json.load(open(f))
        for u in d["zero_units"]:
            A[m, 1 + u] = 1.0
        Y[m] = np.array(d["outputs"], dtype=np.float64) - y_curr

    # Solve OLS: A @ W ≈ Y
    W, _, rank, svals = np.linalg.lstsq(A, Y, rcond=None)
    print(f"Design matrix rank={rank}/93, min/max singular values={svals[-1]:.3f}/{svals[0]:.3f}")

    eps_est = W[0]          # shape (4096,)
    G_est = W[1:]           # shape (92, 4096), G_est[k, x] ≈ -f_k(x)

    pred = A @ W
    resid = pred - Y
    exact_match = np.mean(np.round(pred) == Y)
    print(f"OLS reconstruction: std(resid)={resid.std():.4f}, max(|resid|)={np.abs(resid).max():.4f}, round match={exact_match*100:.2f}%")

    # Check eps_est range
    print(f"eps_est range: [{eps_est.min():.4f}, {eps_est.max():.4f}], mean={eps_est.mean():.4f}, std={eps_est.std():.4f}")

    # Check if y_curr + eps_est + sum_k G_est[k] is constant (= b_out)!
    # Because y(x) = y_curr(x) + eps(x) = b_out - sum_k g_k(x)
    b_out_est = y_curr + eps_est + G_est.sum(axis=0)
    print(f"b_out_est = y_curr + eps + sum(G): mean={b_out_est.mean():.4f}, std={b_out_est.std():.4f}, range=[{b_out_est.min():.4f}, {b_out_est.max():.4f}]")

    # Quick check: OLS of goal - eps_est on G_est.T!
    target = goal - eps_est
    z_ols, _, _, _ = np.linalg.lstsq(G_est.T, target, rcond=None)
    err_ols = G_est.T @ z_ols - target
    print(f"\nOLS of (goal - eps) on G_est: RMSE={np.sqrt(np.mean(err_ols**2)):.4f}, max_abs={np.max(np.abs(err_ols)):.4f}")
    order = np.argsort(-np.abs(z_ols))
    print("Top 25 units by |z_ols|:")
    for k in order[:25]:
        print(f"  h{k:2d}: z_ols={z_ols[k]:+.4f}  G_range=[{G_est[k].min():+.3f}, {G_est[k].max():+.3f}]")

    # Also check correlation of each G_est[k] with pat_101[i]
    pat101 = np.array([((X[:, i] == 1) & (X[:, i+1] == 0) & (X[:, i+2] == 1)).astype(float) for i in range(10)])
    print("\nUnits with highest |z_ols| or close to 1:")
    near1 = [k for k in range(92) if z_ols[k] > 0.4]
    print(f"Units with z_ols > 0.4 ({len(near1)}): {near1}")
    if near1:
        s_pred = eps_est + G_est[near1].sum(axis=0)
        err_near1 = np.abs(s_pred - goal)
        acc = np.mean(np.round(s_pred) == goal)
        print(f"Sum of z_ols>0.4 units: max_err={err_near1.max():.4f}, RMSE={np.sqrt(np.mean(err_near1**2)):.4f}, round_acc={acc*100:.2f}%")

    # Save estimates for next step
    np.savez("tomography_ols.npz", eps_est=eps_est, G_est=G_est, z_ols=z_ols)


if __name__ == "__main__":
    main()
