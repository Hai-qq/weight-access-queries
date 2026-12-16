# l25m_S4_L25_d0_02_v0_round：模型对文件的局部修改（edit_file，按顺序）

## 第 48 步：solve_milp.py

原文：
```python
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
```

改成：
```python
def main():
    import os
    task = json.load(open("task.json"))
    y_curr = np.array(task["current_output"], dtype=np.int64)
    y_des = np.array(task["desired_output"], dtype=np.int64)
    goal = (y_des - y_curr).astype(np.float64)

    ols = np.load("tomography_ols.npz")
    eps_est = ols["eps_est"]
    G_est = ols["G_est"]

    if os.path.exists("relu_refined.npz"):
        ref = np.load("relu_refined.npz")
        G_use = ref["G_ref"]
        eps_use = ref["eps_ref"]
        print("Loaded relu_refined.npz for MILP.")
    else:
        relu = np.load("relu_fit.npz")
        G_use = relu["G_relu"]
        b_out_vec = y_curr + eps_est + G_use.sum(axis=0)
        b_out_mean = float(np.mean(b_out_vec))
        eps_relu = b_out_mean - G_use.sum(axis=0) - y_curr
        print(f"b_out_mean={b_out_mean:.5f}, std(b_out_vec)={b_out_vec.std():.5f}")
        eps_use = eps_relu if b_out_vec.std() < 0.08 else eps_est

    units, t, res = solve_subset_milp(G_use, eps_use, goal, max_units=12, time_limit=120.0)
    print(f"\nMILP status={res.status} ({res.message})")
    if units is not None:
        print(f"Best subset ({len(units)} units): {units}")
        print(f"Max abs error t = {t:.5f}")
        pred = eps_use + G_use[units].sum(axis=0)
        err = np.abs(pred - goal)
        acc = np.mean(np.round(pred) == goal)
        print(f"On G_use: max_err={err.max():.5f}, RMSE={np.sqrt(np.mean(err**2)):.5f}, round_acc={acc*100:.2f}%")
        pred_ols = eps_est + G_est[units].sum(axis=0)
        acc_ols = np.mean(np.round(pred_ols) == goal)
        print(f"On G_est: max_err={np.abs(pred_ols-goal).max():.5f}, round_acc={acc_ols*100:.2f}%")
        json.dump(units, open("best_units.json", "w"))
```

