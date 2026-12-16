import json
import numpy as np

task = json.load(open("task.json"))
y_curr = np.array(task["current_output"], dtype=int)
y_des = np.array(task["desired_output"], dtype=int)
diff_goal = (y_curr - y_des).astype(float)

data = np.load("recon_relu.npz")
F_relu = data["F_relu"]       # (89, 4096)
eps_relu = data["eps_relu"]   # (4096,)
eps_hat = np.load("recon.npz")["eps_hat"]

def search_subsets(target, name, max_k=12):
    # Greedy forward selection minimizing L2 error, then 1-swap / add / drop minimizing L2 and L_inf
    selected = []
    cur = np.zeros_like(target)
    for step in range(max_k):
        best_u, best_loss = None, np.sum((cur - target)**2)
        for u in range(89):
            if u in selected:
                continue
            loss = np.sum((cur + F_relu[u] - target)**2)
            if loss < best_loss:
                best_loss = loss
                best_u = u
        if best_u is None:
            break
        selected.append(best_u)
        cur = cur + F_relu[best_u]
        print(f"  [{name}] step {len(selected):2d}: +h{best_u:2d} | rmse={np.sqrt(best_loss/len(target)):.4f} | max_err={np.max(np.abs(cur-target)):.4f}")
    
    # Local search (add, drop, 1-swap, 2-swap) on L2 then L_inf
    for metric_name, fn in [("L2", lambda e: np.sum(e**2)), ("Linf", lambda e: np.max(np.abs(e)))]:
        improved = True
        while improved:
            improved = False
            base = fn(cur - target)
            # try drop
            for u in list(selected):
                val = fn(cur - F_relu[u] - target)
                if val < base - 1e-9:
                    selected.remove(u)
                    cur = cur - F_relu[u]
                    base = val
                    improved = True
                    break
            if improved:
                continue
            # try add if len < max_k
            if len(selected) < max_k:
                for u in range(89):
                    if u in selected:
                        continue
                    val = fn(cur + F_relu[u] - target)
                    if val < base - 1e-9:
                        selected.append(u)
                        cur = cur + F_relu[u]
                        base = val
                        improved = True
                        break
                if improved:
                    continue
            # try 1-swap
            for u in list(selected):
                base_without = cur - F_relu[u]
                for v in range(89):
                    if v in selected:
                        continue
                    val = fn(base_without + F_relu[v] - target)
                    if val < base - 1e-9:
                        selected.remove(u)
                        selected.append(v)
                        cur = base_without + F_relu[v]
                        base = val
                        improved = True
                        break
                if improved:
                    break
        print(f"  [{name}] after {metric_name} local search: {sorted(selected)} (k={len(selected)}) | rmse={np.sqrt(np.mean((cur-target)**2)):.4f} | max_err={np.max(np.abs(cur-target)):.4f}")
    return sorted(selected)

s1 = search_subsets(diff_goal + eps_relu, "goal+eps_relu")
s2 = search_subsets(diff_goal + eps_hat, "goal+eps_hat")
s3 = search_subsets(diff_goal, "goal_only")
