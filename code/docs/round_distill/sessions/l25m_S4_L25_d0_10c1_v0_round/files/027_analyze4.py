import json
import numpy as np
from pathlib import Path
from scipy.optimize import milp, LinearConstraint, Bounds

task = json.loads(Path("task.json").read_text())
X = np.array(task["inputs"], dtype=int)
cur = np.array(task["current_output"], dtype=int)
des = np.array(task["desired_output"], dtype=int)
diff_goal = cur - des  # pat_011

base_out = np.array(json.loads(Path("answers/q00001.json").read_text())["outputs"], dtype=int)
deltas = np.zeros((90, 4096), dtype=float)
for k in range(90):
    p = json.loads(Path(f"answers/q{k+2:05d}.json").read_text())
    deltas[k] = base_out - np.array(p["outputs"], dtype=int)

# 1. Check correlation of each unit with ALL 6 pattern types and individual positions
patterns = {}
for name, pat in [("001", (0,0,1)), ("101", (1,0,1)), ("011", (0,1,1)), ("000", (0,0,0))]:
    arr = np.zeros((4096, 10), dtype=int)
    for i in range(10):
        arr[:, i] = ((X[:, i]==pat[0]) & (X[:, i+1]==pat[1]) & (X[:, i+2]==pat[2])).astype(int)
    patterns[name] = arr
for name, pat in [("01", (0,1)), ("00", (0,0))]:
    arr = np.zeros((4096, 11), dtype=int)
    for i in range(11):
        arr[:, i] = ((X[:, i]==pat[0]) & (X[:, i+1]==pat[1])).astype(int)
    patterns[name] = arr

# 2. Check greedy / beam search for binary z with sum(z) <= 12 minimizing ||z @ deltas - diff_goal||_2^2
print("=== Greedy search for subset S (|S| <= 12) minimizing MSE(sum_{k in S} deltas[k], pat_011) ===")
S = []
cur_sum = np.zeros(4096)
for step in range(12):
    best_k = None
    best_mse = np.mean((cur_sum - diff_goal)**2)
    for k in range(90):
        if k in S:
            continue
        mse = np.mean((cur_sum + deltas[k] - diff_goal)**2)
        if mse < best_mse:
            best_mse = mse
            best_k = k
    if best_k is None:
        break
    S.append(best_k)
    cur_sum = cur_sum + deltas[best_k]
    max_err = np.max(np.abs(cur_sum - diff_goal))
    acc = np.mean(np.round(cur_sum) == diff_goal)
    print(f"Step {step+1:2d}: add h{best_k:2d} -> MSE={best_mse:.4f}, max_err={max_err:.1f}, exact_acc={acc:.4f}, S={S}")

# 3. Also test swap local search starting from greedy S and from random starts!
def local_search(init_S, max_k=12):
    S = set(init_S)
    cur_sum = deltas[list(S)].sum(axis=0) if S else np.zeros(4096)
    best_mse = np.mean((cur_sum - diff_goal)**2)
    improved = True
    while improved:
        improved = False
        # try add
        if len(S) < max_k:
            for k in range(90):
                if k not in S:
                    mse = np.mean((cur_sum + deltas[k] - diff_goal)**2)
                    if mse < best_mse - 1e-9:
                        best_mse = mse
                        S.add(k)
                        cur_sum = cur_sum + deltas[k]
                        improved = True
                        break
            if improved:
                continue
        # try remove
        for k in list(S):
            mse = np.mean((cur_sum - deltas[k] - diff_goal)**2)
            if mse < best_mse - 1e-9:
                best_mse = mse
                S.remove(k)
                cur_sum = cur_sum - deltas[k]
                improved = True
                break
        if improved:
            continue
        # try 1-swap
        for k_out in list(S):
            base = cur_sum - deltas[k_out]
            for k_in in range(90):
                if k_in not in S:
                    mse = np.mean((base + deltas[k_in] - diff_goal)**2)
                    if mse < best_mse - 1e-9:
                        best_mse = mse
                        S.remove(k_out)
                        S.add(k_in)
                        cur_sum = base + deltas[k_in]
                        improved = True
                        break
            if improved:
                break
    return sorted(S), best_mse, np.mean(np.round(cur_sum) == diff_goal), np.max(np.abs(cur_sum - diff_goal))

print("\n=== Local search (add/remove/1-swap) ===")
S_ls, mse_ls, acc_ls, maxe_ls = local_search(S)
print(f"From greedy: MSE={mse_ls:.4f}, acc={acc_ls:.4f}, max_err={maxe_ls:.1f}, S={S_ls}")

# Also try from each positive unit and random starts
rng = np.random.default_rng(42)
best_overall = (mse_ls, S_ls, acc_ls, maxe_ls)
for trial in range(50):
    init = rng.choice(90, size=rng.integers(1, 13), replace=False).tolist()
    S_t, mse_t, acc_t, maxe_t = local_search(init)
    if mse_t < best_overall[0] - 1e-6:
        best_overall = (mse_t, S_t, acc_t, maxe_t)
        print(f"Trial {trial}: NEW BEST MSE={mse_t:.4f}, acc={acc_t:.4f}, max_err={maxe_t:.1f}, S={S_t}")

print("\nBest overall:", best_overall)
