import json
import glob
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=np.int32)
y_curr = np.array(task["current_output"], dtype=np.int32)
y_des = np.array(task["desired_output"], dtype=np.int32)
target_diff = (y_curr - y_des).astype(np.float64)

deltas = np.zeros((92, len(X)), dtype=np.float64)
for path in sorted(glob.glob("answers/q*.json")):
    d = json.load(open(path))
    zu = d["zero_units"]
    if len(zu) == 1:
        deltas[zu[0]] = (y_curr - np.array(d["outputs"], dtype=np.int32)).astype(np.float64)

# 1. Ordinary least squares of target_diff onto deltas.T
# Exclude dead units
alive = [k for k in range(92) if np.any(deltas[k] != 0)]
A = deltas[alive].T  # (4096, len(alive))
coef, residuals, rank, s = np.linalg.lstsq(A, target_diff, rcond=None)
pred = A @ coef
print(f"OLS R^2 = {1 - np.sum((target_diff - pred)**2) / np.sum((target_diff - target_diff.mean())**2):.6f}")
print(f"OLS max abs err = {np.max(np.abs(target_diff - pred)):.4f}, RMSE = {np.sqrt(np.mean((target_diff - pred)**2)):.4f}")
print("\nTop OLS coefficients (sorted by |coef|):")
order = np.argsort(-np.abs(coef))
for idx in order[:25]:
    k = alive[idx]
    print(f"  h{k:2d}: coef={coef[idx]:+.4f}, nz={np.count_nonzero(deltas[k]):4d}, min={deltas[k].min():+2.0f}, max={deltas[k].max():+2.0f}")

# 2. Check the candidate 12 units from OLS (coef > 0.3)
cand_ols = [alive[idx] for idx in order if coef[idx] > 0.3]
print("\nUnits with OLS coef > 0.3:", sorted(cand_ols), f"(count={len(cand_ols)})")
if len(cand_ols) > 0:
    s_cand = deltas[cand_ols].sum(axis=0)
    err = s_cand - target_diff
    vals, cnts = np.unique(err.astype(int), return_counts=True)
    print("Sum of deltas(cand_ols) - target_diff dist:", dict(zip(vals.tolist(), cnts.tolist())))

# 3. Also check non-negative least squares / L1 MILP with <= 12 binary vars
# Minimize sum_x |sum_k z_k deltas[k, x] - target_diff[x]| s.t. sum z_k <= 12, z_k in {0, 1}
# Actually let's check if 4096 rows is fast for scipy milp or if we can use L2 / greedy first
# Let's do greedy forward/backward + 2-opt on L2 error first, super fast!
def eval_set(S):
    if not S:
        diff = -target_diff
    else:
        diff = deltas[list(S)].sum(axis=0) - target_diff
    return np.sum(diff**2), np.count_nonzero(diff != 0), np.max(np.abs(diff))

S = set()
for step in range(12):
    best_score = (1e18, 1e18, 1e18)
    best_k = None
    cur_sum = deltas[list(S)].sum(axis=0) if S else np.zeros(len(X))
    for k in alive:
        if k in S:
            continue
        diff = cur_sum + deltas[k] - target_diff
        sc = (np.sum(diff**2), np.count_nonzero(diff != 0), np.max(np.abs(diff)))
        if sc < best_score:
            best_score = sc
            best_k = k
    S.add(best_k)
    print(f"Greedy step {step+1:2d}: add h{best_k:2d} -> L2={best_score[0]:.0f}, mismatches={best_score[1]}, max_err={best_score[2]:.0f}")

# Local search (add/remove/swap) with |S| <= 12
improved = True
while improved:
    improved = False
    cur_sc = eval_set(S)
    # Try remove
    for k in list(S):
        S2 = S - {k}
        sc = eval_set(S2)
        if sc < cur_sc:
            S = S2
            cur_sc = sc
            improved = True
            print(f"Removed h{k} -> {cur_sc}")
            break
    if improved:
        continue
    # Try add if |S| < 12
    if len(S) < 12:
        for k in alive:
            if k not in S:
                S2 = S | {k}
                sc = eval_set(S2)
                if sc < cur_sc:
                    S = S2
                    cur_sc = sc
                    improved = True
                    print(f"Added h{k} -> {cur_sc}")
                    break
    if improved:
        continue
    # Try swap
    for k_out in list(S):
        for k_in in alive:
            if k_in in S:
                continue
            S2 = (S - {k_out}) | {k_in}
            sc = eval_set(S2)
            if sc < cur_sc:
                S = S2
                cur_sc = sc
                improved = True
                print(f"Swapped h{k_out} -> h{k_in} -> {cur_sc}")
                break
        if improved:
            break

print("\nBest local-search set from single deltas:", sorted(S), f"(len={len(S)})")
err = deltas[list(S)].sum(axis=0) - target_diff
vals, cnts = np.unique(err.astype(int), return_counts=True)
print("Error dist:", dict(zip(vals.tolist(), cnts.tolist())))
