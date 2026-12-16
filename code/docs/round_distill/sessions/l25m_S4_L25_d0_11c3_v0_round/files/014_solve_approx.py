import json
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=float)  # (4096, 12)
y_cur = np.array(task["current_output"], dtype=int)
y_des = np.array(task["desired_output"], dtype=int)
diff_goal = (y_cur - y_des).astype(float)

def get_out(path):
    return np.array(json.load(open(path))["outputs"], dtype=int)

y0 = get_out("answers/q00001.json")
deltas = np.zeros((74, len(X)), dtype=float)
for u in range(74):
    yu = get_out(f"answers/q{u+2:05d}.json")
    deltas[u] = y0 - yu

# 1. Unconstrained OLS: deltas.T @ w ~ diff_goal
w_ols, residuals, rank, s = np.linalg.lstsq(deltas.T, diff_goal, rcond=None)
pred_ols = deltas.T @ w_ols
print(f"OLS rank={rank}, max_abs_err={np.max(np.abs(pred_ols - diff_goal)):.4f}, rmse={np.sqrt(np.mean((pred_ols - diff_goal)**2)):.4f}")
order = np.argsort(-np.abs(w_ols))
print("Top 25 OLS weights:")
for u in order[:25]:
    print(f"  h{u:02d}: w={w_ols[u]:+.4f}, nz={np.count_nonzero(deltas[u]):4d}, min={deltas[u].min():+.0f}, max={deltas[u].max():+.0f}")

# 2. Check NNLS / bounded [0,1] LP relaxation of L1 error: min sum_x |sum_u z_u delta_u(x) - diff_goal(x)|
# Even better: solve exact MILP with z_u in {0, 1}, sum(z_u) <= 12, minimizing sum_x |sum_u z_u delta_u(x) - diff_goal(x)|
# Wait: 4096 samples might be a bit large for HiGHS MILP if we include all 4096 slack vars, let's test on a subsample or check first!
# Wait: first let's check ridge/LASSO or just round w_ols!
cand_ols = [int(u) for u in range(74) if w_ols[u] > 0.4]
print("\nUnits with w_ols > 0.4:", cand_ols, f"(count={len(cand_ols)})")
if cand_ols:
    s_cand = deltas[cand_ols].sum(axis=0)
    err = s_cand - diff_goal
    print(f"Sum of deltas for cand_ols: max_abs_err={np.max(np.abs(err)):.1f}, rmse={np.sqrt(np.mean(err**2)):.4f}, exact_matches={np.sum(err == 0)}/4096")
    vals, cnts = np.unique(err, return_counts=True)
    print("Error distribution:", dict(zip(vals.tolist(), cnts.tolist())))

# 3. Also check iterative greedy / OMP with binary z_u in {0, 1}
selected = []
rem = diff_goal.copy()
print("\nGreedy binary forward selection (SSE):")
for step in range(15):
    best_u = None
    best_sse = np.sum(rem**2)
    for u in range(74):
        if u in selected:
            continue
        sse = np.sum((rem - deltas[u])**2)
        if sse < best_sse:
            best_sse = sse
            best_u = u
    if best_u is None:
        print(f"  step {step+1}: no improvement")
        break
    selected.append(best_u)
    rem = rem - deltas[best_u]
    print(f"  step {step+1:2d}: add h{best_u:02d} -> rmse={np.sqrt(best_sse/len(X)):.4f}, max_err={np.max(np.abs(rem)):.1f}, exact={np.sum(rem==0)}/4096")

# 4. Try binary local search (1-opt / 2-opt swap / add / remove, size <= 12) minimizing SSE
def eval_set(S):
    r = deltas[list(S)].sum(axis=0) - diff_goal if S else -diff_goal
    return np.sum(r**2), np.max(np.abs(r)), np.sum(r == 0)

S = set(cand_ols[:12]) if len(cand_ols) <= 12 else set(selected[:12])
improved = True
while improved:
    improved = False
    cur_sse, _, _ = eval_set(S)
    best_move = None
    best_sse = cur_sse
    # remove
    for u in list(S):
        S2 = S - {u}
        sse, _, _ = eval_set(S2)
        if sse < best_sse - 1e-9:
            best_sse = sse
            best_move = S2
    # add
    if len(S) < 12:
        for u in range(74):
            if u not in S:
                S2 = S | {u}
                sse, _, _ = eval_set(S2)
                if sse < best_sse - 1e-9:
                    best_sse = sse
                    best_move = S2
    # swap 1-for-1
    for u in list(S):
        for v in range(74):
            if v not in S:
                S2 = (S - {u}) | {v}
                sse, _, _ = eval_set(S2)
                if sse < best_sse - 1e-9:
                    best_sse = sse
                    best_move = S2
    if best_move is not None:
        S = best_move
        improved = True

sse, maxe, exact = eval_set(S)
print(f"\nLocal search result (|S|={len(S)}): {sorted(S)}")
print(f"  rmse={np.sqrt(sse/len(X)):.4f}, max_err={maxe:.1f}, exact={exact}/4096")
err = deltas[sorted(S)].sum(axis=0) - diff_goal
vals, cnts = np.unique(err, return_counts=True)
print("  Error dist:", dict(zip(vals.tolist(), cnts.tolist())))
