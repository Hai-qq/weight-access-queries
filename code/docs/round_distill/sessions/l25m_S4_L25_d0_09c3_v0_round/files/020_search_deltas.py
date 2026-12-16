import json
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)
y_cur = np.array(task["current_output"], dtype=int)
y_des = np.array(task["desired_output"], dtype=int)
target_mask = np.array(task["target_mask"], dtype=bool)
diff_goal = y_des - y_cur

y0 = np.array(json.load(open("answers/q00001.json"))["outputs"], dtype=int)
deltas = np.array([np.array(json.load(open(f"answers/q{k+2:05d}.json"))["outputs"], dtype=int) - y0 for k in range(89)])

# Inspect the sum of top units and residuals
# First let's do greedy forward selection + backward/swap on integer sum of deltas vs diff_goal
def eval_subset(S):
    s = deltas[list(S)].sum(axis=0) if S else np.zeros(4096, dtype=int)
    err = diff_goal - s
    mse = np.mean(err**2)
    l1 = np.mean(np.abs(err))
    exact = np.mean(err == 0)
    maxe = np.max(np.abs(err))
    return mse, l1, exact, maxe

S = []
for step in range(12):
    best_k = None
    best_mse = eval_subset(S)[0]
    for k in range(89):
        if k in S:
            continue
        mse, _, _, _ = eval_subset(S + [k])
        if mse < best_mse:
            best_mse = mse
            best_k = k
    if best_k is None:
        break
    S.append(best_k)
    mse, l1, exact, maxe = eval_subset(S)
    print(f"Step {step+1:2d}: +h{best_k:02d} -> S={S} mse={mse:.4f} l1={l1:.4f} exact={exact:.4f} max_err={maxe}")

# Now try 1-swap and 2-add/1-rem local search from S
improved = True
while improved:
    improved = False
    cur_mse = eval_subset(S)[0]
    # Try removing any
    for u in list(S):
        cand = [x for x in S if x != u]
        if eval_subset(cand)[0] < cur_mse - 1e-9:
            S = cand
            improved = True
            break
    if improved:
        print(f"Remove -> S={S} stats={eval_subset(S)}")
        continue
    # Try swapping any
    for u in list(S):
        for v in range(89):
            if v in S:
                continue
            cand = [x for x in S if x != u] + [v]
            if eval_subset(cand)[0] < cur_mse - 1e-9:
                S = cand
                improved = True
                break
        if improved:
            break
    if improved:
        print(f"Swap -> S={S} stats={eval_subset(S)}")
        continue
    # Try adding if len < 12
    if len(S) < 12:
        for v in range(89):
            if v in S:
                continue
            cand = S + [v]
            if eval_subset(cand)[0] < cur_mse - 1e-9:
                S = cand
                improved = True
                break
        if improved:
            print(f"Add -> S={S} stats={eval_subset(S)}")

print("\nFinal greedy+swap S:", sorted(S))
mse, l1, exact, maxe = eval_subset(S)
print(f"Stats: mse={mse:.4f}, l1={l1:.4f}, exact={exact:.4f}, max_err={maxe}")

# Inspect the residual diff_goal - sum_{k in S} deltas[k]
res = diff_goal - deltas[S].sum(axis=0)
vals, cnts = np.unique(res, return_counts=True)
print("Residual distribution:", dict(zip(vals.tolist(), cnts.tolist())))

# Also inspect each unit in S, plus top correlated units with residual!
print("\nUnits in S:")
for k in sorted(S):
    dk = deltas[k]
    vals, cnts = np.unique(dk, return_counts=True)
    print(f"  h{k:02d}: nz={np.count_nonzero(dk):4d} prot_nz={np.count_nonzero(dk[~target_mask]):4d} vals={dict(zip(vals.tolist(), cnts.tolist()))}")

print("\nTop units correlated with residual:")
corrs = []
for k in range(89):
    if np.count_nonzero(deltas[k]) == 0:
        continue
    c = np.corrcoef(deltas[k], res)[0, 1]
    corrs.append((abs(c), c, k))
for _, c, k in sorted(corrs, reverse=True)[:15]:
    dk = deltas[k]
    print(f"  h{k:02d} (in S: {k in S}): corr={c:+.4f} nz={np.count_nonzero(dk):4d} min={dk.min()} max={dk.max()}")
