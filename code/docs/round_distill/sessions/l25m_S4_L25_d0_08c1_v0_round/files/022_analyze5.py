import json
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)
y_curr = np.array(task["current_output"], dtype=int)
y_des = np.array(task["desired_output"], dtype=int)
diff_goal = y_curr - y_des

deltas = np.zeros((89, len(X)), dtype=int)
for u in range(89):
    q = json.load(open(f"answers/q{u+2:05d}.json"))
    deltas[u] = y_curr - np.array(q["outputs"], dtype=int)

# Compute pat011[0..9]
pat011 = np.zeros((10, len(X)), dtype=int)
for i in range(10):
    pat011[i] = (X[:, i] == 0) & (X[:, i+1] == 1) & (X[:, i+2] == 1)

print("=== Best pat011[i] correlation for each i=0..9 ===")
for i in range(10):
    corrs = []
    for u in range(89):
        if np.std(deltas[u]) > 0:
            c = np.corrcoef(deltas[u], pat011[i])[0, 1]
            corrs.append((c, u))
    corrs.sort(key=lambda t: -abs(t[0]))
    top = ", ".join(f"h{u}({c:+.3f}, nnz={np.count_nonzero(deltas[u])})" for c, u in corrs[:6])
    print(f"pat011[{i}] (x{i}=0,x{i+1}=1,x{i+2}=1): {top}")

# Check how many positive-delta units fire on each input x!
pos_units = [u for u in range(89) if deltas[u].max() == 1 and deltas[u].min() == 0]
neg_units = [u for u in range(89) if deltas[u].min() == -1 and deltas[u].max() == 0]
print(f"\nNumber of strictly {{0,1}} units: {len(pos_units)}: {pos_units}")
print(f"Number of strictly {{0,-1}} units: {len(neg_units)}: {neg_units}")

pos_sum = deltas[pos_units].sum(axis=0)
neg_sum = (-deltas[neg_units]).sum(axis=0)
print("pos_sum distribution (percentiles):", np.percentile(pos_sum, [0, 10, 25, 50, 75, 90, 99, 100]))
print("corr(pos_sum, diff_goal):", np.corrcoef(pos_sum, diff_goal)[0, 1])
print("corr(neg_sum, diff_goal):", np.corrcoef(neg_sum, diff_goal)[0, 1])

# Check correlation of pos_sum with each input bit x0..x11!
print("corr(pos_sum, x_i):", [round(np.corrcoef(pos_sum, X[:, i])[0, 1], 3) for i in range(12)])
print("corr(pos_sum, pat011[i]):", [round(np.corrcoef(pos_sum, pat011[i])[0, 1], 3) for i in range(10)])

# Check pairwise Jaccard / correlation among the strictly {0,1} units!
# Print top correlated pairs or see if they all fire on the same inputs (epsilon effect!)
print("\nLet's check if pos_units are nested / ordered by threshold on epsilon(x)!")
# Sort pos_units by nnz
pos_sorted = sorted(pos_units, key=lambda u: np.count_nonzero(deltas[u]))
for u in pos_sorted[:10]:
    # Check how often deltas[u]==1 implies pos_sum is high
    m = deltas[u] == 1
    print(f"  h{u:2d} (nnz={m.sum():4d}): mean(pos_sum | d=1) = {pos_sum[m].mean():.1f}, min(pos_sum | d=1) = {pos_sum[m].min()}, mean(diff_goal | d=1) = {diff_goal[m].mean():.2f}")

# Check units whose support is NOT explained by pos_sum (i.e. high correlation with a specific bit/pattern)
print("\n=== Units with low mean(pos_sum | d=1) (meaning they fire even when eps isn't near -0.5!) ===")
for u in pos_sorted:
    m = deltas[u] == 1
    # fraction of d=1 where pos_sum <= 10
    low_frac = np.mean(pos_sum[m] <= 10)
    # best single pat011 corr
    best_p = max(range(10), key=lambda i: abs(np.corrcoef(deltas[u], pat011[i])[0, 1]))
    best_c = np.corrcoef(deltas[u], pat011[best_p])[0, 1]
    if low_frac > 0.15 or abs(best_c) > 0.25:
        print(f"  h{u:2d} (nnz={m.sum():4d}): mean_pos_sum={pos_sum[m].mean():4.1f}, low_frac={low_frac:.2f}, best_pat011[{best_p}]={best_c:+.3f}")
