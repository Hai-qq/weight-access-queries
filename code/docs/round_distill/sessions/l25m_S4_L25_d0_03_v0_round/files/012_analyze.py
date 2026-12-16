import json
import numpy as np
from pathlib import Path

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)
y_cur = np.array(task["current_output"], dtype=int)
y_des = np.array(task["desired_output"], dtype=int)
target_mask = np.array(task["target_mask"], dtype=bool)
goal_diff = y_des - y_cur

base = json.load(open("answers/q00001.json"))
y_base = np.array(base["outputs"], dtype=int)
print("Base matches task current_output:", np.array_equal(y_base, y_cur))
print("Unique goal_diff values:", np.unique(goal_diff, return_counts=True))

# Check individual 100 indicators
pat100 = np.zeros((10, len(X)), dtype=int)
for i in range(10):
    pat100[i] = (X[:, i] == 1) & (X[:, i+1] == 0) & (X[:, i+2] == 0)
print("goal_diff == 2 * sum(pat100):", np.array_equal(goal_diff, 2 * pat100.sum(axis=0)))

D = np.zeros((92, len(X)), dtype=int)
for q_idx in range(2, 94):
    ans = json.load(open(f"answers/q{q_idx:05d}.json"))
    u = ans["zero_units"][0]
    D[u] = np.array(ans["outputs"], dtype=int) - y_cur

print("\nSummary of single-unit diffs (u: unique values & counts, corr with goal_diff, matches pat100_i?):")
for u in range(92):
    d = D[u]
    vals, cnts = np.unique(d, return_counts=True)
    nz = np.count_nonzero(d)
    # correlation with goal_diff and each pat100[i]
    if nz == 0:
        print(f"h{u:02d}: ALL ZERO")
        continue
    corrs = [np.corrcoef(d, pat100[i])[0, 1] for i in range(10)]
    best_i = int(np.argmax(np.abs(corrs)))
    best_c = corrs[best_i]
    g_corr = np.corrcoef(d, goal_diff)[0, 1]
    val_str = ", ".join(f"{v}:{c}" for v, c in zip(vals, cnts))
    if len(val_str) > 45:
        val_str = f"min={vals.min()}, max={vals.max()}, nz={nz}"
    print(f"h{u:02d}: [{val_str:45s}] g_corr={g_corr:+.3f} best_pat100[{best_i}]={best_c:+.3f}")
