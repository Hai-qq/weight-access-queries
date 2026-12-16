import json
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)
y_curr = np.array(task["current_output"], dtype=int)
y_des = np.array(task["desired_output"], dtype=int)
target_mask = np.array(task["target_mask"], dtype=bool)
diff_goal = y_curr - y_des

deltas = np.zeros((89, len(X)), dtype=int)
for u in range(89):
    q = json.load(open(f"answers/q{u+2:05d}.json"))
    y_u = np.array(q["outputs"], dtype=int)
    deltas[u] = y_curr - y_u

print("h1 nonzero == ~target_mask?", np.array_equal(deltas[1] != 0, ~target_mask))
print("h1 nonzero & target_mask count:", np.sum((deltas[1] != 0) & target_mask))
print("h1 nonzero & ~target_mask count:", np.sum((deltas[1] != 0) & ~target_mask))

# Check distribution of diff_goal
vals, cnts = np.unique(diff_goal, return_counts=True)
print("diff_goal distribution:", dict(zip(vals.tolist(), cnts.tolist())))

# Check for every unit: how many nonzero on target_mask vs ~target_mask, and mean/min/max
print("\nUnits with max(|delta|) >= 2:")
big_units = []
for u in range(89):
    d = deltas[u]
    if np.max(np.abs(d)) >= 2:
        big_units.append(u)
        on_t = np.sum(d[target_mask] != 0)
        on_p = np.sum(d[~target_mask] != 0)
        # Check which input bits determine d != 0 or exact dependence
        print(f"h{u:2d}: range=[{d.min():3d},{d.max():3d}] nnz={np.count_nonzero(d):4d} (target:{on_t:4d}/3487, prot:{on_p:3d}/609) mean_d={d.mean():+.3f}")

print(f"\nTotal big units (max|d|>=2): {len(big_units)}: {big_units}")

# Check units that are ZERO on protected region (609 inputs) or mostly zero!
print("\nUnits with VERY FEW nonzeros on protected region (~target_mask, 609 inputs):")
for u in range(89):
    d = deltas[u]
    on_t = np.sum(d[target_mask] != 0)
    on_p = np.sum(d[~target_mask] != 0)
    if on_t > 0 and on_p <= 50:
        print(f"h{u:2d}: target_nnz={on_t:4d}, prot_nnz={on_p:3d}, vals={dict(zip(*[a.tolist() for a in np.unique(d, return_counts=True)]))}")

# Check if sum of some units or regression of diff_goal on deltas works!
from numpy.linalg import lstsq
coef, _, _, _ = lstsq(deltas.T, diff_goal, rcond=None)
pred = deltas.T @ coef
print(f"\nOLS R^2 of diff_goal on all 89 single-unit deltas: {1 - np.var(diff_goal - pred)/np.var(diff_goal):.6f}")
print(f"Max abs residual of OLS: {np.max(np.abs(diff_goal - pred)):.4f}")
top_idx = np.argsort(-np.abs(coef))[:25]
print("Top 25 OLS coefficients:")
for idx in top_idx:
    print(f"  h{idx:2d}: coef={coef[idx]:+.4f}, range=[{deltas[idx].min()},{deltas[idx].max()}], nnz={np.count_nonzero(deltas[idx])}")
