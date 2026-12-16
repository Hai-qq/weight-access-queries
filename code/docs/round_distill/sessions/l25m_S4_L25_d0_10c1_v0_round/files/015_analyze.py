import json
import numpy as np
from pathlib import Path

task = json.loads(Path("task.json").read_text())
X = np.array(task["inputs"], dtype=int)  # (4096, 12)
cur = np.array(task["current_output"], dtype=int)
des = np.array(task["desired_output"], dtype=int)
target_mask = np.array(task["target_mask"], dtype=bool)

diff_goal = cur - des  # should be pat_011(x)

# Compute individual pat_011 indicators
I_011 = np.zeros((4096, 10), dtype=int)
for i in range(10):
    I_011[:, i] = ((X[:, i] == 0) & (X[:, i+1] == 1) & (X[:, i+2] == 1)).astype(int)

print("diff_goal matches pat_011:", np.array_equal(diff_goal, I_011.sum(axis=1)))
print("target_mask matches diff_goal != 0:", np.array_equal(target_mask, diff_goal != 0))
print("target count:", target_mask.sum(), "protect count:", (~target_mask).sum())

# Load all single-unit queries
base_payload = json.loads(Path("answers/q00001.json").read_text())
base_out = np.array(base_payload["outputs"], dtype=int)
print("base_out matches cur:", np.array_equal(base_out, cur))

deltas = np.zeros((90, 4096), dtype=int)
for k in range(90):
    p = json.loads(Path(f"answers/q{k+2:05d}.json").read_text())
    assert p["zero_units"] == [k]
    deltas[k] = base_out - np.array(p["outputs"], dtype=int)

print("\nUnit summary:")
nonzero_units = []
zero_units = []
for k in range(90):
    d = deltas[k]
    nz = int((d != 0).sum())
    if nz == 0:
        zero_units.append(k)
        continue
    nonzero_units.append(k)
    vals, cnts = np.unique(d, return_counts=True)
    # Check exact match with any I_011[:, i] or -I_011[:, i]
    matches = []
    for i in range(10):
        if np.array_equal(d, I_011[:, i]):
            matches.append(f"+I011[{i}]")
        elif np.array_equal(d, -I_011[:, i]):
            matches.append(f"-I011[{i}]")
    # Check correlation with each I_011[:, i] and diff_goal
    corrs = [np.corrcoef(d, I_011[:, i])[0, 1] for i in range(10)]
    best_i = int(np.argmax(np.abs(corrs)))
    best_c = corrs[best_i]
    # Also check support overlap with diff_goal == 0 (protected region)
    prot_nz = int((d[~target_mask] != 0).sum())
    print(f"h{k:2d}: nz={nz:4d}, prot_nz={prot_nz:3d}, vals={dict(zip(vals.tolist(), cnts.tolist()))}, best_I011=({best_i}, {best_c:+.3f}), exact={matches}")

print(f"\nNonzero units: {len(nonzero_units)}, All-zero units: {len(zero_units)} -> {zero_units}")
