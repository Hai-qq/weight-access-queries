import json
import glob
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=np.int32)
y_curr = np.array(task["current_output"], dtype=np.int32)
y_des = np.array(task["desired_output"], dtype=np.int32)
target_diff = y_curr - y_des

deltas = np.zeros((92, len(X)), dtype=np.int32)
for path in sorted(glob.glob("answers/q*.json")):
    d = json.load(open(path))
    zu = d["zero_units"]
    if len(zu) == 1:
        deltas[zu[0]] = y_curr - np.array(d["outputs"], dtype=np.int32)

# Build all basis patterns
pats = {}
for i in range(11):
    pats[f"01@{i}"] = ((X[:, i]==0) & (X[:, i+1]==1)).astype(np.float64)
    pats[f"00@{i}"] = ((X[:, i]==0) & (X[:, i+1]==0)).astype(np.float64)
    pats[f"10@{i}"] = ((X[:, i]==1) & (X[:, i+1]==0)).astype(np.float64)
for i in range(10):
    pats[f"011@{i}"] = ((X[:, i]==0) & (X[:, i+1]==1) & (X[:, i+2]==1)).astype(np.float64)
    pats[f"010@{i}"] = ((X[:, i]==0) & (X[:, i+1]==1) & (X[:, i+2]==0)).astype(np.float64)
    pats[f"000@{i}"] = ((X[:, i]==0) & (X[:, i+1]==0) & (X[:, i+2]==0)).astype(np.float64)

pat_names = list(pats.keys())
P = np.column_stack([pats[n] for n in pat_names])

# Check how each unit depends on the 12 bits (marginal mean of delta given x_j=1 minus x_j=0)
print("=== ALL 92 UNITS ===")
for k in range(92):
    dk = deltas[k].astype(np.float64)
    nz = np.count_nonzero(deltas[k])
    if nz == 0:
        print(f"h{k:2d}: DEAD (all 0)")
        continue
    # Check bit effects
    bit_effects = []
    for j in range(12):
        diff = dk[X[:, j] == 1].mean() - dk[X[:, j] == 0].mean()
        bit_effects.append(diff)
    bit_effects = np.array(bit_effects)
    active_bits = [j for j in range(12) if abs(bit_effects[j]) > 0.05 * np.max(np.abs(bit_effects))]
    
    # Linear regression of dk onto P (actually let's check top correlated patterns)
    # Better: check exact linear regression of dk onto all patterns + intercept, or just top correlations
    corrs = []
    for n in pat_names:
        c = np.corrcoef(dk, pats[n])[0, 1]
        corrs.append((abs(c), c, n))
    corrs.sort(reverse=True)
    top3 = ", ".join(f"{n}({c:+.2f})" for _, c, n in corrs[:3])
    
    vals, counts = np.unique(deltas[k], return_counts=True)
    sign = "+" if dk.mean() > 0 else "-"
    print(f"h{k:2d}: {sign} nz={nz:4d} min={dk.min():+2.0f} max={dk.max():+2.0f} sum={dk.sum():+6.0f} bits={active_bits} top=[{top3}]")
