import json
import glob
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=np.int32)  # (4096, 12)
y_cur = np.array(task["current_output"], dtype=np.int32)
y_des = np.array(task["desired_output"], dtype=np.int32)
diff_target = y_cur - y_des  # should be 3 * pat_011(x)

# Verify diff_target == 3 * pat_011(x)
pat_011_pos = np.zeros((10, len(X)), dtype=np.int32)
for i in range(10):
    pat_011_pos[i] = ((X[:, i] == 0) & (X[:, i+1] == 1) & (X[:, i+2] == 1)).astype(np.int32)
assert np.array_equal(diff_target, 3 * pat_011_pos.sum(axis=0)), "diff_target mismatch!"
print("Verified diff_target == 3 * sum(pat_011_i)")

# Load single-unit ablations
deltas = {}
for path in sorted(glob.glob("answers/q*.json")):
    d = json.load(open(path))
    zu = d["zero_units"]
    if len(zu) == 1:
        k = zu[0]
        deltas[k] = y_cur - np.array(d["outputs"], dtype=np.int32)

print(f"Loaded {len(deltas)} single-unit ablations.")

# Build all pattern indicators
patterns = {}
for name, pat in [
    ("pat_001", (0, 0, 1)),
    ("pat_101", (1, 0, 1)),
    ("pat_011", (0, 1, 1)),
    ("pat_000", (0, 0, 0)),
]:
    for i in range(10):
        patterns[f"{name}_{i}"] = ((X[:, i] == pat[0]) & (X[:, i+1] == pat[1]) & (X[:, i+2] == pat[2])).astype(np.int32)

for name, pat in [
    ("adj_01", (0, 1)),
    ("adj_00", (0, 0)),
]:
    for i in range(11):
        patterns[f"{name}_{i}"] = ((X[:, i] == pat[0]) & (X[:, i+1] == pat[1])).astype(np.int32)

pat_names = list(patterns.keys())
P = np.stack([patterns[n] for n in pat_names], axis=0)  # (62, 4096)

nonzero_units = []
zero_units = []
for k in range(90):
    dk = deltas[k]
    nz = int(np.count_nonzero(dk))
    if nz == 0:
        zero_units.append(k)
        continue
    nonzero_units.append(k)
    vals, counts = np.unique(dk, return_counts=True)
    # Find best correlated pattern
    dk_f = dk.astype(np.float64)
    dk_c = dk_f - dk_f.mean()
    dk_n = np.linalg.norm(dk_c)
    best_corr = -1.0
    best_pat = None
    best_sign = 0
    for idx, name in enumerate(pat_names):
        p = P[idx].astype(np.float64)
        p_c = p - p.mean()
        corr = float(np.dot(dk_c, p_c) / (dk_n * np.linalg.norm(p_c) + 1e-12))
        if abs(corr) > best_corr:
            best_corr = abs(corr)
            best_sign = 1 if corr >= 0 else -1
            best_pat = name
    # Also correlation with total diff_target
    dt_f = diff_target.astype(np.float64)
    dt_c = dt_f - dt_f.mean()
    corr_dt = float(np.dot(dk_c, dt_c) / (dk_n * np.linalg.norm(dt_c) + 1e-12))
    val_str = ", ".join(f"{v}:{c}" for v, c in zip(vals, counts))
    print(f"h{k:2d}: nz={nz:4d} vals=[{val_str}] best={best_pat} (r={best_sign*best_corr:+.3f}) r_target={corr_dt:+.3f}")

print(f"\nNonzero single-ablation units: {len(nonzero_units)}")
print(f"Zero single-ablation units ({len(zero_units)}): {zero_units}")
