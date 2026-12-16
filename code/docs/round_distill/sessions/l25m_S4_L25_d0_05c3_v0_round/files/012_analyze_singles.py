import json
import glob
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=np.int32)
y_curr = np.array(task["current_output"], dtype=np.int32)
y_des = np.array(task["desired_output"], dtype=np.int32)
target_diff = y_curr - y_des  # should be 3 * pat_000(x)

# Verify target_diff
pat_000 = np.zeros((10, len(X)), dtype=np.int32)
for i in range(10):
    pat_000[i] = ((X[:, i] == 0) & (X[:, i+1] == 0) & (X[:, i+2] == 0)).astype(np.int32)

print("target_diff == 3 * sum(pat_000):", np.array_equal(target_diff, 3 * pat_000.sum(axis=0)))

deltas = np.zeros((92, len(X)), dtype=np.int32)
for path in sorted(glob.glob("answers/q*.json")):
    d = json.load(open(path))
    zu = d["zero_units"]
    out = np.array(d["outputs"], dtype=np.int32)
    if len(zu) == 0:
        print("Base query matches current_output:", np.array_equal(out, y_curr))
    elif len(zu) == 1:
        k = zu[0]
        deltas[k] = y_curr - out

# Inspect each unit's delta
print("\nUnit summary:")
nonzero_units = []
for k in range(92):
    dk = deltas[k]
    vals, counts = np.unique(dk, return_counts=True)
    n_nz = np.count_nonzero(dk)
    corr = np.corrcoef(dk, target_diff)[0, 1] if n_nz > 0 else 0.0
    # Also check correlation with each pat_000[i]
    best_i = -1
    best_c = 0.0
    if n_nz > 0:
        for i in range(10):
            c = np.corrcoef(dk, pat_000[i])[0, 1]
            if abs(c) > abs(best_c):
                best_c = c
                best_i = i
    if n_nz > 0:
        nonzero_units.append(k)
    val_str = ", ".join(f"{v}:{c}" for v, c in zip(vals, counts))
    if abs(best_c) > 0.3 or n_nz == 0 or len(vals) <= 4:
        print(f"h{k:2d}: nz={n_nz:4d}, corr_tgt={corr:+.3f}, best_p000=p{best_i}({best_c:+.3f}), vals=[{val_str}]")

print(f"\nTotal units with nonzero single-ablation effect: {len(nonzero_units)} / 92")
print("\nAll units sorted by |corr_tgt|:")
corrs = []
for k in range(92):
    dk = deltas[k]
    n_nz = np.count_nonzero(dk)
    corr = np.corrcoef(dk, target_diff)[0, 1] if n_nz > 0 else 0.0
    vals, counts = np.unique(dk, return_counts=True)
    val_str = ", ".join(f"{v}:{c}" for v, c in zip(vals, counts))
    corrs.append((abs(corr), corr, k, n_nz, val_str))
corrs.sort(reverse=True)
for _, corr, k, n_nz, val_str in corrs[:30]:
    # find best pattern
    best_i = -1
    best_c = 0.0
    if n_nz > 0:
        for i in range(10):
            c = np.corrcoef(deltas[k], pat_000[i])[0, 1]
            if abs(c) > abs(best_c):
                best_c = c
                best_i = i
    print(f"h{k:2d}: corr_tgt={corr:+.4f}, best_p000=p{best_i}({best_c:+.4f}), nz={n_nz:4d}, vals=[{val_str}]")
