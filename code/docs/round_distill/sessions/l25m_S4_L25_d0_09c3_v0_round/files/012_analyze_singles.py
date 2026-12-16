import json
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)
y_cur = np.array(task["current_output"], dtype=int)
y_des = np.array(task["desired_output"], dtype=int)
target_mask = np.array(task["target_mask"], dtype=bool)
diff_goal = y_des - y_cur

# Verify diff_goal == 3 * pat_000(x)
pat000_windows = np.array([((X[:, i] == 0) & (X[:, i+1] == 0) & (X[:, i+2] == 0)).astype(int) for i in range(10)])
assert np.array_equal(diff_goal, 3 * pat000_windows.sum(axis=0)), "diff_goal mismatch!"

q1 = json.load(open("answers/q00001.json"))
y0 = np.array(q1["outputs"], dtype=int)
print("Unmodified matches y_cur:", np.array_equal(y0, y_cur), "max diff:", np.max(np.abs(y0 - y_cur)))

deltas = []
for k in range(89):
    q = json.load(open(f"answers/q{k+2:05d}.json"))
    assert q["zero_units"] == [k]
    yk = np.array(q["outputs"], dtype=int)
    dk = yk - y0
    deltas.append(dk)
deltas = np.array(deltas) # (89, 4096)

# Check stats of each delta
nonzero_units = []
zero_units = []
for k in range(89):
    dk = deltas[k]
    nz = np.count_nonzero(dk)
    vals, cnts = np.unique(dk, return_counts=True)
    if nz == 0:
        zero_units.append(k)
    else:
        nonzero_units.append(k)
        # Check if dk is proportional to any pat000 window or other window
        # Also check correlation with diff_goal and each pat000 window
        corrs = [np.corrcoef(dk, pat000_windows[i])[0, 1] for i in range(10)]
        best_i = int(np.argmax(np.abs(corrs)))
        best_c = corrs[best_i]
        # Check if dk has nonzero entries on protected region (where diff_goal == 0)
        prot_nz = np.count_nonzero(dk[~target_mask])
        targ_nz = np.count_nonzero(dk[target_mask])
        print(f"h{k:02d}: nz={nz:4d} (targ={targ_nz:4d}, prot={prot_nz:4d}) vals={dict(zip(vals.tolist(), cnts.tolist()))} best_pat000=w{best_i}({best_c:+.3f})")

print(f"\nTotal nonzero units: {len(nonzero_units)}, zero-effect units: {len(zero_units)}")
print("Zero-effect units:", zero_units)
