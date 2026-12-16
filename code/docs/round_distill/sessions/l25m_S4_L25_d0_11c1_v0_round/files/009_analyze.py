import json
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)  # (4096, 12)
y_cur = np.array(task["current_output"], dtype=int)
y_des = np.array(task["desired_output"], dtype=int)
target_mask = np.array(task["target_mask"], dtype=bool)
diff_goal = y_cur - y_des  # should be pat_010(x)

# Check format of answer file
q1 = json.load(open("answers/q00001.json"))
print("Answer keys:", list(q1.keys()) if isinstance(q1, dict) else type(q1))
if isinstance(q1, dict):
    print({k: (len(v) if isinstance(v, list) else v) for k, v in q1.items()})
    y0 = np.array(q1["output"] if "output" in q1 else q1["outputs"], dtype=int)
else:
    y0 = np.array(q1, dtype=int)

print("Baseline matches current_output:", np.array_equal(y0, y_cur))

# Compute individual pat_010 indicators for each i in 0..9
pat010 = np.zeros((10, len(X)), dtype=int)
for i in range(10):
    pat010[i] = ((X[:, i] == 0) & (X[:, i+1] == 1) & (X[:, i+2] == 0)).astype(int)

print("diff_goal matches sum(pat010):", np.array_equal(diff_goal, pat010.sum(axis=0)))

deltas = []
for k in range(74):
    qk = json.load(open(f"answers/q{k+2:05d}.json"))
    yk = np.array(qk["output"] if isinstance(qk, dict) and "output" in qk else (qk["outputs"] if isinstance(qk, dict) else qk), dtype=int)
    dk = y0 - yk
    deltas.append(dk)
    nz = np.count_nonzero(dk)
    vals, counts = np.unique(dk, return_counts=True)
    val_str = ", ".join(f"{v}:{c}" for v, c in zip(vals, counts))
    # Check correlation / match with pat010 positions
    matches = []
    for i in range(10):
        if np.array_equal(dk, pat010[i]):
            matches.append(f"EXACT pat010[{i}]")
        else:
            corr = np.corrcoef(dk, pat010[i])[0, 1] if nz > 0 else 0.0
            if abs(corr) > 0.2:
                matches.append(f"p010[{i}]:r={corr:.3f}")
    # Also check correlation with diff_goal
    corr_goal = np.corrcoef(dk, diff_goal)[0, 1] if nz > 0 else 0.0
    print(f"h{k:02d}: nz={nz:4d} | vals=[{val_str}] | corr_goal={corr_goal:+.3f} | {' '.join(matches)}")

deltas = np.array(deltas)
print("\nUnits with zero delta everywhere:", [k for k in range(74) if np.count_nonzero(deltas[k]) == 0])
