import json
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)  # (4096, 12)
y_curr = np.array(task["current_output"], dtype=int)
y_des = np.array(task["desired_output"], dtype=int)
target_mask = np.array(task["target_mask"], dtype=bool)
diff_goal = y_curr - y_des  # should equal pat_011(x)

# Verify baseline q00001
q1 = json.load(open("answers/q00001.json"))
print("q1 keys:", q1.keys() if isinstance(q1, dict) else type(q1))
if isinstance(q1, dict):
    for k, v in q1.items():
        print(f"  {k}: {type(v)} len={len(v) if hasattr(v, '__len__') else v}")
    y_base = np.array(q1["outputs"], dtype=int)
else:
    y_base = np.array(q1, dtype=int)

print("baseline == current_output:", np.array_equal(y_base, y_curr))

# Compute pat_011 per position i=0..9
pat011 = np.zeros((10, len(X)), dtype=int)
for i in range(10):
    pat011[i] = (X[:, i] == 0) & (X[:, i+1] == 1) & (X[:, i+2] == 1)

print("diff_goal == sum(pat011):", np.array_equal(diff_goal, pat011.sum(axis=0)))

# Compute single-unit deltas
deltas = np.zeros((89, len(X)), dtype=int)
for u in range(89):
    q = json.load(open(f"answers/q{u+2:05d}.json"))
    y_u = np.array(q["outputs"] if isinstance(q, dict) else q, dtype=int)
    deltas[u] = y_base - y_u

print("\nSummary of single-unit deltas:")
nonzero_units = []
for u in range(89):
    d = deltas[u]
    nnz = int(np.count_nonzero(d))
    if nnz > 0:
        nonzero_units.append(u)
    vals, counts = np.unique(d, return_counts=True)
    val_str = ", ".join(f"{v}:{c}" for v, c in zip(vals, counts))
    # check correlation with diff_goal and each pat011[i]
    matches = []
    for i in range(10):
        if np.array_equal(d, pat011[i]):
            matches.append(f"EXACT pat011[{i}]")
        elif np.array_equal(d, -pat011[i]):
            matches.append(f"EXACT -pat011[{i}]")
    # check subset of support of pat011[i]
    corr_goal = np.corrcoef(d, diff_goal)[0, 1] if nnz > 0 else 0.0
    print(f"h{u:2d}: nnz={nnz:4d} | vals=({val_str}) | corr_goal={corr_goal:+.3f} | {' '.join(matches)}")

print(f"\nTotal units with nonzero single-unit delta: {len(nonzero_units)} / 89")
print("Zero-delta units:", [u for u in range(89) if u not in nonzero_units])
