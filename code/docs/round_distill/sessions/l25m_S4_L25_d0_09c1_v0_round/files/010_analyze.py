import json
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=np.int32)
curr = np.array(task["current_output"], dtype=np.int32)
des = np.array(task["desired_output"], dtype=np.int32)
mask = np.array(task["target_mask"], dtype=bool)
diff_goal = des - curr  # should be +pat_000(x)

# Verify diff_goal == pat_000(x)
pat_000 = np.zeros(len(X), dtype=np.int32)
pat_000_pos = np.zeros((10, len(X)), dtype=np.int32)
for i in range(10):
    p = ((X[:, i] == 0) & (X[:, i+1] == 0) & (X[:, i+2] == 0)).astype(np.int32)
    pat_000_pos[i] = p
    pat_000 += p

print("diff_goal == pat_000 everywhere:", np.array_equal(diff_goal, pat_000))
print("target mask count:", mask.sum(), "non-target:", (~mask).sum())

base_q = json.load(open("answers/q00001.json"))
print("q00001 keys:", list(base_q.keys()) if isinstance(base_q, dict) else type(base_q))
if isinstance(base_q, dict):
    for k, v in base_q.items():
        print(" ", k, len(v) if isinstance(v, list) else v)
    y0 = np.array(base_q["outputs"] if "outputs" in base_q else base_q["output"], dtype=np.int32)
else:
    y0 = np.array(base_q, dtype=np.int32)

print("y0 == curr everywhere:", np.array_equal(y0, curr))

diffs = []
for u in range(89):
    q = json.load(open(f"answers/q{u+2:05d}.json"))
    yu = np.array(q["outputs"] if isinstance(q, dict) and "outputs" in q else (q["output"] if isinstance(q, dict) else q), dtype=np.int32)
    d = yu - y0
    diffs.append(d)
    nz = np.count_nonzero(d)
    vals, counts = np.unique(d, return_counts=True)
    val_str = ", ".join(f"{v}:{c}" for v, c in zip(vals, counts))
    # check correlation with diff_goal and each pat_000_pos
    exact_pos = [i for i in range(10) if np.array_equal(d, pat_000_pos[i])]
    neg_pos = [i for i in range(10) if np.array_equal(d, -pat_000_pos[i])]
    if nz > 0:
        corr = np.corrcoef(d, diff_goal)[0, 1] if np.std(d) > 0 else 0.0
    else:
        corr = 0.0
    print(f"h{u:02d}: nz={nz:4d} corr={corr:+.3f} vals=[{val_str}] exact_000={exact_pos}")

diffs = np.array(diffs)
print("Total units with zero single-ablation effect:", np.sum(np.all(diffs == 0, axis=1)))
