import json
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)  # (4096, 12)
y_cur = np.array(task["current_output"], dtype=int)
y_des = np.array(task["desired_output"], dtype=int)
target_mask = np.array(task["target_mask"], dtype=bool)
diff_goal = y_cur - y_des  # what we want to SUBTRACT from y_cur! (= 3 * pat_010(x))

q1 = json.load(open("answers/q00001.json"))
print("q00001 keys:", list(q1.keys()) if isinstance(q1, dict) else type(q1))
if isinstance(q1, dict):
    for k, v in q1.items():
        print(" ", k, type(v).__name__, len(v) if isinstance(v, list) else v)

# Extract outputs
def get_out(path):
    d = json.load(open(path))
    if isinstance(d, dict):
        for k in ("outputs", "output", "y", "predictions"):
            if k in d:
                return np.array(d[k], dtype=int)
        raise KeyError(f"Unknown keys: {d.keys()}")
    return np.array(d, dtype=int)

y0 = get_out("answers/q00001.json")
print("y0 == y_cur:", np.array_equal(y0, y_cur))

# Compute pat_010 at each position i = 0..9
pat010 = np.zeros((10, len(X)), dtype=int)
for i in range(10):
    pat010[i] = (X[:, i] == 0) & (X[:, i+1] == 1) & (X[:, i+2] == 0)

print("diff_goal == 3 * sum(pat010):", np.array_equal(diff_goal, 3 * pat010.sum(axis=0)))

deltas = np.zeros((74, len(X)), dtype=int)
for u in range(74):
    yu = get_out(f"answers/q{u+2:05d}.json")
    deltas[u] = y0 - yu  # contribution removed when zeroing u

print("\nSummary of single-unit deltas (y0 - y_zero_u):")
for u in range(74):
    d = deltas[u]
    nz = np.count_nonzero(d)
    vals, cnts = np.unique(d, return_counts=True)
    # Check correlation with each pat010[i] and with diff_goal
    corr_goal = np.corrcoef(d, diff_goal)[0, 1] if nz > 0 else 0.0
    # Check if d matches c * pat_p_i for any 3-bit pattern or 1-bit or 2-bit
    best_match = ""
    for i in range(10):
        for bits in [(0,0,0),(0,0,1),(0,1,0),(0,1,1),(1,0,0),(1,0,1),(1,1,0),(1,1,1)]:
            m = (X[:, i] == bits[0]) & (X[:, i+1] == bits[1]) & (X[:, i+2] == bits[2])
            for c in (-3, -2, -1, 1, 2, 3):
                if np.array_equal(d, c * m):
                    best_match = f"EXACT {c}*pat_{bits[0]}{bits[1]}{bits[2]}@{i}"
    if not best_match and nz > 0:
        # check 1-bit match
        for i in range(12):
            for c in (-3, -2, -1, 1, 2, 3):
                if np.array_equal(d, c * X[:, i]):
                    best_match = f"EXACT {c}*x{i}"
                elif np.array_equal(d, c * (1 - X[:, i])):
                    best_match = f"EXACT {c}*(1-x{i})"
    print(f"h{u:02d}: nz={nz:4d}, vals={dict(zip(vals.tolist(), cnts.tolist()))}, corr_goal={corr_goal:+.3f} {best_match}")
