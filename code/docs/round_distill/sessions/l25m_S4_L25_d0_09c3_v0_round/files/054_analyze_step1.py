import json
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)
y_cur = np.array(task["current_output"], dtype=int)
y_des = np.array(task["desired_output"], dtype=int)
tmask = np.array(task["target_mask"], dtype=bool)
y0 = np.array(json.load(open("answers/q00001.json"))["outputs"], dtype=int)

for qid, label in [(96, "S0"), (162, "S0+72"), (150, "S0+56"), (165, "S0+75"), (185, "S0-87"), (179, "S0-48")]:
    q = json.load(open(f"answers/q{qid:05d}.json"))
    yS = np.array(q["outputs"], dtype=int)
    err = y_des - yS
    vals, cnts = np.unique(err, return_counts=True)
    print(f"\n=== q{qid:05d} {label} {q['zero_units']} ===")
    print(f"err dist: {dict(zip(vals.tolist(), cnts.tolist()))}")
    # Check bit correlations
    bc = [round(float(np.corrcoef(err, X[:, j])[0, 1]), 3) for j in range(12)]
    print("bit corrs:", bc)
    # Check which blocks of bits explain err (R^2 of grouping by 4-bit windows!)
    for start in range(9):
        # variance explained by X[:, start:start+4]
        tot_var = np.var(err)
        means = []
        within = 0.0
        for v in range(16):
            bits = [(v >> (3-b)) & 1 for b in range(4)]
            m = np.all(X[:, start:start+4] == bits, axis=1)
            within += np.var(err[m]) / 16.0
        r2 = 1.0 - within / tot_var if tot_var > 0 else 0.0
        if r2 > 0.10:
            print(f"  x{start}..x{start+3} explains R^2 = {r2:.3f}")

# Detailed breakdown of q00096 (S0) and q00162 (S0+72) by x0..4 and by x5..9!
for qid, label in [(96, "S0"), (162, "S0+72")]:
    yS = np.array(json.load(open(f"answers/q{qid:05d}.json"))["outputs"], dtype=int)
    err = y_des - yS
    print(f"\n--- {label} err by x0..4 ---")
    for v in range(32):
        bits = [(v >> (4-b)) & 1 for b in range(5)]
        m = np.all(X[:, :5] == bits, axis=1)
        if np.any(err[m] != 0):
            vals, cnts = np.unique(err[m], return_counts=True)
            print(f"  x0..4={''.join(map(str,bits))}: mean={err[m].mean():+.3f} dist={dict(zip(vals.tolist(), cnts.tolist()))}")
    print(f"\n--- {label} err by x5..9 ---")
    for v in range(32):
        bits = [(v >> (4-b)) & 1 for b in range(5)]
        m = np.all(X[:, 5:10] == bits, axis=1)
        if abs(err[m].mean()) > 0.15:
            vals, cnts = np.unique(err[m], return_counts=True)
            print(f"  x5..9={''.join(map(str,bits))}: mean={err[m].mean():+.3f} dist={dict(zip(vals.tolist(), cnts.tolist()))}")
