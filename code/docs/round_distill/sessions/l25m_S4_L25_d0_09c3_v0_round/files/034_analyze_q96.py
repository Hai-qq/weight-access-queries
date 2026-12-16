import json
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)
y_cur = np.array(task["current_output"], dtype=int)
y_des = np.array(task["desired_output"], dtype=int)
tmask = np.array(task["target_mask"], dtype=bool)
y0 = np.array(json.load(open("answers/q00001.json"))["outputs"], dtype=int)
deltas = np.array([np.array(json.load(open(f"answers/q{k+2:05d}.json"))["outputs"], dtype=int) - y0 for k in range(89)])

pat000 = np.array([((X[:, i] == 0) & (X[:, i+1] == 0) & (X[:, i+2] == 0)).astype(int) for i in range(10)])

for qid in [94, 95, 96]:
    q = json.load(open(f"answers/q{qid:05d}.json"))
    S = q["zero_units"]
    yS = np.array(q["outputs"], dtype=int)
    err = y_des - yS # we want to ADD err to yS (i.e. add units with delta ~ err)
    print(f"\n=== q{qid:05d} S={S} ===")
    print(f"err dist: {dict(zip(*[a.tolist() for a in np.unique(err, return_counts=True)]))}")
    print(f"err on target: {dict(zip(*[a.tolist() for a in np.unique(err[tmask], return_counts=True)]))}")
    print(f"err on prot:   {dict(zip(*[a.tolist() for a in np.unique(err[~tmask], return_counts=True)]))}")
    # Correlate err with each bit x_0..x_11 and each pat000 window
    bit_c = [round(float(np.corrcoef(err, X[:, j])[0, 1]), 3) for j in range(12)]
    w_c = [round(float(np.corrcoef(err, pat000[i])[0, 1]), 3) for i in range(10)]
    print(f"err bit corrs: {bit_c}")
    print(f"err pat000 corrs: {w_c}")
    # Correlate err with all 89 deltas
    corrs = []
    for k in range(89):
        if np.count_nonzero(deltas[k]) == 0:
            continue
        c = float(np.corrcoef(err, deltas[k])[0, 1])
        # Also compute MSE reduction if we naively add deltas[k]
        mse0 = np.mean(err**2)
        mse_add = np.mean((err - deltas[k])**2)
        mse_rem = np.mean((err + deltas[k])**2)
        corrs.append((abs(c), c, k, mse_add - mse0, mse_rem - mse0))
    print("Top correlated units with err (y_des - yS):")
    for _, c, k, d_add, d_rem in sorted(corrs, reverse=True)[:15]:
        print(f"  h{k:02d} (inS={k in S!s:5s}): corr={c:+.4f} nz={np.count_nonzero(deltas[k]):4d} range=[{deltas[k].min():+d},{deltas[k].max():+d}] dMSE_add={d_add:+.4f} dMSE_rem={d_rem:+.4f}")
