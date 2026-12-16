import json
import numpy as np
from pathlib import Path

task = json.loads(Path("task.json").read_text())
X = np.array(task["inputs"], dtype=int)  # (4096, 12)
cur = np.array(task["current_output"], dtype=int)
des = np.array(task["desired_output"], dtype=int)
diff_goal = cur - des  # pat_011

base_out = np.array(json.loads(Path("answers/q00001.json").read_text())["outputs"], dtype=int)
deltas = np.zeros((90, 4096), dtype=int)
for k in range(90):
    p = json.loads(Path(f"answers/q{k+2:05d}.json").read_text())
    deltas[k] = base_out - np.array(p["outputs"], dtype=int)

# Note: inputs are ordered 0..4095 in binary (x0 is MSB, x11 is LSB). Let's verify!
idx_check = (X * (2 ** np.arange(11, -1, -1))).sum(axis=1)
assert np.array_equal(idx_check, np.arange(4096))

# For each unit k, compute bit sensitivity: how often does flipping bit j change deltas[k]?
print("Bit sensitivity for all 80 nonzero units (mean |d(x) - d(x^e_j)|):")
for k in range(90):
    d = deltas[k]
    if np.all(d == 0):
        continue
    sens = []
    for j in range(12):
        bit = 1 << (11 - j)
        flipped = d[np.arange(4096) ^ bit]
        # signed average effect of setting x_j from 0 to 1
        mask0 = (X[:, j] == 0)
        eff = (d[~mask0] - d[mask0]).mean()
        diff_cnt = int((d[mask0] != d[~mask0]).sum())
        sens.append((j, eff, diff_cnt))
    top_bits = [(j, round(eff, 3), cnt) for j, eff, cnt in sens if cnt > 0]
    top_bits.sort(key=lambda t: -abs(t[1]))
    # Keep bits with diff_cnt > 10% of max or top 5
    max_cnt = max(t[2] for t in top_bits) if top_bits else 0
    sig_bits = [f"x{j}({eff:+.2f})" for j, eff, cnt in top_bits if abs(eff) >= 0.05 or cnt >= max(3, 0.3*max_cnt)]
    sgn = '+' if d.sum() > 0 else '-'
    print(f"h{k:2d} ({sgn}) nz={int((d!=0).sum()):4d} max={int(np.max(np.abs(d)))} | {', '.join(sig_bits[:8])}")
