import json
import numpy as np
from pathlib import Path

task = json.loads(Path("task.json").read_text())
X = np.array(task["inputs"], dtype=int)
cur = np.array(task["current_output"], dtype=int)
des = np.array(task["desired_output"], dtype=int)
diff_goal = cur - des  # pat_011

base_out = np.array(json.loads(Path("answers/q00001.json").read_text())["outputs"], dtype=int)
deltas = np.zeros((90, 4096), dtype=int)
for k in range(90):
    p = json.loads(Path(f"answers/q{k+2:05d}.json").read_text())
    deltas[k] = base_out - np.array(p["outputs"], dtype=int)

I_011 = np.zeros((4096, 10), dtype=int)
for i in range(10):
    I_011[:, i] = ((X[:, i]==0) & (X[:, i+1]==1) & (X[:, i+2]==1)).astype(int)

pos_units = [k for k in range(90) if deltas[k].sum() > 0]
neg_units = [k for k in range(90) if deltas[k].sum() < 0]
zero_units = [k for k in range(90) if np.all(deltas[k] == 0)]
print("pos_units:", len(pos_units), pos_units)
print("neg_units:", len(neg_units))
print("zero_units:", len(zero_units), zero_units)

# Check h18 + h79
s = deltas[18] + deltas[79]
print("\nh18 + h79 unique vals:", dict(zip(*np.unique(s, return_counts=True))))
for i in range(10):
    acc = (s == I_011[:, i]).mean()
    corr = np.corrcoef(s, I_011[:, i])[0, 1]
    if abs(corr) > 0.2:
        print(f"  vs I_011[{i}]: acc={acc:.4f}, corr={corr:+.4f}")

# Check ALL pairs (p, n) for best correlation/match with each I_011[i] or diff_goal!
print("\nBest pairs (p in pos, n in neg) vs each I_011[i]:")
for i in range(10):
    best = []
    target = I_011[:, i]
    for p in pos_units:
        # single pos
        mse = np.mean((deltas[p] - target)**2)
        best.append((mse, (p,), np.corrcoef(deltas[p], target)[0,1]))
        for n in neg_units:
            comb = deltas[p] + deltas[n]
            mse = np.mean((comb - target)**2)
            best.append((mse, (p, n), np.corrcoef(comb, target)[0,1]))
    best.sort()
    print(f"  I_011[{i}]:", [(round(m, 4), u, round(c, 3)) for m, u, c in best[:5]])

# Check ALL pairs (p1, p2) or (u1, u2) in general vs diff_goal
print("\nCheck sum of ALL 11 pos_units vs diff_goal and cur:")
sum_pos = deltas[pos_units].sum(axis=0)
print("sum_pos stats: min, max, mean:", sum_pos.min(), sum_pos.max(), sum_pos.mean())
print("corr(sum_pos, diff_goal):", np.corrcoef(sum_pos, diff_goal)[0, 1])

# Let's check exact values of deltas[18] and deltas[79] as function of (x4, x5, x6, x7)!
print("\nMean deltas[18] and deltas[79] by (x4, x5, x6, x7):")
for b in range(16):
    x4, x5, x6, x7 = (b>>3)&1, (b>>2)&1, (b>>1)&1, b&1
    m = (X[:,4]==x4) & (X[:,5]==x5) & (X[:,6]==x6) & (X[:,7]==x7)
    d18 = deltas[18][m]
    d79 = deltas[79][m]
    ds = d18 + d79
    print(f"  ({x4}{x5}{x6}{x7}) I011[5]={int(x5==0 and x6==1 and x7==1)} | h18={d18.mean():+5.2f} [{d18.min()},{d18.max()}] | h79={d79.mean():+5.2f} [{d79.min()},{d79.max()}] | sum={ds.mean():+5.2f}")
