import json
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)
y_cur = np.array(task["current_output"], dtype=int)
y_des = np.array(task["desired_output"], dtype=int)
tmask = np.array(task["target_mask"], dtype=bool)
y0 = np.array(json.load(open("answers/q00001.json"))["outputs"], dtype=int)
deltas = np.array([np.array(json.load(open(f"answers/q{k+2:05d}.json"))["outputs"], dtype=int) - y0 for k in range(89)])

# 1. Check the exact distribution of y_des - yS for q00095 ([15, 25, 60, 63, 65, 71])
# grouped by (x0..x7) or by pat000 windows!
q95 = json.load(open("answers/q00095.json"))
y95 = np.array(q95["outputs"], dtype=int)
err95 = y_des - y95
pat000 = np.array([((X[:, i] == 0) & (X[:, i+1] == 0) & (X[:, i+2] == 0)).astype(int) for i in range(10)])

print("=== q95 error broken down by which pat000 windows are active ===")
# Group by x0..x4 (32 patterns) and by x5..x7 (8 patterns)
print("\nMean err95 by (x0,x1,x2,x3,x4):")
for v in range(32):
    bits = [(v >> (4-b)) & 1 for b in range(5)]
    m = np.all(X[:, :5] == bits, axis=1)
    vals, cnts = np.unique(err95[m], return_counts=True)
    if np.any(err95[m] != 0):
        print(f"  x0..4={''.join(map(str,bits))}: mean={err95[m].mean():.3f} dist={dict(zip(vals.tolist(), cnts.tolist()))}")

print("\nMean err95 by (x4,x5,x6,x7,x8):")
for v in range(32):
    bits = [(v >> (4-b)) & 1 for b in range(5)]
    m = np.all(X[:, 4:9] == bits, axis=1)
    vals, cnts = np.unique(err95[m], return_counts=True)
    if err95[m].mean() > 0.6:
        print(f"  x4..8={''.join(map(str,bits))}: mean={err95[m].mean():.3f} dist={dict(zip(vals.tolist(), cnts.tolist()))}")

# 2. Check the exact values of h25, h60, h63, h65, h84, h55, h78, h71, h15 by their local bits!
print("\n=== h25 by x8..11 ===")
for v in range(16):
    bits = [(v >> (3-b)) & 1 for b in range(4)]
    m = np.all(X[:, 8:12] == bits, axis=1)
    if np.any(deltas[25][m] != 0):
        print(f"  x8..11={''.join(map(str,bits))}: {dict(zip(*[a.tolist() for a in np.unique(deltas[25][m], return_counts=True)]))}")

print("\n=== h60 by x5..9 ===")
for v in range(32):
    bits = [(v >> (4-b)) & 1 for b in range(5)]
    m = np.all(X[:, 5:10] == bits, axis=1)
    if np.any(deltas[60][m] != 0):
        print(f"  x5..9={''.join(map(str,bits))}: {dict(zip(*[a.tolist() for a in np.unique(deltas[60][m], return_counts=True)]))}")

print("\n=== h63 by x3..7 ===")
for v in range(32):
    bits = [(v >> (4-b)) & 1 for b in range(5)]
    m = np.all(X[:, 3:8] == bits, axis=1)
    if np.any(deltas[63][m] != 0):
        print(f"  x3..7={''.join(map(str,bits))}: {dict(zip(*[a.tolist() for a in np.unique(deltas[63][m], return_counts=True)]))}")

print("\n=== h55 by x4..7 ===")
for v in range(16):
    bits = [(v >> (3-b)) & 1 for b in range(4)]
    m = np.all(X[:, 4:8] == bits, axis=1)
    if np.any(deltas[55][m] != 0):
        print(f"  x4..7={''.join(map(str,bits))}: {dict(zip(*[a.tolist() for a in np.unique(deltas[55][m], return_counts=True)]))}")

print("\n=== h65 by x5..7 ===")
for v in range(8):
    bits = [(v >> (2-b)) & 1 for b in range(3)]
    m = np.all(X[:, 5:8] == bits, axis=1)
    if np.any(deltas[65][m] != 0):
        print(f"  x5..7={''.join(map(str,bits))}: {dict(zip(*[a.tolist() for a in np.unique(deltas[65][m], return_counts=True)]))}")

print("\n=== h84 by x5..7 ===")
for v in range(8):
    bits = [(v >> (2-b)) & 1 for b in range(3)]
    m = np.all(X[:, 5:8] == bits, axis=1)
    if np.any(deltas[84][m] != 0):
        print(f"  x5..7={''.join(map(str,bits))}: {dict(zip(*[a.tolist() for a in np.unique(deltas[84][m], return_counts=True)]))}")

print("\n=== h71 by x0..4 ===")
for v in range(32):
    bits = [(v >> (4-b)) & 1 for b in range(5)]
    m = np.all(X[:, 0:5] == bits, axis=1)
    if np.any(deltas[71][m] != 0):
        print(f"  x0..4={''.join(map(str,bits))}: {dict(zip(*[a.tolist() for a in np.unique(deltas[71][m], return_counts=True)]))}")

print("\n=== h15 by x0..4 ===")
for v in range(32):
    bits = [(v >> (4-b)) & 1 for b in range(5)]
    m = np.all(X[:, 0:5] == bits, axis=1)
    if np.any(deltas[15][m] != 0):
        print(f"  x0..4={''.join(map(str,bits))}: {dict(zip(*[a.tolist() for a in np.unique(deltas[15][m], return_counts=True)]))}")
