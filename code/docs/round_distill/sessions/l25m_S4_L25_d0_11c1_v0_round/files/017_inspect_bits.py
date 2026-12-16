import json
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)
y0 = np.array(json.load(open("answers/q00001.json"))["outputs"], dtype=int)
deltas = np.zeros((4096, 74), dtype=int)
for k in range(74):
    yk = np.array(json.load(open(f"answers/q{k+2:05d}.json"))["outputs"], dtype=int)
    deltas[:, k] = y0 - yk

# For each unit, check which input bits flipping causes delta_k to change!
print("Input bit dependencies (number of pairs differing in bit j where delta_k changes):")
for k in range(74):
    dk = deltas[:, k]
    if np.count_nonzero(dk) == 0:
        continue
    deps = []
    for j in range(12):
        # X is ordered? Let's pair by XOR (1 << (11-j)) or index
        pass
    # Build lookup from bitstring to index
    if k == 0:
        powers = 1 << np.arange(11, -1, -1)
        idx_map = np.zeros(4096, dtype=int)
        codes = X @ powers
        idx_map[codes] = np.arange(4096)
        # Reorder X_ord by code 0..4095
    dk_ord = dk[idx_map]
    bit_changes = []
    for j in range(12):
        bit = 1 << (11 - j)
        diff = np.abs(dk_ord - dk_ord[np.arange(4096) ^ bit])
        bit_changes.append(int(np.count_nonzero(diff) // 2))
    nz_bits = [(j, c) for j, c in enumerate(bit_changes) if c > 0]
    if k in [17, 19, 22, 37, 42, 55, 0, 1, 2, 4, 5, 6, 8, 11, 13, 15, 20, 35, 44, 53, 60, 66, 71] or len(nz_bits) <= 5:
        print(f"h{k:02d} (nz={np.count_nonzero(dk):4d}, range=[{dk.min():+d},{dk.max():+d}]): bits={nz_bits}")

# Inspect h17 as a function of bits 2,3,4,5,6
print("\nDetailed look at h17 (mean, min, max by bits x3,x4,x5,x6):")
for bits in range(16):
    b3, b4, b5, b6 = (bits>>3)&1, (bits>>2)&1, (bits>>1)&1, bits&1
    m = (X[:,3]==b3) & (X[:,4]==b4) & (X[:,5]==b5) & (X[:,6]==b6)
    vals, cnts = np.unique(deltas[m, 17], return_counts=True)
    if np.any(vals != 0):
        print(f"  x3..x6={b3}{b4}{b5}{b6}: {dict(zip(vals.tolist(), cnts.tolist()))}")

print("\nDetailed look at h19 (by bits x0,x1,x2,x3,x4):")
for bits in range(32):
    b = [(bits>>(4-i))&1 for i in range(5)]
    m = np.ones(4096, dtype=bool)
    for i in range(5):
        m &= (X[:,i] == b[i])
    vals, cnts = np.unique(deltas[m, 19], return_counts=True)
    if np.any(vals != 0):
        print(f"  x0..x4={''.join(map(str,b))}: {dict(zip(vals.tolist(), cnts.tolist()))}")

print("\nDetailed look at h42 (by bits x8,x9,x10,x11):")
for bits in range(16):
    b = [(bits>>(3-i))&1 for i in range(4)]
    m = np.ones(4096, dtype=bool)
    for i in range(4):
        m &= (X[:,8+i] == b[i])
    vals, cnts = np.unique(deltas[m, 42], return_counts=True)
    if np.any(vals != 0):
        print(f"  x8..x11={''.join(map(str,b))}: {dict(zip(vals.tolist(), cnts.tolist()))}")
