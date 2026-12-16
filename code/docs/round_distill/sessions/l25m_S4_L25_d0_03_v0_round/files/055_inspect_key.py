import json
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)
y_cur = np.array(task["current_output"], dtype=int)
y_des = np.array(task["desired_output"], dtype=int)
goal_diff = y_des - y_cur

D = np.zeros((92, len(X)), dtype=int)
for q_idx in range(2, 94):
    ans = json.load(open(f"answers/q{q_idx:05d}.json"))
    u = ans["zero_units"][0]
    D[u] = np.array(ans["outputs"], dtype=int) - y_cur

print("=== Middle units h34..h59 ===")
for u in range(34, 60):
    d = D[u]
    if not np.any(d): continue
    flips = []
    for bit in range(12):
        mask = 1 << (11 - bit)
        idx0 = np.where((np.arange(4096) & mask) == 0)[0]
        idx1 = idx0 | mask
        diff = d[idx1] - d[idx0]
        nz = np.count_nonzero(diff)
        if nz > 0:
            flips.append(f"x{bit}({diff.mean():+.2f},{nz})")
    sign = "+" if d.max() > 0 else "-"
    print(f"h{u:02d} ({sign}, nz={np.count_nonzero(d):4d}, max={np.abs(d).max()}): " + " ".join(flips))

print("\n=== Detailed truth tables of key candidate units ===")
def show_table(u, bits):
    d = D[u]
    print(f"\nh{u:02d} grouped by bits {bits}:")
    for pattern in range(1 << len(bits)):
        mask = np.ones(len(X), dtype=bool)
        s = ""
        for j, b in enumerate(bits):
            val = (pattern >> (len(bits) - 1 - j)) & 1
            mask &= (X[:, b] == val)
            s += str(val)
        vals = d[mask]
        if np.any(vals != 0):
            uv, uc = np.unique(vals, return_counts=True)
            print(f"  {s}: mean={vals.mean():+.3f}  counts={dict(zip(uv.tolist(), uc.tolist()))}")

show_table(65, [2,3,4])
show_table(47, [2,3,4])
show_table(80, [3,4,5,6])
show_table(38, [3,4,5,6])
show_table(49, [3,4,5,6])
show_table(78, [3,4,5,6])
show_table(44, [5,6,7,8,9,10])
show_table(69, [6,7,8,9])
show_table(34, [7,8,9,10])
show_table(27, [8,9,10])
show_table(3, [7,8,9,10])
