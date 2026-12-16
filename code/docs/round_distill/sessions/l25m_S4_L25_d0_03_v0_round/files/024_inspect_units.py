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

# For each unit, check influence of each bit x_j: mean(d | x_j=1) - mean(d | x_j=0)
# and also max abs change when flipping bit j!
# Notice inputs in task.json are ordered 0..4095 in standard binary order? Let's verify!
idx_check = (X @ (1 << np.arange(11, -1, -1)))
print("Standard binary order:", np.array_equal(idx_check, np.arange(4096)))

for u in range(92):
    d = D[u]
    if not np.any(d):
        continue
    flips = []
    for bit in range(12):
        mask = 1 << (11 - bit)
        idx0 = np.where((np.arange(4096) & mask) == 0)[0]
        idx1 = idx0 | mask
        diff = d[idx1] - d[idx0]
        nz = np.count_nonzero(diff)
        if nz > 0:
            mean_d = diff.mean()
            flips.append(f"x{bit}({mean_d:+.2f},{nz})")
    sign = "+" if d.max() > 0 else "-"
    print(f"h{u:02d} ({sign}, nz={np.count_nonzero(d):4d}, max={np.abs(d).max()}): " + " ".join(flips))
