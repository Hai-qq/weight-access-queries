import json
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)
y_cur = np.array(task["current_output"], dtype=int)
y_des = np.array(task["desired_output"], dtype=int)
diff_goal = y_cur - y_des

def get_out(path):
    return np.array(json.load(open(path))["outputs"], dtype=int)

y0 = get_out("answers/q00001.json")
deltas = np.zeros((74, len(X)), dtype=int)
for u in range(74):
    deltas[u] = y0 - get_out(f"answers/q{u+2:05d}.json")

S12 = [10, 18, 20, 21, 24, 28, 38, 41, 43, 47, 65, 71]
s = deltas[S12].sum(axis=0)
err = s - diff_goal
vals, cnts = np.unique(err, return_counts=True)
print("S12 sum(deltas) - diff_goal:", dict(zip(vals.tolist(), cnts.tolist())))
print("S12 exact matches:", np.sum(err == 0), "/ 4096, rmse:", np.sqrt(np.mean(err**2)))

# Check individual pairs! Maybe positive and negative units pair up to compute pat_010 at specific positions!
pat010 = np.zeros((10, len(X)), dtype=int)
for i in range(10):
    pat010[i] = (X[:, i] == 0) & (X[:, i+1] == 1) & (X[:, i+2] == 0)

print("\nCheck pairs (u, v) in S12 (and all 74 units) whose delta_u + delta_v matches 3*pat010[i] or combinations:")
for u in S12:
    # check which bits deltas[u] depends on!
    dep = []
    for b in range(12):
        # flip bit b: index xor (1 << (11 - b))
        idx = np.arange(4096) ^ (1 << (11 - b))
        diff_b = np.abs(deltas[u] - deltas[u][idx])
        max_d = diff_b.max()
        mean_d = diff_b.mean()
        if mean_d > 0.05:
            dep.append(f"x{b}(max={max_d},m={mean_d:.2f})")
    print(f"h{u:02d} [min={deltas[u].min():+d}, max={deltas[u].max():+d}]: {', '.join(dep)}")

print("\nCheck ALL 74 units for bit dependence and correlation with each pat010[i]:")
for u in range(74):
    corrs = [np.corrcoef(deltas[u], pat010[i])[0, 1] if np.std(deltas[u]) > 0 else 0 for i in range(10)]
    max_i = int(np.argmax(np.abs(corrs)))
    if abs(corrs[max_i]) > 0.15 or u in S12:
        top_str = ", ".join(f"p{i}:{corrs[i]:+.2f}" for i in range(10) if abs(corrs[i]) > 0.12)
        print(f"h{u:02d} (in S12={u in S12}): {top_str}")

print("\nLet's inspect pairs of S12 units:")
for idx_a in range(len(S12)):
    for idx_b in range(idx_a+1, len(S12)):
        u, v = S12[idx_a], S12[idx_b]
        sm = deltas[u] + deltas[v]
        for i in range(10):
            if np.mean(np.abs(sm - 3*pat010[i])) < 0.8:
                print(f"  h{u:02d} + h{v:02d} ~ 3*pat010@{i}: mae={np.mean(np.abs(sm - 3*pat010[i])):.4f}, exact={np.sum(sm == 3*pat010[i])}/4096")
        for i in range(10):
            for j in range(i+1, 10):
                tgt = 3*(pat010[i] + pat010[j])
                if np.mean(np.abs(sm - tgt)) < 0.8:
                    print(f"  h{u:02d} + h{v:02d} ~ 3*(pat010@{i}+pat010@{j}): mae={np.mean(np.abs(sm - tgt)):.4f}, exact={np.sum(sm == tgt)}/4096")
