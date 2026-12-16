# l25m_S4_L25_d0_05c1_v0_round：模型执行的命令（按顺序）

Antigravity 会话 id：`f98168b5-75cb-48ca-a66e-9447f36d9d57`。只收工具调用 run_command 的命令行原文（路径已脱敏），不含命令输出。

## 第 1 步

```bash
ls -la
```

## 第 6 步

```bash
python3 -c '
import json
t = json.load(open("task.json"))
for k, v in t.items():
    if isinstance(v, list):
        print(k, len(v), "sample:", v[:3])
    else:
        print(k, v)
'
```

## 第 8 步

```bash
python3 -c '
import json
patches = [[]] + [[i] for i in range(92)]
with open("patches_single.json", "w") as f:
    json.dump(patches, f)
' && python3 query.py --file patches_single.json | tail -n 10
```

## 第 10 步

```bash
python3 -c '
import json, glob
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int) # (4096, 12)
curr = np.array(task["current_output"], dtype=int)
des = np.array(task["desired_output"], dtype=int)
diff_goal = des - curr # desired change: -pat_000(x)

print("Sample answer file:", json.load(open("answers/q00001.json")).keys() if isinstance(json.load(open("answers/q00001.json")), dict) else type(json.load(open("answers/q00001.json"))))
a1 = json.load(open("answers/q00001.json"))
if isinstance(a1, dict):
    for k, v in a1.items():
        print(" ", k, len(v) if isinstance(v, list) else v)

# Compute pat_000 positions
pat000 = np.zeros((10, 4096), dtype=int)
for i in range(10):
    pat000[i] = ((X[:, i] == 0) & (X[:, i+1] == 0) & (X[:, i+2] == 0)).astype(int)

print("Check diff_goal == -sum(pat000):", np.all(diff_goal == -pat000.sum(axis=0)))

base = np.array(a1["output"] if isinstance(a1, dict) else a1, dtype=int)
print("Check base == curr:", np.all(base == curr))

# Load all 92 single unit ablations
diffs = np.zeros((92, 4096), dtype=int)
for u in range(92):
    d = json.load(open(f"answers/q{u+2:05d}.json"))
    out = np.array(d["output"] if isinstance(d, dict) else d, dtype=int)
    diffs[u] = out - base # = round(y - c_u) - round(y) ≈ -c_u

# Summarize each unit
print("\nUnit summary (nonzero count, min, max, unique values, corr with diff_goal, exact match to -pat000[i]):")
for u in range(92):
    du = diffs[u]
    nz = np.count_nonzero(du)
    uniq, counts = np.unique(du, return_counts=True)
    # Check correlation with diff_goal
    if nz > 0:
        corr = np.corrcoef(du, diff_goal)[0, 1]
    else:
        corr = 0.0
    # Check match with any -pat000[i]
    matches = [i for i in range(10) if np.all(du == -pat000[i])]
    # Also check correlation with each -pat000[i]
    best_i = -1
    best_c = 0
    if nz > 0:
        for i in range(10):
            c = np.corrcoef(du, -pat000[i])[0, 1]
            if abs(c) > abs(best_c):
                best_c = c
                best_i = i
    if nz == 0 or abs(corr) > 0.05 or abs(best_c) > 0.2 or matches:
        print(f"h{u:2d}: nz={nz:4d} vals={dict(zip(uniq.tolist(), counts.tolist()))} corr_goal={corr:+.3f} best_pat000[{best_i}]={best_c:+.3f} exact={matches}")
'
```

## 第 12 步

```bash
python3 -c '
import json
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)
curr = np.array(task["current_output"], dtype=int)
des = np.array(task["desired_output"], dtype=int)
diff_goal = des - curr

pat000 = np.zeros((10, 4096), dtype=int)
for i in range(10):
    pat000[i] = ((X[:, i] == 0) & (X[:, i+1] == 0) & (X[:, i+2] == 0)).astype(int)

base = np.array(json.load(open("answers/q00001.json"))["outputs"], dtype=int)
print("Check base == curr:", np.all(base == curr))

diffs = np.zeros((92, 4096), dtype=int)
for u in range(92):
    d = json.load(open(f"answers/q{u+2:05d}.json"))
    assert d["zero_units"] == [u]
    diffs[u] = np.array(d["outputs"], dtype=int) - base

for u in range(92):
    du = diffs[u]
    nz = np.count_nonzero(du)
    uniq, counts = np.unique(du, return_counts=True)
    corr = np.corrcoef(du, diff_goal)[0, 1] if nz > 0 else 0.0
    matches = [i for i in range(10) if np.all(du == -pat000[i])]
    best_i, best_c = -1, 0.0
    if nz > 0:
        for i in range(10):
            c = np.corrcoef(du, -pat000[i])[0, 1]
            if abs(c) > abs(best_c):
                best_c, best_i = c, i
    print(f"h{u:2d}: nz={nz:4d} vals={dict(zip(uniq.tolist(), counts.tolist()))} corr_goal={corr:+.3f} best_p[{best_i}]={best_c:+.3f} exact={matches}")
'
```

## 第 14 步

```bash
python3 -c '
import json
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)
curr = np.array(task["current_output"], dtype=int)
des = np.array(task["desired_output"], dtype=int)
diff_goal = des - curr

pat000 = np.zeros((10, 4096), dtype=int)
for i in range(10):
    pat000[i] = ((X[:, i] == 0) & (X[:, i+1] == 0) & (X[:, i+2] == 0)).astype(int)

base = np.array(json.load(open("answers/q00001.json"))["outputs"], dtype=int)
diffs = np.zeros((92, 4096), dtype=int)
for u in range(92):
    d = json.load(open(f"answers/q{u+2:05d}.json"))
    diffs[u] = np.array(d["outputs"], dtype=int) - base

# Check h0, h29, h33, h86 specifically against sums of pat000
for u in [0, 29, 33, 86]:
    print(f"=== h{u} ===")
    for i in range(10):
        c = np.corrcoef(diffs[u], -pat000[i])[0, 1]
        if abs(c) > 0.15:
            print(f"  corr with -pat000[{i}]: {c:+.4f}")
    # Check exact match with sums of 1, 2, 3 pat000s
    for i in range(10):
        if np.all(diffs[u] == -pat000[i]):
            print(f"  EXACT == -pat000[{i}]")
        for j in range(i+1, 10):
            err = np.abs(diffs[u] - (-pat000[i] - pat000[j]))
            if err.max() <= 1 and (err > 0).sum() < 200:
                print(f"  near -pat000[{i}]-pat000[{j}]: exact_match={(err==0).sum()}/4096, max_err={err.max()}, diff_vals={dict(zip(*np.unique(diffs[u] - (-pat000[i] - pat000[j]), return_counts=True)))}")

# For EVERY unit, find which input bits it depends on!
# For each bit b, compare diffs[u] on x_b=0 vs x_b=1 (paired by flipping bit b)
print("\nBit sensitivity for all units (count of pairs where flipping x_b changes diffs[u]):")
for u in range(92):
    du = diffs[u]
    if np.count_nonzero(du) == 0:
        continue
    sens = []
    for b in range(12):
        # In task.json, check if inputs are ordered 0..4095 in standard binary!
        pass
    # Let us check ordering of X first
    break

idx = X @ (1 << np.arange(11, -1, -1))
print("Inputs are standard binary 0..4095:", np.all(idx == np.arange(4096)))

for u in range(92):
    du = diffs[u]
    if np.count_nonzero(du) == 0:
        print(f"h{u:2d}: ALL ZERO")
        continue
    bits = []
    for b in range(12):
        stride = 1 << (11 - b)
        # reshape to pairs differing only in bit b
        a = du.reshape(-1, 2, stride)
        chg = np.count_nonzero(a[:, 0, :] != a[:, 1, :])
        if chg > 0:
            bits.append((b, chg))
    # Also compute mean(du) when pat000[i]=1 vs 0, and correlation with diff_goal
    corr = np.corrcoef(du, diff_goal)[0, 1]
    top_bits = [(b, c) for b, c in bits if c >= 100]
    all_b = [b for b, c in bits]
    print(f"h{u:2d}: nz={np.count_nonzero(du):4d} min={du.min():2d} max={du.max():2d} corr={corr:+.3f} top_bits={top_bits} n_sens_bits={len(all_b)}")
'
```

## 第 16 步

```bash
python3 -c '
import json
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)
curr = np.array(task["current_output"], dtype=int)
des = np.array(task["desired_output"], dtype=int)
diff_goal = des - curr

pat000 = np.zeros((10, 4096), dtype=int)
for i in range(10):
    pat000[i] = ((X[:, i] == 0) & (X[:, i+1] == 0) & (X[:, i+2] == 0)).astype(int)

base = np.array(json.load(open("answers/q00001.json"))["outputs"], dtype=int)
diffs = np.zeros((92, 4096), dtype=int)
for u in range(92):
    d = json.load(open(f"answers/q{u+2:05d}.json"))
    diffs[u] = np.array(d["outputs"], dtype=int) - base

# Print units with NEGATIVE diffs (meaning positive contribution to y, so zeroing decreases y!)
print("=== Units with any negative diff (c_u > 0) ===")
for u in range(92):
    du = diffs[u]
    if du.min() < 0:
        nz = np.count_nonzero(du)
        # check overlap with each pat000[i]
        # fraction of nonzero entries where pat000[i]==1, and fraction of pat000[i]==1 where du<0
        hits = []
        for i in range(10):
            p = pat000[i]
            in_p = np.count_nonzero((du < 0) & (p == 1))
            if in_p > 0 and (in_p / nz > 0.3 or in_p / 512 > 0.3):
                hits.append(f"p{i}:{in_p}/{nz}({in_p/512:.2f})")
        # bit sensitivity top 5
        bits = []
        for b in range(12):
            stride = 1 << (11 - b)
            a = du.reshape(-1, 2, stride)
            chg = np.count_nonzero(a[:, 0, :] != a[:, 1, :])
            if chg > 0:
                bits.append((b, int(chg)))
        bits.sort(key=lambda x: -x[1])
        print(f"h{u:2d}: nz={nz:4d} min={du.min():2d} max={du.max():2d} corr={np.corrcoef(du, diff_goal)[0,1]:+.3f} topbits={bits[:5]} pat_hits={hits}")

print("\n=== Units with ONLY non-negative diffs (c_u < 0) that correlate strongly with pat000 ===")
for u in range(92):
    du = diffs[u]
    if du.min() == 0 and du.max() > 0:
        nz = np.count_nonzero(du)
        corrs = [np.corrcoef(du, pat000[i])[0, 1] for i in range(10)]
        bi = int(np.argmax(np.abs(corrs)))
        if abs(corrs[bi]) > 0.3:
            print(f"h{u:2d}: nz={nz:4d} max={du.max():2d} corr_goal={np.corrcoef(du, diff_goal)[0,1]:+.3f} best_pat000[{bi}]={corrs[bi]:+.3f}")
'
```

## 第 18 步

```bash
python3 -c '
import json
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)
curr = np.array(task["current_output"], dtype=int)
des = np.array(task["desired_output"], dtype=int)
diff_goal = des - curr # -pat_000

base = np.array(json.load(open("answers/q00001.json"))["outputs"], dtype=int)
diffs = np.zeros((92, 4096), dtype=float)
for u in range(92):
    d = json.load(open(f"answers/q{u+2:05d}.json"))
    diffs[u] = np.array(d["outputs"], dtype=float) - base

# 1. Ordinary least squares: diffs.T @ w ≈ diff_goal
w_ols, _, _, _ = np.linalg.lstsq(diffs.T, diff_goal, rcond=None)
pred_ols = diffs.T @ w_ols
print("OLS RMSE:", np.sqrt(np.mean((pred_ols - diff_goal)**2)), "max err:", np.max(np.abs(pred_ols - diff_goal)))
top_idx = np.argsort(-np.abs(w_ols))
print("Top 25 OLS weights:")
for u in top_idx[:25]:
    print(f"  h{u:2d}: w={w_ols[u]:+.4f}  nz={np.count_nonzero(diffs[u]):4d}  min={diffs[u].min():+.0f} max={diffs[u].max():+.0f}")

# 2. Check binary greedy (only allowing +1 coefficients, since we are selecting a subset S!)
S = []
cur_sum = np.zeros(4096)
print("\nGreedy subset selection (minimizing L2 to diff_goal):")
for step in range(15):
    best_u = -1
    best_loss = np.sum((cur_sum - diff_goal)**2)
    for u in range(92):
        if u in S:
            continue
        loss = np.sum((cur_sum + diffs[u] - diff_goal)**2)
        if loss < best_loss:
            best_loss = loss
            best_u = u
    if best_u == -1:
        print(f"Step {step+1}: no improvement")
        break
    S.append(best_u)
    cur_sum = cur_sum + diffs[best_u]
    rmse = np.sqrt(best_loss / 4096)
    exact = np.sum(np.round(cur_sum) == diff_goal)
    print(f"Step {step+1:2d}: add h{best_u:2d} -> RMSE={rmse:.4f}, exact={exact}/4096, S={S}")
'
```

## 第 20 步

```bash
python3 -c '
import json
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)
curr = np.array(task["current_output"], dtype=int)
des = np.array(task["desired_output"], dtype=int)
diff_goal = des - curr

pat000 = np.zeros((10, 4096), dtype=int)
for i in range(10):
    pat000[i] = ((X[:, i] == 0) & (X[:, i+1] == 0) & (X[:, i+2] == 0)).astype(int)

base = np.array(json.load(open("answers/q00001.json"))["outputs"], dtype=int)
diffs = np.zeros((92, 4096), dtype=int)
for u in range(92):
    d = json.load(open(f"answers/q{u+2:05d}.json"))
    diffs[u] = np.array(d["outputs"], dtype=int) - base

# 1. Inspect h33 extra 119 inputs
r33 = diffs[33] - (-pat000[7] - pat000[8])
idx33 = np.where(r33 != 0)[0]
print(f"h33 extra diff != 0 count: {len(idx33)}, vals: {np.unique(r33[idx33], return_counts=True)}")
print("Bit means on h33 extra 119 inputs:")
print(np.round(X[idx33].mean(axis=0), 3))
print("Compare X[idx33] on bits 7..11:")
uniq_tail, cnt_tail = np.unique(X[idx33, 7:], axis=0, return_counts=True)
for row, c in zip(uniq_tail, cnt_tail):
    print("  bits 7..11 =", row.tolist(), "count =", int(c))

# 2. Check all pairs (u, v) against -pat000[i] for i in [3, 6, 9] and ALL i
print("\nBest pairs (u, v) matching -pat000[i]:")
for i in range(10):
    target = -pat000[i]
    # Compute ||diffs[u] + diffs[v] - target||^2 efficiently
    # = ||diffs[u] - target||^2 + ||diffs[v]||^2 + 2*(diffs[u]-target)@diffs[v]
    A = diffs.astype(np.float32)
    t = target.astype(np.float32)
    B = A - t[None, :]
    normB = np.sum(B*B, axis=1)
    normA = np.sum(A*A, axis=1)
    dist2 = normB[:, None] + normA[None, :] + 2 * (B @ A.T)
    np.fill_diagonal(dist2, 1e9)
    flat_idx = np.argsort(dist2.ravel())[:5]
    best = []
    seen = set()
    for fi in flat_idx:
        u, v = divmod(int(fi), 92)
        key = (min(u,v), max(u,v))
        if key in seen: continue
        seen.add(key)
        best.append((u, v, float(dist2[u, v])))
    print(f"  -pat000[{i}]: {best[:3]}")

# 3. Check residual after [29, 0, 86, 33]
res4 = diff_goal - (diffs[29] + diffs[0] + diffs[86] + diffs[33])
print("\nResidual after [29, 0, 86, 33]:")
print("  unique vals:", dict(zip(*np.unique(res4, return_counts=True))))
# Check which single units or pairs best reduce res4
A = diffs.astype(np.float32)
t = res4.astype(np.float32)
norm_t = float(np.sum(t*t))
print(f"  ||res4||^2 = {norm_t}")
# Singles
s_dist = np.sum((A - t[None, :])**2, axis=1)
for u in np.argsort(s_dist)[:8]:
    print(f"    +h{u:2d}: dist2={s_dist[u]:.1f} (delta={s_dist[u]-norm_t:+.1f})")
# Pairs
B = A - t[None, :]
normB = np.sum(B*B, axis=1)
normA = np.sum(A*A, axis=1)
dist2 = normB[:, None] + normA[None, :] + 2 * (B @ A.T)
np.fill_diagonal(dist2, 1e9)
print("  Best pairs added to [29, 0, 86, 33]:")
seen = set()
for fi in np.argsort(dist2.ravel())[:20]:
    u, v = divmod(int(fi), 92)
    if u in (29,0,86,33) or v in (29,0,86,33): continue
    key = (min(u,v), max(u,v))
    if key in seen: continue
    seen.add(key)
    print(f"    +({u:2d},{v:2d}): dist2={dist2[u,v]:.1f} (delta={dist2[u,v]-norm_t:+.1f})")
    if len(seen) >= 8: break
'
```

## 第 22 步

```bash
python3 -c '
import json
patches = [
    [29, 0, 86, 33],
    [27, 37, 46, 47, 50, 55, 63, 68, 76, 90, 91],
    [6, 38, 49, 70, 78, 87],
    [29, 0, 86, 33, 6, 38, 87],
    [2, 58, 88],
    [29, 0, 86, 33, 2, 58, 88],
    [29, 0, 86, 33, 88],
    [29, 0, 86, 33, 58],
    [29, 0, 86, 33, 2],
    [6, 27, 37, 46, 47, 50, 55, 63, 68, 76, 90, 91],
]
with open("patches_probe1.json", "w") as f:
    json.dump(patches, f)
' && python3 query.py --file patches_probe1.json
```

## 第 24 步

```bash
python3 -c '
import json
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)
curr = np.array(task["current_output"], dtype=int)
des = np.array(task["desired_output"], dtype=int)
diff_goal = des - curr

pat000 = np.zeros((10, 4096), dtype=int)
for i in range(10):
    pat000[i] = ((X[:, i] == 0) & (X[:, i+1] == 0) & (X[:, i+2] == 0)).astype(int)

base = np.array(json.load(open("answers/q00001.json"))["outputs"], dtype=int)

for qid in range(94, 104):
    d = json.load(open(f"answers/q{qid:05d}.json"))
    out = np.array(d["outputs"], dtype=int)
    diff = out - base
    err_des = out - des
    nz = np.count_nonzero(diff)
    exact_des = np.sum(err_des == 0)
    print(f"q{qid:05d} zero={d[\"zero_units\"]}:")
    print(f"  diff vs base: nz={nz}, vals={dict(zip(*np.unique(diff, return_counts=True)))}")
    print(f"  out - des:    exact={exact_des}/4096, vals={dict(zip(*np.unique(err_des, return_counts=True)))}")
    # Check difference between combined diff and sum of single diffs!
    s_sum = np.zeros(4096, dtype=int)
    for u in d["zero_units"]:
        du = np.array(json.load(open(f"answers/q{u+2:05d}.json"))["outputs"], dtype=int) - base
        s_sum += du
    nonadd = diff - s_sum
    print(f"  diff - sum(single_diffs): nz={np.count_nonzero(nonadd)}, vals={dict(zip(*np.unique(nonadd, return_counts=True)))}")
'
```

## 第 26 步

```bash
python3 -c '
import json
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)
curr = np.array(task["current_output"], dtype=int)
des = np.array(task["desired_output"], dtype=int)
base = np.array(json.load(open("answers/q00001.json"))["outputs"], dtype=int)

for qid in range(94, 104):
    d = json.load(open(f"answers/q{qid:05d}.json"))
    out = np.array(d["outputs"], dtype=int)
    diff = out - base
    err_des = out - des
    nz = np.count_nonzero(diff)
    exact_des = np.sum(err_des == 0)
    zu = d["zero_units"]
    print(f"q{qid:05d} zero={zu}:")
    print("  diff vs base: nz=%d, vals=%s" % (nz, {int(k): int(v) for k, v in zip(*np.unique(diff, return_counts=True))}))
    print("  out - des:    exact=%d/4096, vals=%s" % (exact_des, {int(k): int(v) for k, v in zip(*np.unique(err_des, return_counts=True))}))
    s_sum = np.zeros(4096, dtype=int)
    for u in zu:
        du = np.array(json.load(open(f"answers/q{u+2:05d}.json"))["outputs"], dtype=int) - base
        s_sum += du
    nonadd = diff - s_sum
    print("  diff - sum(single): nz=%d, vals=%s" % (np.count_nonzero(nonadd), {int(k): int(v) for k, v in zip(*np.unique(nonadd, return_counts=True))}))
'
```

## 第 28 步

```bash
python3 -c '
import json
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)
des = np.array(task["desired_output"], dtype=int)
base = np.array(json.load(open("answers/q00001.json"))["outputs"], dtype=int)

pat000 = np.zeros((10, 4096), dtype=int)
for i in range(10):
    pat000[i] = ((X[:, i] == 0) & (X[:, i+1] == 0) & (X[:, i+2] == 0)).astype(int)

out94 = np.array(json.load(open("answers/q00094.json"))["outputs"], dtype=int)
err94 = out94 - des # what is STILL LEFT to subtract!

print("Correlation of err94 with each pat000[i]:")
for i in range(10):
    print(f"  pat000[{i}]: corr={np.corrcoef(err94, pat000[i])[0,1]:+.4f}, mean(err94|p=1)={err94[pat000[i]==1].mean():.3f}, mean(err94|p=0)={err94[pat000[i]==0].mean():.3f}")

# Compare err94 to pat000[3] + pat000[6] + pat000[9]
p369 = pat000[3] + pat000[6] + pat000[9]
d = err94 - p369
print("\nerr94 - (p3 + p6 + p9):", {int(k): int(v) for k, v in zip(*np.unique(d, return_counts=True))})
for val in np.unique(d):
    if val != 0:
        idx = np.where(d == val)[0]
        print(f"  where err94 - (p3+p6+p9) == {val} (n={len(idx)}):")
        print("    bit means:", np.round(X[idx].mean(axis=0), 3))
        print("    pat000 means:", np.round(pat000[:, idx].mean(axis=1), 3))

# Also check err94 against ALL 10 pat000 combinations
print("\nerr94 grouped by (p3, p6, p7, p8, p9):")
for p3 in [0,1]:
    for p6 in [0,1]:
        for p7 in [0,1]:
            for p8 in [0,1]:
                for p9 in [0,1]:
                    m = (pat000[3]==p3)&(pat000[6]==p6)&(pat000[7]==p7)&(pat000[8]==p8)&(pat000[9]==p9)
                    if m.sum() == 0: continue
                    u, c = np.unique(err94[m], return_counts=True)
                    if not (len(u)==1 and u[0] == p3+p6+p9):
                        print(f"  p3={p3} p6={p6} p7={p7} p8={p8} p9={p9} (n={m.sum():3d}): err94={dict(zip(u.tolist(), c.tolist()))} (p3+p6+p9={p3+p6+p9})")
'
```

## 第 30 步

```bash
python3 -c '
import json
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)
base = np.array(json.load(open("answers/q00001.json"))["outputs"], dtype=int)
diffs = np.zeros((92, 4096), dtype=float)
for u in range(92):
    d = json.load(open(f"answers/q{u+2:05d}.json"))
    diffs[u] = np.array(d["outputs"], dtype=float) - base

# Build all 63 pattern features + constant + single bits x_i
feats = [np.ones(4096)]
names = ["1"]
for i in range(12):
    feats.append(X[:, i])
    names.append(f"x{i}")
for i in range(11):
    for a in (0, 1):
        for b in (0, 1):
            feats.append(((X[:, i]==a) & (X[:, i+1]==b)).astype(float))
            names.append(f"a{a}{b}_{i}")
for i in range(10):
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                feats.append(((X[:, i]==a) & (X[:, i+1]==b) & (X[:, i+2]==c)).astype(float))
                names.append(f"p{a}{b}{c}_{i}")

# Check exact/near match of each unit to local 2-bit, 3-bit, 4-bit ReLUs or pattern linear combos
# First, let us check the SUM of all 92 diffs vs -base (since base = b_out + sum c_u, sum(-c_u) = b_out - base!)
sum_diffs = diffs.sum(axis=0)
diff_from_neg_base = sum_diffs + base
print("sum(diffs) + base stats: min=%.1f max=%.1f mean=%.2f std=%.2f" % (
    diff_from_neg_base.min(), diff_from_neg_base.max(), diff_from_neg_base.mean(), diff_from_neg_base.std()))

# Regress each unit on the 6 pattern types (63 features + const)
F63 = [np.ones(4096)]
N63 = ["const"]
for i in range(11):
    F63.append(((X[:, i]==0)&(X[:, i+1]==1)).astype(float)); N63.append(f"adj01[{i}]")
    F63.append(((X[:, i]==0)&(X[:, i+1]==0)).astype(float)); N63.append(f"adj00[{i}]")
    F63.append(((X[:, i]==1)&(X[:, i+1]==0)).astype(float)); N63.append(f"adj10[{i}]")
for i in range(10):
    F63.append(((X[:, i]==0)&(X[:, i+1]==1)&(X[:, i+2]==1)).astype(float)); N63.append(f"p011[{i}]")
    F63.append(((X[:, i]==0)&(X[:, i+1]==1)&(X[:, i+2]==0)).astype(float)); N63.append(f"p010[{i}]")
    F63.append(((X[:, i]==0)&(X[:, i+1]==0)&(X[:, i+2]==0)).astype(float)); N63.append(f"p000[{i}]")
F63 = np.column_stack(F63)

# Wait: also check how well F63 fits each diffs[u]
print("\nUnits well-explained (R^2 > 0.7) by the 63 patterns (showing top coeffs |w|>0.25):")
for u in range(92):
    du = diffs[u]
    if np.count_nonzero(du) == 0:
        continue
    w, _, _, _ = np.linalg.lstsq(F63, du, rcond=None)
    pred = F63 @ w
    r2 = 1.0 - np.sum((du - pred)**2) / np.sum((du - du.mean())**2)
    terms = [(N63[k], round(float(w[k]), 2)) for k in range(len(N63)) if abs(w[k]) > 0.25]
    if r2 > 0.7 or any("p000" in t[0] for t in terms):
        print(f"h{u:2d}: R2={r2:.3f} nz={np.count_nonzero(du):4d} terms={terms}")
'
```

## 第 32 步

```bash
python3 -c '
import json
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)
base = np.array(json.load(open("answers/q00001.json"))["outputs"], dtype=int)
diffs = np.zeros((92, 4096), dtype=int)
for u in range(92):
    d = json.load(open(f"answers/q{u+2:05d}.json"))
    diffs[u] = np.array(d["outputs"], dtype=int) - base

for u, bits in [(24, (3,4,5)), (53, (6,7,8)), (42, (9,10,11)), (8, (5,6,7)), (65, (7,8,9)), (10, (0,1,2))]:
    print(f"=== h{u} on bits {bits} ===")
    du = diffs[u]
    for a in (0,1):
        for b in (0,1):
            for c in (0,1):
                m = (X[:,bits[0]]==a)&(X[:,bits[1]]==b)&(X[:,bits[2]]==c)
                vals = {int(k): int(v) for k, v in zip(*np.unique(du[m], return_counts=True))}
                print(f"  {a}{b}{c}: {vals}")
'
```

## 第 34 步

```bash
python3 -c '
import json
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)
des = np.array(task["desired_output"], dtype=int)
base = np.array(json.load(open("answers/q00001.json"))["outputs"], dtype=int)
diff_goal = des - base

pat000 = np.zeros((10, 4096), dtype=int)
for i in range(10):
    pat000[i] = ((X[:, i] == 0) & (X[:, i+1] == 0) & (X[:, i+2] == 0)).astype(int)

diffs = np.zeros((92, 4096), dtype=float)
for u in range(92):
    d = json.load(open(f"answers/q{u+2:05d}.json"))
    diffs[u] = np.array(d["outputs"], dtype=float) - base

# Check if any unit is approximately linear in X (1 + x0..x11)!
X1 = np.column_stack([np.ones(4096), X])
print("=== Units well-fit by linear function of X (R2 > 0.85) ===")
for u in range(92):
    du = diffs[u]
    if np.count_nonzero(du) == 0: continue
    w, _, _, _ = np.linalg.lstsq(X1, du, rcond=None)
    pred = X1 @ w
    r2 = 1.0 - np.sum((du - pred)**2) / np.sum((du - du.mean())**2)
    if r2 > 0.70:
        print(f"h{u:2d}: R2={r2:.4f} const={w[0]:+.2f} x={np.round(w[1:], 2).tolist()}")

# Specifically check what is needed to cancel the linear parts of h24, h53, h42!
# Target for h24+h53+h42 residual:
# We want diffs[29] + diffs[0] + diffs[86] + diffs[33] + diffs[24] + diffs[53] + diffs[42] + (something) == diff_goal
# Wait: diffs[24] = -max(0, x3+x4+x5-1) = -pat000[3] - (x3+x4+x5-1)
# So diffs[24] + diffs[53] + diffs[42] = -(p3+p6+p9) - (sum_{i=3..11} x_i - 3)
# Therefore we need a unit(s) whose diff is +(sum_{i=3..11} x_i - 3)!!
# Wait: check diffs[u] against (x3+x4+x5-1), (x6+x7+x8-1), (x9+x10+x11-1), and their sum!
lin3 = X[:,3]+X[:,4]+X[:,5] - 1
lin6 = X[:,6]+X[:,7]+X[:,8] - 1
lin9 = X[:,9]+X[:,10]+X[:,11] - 1
lin369 = lin3 + lin6 + lin9

print("\n=== Check residual after [29, 0, 86, 33, 24, 53, 42] ===")
r7 = diff_goal - (diffs[29]+diffs[0]+diffs[86]+diffs[33]+diffs[24]+diffs[53]+diffs[42])
w, _, _, _ = np.linalg.lstsq(X1, r7, rcond=None)
pred = X1 @ w
r2 = 1.0 - np.sum((r7 - pred)**2) / np.sum((r7 - r7.mean())**2)
print(f"r7 linear fit: R2={r2:.4f} const={w[0]:+.2f} x={np.round(w[1:], 2).tolist()}")
print("r7 min/max:", r7.min(), r7.max())

# Compare r7 to ALL single units and pairs of units!
A = diffs
for u in range(92):
    err = np.sum((A[u] - r7)**2)
    if err < 30000:
        print(f"  single h{u:2d}: dist2={err:.1f}, RMSE={np.sqrt(err/4096):.3f}")

# Check pairs (u, v) for r7!
B = A - r7[None, :]
normB = np.sum(B*B, axis=1)
normA = np.sum(A*A, axis=1)
dist2 = normB[:, None] + normA[None, :] + 2 * (B @ A.T)
np.fill_diagonal(dist2, 1e9)
print("\nBest pairs (u, v) for r7:")
seen = set()
for fi in np.argsort(dist2.ravel())[:30]:
    u, v = divmod(int(fi), 92)
    key = (min(u,v), max(u,v))
    if key in seen: continue
    seen.add(key)
    print(f"  ({u:2d}, {v:2d}): dist2={dist2[u,v]:.1f}, RMSE={np.sqrt(dist2[u,v]/4096):.3f}")
    if len(seen) >= 10: break
'
```

## 第 36 步

```bash
python3 -c '
import json, time
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csc_matrix, hstack, eye

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)
des = np.array(task["desired_output"], dtype=int)
base = np.array(json.load(open("answers/q00001.json"))["outputs"], dtype=int)
diff_goal = des - base

diffs = np.zeros((92, 4096), dtype=float)
for u in range(92):
    d = json.load(open(f"answers/q{u+2:05d}.json"))
    diffs[u] = np.array(d["outputs"], dtype=float) - base

# Subsample 256 stratified/random rows for fast MILP
rng = np.random.default_rng(42)
idx = rng.choice(4096, size=256, replace=False)
A = diffs[:, idx].T # (256, 92)
b = diff_goal[idx]  # (256,)
m, n = A.shape

# Variables: z (n binary), t (m >= 0) such that -t <= A z - b <= t, sum(z) <= 12
# Minimize sum(t) + 0.01 * sum(z)
c = np.concatenate([np.full(n, 0.01), np.ones(m)])
integrality = np.concatenate([np.ones(n), np.zeros(m)])
bounds = Bounds(
    lb=np.concatenate([np.zeros(n), np.zeros(m)]),
    ub=np.concatenate([np.ones(n), np.full(m, np.inf)])
)
A_sp = csc_matrix(A)
I_m = eye(m, format="csc")
# A z - t <= b
C1 = hstack([A_sp, -I_m], format="csc")
# -A z - t <= -b
C2 = hstack([-A_sp, -I_m], format="csc")
# sum(z) <= 12
C3 = csc_matrix(np.concatenate([np.ones(n), np.zeros(m)]).reshape(1, -1))

from scipy.sparse import vstack
C = vstack([C1, C2, C3], format="csc")
ub = np.concatenate([b, -b, [12.0]])
lb = np.full(len(ub), -np.inf)

t0 = time.time()
res = milp(c=c, integrality=integrality, bounds=bounds, constraints=LinearConstraint(C, lb, ub), options={"time_limit": 20.0})
print(f"MILP status={res.status} ({res.message}) time={time.time()-t0:.2f}s obj={res.fun:.2f}")
if res.x is not None:
    z = np.round(res.x[:n]).astype(int)
    S = np.where(z == 1)[0].tolist()
    pred = diffs[S].sum(axis=0)
    err = pred - diff_goal
    print(f"Selected S (len={len(S)}): {S}")
    print(f"Full 4096: RMSE={np.sqrt(np.mean(err**2)):.4f}, MAE={np.mean(np.abs(err)):.4f}, exact={np.sum(err==0)}/4096")
    print("err vals:", {int(k): int(v) for k, v in zip(*np.unique(err, return_counts=True))})
'
```

## 第 38 步

```bash
python3 -c '
import json
import numpy as np

# Load existing 103 queries
existing = []
for qid in range(1, 104):
    d = json.load(open(f"answers/q{qid:05d}.json"))
    existing.append(d["zero_units"])

rng = np.random.default_rng(12345)
new_patches = []
# 500 queries of size 12, 100 queries of size 6 (total 600 new queries)
for _ in range(500):
    new_patches.append(sorted(rng.choice(92, size=12, replace=False).tolist()))
for _ in range(100):
    new_patches.append(sorted(rng.choice(92, size=6, replace=False).tolist()))

all_patches = existing + new_patches
Q = len(all_patches)
M = np.zeros((Q, 93), dtype=float)
M[:, 0] = 1.0 # intercept = y(x)
for q, zu in enumerate(all_patches):
    for u in zu:
        M[q, u + 1] = -1.0 # y(x) - sum_{u in S} c_u(x)

G = np.linalg.inv(M.T @ M)
se = np.sqrt(np.diag(G)) * (1.0 / np.sqrt(12.0)) # assuming uniform[-0.5,0.5] noise
print(f"Total queries: {Q}, cond(M): {np.linalg.cond(M):.2f}")
print(f"SE(y(x)): {se[0]:.4f}")
print(f"SE(c_u(x)): min={se[1:].min():.4f}, median={np.median(se[1:]):.4f}, max={se[1:].max():.4f}")

with open("patches_rand600.json", "w") as f:
    json.dump(new_patches, f)
' && python3 query.py --file patches_rand600.json | tail -n 5
```

## 第 42 步

```bash
python3 -c '
import json
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)
curr = np.array(task["current_output"], dtype=int)
des = np.array(task["desired_output"], dtype=int)
target_remove = (curr - des).astype(float) # = +pat_000(x), we want sum_{u in S} c_u(x) == pat_000(x)!

Q = 703
M = np.zeros((Q, 93), dtype=float)
Y = np.zeros((Q, 4096), dtype=float)
M[:, 0] = 1.0
for qid in range(1, Q + 1):
    d = json.load(open(f"answers/q{qid:05d}.json"))
    for u in d["zero_units"]:
        M[qid - 1, u + 1] = -1.0
    Y[qid - 1] = d["outputs"]

# OLS across all 4096 inputs at once!
Theta, _, _, _ = np.linalg.lstsq(M, Y, rcond=None) # (93, 4096)
y_hat = Theta[0]    # (4096,)
C_hat = Theta[1:]   # (92, 4096) = estimated c_u(x)

# Check rounding residuals!
Y_pred = M @ Theta
res = Y - Y_pred
print(f"Residual (Y - M@Theta): std={res.std():.4f} (uniform[-0.5,0.5] is 0.2887), max_abs={np.abs(res).max():.4f}")
print(f"Frac |res| > 0.55: {np.mean(np.abs(res) > 0.55):.6f}, > 0.60: {np.mean(np.abs(res) > 0.60):.6f}")

# Check y_hat vs curr!
y_eps = y_hat - curr
print(f"y_hat - curr: min={y_eps.min():.4f}, max={y_eps.max():.4f}, std={y_eps.std():.4f}, mean={y_eps.mean():.4f}")

# Save C_hat and y_hat for fast reuse!
np.savez("tomo_703.npz", y_hat=y_hat, C_hat=C_hat, M=M, Y=Y)

# Inspect ALL 92 units: max|c_u|, min, max, RMS, corr with pat_000
pat000 = np.zeros((10, 4096), dtype=float)
for i in range(10):
    pat000[i] = ((X[:, i] == 0) & (X[:, i+1] == 0) & (X[:, i+2] == 0)).astype(float)

# Also check OLS of target_remove = C_hat.T @ w!
w_ols, _, _, _ = np.linalg.lstsq(C_hat.T, target_remove, rcond=None)
pred_ols = C_hat.T @ w_ols
print(f"\nContinuous OLS C_hat.T @ w ≈ pat_000: RMSE={np.sqrt(np.mean((pred_ols - target_remove)**2)):.5f}, max_err={np.max(np.abs(pred_ols - target_remove)):.5f}")
print("Top 30 OLS weights on C_hat:")
for u in np.argsort(-np.abs(w_ols))[:30]:
    cu = C_hat[u]
    print(f"  h{u:2d}: w={w_ols[u]:+.4f}  min={cu.min():+.3f} max={cu.max():+.3f} rms={np.sqrt(np.mean(cu**2)):.3f}")
'
```

## 第 44 步

```bash
python3 -c '
import json, time
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csc_matrix, hstack, vstack, eye

task = json.load(open("task.json"))
curr = np.array(task["current_output"], dtype=float)
des = np.array(task["desired_output"], dtype=float)

data = np.load("tomo_703.npz")
y_hat = data["y_hat"]
C_hat = data["C_hat"] # (92, 4096)

# Target to subtract from y_hat to get des:
target = y_hat - des # ≈ pat_000(x)

# 1. Fast L-infinity MILP on 512 subsampled rows first, then check on all 4096!
rng = np.random.default_rng(0)
idx = rng.choice(4096, size=512, replace=False)
A = C_hat[:, idx].T # (512, 92)
b = target[idx]
m, n = A.shape

# Minimize t (scalar max error) + 1e-4 * sum(z), s.t. -t <= A z - b <= t, sum(z) <= 12
c = np.concatenate([np.full(n, 1e-4), [1.0]])
integrality = np.concatenate([np.ones(n), [0]])
bounds = Bounds(lb=np.concatenate([np.zeros(n), [0.0]]), ub=np.concatenate([np.ones(n), [np.inf]]))

A_sp = csc_matrix(A)
ones_m = csc_matrix(np.ones((m, 1)))
C1 = hstack([A_sp, -ones_m], format="csc")
C2 = hstack([-A_sp, -ones_m], format="csc")
C3 = csc_matrix(np.concatenate([np.ones(n), [0.0]]).reshape(1, -1))
C = vstack([C1, C2, C3], format="csc")
ub = np.concatenate([b, -b, [12.0]])
lb = np.full(len(ub), -np.inf)

t0 = time.time()
res = milp(c=c, integrality=integrality, bounds=bounds, constraints=LinearConstraint(C, lb, ub), options={"time_limit": 30.0})
print(f"L-inf MILP (512 rows): status={res.status} ({res.message}) time={time.time()-t0:.2f}s obj={res.fun:.4f}")
if res.x is not None:
    z = np.round(res.x[:n]).astype(int)
    S = np.where(z == 1)[0].tolist()
    pred = C_hat[S].sum(axis=0)
    err = pred - target
    print(f"Selected S (len={len(S)}): {S}")
    print(f"Full 4096: max|err|={np.max(np.abs(err)):.4f}, RMSE={np.sqrt(np.mean(err**2)):.4f}, exact_round={np.sum(np.round(y_hat - pred) == des)}/4096")

# 2. Also run L1 MILP on 256 rows (often much faster and finds exact sparse solutions!)
idx2 = rng.choice(4096, size=256, replace=False)
A2 = C_hat[:, idx2].T
b2 = target[idx2]
m2 = len(idx2)
c2 = np.concatenate([np.full(n, 0.01), np.ones(m2)])
integrality2 = np.concatenate([np.ones(n), np.zeros(m2)])
bounds2 = Bounds(lb=np.zeros(n + m2), ub=np.concatenate([np.ones(n), np.full(m2, np.inf)]))
A2_sp = csc_matrix(A2)
I2 = eye(m2, format="csc")
C_l1 = vstack([hstack([A2_sp, -I2]), hstack([-A2_sp, -I2]), csc_matrix(np.concatenate([np.ones(n), np.zeros(m2)]).reshape(1, -1))], format="csc")
ub2 = np.concatenate([b2, -b2, [12.0]])
lb2 = np.full(len(ub2), -np.inf)

t0 = time.time()
res2 = milp(c=c2, integrality=integrality2, bounds=bounds2, constraints=LinearConstraint(C_l1, lb2, ub2), options={"time_limit": 30.0})
print(f"\nL1 MILP (256 rows): status={res2.status} ({res2.message}) time={time.time()-t0:.2f}s obj={res2.fun:.4f}")
if res2.x is not None:
    z = np.round(res2.x[:n]).astype(int)
    S = np.where(z == 1)[0].tolist()
    pred = C_hat[S].sum(axis=0)
    err = pred - target
    print(f"Selected S (len={len(S)}): {S}")
    print(f"Full 4096: max|err|={np.max(np.abs(err)):.4f}, RMSE={np.sqrt(np.mean(err**2)):.4f}, exact_round={np.sum(np.round(y_hat - pred) == des)}/4096")
'
```

## 第 48 步

```bash
python3 query.py 0 2 7 24 29 33 42 53 58 66 86 88 && python3 -c '
import json, numpy as np
task = json.load(open("task.json"))
des = np.array(task["desired_output"], dtype=int)
curr = np.array(task["current_output"], dtype=int)
mask = np.array(task["target_mask"], dtype=bool)
d = json.load(open("answers/q00704.json"))
out = np.array(d["outputs"], dtype=int)
print("zero_units:", d["zero_units"])
print("Total exact:", np.sum(out == des), "/ 4096")
print("Target region exact:", np.sum(out[mask] == des[mask]), "/", np.sum(mask))
print("Protected region exact:", np.sum(out[~mask] == curr[~mask]), "/", np.sum(~mask))
print("Errors (out - des):", {int(k): int(v) for k, v in zip(*np.unique(out - des, return_counts=True))})
'
```

## 第 50 步

```bash
python3 -c '
import numpy as np, json
d = np.load("tomo_703.npz")
C = d["C_hat"]
S = [0, 2, 7, 24, 29, 33, 42, 53, 58, 66, 86, 88]
for u in S:
    print(f"h{u:2d}: min={C[u].min():+.3f} max={C[u].max():+.3f} mean={C[u].mean():+.3f} rms={np.sqrt(np.mean(C[u]**2)):.3f}")
# Also verify q00704.json against task.json one more time
task = json.load(open("task.json"))
q = json.load(open("answers/q00704.json"))
assert q["zero_units"] == S
assert q["outputs"] == task["desired_output"]
print("Verified q00704 outputs == task desired_output exactly!")
' && rm -f patches_single.json patches_probe1.json patches_rand600.json tomo_703.npz && ls -la
```

