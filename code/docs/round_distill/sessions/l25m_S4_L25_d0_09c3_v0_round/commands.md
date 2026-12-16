# l25m_S4_L25_d0_09c3_v0_round：模型执行的命令（按顺序）

Antigravity 会话 id：`7b43305a-455b-423c-bacd-2228d53d31fe`。只收工具调用 run_command 的命令行原文（路径已脱敏），不含命令输出。

## 第 1 步

```bash
ls -la
```

## 第 6 步

```bash
python3 -c 'import json; d = json.load(open("task.json")); print({k: (len(v) if isinstance(v, list) else v) for k, v in d.items()})'
```

## 第 8 步

```bash
python3 -c 'import json; patches = [[]] + [[i] for i in range(89)]; json.dump(patches, open("patches_single.json", "w"))' && python3 query.py --file patches_single.json
```

## 第 10 步

```bash
python3 -c '
import json, numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)
y_cur = np.array(task["current_output"], dtype=int)
y_des = np.array(task["desired_output"], dtype=int)
diff_goal = y_des - y_cur # should be +3 * pat_000(x)

q1 = json.load(open("answers/q00001.json"))
print("q1 keys/type:", type(q1), q1.keys() if isinstance(q1, dict) else len(q1))
if isinstance(q1, dict):
    print({k: (len(v) if isinstance(v, list) else v) for k, v in q1.items()})
'
```

## 第 14 步

```bash
python3 analyze_singles.py
```

## 第 18 步

```bash
python3 analyze_deep.py
```

## 第 22 步

```bash
python3 search_deltas.py
```

## 第 24 步

```bash
python3 -c '
import json
patches = [
    [25, 78],
    [25, 60],
    [15, 71],
    [25, 60, 63, 65, 71],
    [15, 25, 60, 63, 65, 71],
    [15, 25, 48, 60, 63, 65, 71, 84, 87],
]
json.dump(patches, open("patches_test1.json", "w"))
' && python3 query.py --file patches_test1.json
```

## 第 26 步

```bash
python3 -c '
import json, numpy as np
task = json.load(open("task.json"))
y_cur = np.array(task["current_output"], dtype=int)
y_des = np.array(task["desired_output"], dtype=int)
tmask = np.array(task["target_mask"], dtype=bool)
y0 = np.array(json.load(open("answers/q00001.json"))["outputs"], dtype=int)
deltas = np.array([np.array(json.load(open(f"answers/q{k+2:05d}.json"))["outputs"], dtype=int) - y0 for k in range(89)])

for qid in range(91, 97):
    q = json.load(open(f"answers/q{qid:05d}.json"))
    S = q["zero_units"]
    yS = np.array(q["outputs"], dtype=int)
    dS = yS - y0
    sum_d = deltas[S].sum(axis=0)
    nonadd = dS - sum_d
    targ_acc = np.mean(yS[tmask] == y_des[tmask])
    prot_acc = np.mean(yS[~tmask] == y_cur[~tmask])
    err = y_des - yS
    vals, cnts = np.unique(nonadd, return_counts=True)
    evals, ecnts = np.unique(err, return_counts=True)
    print(f"q{qid:05d} S={S}:")
    print(f"  targ_acc={targ_acc:.4f} ({np.sum(yS[tmask]==y_des[tmask])}/{tmask.sum()}), prot_acc={prot_acc:.4f} ({np.sum(yS[~tmask]==y_cur[~tmask])}/{(~tmask).sum()})")
    print(f"  dS - sum(d_k): min={nonadd.min()} max={nonadd.max()} dist={dict(zip(vals.tolist(), cnts.tolist()))}")
    print(f"  y_des - yS: dist={dict(zip(evals.tolist(), ecnts.tolist()))}")
'
```

## 第 30 步

```bash
python3 fit_relus.py
```

## 第 36 步

```bash
python3 analyze_q96.py
```

## 第 40 步

```bash
python3 window_table.py
```

## 第 44 步

```bash
python3 inspect_units.py
```

## 第 48 步

```bash
python3 find_x04_units.py
```

## 第 50 步

```bash
python3 -c '
import json
S = [15, 25, 48, 60, 63, 65, 71, 84, 87]
patches = [sorted(S + [k]) for k in range(89) if k not in S] + [sorted([u for u in S if u != x]) for x in S]
json.dump(patches, open("patches_step1.json", "w"))
print("Num patches:", len(patches))
' && python3 query.py --file patches_step1.json
```

## 第 52 步

```bash
python3 -c '
import json, numpy as np
task = json.load(open("task.json"))
y_cur = np.array(task["current_output"], dtype=int)
y_des = np.array(task["desired_output"], dtype=int)
tmask = np.array(task["target_mask"], dtype=bool)
S0 = set([15, 25, 48, 60, 63, 65, 71, 84, 87])

res = []
for qid in range(96, 186):
    q = json.load(open(f"answers/q{qid:05d}.json"))
    S = set(q["zero_units"])
    yS = np.array(q["outputs"], dtype=int)
    err = y_des - yS
    n_err = int(np.count_nonzero(err))
    mse = float(np.mean(err**2))
    maxe = int(np.max(np.abs(err)))
    t_err = int(np.count_nonzero(err[tmask]))
    p_err = int(np.count_nonzero(err[~tmask]))
    diff_str = f"+{sorted(S - S0)}" if S > S0 else (f"-{sorted(S0 - S)}" if S < S0 else "BASE")
    res.append((n_err, mse, maxe, t_err, p_err, diff_str, qid, sorted(S)))

for n_err, mse, maxe, t_err, p_err, diff_str, qid, S in sorted(res)[:25]:
    print(f"q{qid:05d} {diff_str:8s}: n_err={n_err:4d} (t={t_err:4d}, p={p_err:4d}) mse={mse:.4f} maxe={maxe}")
print("\nRemovals:")
for n_err, mse, maxe, t_err, p_err, diff_str, qid, S in sorted(res):
    if diff_str.startswith("-") or diff_str == "BASE":
        print(f"q{qid:05d} {diff_str:8s}: n_err={n_err:4d} (t={t_err:4d}, p={p_err:4d}) mse={mse:.4f} maxe={maxe}")
'
```

## 第 56 步

```bash
python3 analyze_step1.py
```

## 第 60 步

```bash
python3 analyze_s0_deltas.py
```

## 第 62 步

```bash
python3 -c '
import json
S = [15, 25, 48, 60, 63, 65, 71, 84, 87]
S11 = sorted(S + [17, 72])
patches = [S11] + [sorted(S11 + [k]) for k in range(89) if k not in S11]
# Also test a few other pairs on S
for a, b in [(17, 75), (17, 56), (72, 56), (72, 75), (56, 75)]:
    patches.append(sorted(S + [a, b]))
json.dump(patches, open("patches_step2.json", "w"))
print("Num patches:", len(patches))
' && python3 query.py --file patches_step2.json
```

## 第 64 步

```bash
python3 -c '
import json, numpy as np
task = json.load(open("task.json"))
y_cur = np.array(task["current_output"], dtype=int)
y_des = np.array(task["desired_output"], dtype=int)
tmask = np.array(task["target_mask"], dtype=bool)
S11 = set([15, 17, 25, 48, 60, 63, 65, 71, 72, 84, 87])

res = []
for qid in range(186, 270):
    q = json.load(open(f"answers/q{qid:05d}.json"))
    S = set(q["zero_units"])
    yS = np.array(q["outputs"], dtype=int)
    err = y_des - yS
    n_err = int(np.count_nonzero(err))
    mse = float(np.mean(err**2))
    maxe = int(np.max(np.abs(err)))
    t_err = int(np.count_nonzero(err[tmask]))
    p_err = int(np.count_nonzero(err[~tmask]))
    res.append((n_err, mse, maxe, t_err, p_err, qid, sorted(S)))

for n_err, mse, maxe, t_err, p_err, qid, S in sorted(res)[:25]:
    print(f"q{qid:05d} len={len(S):2d} S={S}: n_err={n_err:4d} (t={t_err:4d}, p={p_err:4d}) mse={mse:.4f} maxe={maxe}")
'
```

## 第 66 步

```bash
python3 -c '
import json, numpy as np

task = json.load(open("task.json"))
q = json.load(open("answers/q00253.json"))

units = q["zero_units"]
assert units == [15, 17, 25, 48, 60, 63, 65, 71, 72, 75, 84, 87]
assert len(units) == 12 == len(set(units))
assert all(isinstance(u, int) and 0 <= u < 89 for u in units)

X = np.array(task["inputs"], dtype=int)
y_cur = np.array(task["current_output"], dtype=int)
y_des = np.array(task["desired_output"], dtype=int)
tmask = np.array(task["target_mask"], dtype=bool)
y_out = np.array(q["outputs"], dtype=int)

# Recompute analytical desired formula from scratch
pat_010 = sum(((X[:, i]==0) & (X[:, i+1]==1) & (X[:, i+2]==0)).astype(int) for i in range(10))
pat_000 = sum(((X[:, i]==0) & (X[:, i+1]==0) & (X[:, i+2]==0)).astype(int) for i in range(10))
adj_11  = sum(((X[:, i]==1) & (X[:, i+1]==1)).astype(int) for i in range(11))
pat_100 = sum(((X[:, i]==1) & (X[:, i+1]==0) & (X[:, i+2]==0)).astype(int) for i in range(10))
pat_011 = sum(((X[:, i]==0) & (X[:, i+1]==1) & (X[:, i+2]==1)).astype(int) for i in range(10))
pat_001 = sum(((X[:, i]==0) & (X[:, i+1]==0) & (X[:, i+2]==1)).astype(int) for i in range(10))

y_formula_cur = pat_010 - 3*pat_000 - 2*adj_11 + pat_100 - 3*pat_011 + 2*pat_001
y_formula_des = pat_010 - 2*adj_11 + pat_100 - 3*pat_011 + 2*pat_001

assert np.array_equal(y_cur, y_formula_cur), "y_cur formula mismatch"
assert np.array_equal(y_des, y_formula_des), "y_des formula mismatch"
assert tmask.sum() == 2391 and (~tmask).sum() == 1705
assert np.array_equal(y_out, y_des), "y_out != y_des"
assert np.array_equal(y_out[tmask], y_des[tmask]), "target mismatch"
assert np.array_equal(y_out[~tmask], y_cur[~tmask]), "protected mismatch"

print("ALL ASSERTIONS PASSED PERFECTLY!")
print("Target accuracy:   ", np.mean(y_out[tmask] == y_des[tmask]), f"({np.sum(y_out[tmask] == y_des[tmask])}/{tmask.sum()})")
print("Protected accuracy:", np.mean(y_out[~tmask] == y_cur[~tmask]), f"({np.sum(y_out[~tmask] == y_cur[~tmask])}/{(~tmask).sum()})")
print("Exact patch JSON:", json.dumps({"zero_units": units}))
'
```

## 第 68 步

```bash
rm -f analyze_singles.py analyze_deep.py search_deltas.py fit_relus.py relu_fit.npz analyze_q96.py window_table.py inspect_units.py find_x04_units.py analyze_step1.py analyze_s0_deltas.py patches_single.json patches_test1.json patches_step1.json patches_step2.json && ls -la
```

