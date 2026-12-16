# l25m_S4_L25_d0_09c1_v0_round：模型执行的命令（按顺序）

Antigravity 会话 id：`39501d8b-fc75-4ff4-8946-233597aeabed`。只收工具调用 run_command 的命令行原文（路径已脱敏），不含命令输出。

## 第 1 步

```bash
ls -la
```

## 第 6 步

```bash
python3 -c "import json; d=json.load(open('task.json')); print({k: (len(v) if isinstance(v, list) else v) for k, v in d.items()})"
```

## 第 8 步

```bash
python3 -c "import json; json.dump([[]] + [[i] for i in range(89)], open('patches_single.json', 'w'))" && python3 query.py --file patches_single.json
```

## 第 12 步

```bash
python3 analyze.py
```

## 第 16 步

```bash
python3 analyze2.py
```

## 第 20 步

```bash
python3 inspect_units.py
```

## 第 24 步

```bash
python3 analyze3.py
```

## 第 26 步

```bash
python3 -c "
import json, random
random.seed(42)
qs = [
    [24, 31, 49, 51, 68, 77, 81],
    [1, 8, 56, 83],
    [1, 56, 83],
    [1, 8, 56],
] + [sorted(random.sample(range(89), 12)) for _ in range(16)]
json.dump(qs, open('patches_probe1.json', 'w'))
" && python3 query.py --file patches_probe1.json
```

## 第 30 步

```bash
python3 check_probe1.py
```

## 第 32 步

```bash
python3 -c "
import json, random
rng = random.Random(12345)
qs = []
# Generate 300 balanced subsets of size 12 from 0..88
pool = []
for _ in range(300):
    if len(pool) < 12:
        extra = list(range(89))
        rng.shuffle(extra)
        pool.extend(extra)
    # pick 12 distinct
    s = []
    used = set()
    i = 0
    while len(s) < 12:
        if i >= len(pool):
            extra = [u for u in range(89) if u not in used]
            rng.shuffle(extra)
            pool.extend(extra)
        u = pool[i]
        if u not in used:
            used.add(u)
            s.append(u)
            pool.pop(i)
        else:
            i += 1
    qs.append(sorted(s))
json.dump(qs, open('patches_probe2.json', 'w'))
" && python3 query.py --file patches_probe2.json | tail -n 10
```

## 第 36 步

```bash
python3 recover.py
```

## 第 40 步

```bash
python3 fit_relu_and_solve.py
```

## 第 46 步

```bash
python3 solve_milp.py
```

## 第 50 步

```bash
python3 query.py 1 8 16 32 40 48 53 56 60 71 72 74
```

## 第 52 步

```bash
python3 -c "
import json, numpy as np
t = json.load(open('task.json'))
q = json.load(open('answers/q00411.json'))
out = np.array(q['outputs'])
des = np.array(t['desired_output'])
curr = np.array(t['current_output'])
mask = np.array(t['target_mask'], dtype=bool)
print('zero_units:', q['zero_units'])
print('total match:', np.sum(out == des), '/', len(des), f'({np.mean(out == des)*100:.4f}%)')
print('target match:', np.sum(out[mask] == des[mask]), '/', mask.sum(), f'({np.mean(out[mask] == des[mask])*100:.4f}%)')
print('protected match:', np.sum(out[~mask] == curr[~mask]), '/', (~mask).sum(), f'({np.mean(out[~mask] == curr[~mask])*100:.4f}%)')
if np.any(out != des):
    bad = np.where(out != des)[0]
    print('mismatches:', len(bad), 'first 10:', [(int(i), int(out[i]), int(des[i]), int(curr[i])) for i in bad[:10]])
"
```

## 第 54 步

```bash
rm -f analyze.py analyze2.py analyze3.py inspect_units.py check_probe1.py recover.py fit_relu_and_solve.py solve_milp.py patches_single.json patches_probe1.json patches_probe2.json recovered_model.npz && ls -la
```

