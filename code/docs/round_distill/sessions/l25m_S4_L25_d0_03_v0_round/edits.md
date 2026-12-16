# l25m_S4_L25_d0_03_v0_round：模型对文件的局部修改（edit_file，按顺序）

## 第 61 步：check_sum.py

原文：
```python
import json
import subprocess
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

zero_units = [u for u in range(92) if not np.any(D[u] != 0)]
print("All-zero units (22):", zero_units)

S9 = [1, 66, 65, 80, 78, 44, 69, 34, 50]
S10 = [1, 66, 65, 47, 80, 78, 44, 69, 34, 50]
S11_a = S10 + [27]
S11_b = S10 + [3]
S12_ab = S10 + [27, 3]

queries = [
    zero_units[:11],
    zero_units[11:],
    [65, 47],
    S9,
    S10,
    S11_a,
    S11_b,
    S12_ab,
]
json.dump(queries, open("batch1.json", "w"))
out = subprocess.check_output(["python3", "query.py", "--file", "batch1.json"], text=True)
print(out)

paths = [line.strip() for line in out.splitlines() if line.strip().startswith("answers/")]
for q, p in zip(queries, paths):
    ans = json.load(open(p))
    y = np.array(ans["outputs"], dtype=int)
    diff = y - y_cur
    err = y - y_des
    print(f"\nQuery {q}:")
    print(f"  changed from cur: {np.count_nonzero(diff)}, matches des: {np.sum(err == 0)}/4096")
    uv, uc = np.unique(err, return_counts=True)
    print(f"  err (y - y_des) counts: {dict(zip(uv.tolist(), uc.tolist()))}")
```

改成：
```python
import json
import sys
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

zero_units = [u for u in range(92) if not np.any(D[u] != 0)]
print("All-zero units (22):", zero_units)

S9 = [1, 66, 65, 80, 78, 44, 69, 34, 50]
S10 = [1, 66, 65, 47, 80, 78, 44, 69, 34, 50]
S11_a = S10 + [27]
S11_b = S10 + [3]
S12_ab = S10 + [27, 3]

queries = [
    zero_units[:11],
    zero_units[11:],
    [65, 47],
    S9,
    S10,
    S11_a,
    S11_b,
    S12_ab,
]
if len(sys.argv) == 1:
    json.dump(queries, open("batch1.json", "w"))
    print("Wrote batch1.json")
else:
    start_q = int(sys.argv[1])
    for i, q in enumerate(queries):
        ans = json.load(open(f"answers/q{start_q + i:05d}.json"))
        y = np.array(ans["outputs"], dtype=int)
        diff = y - y_cur
        err = y - y_des
        print(f"\nQuery {q}:")
        print(f"  changed from cur: {np.count_nonzero(diff)}, matches des: {np.sum(err == 0)}/4096")
        uv, uc = np.unique(err, return_counts=True)
        print(f"  err (y - y_des) counts: {dict(zip(uv.tolist(), uc.tolist()))}")

```

