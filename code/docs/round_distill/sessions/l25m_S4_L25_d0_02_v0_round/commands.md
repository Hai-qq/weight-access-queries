# l25m_S4_L25_d0_02_v0_round：模型执行的命令（按顺序）

Antigravity 会话 id：`39b017c0-7448-48f0-b6bf-93d5e127e7c1`。只收工具调用 run_command 的命令行原文（路径已脱敏），不含命令输出。

## 第 1 步

```bash
ls -la
```

## 第 6 步

```bash
python3 -c "import json; d=json.load(open('task.json')); print({k: (len(v) if isinstance(v, list) else v) for k,v in d.items()})"
```

## 第 8 步

```bash
python3 -c "import json; json.dump([[]] + [[i] for i in range(92)], open('single_queries.json', 'w'))" && python3 query.py --file single_queries.json | tail -n 20
```

## 第 10 步

```bash
python3 -c "
import json, numpy as np
task = json.load(open('task.json'))
X = np.array(task['inputs'], dtype=int)
y_curr = np.array(task['current_output'], dtype=int)
y_des = np.array(task['desired_output'], dtype=int)
diff_goal = y_des - y_curr # should equal +pat_101(x)

q0 = json.load(open('answers/q00001.json'))
print('q0 keys:', list(q0.keys()) if isinstance(q0, dict) else type(q0))
if isinstance(q0, dict):
    for k,v in q0.items():
        print(' ', k, len(v) if isinstance(v, list) else v)
"
```

## 第 12 步

```bash
python3 -c "
import json, numpy as np

task = json.load(open('task.json'))
X = np.array(task['inputs'], dtype=int)
y_curr = np.array(task['current_output'], dtype=int)
y_des = np.array(task['desired_output'], dtype=int)
goal = y_des - y_curr

# Verify baseline
q0 = json.load(open('answers/q00001.json'))
y0 = np.array(q0['outputs'], dtype=int)
print('Baseline matches current_output:', np.array_equal(y0, y_curr))

# Build candidate features: pat_101_i for i=0..9, etc.
pat101 = [(X[:, i] == 1) & (X[:, i+1] == 0) & (X[:, i+2] == 1) for i in range(10)]
pat111 = [(X[:, i] == 1) & (X[:, i+1] == 1) & (X[:, i+2] == 1) for i in range(10)]
pat000 = [(X[:, i] == 0) & (X[:, i+1] == 0) & (X[:, i+2] == 0) for i in range(10)]
adj01  = [(X[:, i] == 0) & (X[:, i+1] == 1) for i in range(11)]
adj10  = [(X[:, i] == 1) & (X[:, i+1] == 0) for i in range(11)]
adj00  = [(X[:, i] == 0) & (X[:, i+1] == 0) for i in range(11)]

print('goal == sum(pat101):', np.array_equal(goal, sum(p.astype(int) for p in pat101)))

nonzero_units = []
zero_units = []
for k in range(92):
    q = json.load(open(f'answers/q{k+2:05d}.json'))
    assert q['zero_units'] == [k]
    yk = np.array(q['outputs'], dtype=int)
    dk = yk - y0
    nnz = np.count_nonzero(dk)
    if nnz == 0:
        zero_units.append(k)
    else:
        vals, cnts = np.unique(dk, return_counts=True)
        # Check exact match with +/- any pattern
        matches = []
        for name, plist in [('pat101', pat101), ('pat111', pat111), ('pat000', pat000), ('adj01', adj01), ('adj10', adj10), ('adj00', adj00)]:
            for idx, p in enumerate(plist):
                p_int = p.astype(int)
                for c in [-3, -2, -1, 1, 2, 3]:
                    if np.array_equal(dk, c * p_int):
                        matches.append(f'{c}*{name}[{idx}]')
        # Also check correlation with goal and each pat101
        corrs = [np.corrcoef(dk, p.astype(float))[0,1] for p in pat101]
        best_i = int(np.argmax(np.abs(corrs)))
        nonzero_units.append((k, nnz, dict(zip(vals.tolist(), cnts.tolist())), matches, best_i, corrs[best_i]))

print(f'Zero-effect single units ({len(zero_units)}): {zero_units}')
print(f'Nonzero-effect single units ({len(nonzero_units)}):')
for k, nnz, vc, matches, best_i, best_c in nonzero_units:
    print(f'  h{k:2d}: nnz={nnz:4d}, vals={vc}, matches={matches}, best_pat101[{best_i}] r={best_c:+.3f}')
"
```

## 第 14 步

```bash
python3 -c "
import json, numpy as np

task = json.load(open('task.json'))
X = np.array(task['inputs'], dtype=float)
y0 = np.array(json.load(open('answers/q00001.json'))['outputs'], dtype=int)
y_des = np.array(task['desired_output'], dtype=int)
goal = y_des - y0

D = np.zeros((92, 4096), dtype=int)
for k in range(92):
    D[k] = np.array(json.load(open(f'answers/q{k+2:05d}.json'))['outputs'], dtype=int) - y0

# First check: linear regression of goal on D!
# Wait: if we zero a subset S of units, sum_{k in S} (-f_k(x)) should equal goal(x)!
# Let's check what units correlate with goal, AND inspect the structure of D[k] on X.
X1 = np.hstack([X, np.ones((4096, 1))])

for k in [24, 7, 57, 78, 8, 26, 56, 66, 0, 1, 2, 3, 23, 29]:
    dk = D[k]
    sign = 1 if dk.max() > 0 else -1
    y_abs = sign * dk
    mask = y_abs > 0
    if mask.sum() >= 15:
        coef, _, _, _ = np.linalg.lstsq(X1[mask], y_abs[mask], rcond=None)
        pred = np.maximum(0, X1 @ coef)
        err = np.abs(np.round(pred) - y_abs)
        print(f'h{k:2d} (s={sign:+d}, nnz={mask.sum():4d}): max_err={err.max():.2f}, mean_err={err.mean():.3f}, w={np.round(coef[:-1], 2).tolist()}, b={coef[-1]:.2f}')
    else:
        idxs = np.where(mask)[0]
        print(f'h{k:2d} (s={sign:+d}, nnz={mask.sum():4d}): active inputs={X[idxs].astype(int).tolist()}')
"
```

## 第 16 步

```bash
python3 -c "
import json, numpy as np

task = json.load(open('task.json'))
X = np.array(task['inputs'], dtype=int)
y0 = np.array(json.load(open('answers/q00001.json'))['outputs'], dtype=int)
goal = np.array(task['desired_output'], dtype=int) - y0

D = np.zeros((92, 4096), dtype=int)
for k in range(92):
    D[k] = np.array(json.load(open(f'answers/q{k+2:05d}.json'))['outputs'], dtype=int) - y0

# Check which coordinates x_i are constant or strongly correlated with D[k] for several units
for k in [24, 26, 56, 66, 7, 57, 78, 8, 1, 5, 13, 19, 82, 63, 25, 53]:
    dk = D[k]
    print(f'=== h{k} ===')
    for v in sorted(np.unique(dk)):
        if v == 0: continue
        m = (dk == v)
        means = X[m].mean(axis=0)
        fixed = [f'x{i}={int(means[i])}' for i in range(12) if means[i] in (0.0, 1.0)]
        strong = [f'x{i}:{means[i]:.2f}' for i in range(12) if means[i] not in (0.0, 1.0) and abs(means[i]-0.5) > 0.15]
        print(f'  val={v:+d} (n={m.sum():4d}): fixed={fixed} strong={strong}')
"
```

## 第 18 步

```bash
python3 -c "
import json, numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

task = json.load(open('task.json'))
X = np.array(task['inputs'], dtype=float)
y0 = np.array(json.load(open('answers/q00001.json'))['outputs'], dtype=int)
goal = np.array(task['desired_output'], dtype=int) - y0

D = np.zeros((92, 4096), dtype=float)
for k in range(92):
    D[k] = np.array(json.load(open(f'answers/q{k+2:05d}.json'))['outputs'], dtype=float) - y0

# 1. Ordinary least squares: goal ~ D.T @ c
c_ols, _, _, _ = np.linalg.lstsq(D.T, goal, rcond=None)
pred_ols = D.T @ c_ols
print('OLS residual norm:', np.linalg.norm(goal - pred_ols), 'max abs err:', np.max(np.abs(goal - pred_ols)))
top_idx = np.argsort(-np.abs(c_ols))[:25]
print('Top 25 OLS coeffs:')
for i in top_idx:
    print(f'  h{i:2d}: c={c_ols[i]:+.4f}  (min={D[i].min():+.0f}, max={D[i].max():+.0f}, nnz={np.count_nonzero(D[i]):4d})')
"
```

## 第 20 步

```bash
python3 -c "import json; json.dump([[23, 29], [24, 20], [57, 7], [26, 56], [0, 1], [24, 7]], open('pair_test.json', 'w'))" && python3 query.py --file pair_test.json
```

## 第 22 步

```bash
python3 -c "
import json, numpy as np
y0 = np.array(json.load(open('answers/q00001.json'))['outputs'], dtype=int)
D = {k: np.array(json.load(open(f'answers/q{k+2:05d}.json'))['outputs'], dtype=int) - y0 for k in range(92)}
for qid in range(94, 100):
    q = json.load(open(f'answers/q{qid:05d}.json'))
    i, j = q['zero_units']
    dij = np.array(q['outputs'], dtype=int) - y0
    diff = dij - (D[i] + D[j])
    vals, cnts = np.unique(diff, return_counts=True)
    print(f'[{i}, {j}]: diff = D_ij - (D_i + D_j) distribution: {dict(zip(vals.tolist(), cnts.tolist()))}')
"
```

## 第 24 步

```bash
python3 -c "
import json, numpy as np

task = json.load(open('task.json'))
X = np.array(task['inputs'], dtype=float)
y0 = np.array(json.load(open('answers/q00001.json'))['outputs'], dtype=int)
goal = np.array(task['desired_output'], dtype=int) - y0

D = np.zeros((92, 4096), dtype=int)
for k in range(92):
    D[k] = np.array(json.load(open(f'answers/q{k+2:05d}.json'))['outputs'], dtype=int) - y0

# Build feature dict
feats = {}
for i in range(10):
    feats[f'111[{i}]'] = ((X[:,i]==1)&(X[:,i+1]==1)&(X[:,i+2]==1)).astype(float)
    feats[f'000[{i}]'] = ((X[:,i]==0)&(X[:,i+1]==0)&(X[:,i+2]==0)).astype(float)
    feats[f'101[{i}]'] = ((X[:,i]==1)&(X[:,i+1]==0)&(X[:,i+2]==1)).astype(float)
for i in range(11):
    feats[f'01[{i}]'] = ((X[:,i]==0)&(X[:,i+1]==1)).astype(float)
    feats[f'10[{i}]'] = ((X[:,i]==1)&(X[:,i+1]==0)).astype(float)
    feats[f'00[{i}]'] = ((X[:,i]==0)&(X[:,i+1]==0)).astype(float)
    feats[f'11[{i}]'] = ((X[:,i]==1)&(X[:,i+1]==1)).astype(float)
for i in range(12):
    feats[f'x{i}'] = X[:,i]

fnames = list(feats.keys())
F = np.column_stack([feats[n] for n in fnames])
# Standardize F
F_std = (F - F.mean(0)) / (F.std(0) + 1e-12)

neg_units = [k for k in range(92) if D[k].min() < 0]
pos_units = [k for k in range(92) if D[k].max() > 0]
both_units = [k for k in range(92) if D[k].min() < 0 and D[k].max() > 0]
print(f'neg_units: {len(neg_units)}, pos_units: {len(pos_units)}, both: {len(both_units)}')

print('\n--- ALL UNITS ---')
for k in range(92):
    dk = D[k].astype(float)
    dk_std = (dk - dk.mean()) / (dk.std() + 1e-12)
    corrs = (F_std.T @ dk_std) / 4096.0
    top3 = np.argsort(-np.abs(corrs))[:3]
    top_str = ', '.join(f'{fnames[j]}:{corrs[j]:+.2f}' for j in top3)
    # Also correlation with goal
    cg = np.corrcoef(dk, goal)[0,1]
    print(f'h{k:2d} [{D[k].min():+2d},{D[k].max():+2d}] nnz={np.count_nonzero(D[k]):4d} r_goal={cg:+.3f} | {top_str}')
"
```

## 第 26 步

```bash
python3 -c "
import numpy as np

rng = np.random.default_rng(42)
# Existing 93 queries: [] and [k] for k=0..91
rows = [np.zeros(92)]
for k in range(92):
    r = np.zeros(92); r[k] = 1; rows.append(r)

# Compare: 500 queries of size 12 vs mixed
for name, sizes in [('500x12', [12]*500), ('450x12+50x4', [12]*450 + [4]*50), ('400x12+100x6', [12]*400 + [6]*100)]:
    R = list(rows)
    for s in sizes:
        r = np.zeros(92)
        r[rng.choice(92, size=s, replace=False)] = 1
        R.append(r)
    A = np.hstack([np.ones((len(R), 1)), np.array(R)])
    cov = np.linalg.inv(A.T @ A)
    se_eps = np.sqrt(cov[0,0] / 12.0)
    se_g = np.sqrt(np.diag(cov)[1:] / 12.0)
    print(f'{name:15s}: se(eps)={se_eps:.4f}, se(g) mean={se_g.mean():.4f} max={se_g.max():.4f}')
"
```

## 第 28 步

```bash
python3 -c "
import json, numpy as np
rng = np.random.default_rng(12345)
queries = []
pool = []
for _ in range(500):
    if len(pool) < 12:
        p = list(range(92))
        rng.shuffle(p)
        pool.extend(p)
    q = pool[:12]
    pool = pool[12:]
    # ensure unique in case wrap-around
    if len(set(q)) < 12:
        q = rng.choice(92, size=12, replace=False).tolist()
    queries.append(sorted(int(x) for x in q))
json.dump(queries, open('batch1.json', 'w'))
print('Wrote', len(queries), 'queries')
" && python3 query.py --file batch1.json | tail -n 5
```

## 第 33 步

```bash
python3 analyze_batch.py
```

## 第 35 步

```bash
python3 -c "
import json, numpy as np
import torch

task = json.load(open('task.json'))
X = np.array(task['inputs'], dtype=np.float64)
y_curr = np.array(task['current_output'], dtype=np.int64)
y_des = np.array(task['desired_output'], dtype=np.int64)
goal = (y_des - y_curr).astype(np.float64)

data = np.load('tomography_ols.npz')
eps_est = data['eps_est']
G_est = data['G_est']

# First check: does b_out_est correlate with X?
b_out_est = y_curr + eps_est + G_est.sum(axis=0)
X1 = np.hstack([X, np.ones((4096, 1))])
coef, _, _, _ = np.linalg.lstsq(X1, b_out_est, rcond=None)
resid_b = b_out_est - X1 @ coef
print('b_out_est linear fit on X: coef=', np.round(coef, 3).tolist(), 'std before/after=', b_out_est.std(), resid_b.std())

# Check those top 12 units right away!
top12 = [6, 8, 14, 20, 32, 48, 54, 57, 61, 65, 82, 86]
s_pred = eps_est + G_est[top12].sum(axis=0)
err = np.abs(s_pred - goal)
print(f'top12: max_err={err.max():.4f}, RMSE={np.sqrt(np.mean(err**2)):.4f}, round_acc={np.mean(np.round(s_pred)==goal)*100:.2f}%')

# Fit ReLU s_k * relu(a_k @ x + c_k) to each G_est[k] using PyTorch!
device = 'cpu'
Xt = torch.tensor(X, dtype=torch.float32)
Gt = torch.tensor(G_est, dtype=torch.float32) # (92, 4096)

# Determine sign of each unit from G_est
signs = np.where(G_est.mean(axis=1) >= 0, 1.0, -1.0)
st = torch.tensor(signs, dtype=torch.float32).unsqueeze(1) # (92, 1)
target_pos = Gt * st # should be >= 0 everywhere!

# Fit all 92 ReLUs in parallel with Adam + LBFGS!
W_relu = torch.zeros((92, 12), dtype=torch.float32, requires_grad=True)
b_relu = torch.zeros((92, 1), dtype=torch.float32, requires_grad=True)

# Initialize by OLS on target_pos > 0.2
with torch.no_grad():
    for k in range(92):
        tp = target_pos[k].numpy()
        m = tp > max(0.15, tp.max() * 0.2)
        if m.sum() >= 20:
            c, _, _, _ = np.linalg.lstsq(X1[m], tp[m], rcond=None)
            W_relu[k] = torch.tensor(c[:-1], dtype=torch.float32)
            b_relu[k, 0] = float(c[-1])
        else:
            b_relu[k, 0] = 0.05

opt = torch.optim.Adam([W_relu, b_relu], lr=0.05)
for step in range(1500):
    opt.zero_grad()
    pred = torch.relu(W_relu @ Xt.T + b_relu)
    loss = ((pred - target_pos) ** 2).mean()
    loss.backward()
    opt.step()

opt2 = torch.optim.LBFGS([W_relu, b_relu], lr=1.0, max_iter=500, line_search_fn='strong_wolfe')
def closure():
    opt2.zero_grad()
    pred = torch.relu(W_relu @ Xt.T + b_relu)
    loss = ((pred - target_pos) ** 2).mean()
    loss.backward()
    return loss
opt2.step(closure)

with torch.no_grad():
    G_relu = (st * torch.relu(W_relu @ Xt.T + b_relu)).numpy()

rmses = np.sqrt(np.mean((G_relu - G_est) ** 2, axis=1))
print(f'\nReLU fit to G_est across 92 units: min RMSE={rmses.min():.4f}, median={np.median(rmses):.4f}, max={rmses.max():.4f}')
worst = np.argsort(-rmses)[:10]
print('10 worst ReLU fits:')
for k in worst:
    print(f'  h{k:2d}: rmse={rmses[k]:.4f}, G_est range=[{G_est[k].min():+.3f}, {G_est[k].max():+.3f}], G_relu range=[{G_relu[k].min():+.3f}, {G_relu[k].max():+.3f}]')

b_out_relu = y_curr + eps_est + G_relu.sum(axis=0)
print(f'\nb_out_relu = y_curr + eps_est + sum(G_relu): mean={b_out_relu.mean():.4f}, std={b_out_relu.std():.4f}, range=[{b_out_relu.min():.4f}, {b_out_relu.max():.4f}]')

# Save G_relu!
np.savez('relu_fit.npz', G_relu=G_relu, W_relu=W_relu.detach().numpy(), b_relu=b_relu.detach().numpy(), signs=signs)
"
```

## 第 46 步

```bash
python3 -c "
import json, numpy as np, torch

task = json.load(open('task.json'))
X = np.array(task['inputs'], dtype=np.float32)
y_curr = np.array(task['current_output'], dtype=np.float64)
ols = np.load('tomography_ols.npz')
eps_est = ols['eps_est']
G_est = ols['G_est'].astype(np.float32)

# Sign of each unit: check max positive vs max negative magnitude!
signs = np.where(G_est.max(axis=1) >= -G_est.min(axis=1), 1.0, -1.0).astype(np.float32)
Xt = torch.tensor(X)
st = torch.tensor(signs).unsqueeze(1)
target_pos = torch.tensor(G_est) * st

# Initialize via OLS on ALL points with positive bias so NO ReLU starts dead!
X1 = np.hstack([X, np.ones((4096, 1), dtype=np.float32)])
W_init = np.zeros((92, 12), dtype=np.float32)
b_init = np.zeros((92, 1), dtype=np.float32)
for k in range(92):
    tp = target_pos[k].numpy()
    c, _, _, _ = np.linalg.lstsq(X1, tp, rcond=None)
    W_init[k] = c[:-1]
    b_init[k, 0] = max(c[-1], 0.05)

W = torch.tensor(W_init, requires_grad=True)
b = torch.tensor(b_init, requires_grad=True)

opt = torch.optim.Adam([W, b], lr=0.05)
# Softplus continuation -> ReLU so NO unit can ever die!
for step in range(800):
    opt.zero_grad()
    if step < 300:
        beta = 5.0 + step * 0.1
        pred = torch.nn.functional.softplus(W @ Xt.T + b, beta=beta)
    else:
        pred = torch.relu(W @ Xt.T + b)
    loss = ((pred - target_pos) ** 2).mean()
    loss.backward()
    opt.step()
    if step == 500:
        for g in opt.param_groups: g['lr'] = 0.01

with torch.no_grad():
    G_relu = (st * torch.relu(W @ Xt.T + b)).numpy().astype(np.float64)

rmses = np.sqrt(np.mean((G_relu - G_est) ** 2, axis=1))
print(f'ReLU fit across ALL 92 units: min={rmses.min():.4f}, median={np.median(rmses):.4f}, max={rmses.max():.4f}')
worst = np.argsort(-rmses)[:5]
for k in worst:
    print(f'  worst h{k:2d}: rmse={rmses[k]:.4f}, G_est=[{G_est[k].min():+.3f},{G_est[k].max():+.3f}], G_relu=[{G_relu[k].min():+.3f},{G_relu[k].max():+.3f}]')

b_out_relu = y_curr + eps_est + G_relu.sum(axis=0)
print(f'b_out_relu: mean={b_out_relu.mean():.5f}, std={b_out_relu.std():.5f}, range=[{b_out_relu.min():.4f}, {b_out_relu.max():.4f}]')
np.savez('relu_fit.npz', G_relu=G_relu, W_relu=W.detach().numpy(), b_relu=b.detach().numpy(), signs=signs)
"
```

## 第 53 步

```bash
python3 -c "
import json, numpy as np
from scipy.optimize import minimize

task = json.load(open('task.json'))
X = np.array(task['inputs'], dtype=np.float64)
X1 = np.hstack([X, np.ones((4096, 1))])
y_curr = np.array(task['current_output'], dtype=np.float64)
ols = np.load('tomography_ols.npz')
eps_est = ols['eps_est']
G_est = ols['G_est']

relu = np.load('relu_fit.npz')
W_relu = relu['W_relu'].astype(np.float64).copy()
b_relu = relu['b_relu'].astype(np.float64).copy()
signs = relu['signs'].astype(np.float64).copy()
G_relu = relu['G_relu'].astype(np.float64).copy()

rmses = np.sqrt(np.mean((G_relu - G_est) ** 2, axis=1))
bad = np.where(rmses > 0.046)[0]
print('Fixing', len(bad), 'units:', bad.tolist())

for k in bad:
    y = signs[k] * G_est[k]
    # Init from top 10% largest values of y
    thr = np.percentile(y, 85)
    m = y >= thr
    c0, _, _, _ = np.linalg.lstsq(X1[m], y[m], rcond=None)
    # Try multiple random / top-percentile inits with smooth softplus -> exact ReLU via Powell/BFGS
    best_loss = 1e9
    best_p = None
    for pct in [50, 70, 85, 95]:
        m = y >= np.percentile(y, pct)
        p0, _, _, _ = np.linalg.lstsq(X1[m], y[m], rcond=None)
        def loss_fn(p):
            z = X1 @ p
            r = np.maximum(0.0, z) - y
            return 0.5 * np.mean(r * r)
        def grad_fn(p):
            z = X1 @ p
            act = (z > 0.0).astype(np.float64)
            r = (np.maximum(0.0, z) - y) * act
            return (X1.T @ r) / len(y)
        # First softplus with beta=15
        def sp_loss_grad(p):
            z = X1 @ p
            bz = np.clip(15.0 * z, -50, 50)
            sp = np.where(15.0 * z > 50, z, np.log1p(np.exp(bz)) / 15.0)
            sig = 1.0 / (1.0 + np.exp(-bz))
            r = sp - y
            return 0.5 * np.mean(r * r), (X1.T @ (r * sig)) / len(y)
        res1 = minimize(sp_loss_grad, p0, jac=True, method='L-BFGS-B')
        res2 = minimize(loss_fn, res1.x, jac=grad_fn, method='BFGS')
        if res2.fun < best_loss:
            best_loss = res2.fun
            best_p = res2.x
    W_relu[k] = best_p[:-1]
    b_relu[k, 0] = best_p[-1]
    G_relu[k] = signs[k] * np.maximum(0.0, X1 @ best_p)
    rmse_new = np.sqrt(np.mean((G_relu[k] - G_est[k]) ** 2))
    print(f'  h{k:2d}: rmse {rmses[k]:.4f} -> {rmse_new:.4f}, range=[{G_relu[k].min():+.3f}, {G_relu[k].max():+.3f}]')

rmses_all = np.sqrt(np.mean((G_relu - G_est) ** 2, axis=1))
print(f'\nALL 92 units RMSE: min={rmses_all.min():.4f}, median={np.median(rmses_all):.4f}, max={rmses_all.max():.4f}')
b_out_relu = y_curr + eps_est + G_relu.sum(axis=0)
print(f'b_out_relu: mean={b_out_relu.mean():.5f}, std={b_out_relu.std():.5f}, range=[{b_out_relu.min():.4f}, {b_out_relu.max():.4f}]')
np.savez('relu_fit.npz', G_relu=G_relu, W_relu=W_relu, b_relu=b_relu, signs=signs)
"
```

## 第 55 步

```bash
python3 -c "
import json, numpy as np
from scipy.optimize import minimize

task = json.load(open('task.json'))
X = np.array(task['inputs'], dtype=np.float64)
X1 = np.hstack([X, np.ones((4096, 1))])
y_curr = np.array(task['current_output'], dtype=np.float64)
ols = np.load('tomography_ols.npz')
eps_est = ols['eps_est']
G_est = ols['G_est']

relu = np.load('relu_fit.npz')
W_relu = relu['W_relu'].astype(np.float64).copy()
b_relu = relu['b_relu'].astype(np.float64).copy()
signs = relu['signs'].astype(np.float64).copy()
G_relu = relu['G_relu'].astype(np.float64).copy()

for k in [23, 39, 50]:
    y = signs[k] * G_est[k]
    best_loss = 1e9
    best_p = None
    for init_p in [np.linalg.lstsq(X1, y, rcond=None)[0], np.r_[np.zeros(12), 0.1], np.r_[np.random.default_rng(k).normal(0, 0.1, 12), 0.05]]:
        p = init_p.copy()
        for beta in [3.0, 10.0, 40.0]:
            def sp_lg(p, beta=beta):
                z = X1 @ p
                bz = np.clip(beta * z, -50, 50)
                sp = np.where(beta * z > 50, z, np.log1p(np.exp(bz)) / beta)
                sig = 1.0 / (1.0 + np.exp(-bz))
                r = sp - y
                return 0.5 * np.mean(r * r), (X1.T @ (r * sig)) / len(y)
            p = minimize(sp_lg, p, jac=True, method='L-BFGS-B').x
        def loss_fn(p):
            r = np.maximum(0.0, X1 @ p) - y
            return 0.5 * np.mean(r * r)
        def grad_fn(p):
            z = X1 @ p
            r = (np.maximum(0.0, z) - y) * (z > 0.0)
            return (X1.T @ r) / len(y)
        res = minimize(loss_fn, p, jac=grad_fn, method='BFGS')
        if res.fun < best_loss:
            best_loss = res.fun
            best_p = res.x
    W_relu[k] = best_p[:-1]
    b_relu[k, 0] = best_p[-1]
    G_relu[k] = signs[k] * np.maximum(0.0, X1 @ best_p)
    rmse_new = np.sqrt(np.mean((G_relu[k] - G_est[k]) ** 2))
    print(f'  h{k:2d}: rmse={rmse_new:.4f}, range=[{G_relu[k].min():+.3f}, {G_relu[k].max():+.3f}]')

rmses_all = np.sqrt(np.mean((G_relu - G_est) ** 2, axis=1))
print(f'\nALL 92 units RMSE: min={rmses_all.min():.4f}, median={np.median(rmses_all):.4f}, max={rmses_all.max():.4f}')
b_out_relu = y_curr + eps_est + G_relu.sum(axis=0)
print(f'b_out_relu: mean={b_out_relu.mean():.5f}, std={b_out_relu.std():.5f}, range=[{b_out_relu.min():.4f}, {b_out_relu.max():.4f}]')
np.savez('relu_fit.npz', G_relu=G_relu, W_relu=W_relu, b_relu=b_relu, signs=signs)
"
```

## 第 57 步

```bash
python3 refine_weights.py
```

## 第 63 步

```bash
python3 -c "
import json, numpy as np
from solve_milp import solve_subset_milp

task = json.load(open('task.json'))
y_curr = np.array(task['current_output'], dtype=np.int64)
y_des = np.array(task['desired_output'], dtype=np.int64)
goal = (y_des - y_curr).astype(np.float64)

ols = np.load('tomography_ols.npz')
eps_est = ols['eps_est']
relu = np.load('relu_fit.npz')
G_relu = relu['G_relu']
b_out_mean = float(np.mean(y_curr + eps_est + G_relu.sum(axis=0)))
eps_relu = b_out_mean - G_relu.sum(axis=0) - y_curr

units, t, res = solve_subset_milp(G_relu, eps_relu, goal, max_units=12, time_limit=30.0)
print('status:', res.status, res.message)
print('units:', units, 't:', t)
if units is not None:
    pred = eps_relu + G_relu[units].sum(axis=0)
    print('round_acc on G_relu:', np.mean(np.round(pred) == goal)*100)
"
```

## 第 67 步

```bash
python3 -c "
import glob, json, numpy as np

task = json.load(open('task.json'))
X = np.array(task['inputs'], dtype=np.float64)
y_curr = np.array(task['current_output'], dtype=np.float64)
ref = np.load('relu_refined.npz')
G_ref = ref['G_ref']
b_out = float(ref['b_out'])
eps_ref = ref['eps_ref']

ols = np.load('tomography_ols.npz')
eps_est = ols['eps_est']
G_est = ols['G_est']

# Check difference between G_ref and G_est!
diff_G = np.sqrt(np.mean((G_ref - G_est)**2, axis=1))
print('G_ref vs G_est RMSE: min/med/max =', diff_G.min(), np.median(diff_G), diff_G.max())
print('eps_ref vs eps_est RMSE:', np.sqrt(np.mean((eps_ref - eps_est)**2)), 'max:', np.max(np.abs(eps_ref - eps_est)))

# Check per-query violation rate!
files = sorted(glob.glob('answers/q*.json'))
y_base = b_out - G_ref.sum(axis=0)
viols_per_q = []
for m, f in enumerate(files):
    d = json.load(open(f))
    u = d['zero_units']
    yp = y_base + (G_ref[u].sum(axis=0) if u else 0.0)
    yo = np.array(d['outputs'], dtype=np.float64)
    nv = np.sum(np.abs(yp - yo) > 0.5)
    viols_per_q.append((nv, m, u, np.max(np.abs(yp - yo))))
viols_per_q.sort(reverse=True)
print('Top 10 queries by violations:')
for nv, m, u, me in viols_per_q[:10]:
    print(f'  q{m+1:05d} (len={len(u):2d}): n_viol={nv:4d}, max_err={me:.4f}, u={u}')
print('Queries with 0 violations:', sum(1 for nv, *_ in viols_per_q if nv == 0), '/', len(files))

# Also check OLS of (goal - eps_ref) on G_ref!
goal = np.array(task['desired_output'], dtype=np.float64) - y_curr
z_ols, _, _, _ = np.linalg.lstsq(G_ref.T, goal - eps_ref, rcond=None)
err_ols = G_ref.T @ z_ols - (goal - eps_ref)
print(f'\nOLS of (goal - eps_ref) on G_ref: RMSE={np.sqrt(np.mean(err_ols**2)):.5f}, max_abs={np.max(np.abs(err_ols)):.5f}')
for k in np.argsort(-np.abs(z_ols))[:16]:
    print(f'  h{k:2d}: z={z_ols[k]:+.4f}')
"
```

## 第 72 步

```bash
python3 verify_patch.py 6 8 14 20 32 48 54 57 61 65 82 86
```

## 第 75 步

```bash
python3 query.py 6 8 14 20 32 48 54 57 61 65 82 86 && python3 -c "
import json, numpy as np
task = json.load(open('task.json'))
y_curr = np.array(task['current_output'], dtype=int)
y_des = np.array(task['desired_output'], dtype=int)
tmask = np.array(task['target_mask'], dtype=bool)
y_new = np.array(json.load(open('answers/q00600.json'))['outputs'], dtype=int)
t_m = int(np.sum(y_new[tmask] == y_des[tmask]))
p_m = int(np.sum(y_new[~tmask] == y_curr[~tmask]))
print(f'Target:    {t_m}/{tmask.sum()} ({100*t_m/tmask.sum():.4f}%)')
print(f'Protected: {p_m}/{(~tmask).sum()} ({100*p_m/(~tmask).sum():.4f}%)')
print(f'Total:     {t_m+p_m}/4096 ({100*(t_m+p_m)/4096:.4f}%)')
"
```

## 第 77 步

```bash
python3 -c "
import json, numpy as np
task = json.load(open('task.json'))
X = np.array(task['inputs'], dtype=int)
y_curr = np.array(task['current_output'], dtype=int)
y_des = np.array(task['desired_output'], dtype=int)
tmask = np.array(task['target_mask'], dtype=bool)

q = json.load(open('answers/q00600.json'))
print('zero_units:', q['zero_units'], 'len:', len(q['zero_units']))
y_out = np.array(q['outputs'], dtype=int)

# Independent formula check
pat111 = sum(((X[:,i]==1)&(X[:,i+1]==1)&(X[:,i+2]==1)).astype(int) for i in range(10))
pat000 = sum(((X[:,i]==0)&(X[:,i+1]==0)&(X[:,i+2]==0)).astype(int) for i in range(10))
pat101 = sum(((X[:,i]==1)&(X[:,i+1]==0)&(X[:,i+2]==1)).astype(int) for i in range(10))
adj01  = sum(((X[:,i]==0)&(X[:,i+1]==1)).astype(int) for i in range(11))
adj10  = sum(((X[:,i]==1)&(X[:,i+1]==0)).astype(int) for i in range(11))
adj00  = sum(((X[:,i]==0)&(X[:,i+1]==0)).astype(int) for i in range(11))

formula_curr = 2*pat111 - 3*pat000 - pat101 + adj01 - 2*adj10 + adj00
formula_des  = 2*pat111 - 3*pat000 + adj01 - 2*adj10 + adj00

assert np.array_equal(y_curr, formula_curr), 'curr mismatch'
assert np.array_equal(y_des, formula_des), 'des mismatch'
assert np.array_equal(y_out, y_des), 'out vs des mismatch'
assert np.array_equal(y_out[tmask], y_des[tmask]), 'target mismatch'
assert np.array_equal(y_out[~tmask], y_curr[~tmask]), 'protected mismatch'
assert len(q['zero_units']) <= 12
assert len(set(q['zero_units'])) == len(q['zero_units'])
assert all(0 <= u < 92 for u in q['zero_units'])
print('ALL ASSERTIONS PASSED PERFECTLY!')
"
```

## 第 79 步

```bash
rm -f analyze_batch.py batch1.json pair_test.json single_queries.json solve_milp.py refine_weights.py verify_patch.py tomography_ols.npz relu_fit.npz relu_refined.npz && ls -la
```

