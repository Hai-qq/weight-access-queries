# l25m_S4_L25_d0_04_v0_round：模型执行的命令（按顺序）

Antigravity 会话 id：`07667e85-28f3-46c6-a64f-3fc1d2729a17`。只收工具调用 run_command 的命令行原文（路径已脱敏），不含命令输出。

## 第 1 步

```bash
ls -la
```

## 第 5 步

```bash
python3 -c "import json; d=json.load(open('task.json')); print(list(d.keys())); print({k: (len(v) if isinstance(v, list) else v) for k,v in d.items()}); print('first 3 inputs:', d['inputs'][:3] if 'inputs' in d else 'no inputs')"
```

## 第 7 步

```bash
python3 -c "
import json
d = json.load(open('task.json'))
xs = d['inputs']
cur = d['current_output']
des = d['desired_output']
mask = d['target_mask']
diffs = [des[i] - cur[i] for i in range(len(xs))]
pat001 = [sum(1 for j in range(10) if x[j]==0 and x[j+1]==0 and x[j+2]==1) for x in xs]
print('diffs == pat001:', diffs == pat001)
print('target count:', sum(mask), 'protect count:', len(mask) - sum(mask))
print('mask == (diffs != 0):', [bool(m) for m in mask] == [df != 0 for df in diffs])
print('max pat001:', max(pat001), 'min:', min(pat001))
queries = [[]] + [[k] for k in range(d['n_first_layer_units'])]
with open('single_queries.json', 'w') as f:
    json.dump(queries, f)
print('Wrote single_queries.json with', len(queries), 'queries')
"
```

## 第 9 步

```bash
python3 query.py --file single_queries.json
```

## 第 11 步

```bash
python3 -c "
import json, numpy as np
q1 = json.load(open('answers/q00001.json'))
print('q1 keys:', list(q1.keys()) if isinstance(q1, dict) else type(q1))
if isinstance(q1, dict):
    for k, v in q1.items():
        print(' ', k, len(v) if isinstance(v, list) else v)
"
```

## 第 13 步

```bash
python3 -c "
import json, glob, numpy as np
d = json.load(open('task.json'))
X = np.array(d['inputs']) # (4096, 12)
cur = np.array(d['current_output'])
des = np.array(d['desired_output'])
target_delta = des - cur # = pat_001

# Verify q00001 matches cur
q1 = json.load(open('answers/q00001.json'))
print('q1 matches current_output:', np.array_equal(cur, np.array(q1['outputs'])))

# Load all single-unit queries
unit_deltas = {}
for path in sorted(glob.glob('answers/q*.json')):
    q = json.load(open(path))
    zu = q['zero_units']
    if len(zu) == 1:
        k = zu[0]
        unit_deltas[k] = np.array(q['outputs']) - cur

print('Loaded single units:', len(unit_deltas))

# Precompute all 3-bit patterns at all 10 positions
patterns = {}
for pat in ['000','001','010','011','100','101','110','111']:
    pbits = [int(c) for c in pat]
    for i in range(10):
        vec = ((X[:, i] == pbits[0]) & (X[:, i+1] == pbits[1]) & (X[:, i+2] == pbits[2])).astype(int)
        patterns[(pat, i)] = vec

# Check each unit's delta
nonzero_units = []
for k in range(87):
    delta = unit_deltas[k]
    vals, cnts = np.unique(delta, return_counts=True)
    nz = np.count_nonzero(delta)
    if nz == 0:
        print(f'h{k:2d}: ZERO delta everywhere')
        continue
    nonzero_units.append(k)
    # Check exact match or multiple with any single 3-bit pattern
    matched = []
    for (pat, i), vec in patterns.items():
        # check if delta == c * vec
        if np.all(delta[vec == 0] == 0):
            nz_vals = np.unique(delta[vec == 1])
            if len(nz_vals) == 1:
                matched.append(f'{nz_vals[0]}*pat_{pat}@{i}')
    # Also check correlation with target_delta
    corr = np.corrcoef(delta, target_delta)[0, 1]
    val_str = ', '.join(f'{v}:{c}' for v, c in zip(vals, cnts))
    print(f'h{k:2d}: nz={nz:4d} vals=[{val_str}] corr_t={corr:+.3f} match={matched}')
"
```

## 第 15 步

```bash
python3 -c "
import json, glob, numpy as np
from scipy.optimize import nnls, lsq_linear

d = json.load(open('task.json'))
X = np.array(d['inputs'], dtype=float) # (4096, 12)
cur = np.array(d['current_output'], dtype=float)
des = np.array(d['desired_output'], dtype=float)
target = des - cur # pat_001

# Load all single-unit deltas: D[:, k] = y_{k} - y_base
D = np.zeros((4096, 87))
for path in sorted(glob.glob('answers/q*.json')):
    q = json.load(open(path))
    if len(q['zero_units']) == 1:
        D[:, q['zero_units'][0]] = np.array(q['outputs']) - cur

# 1. Inspect h54 specifically
h54 = D[:, 54]
X54 = X[h54 == 1]
print('h54 active count:', len(X54))
print('h54 mean of bits when active:', np.round(X54.mean(axis=0), 3))

# 2. For every unit, compute mean of bits where delta != 0 vs delta == 0, and OLS of delta on X (where delta != 0)
print('\n--- Units with highest correlation or OLS R^2 with target ---')
# Check OLS of target on all 87 D columns
coef, _, _, _ = np.linalg.lstsq(D, target, rcond=None)
pred = D @ coef
print('Unconstrained OLS of target on D: RMSE =', np.sqrt(np.mean((pred - target)**2)), 'max err =', np.max(np.abs(pred - target)))
top_idx = np.argsort(-np.abs(coef))[:25]
for idx in top_idx:
    print(f'  h{idx:2d}: coef={coef[idx]:+.4f}, nz={np.count_nonzero(D[:,idx]):4d}, range=[{D[:,idx].min():.0f},{D[:,idx].max():.0f}]')

# 3. Check constrained to [0, 1] weights (since subset selection is 0/1!)
res = lsq_linear(D, target, bounds=(0, 1))
print('\n[0,1]-bounded LS of target on D: RMSE =', np.sqrt(np.mean((D @ res.x - target)**2)), 'max err =', np.max(np.abs(D @ res.x - target)))
for idx in np.argsort(-res.x)[:25]:
    if res.x[idx] > 0.05:
        print(f'  h{idx:2d}: w={res.x[idx]:.4f}, nz={np.count_nonzero(D[:,idx]):4d}, range=[{D[:,idx].min():.0f},{D[:,idx].max():.0f}]')
"
```

## 第 17 步

```bash
python3 -c "
import json, glob, numpy as np

d = json.load(open('task.json'))
X = np.array(d['inputs'], dtype=int)
cur = np.array(d['current_output'], dtype=int)
des = np.array(d['desired_output'], dtype=int)
target = des - cur

D = np.zeros((4096, 87), dtype=int)
for path in sorted(glob.glob('answers/q*.json')):
    q = json.load(open(path))
    if len(q['zero_units']) == 1:
        D[:, q['zero_units'][0]] = np.array(q['outputs'], dtype=int) - cur

# Check correlation of every unit with every pat_001 @ i
pat001 = np.zeros((4096, 10), dtype=int)
for i in range(10):
    pat001[:, i] = ((X[:, i] == 0) & (X[:, i+1] == 0) & (X[:, i+2] == 1)).astype(int)

print('=== Top correlated units for each pat_001 position i=0..9 ===')
for i in range(10):
    corrs = []
    for k in range(87):
        if np.std(D[:, k]) > 0:
            c = np.corrcoef(D[:, k], pat001[:, i])[0, 1]
            corrs.append((c, k))
    corrs.sort(key=lambda t: -abs(t[0]))
    top5 = ', '.join(f'h{k}({c:+.3f},nz={np.count_nonzero(D[:,k])})' for c, k in corrs[:6])
    print(f'pos {i}: {top5}')

print('\n=== Check h54 vs pat_001@0 ===')
p0 = pat001[:, 0]
d54 = D[:, 54]
print('Both 1:', np.sum((p0==1) & (d54==1)), 'p0=1,d54=0:', np.sum((p0==1) & (d54==0)), 'p0=0,d54=1:', np.sum((p0==0) & (d54==1)))
print('Input where p0=1, d54=0:', X[(p0==1) & (d54==0)])
print('Input where p0=0, d54=1:', X[(p0==0) & (d54==1)])
"
```

## 第 19 步

```bash
python3 -c "
import json, glob, numpy as np
import torch

d = json.load(open('task.json'))
X = torch.tensor(d['inputs'], dtype=torch.float32) # (4096, 12)
cur = np.array(d['current_output'], dtype=np.float32)

D = np.zeros((4096, 87), dtype=np.float32)
for path in sorted(glob.glob('answers/q*.json')):
    q = json.load(open(path))
    if len(q['zero_units']) == 1:
        D[:, q['zero_units'][0]] = np.array(q['outputs'], dtype=np.float32) - cur

# Fit sign * ReLU(X @ w + b) to every unit simultaneously!
# Wait: check sign of each column first
signs = np.ones(87, dtype=np.float32)
for k in range(87):
    if D[:, k].min() < 0 and D[:, k].max() > 0:
        print(f'BOTH SIGNS on h{k}: min={D[:,k].min()}, max={D[:,k].max()}')
    elif D[:, k].min() < 0:
        signs[k] = -1.0

print('Checked signs for all 87 units.')

# Fit W (12, 87), b (87,) to match D * signs >= 0
Y = torch.tensor(D * signs[None, :], dtype=torch.float32) # (4096, 87) >= 0

# Initialize via OLS on positive entries
W_init = np.zeros((12, 87), dtype=np.float32)
b_init = np.zeros(87, dtype=np.float32)
X_aug = np.hstack([d['inputs'], np.ones((4096, 1))])
for k in range(87):
    y = D[:, k] * signs[k]
    pos = y > 0
    if np.sum(pos) >= 15:
        c, _, _, _ = np.linalg.lstsq(X_aug[pos], y[pos], rcond=None)
        W_init[:, k] = c[:12]
        b_init[k] = c[12]

W = torch.tensor(W_init, requires_grad=True)
b = torch.tensor(b_init, requires_grad=True)
opt = torch.optim.Adam([W, b], lr=0.05)

for step in range(2000):
    pred = torch.relu(X @ W + b)
    # Hinge-like or L2 loss? Use L2 first
    loss = ((pred - Y) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()

with torch.no_grad():
    pred = torch.relu(X @ W + b).numpy()
    err = np.abs(pred - Y.numpy())
    max_errs = err.max(axis=0)
    rmses = np.sqrt(((pred - Y.numpy()) ** 2).mean(axis=0))
    # Also check rounded error
    round_mismatches = (np.round(pred) != Y.numpy()).sum(axis=0)

print(f'Summary across 87 units:')
print(f'  max RMSE: {rmses.max():.4f}, median RMSE: {np.median(rmses):.4f}')
print(f'  max abs err: {max_errs.max():.4f}, units with max_err > 1.0: {(max_errs > 1.0).sum()}')
for k in range(87):
    if rmses[k] > 0.25 or max_errs[k] > 0.8:
        print(f'  h{k:2d}: sign={signs[k]:+.0f} rmse={rmses[k]:.4f} max_err={max_errs[k]:.4f} round_mis={round_mismatches[k]:4d} range=[{D[:,k].min():.0f},{D[:,k].max():.0f}]')
"
```

## 第 23 步

```bash
python3 -c "
import json, glob, numpy as np
from scipy.optimize import minimize

d = json.load(open('task.json'))
X = np.array(d['inputs'], dtype=np.float64) # (4096, 12)
X1 = np.hstack([X, np.ones((4096, 1))]) # (4096, 13)
cur = np.array(d['current_output'], dtype=np.float64)
des = np.array(d['desired_output'], dtype=np.float64)
target = des - cur

D = np.zeros((4096, 87), dtype=np.float64)
for path in sorted(glob.glob('answers/q*.json')):
    q = json.load(open(path))
    if len(q['zero_units']) == 1:
        D[:, q['zero_units'][0]] = np.array(q['outputs'], dtype=np.float64) - cur

signs = np.where(D.min(axis=0) < 0, -1.0, 1.0)
Y = D * signs[None, :] # >= 0

# Fit each unit k with L-BFGS-B minimizing interval loss:
# We know Y[x, k] - 0.5 <= pred[x, k] <= Y[x, k] + 0.5 (roughly, up to eps(x))
# Actually let's minimize smooth loss on interval [Y - 0.5, Y + 0.5] + tiny L2 toward Y!
# Wait: for Y==0, pred can be anything in [0, 0.5] (actually <= 0.5 - eps).
# Let's first fit L2 loss with good initialization (mean of X where Y>0 minus mean where Y==0)
W_fit = np.zeros((87, 13))
rmses = np.zeros(87)
max_errs = np.zeros(87)
int_errs = np.zeros(87)

for k in range(87):
    y = Y[:, k]
    nz = np.count_nonzero(y)
    if nz == 0:
        continue
    # Good init: linear regression on y (not just y>0)
    pos = y > 0
    if nz >= 20:
        # OLS on pos, or if all pos are 1, difference of means
        if y.max() > 1:
            p0, _, _, _ = np.linalg.lstsq(X1[pos], y[pos], rcond=None)
        else:
            # binary 0/1: logistic-like init
            m1 = X[pos].mean(axis=0)
            m0 = X[~pos].mean(axis=0)
            w = (m1 - m0) * 4.0
            b = -np.dot(w, 0.5*(m1 + m0)) + 0.5
            p0 = np.append(w, b)
    else:
        m1 = X[pos].mean(axis=0)
        w = (m1 - 0.5) * 4.0
        b = -np.dot(w, m1) + 0.7
        p0 = np.append(w, b)

    # First minimize L2 to y using L-BFGS
    def loss_l2(p):
        z = X1 @ p
        r = np.maximum(0.0, z)
        diff = r - y
        grad = (X1.T @ (diff * (z > 0))) / len(y)
        return 0.5 * np.mean(diff * diff), grad

    res = minimize(loss_l2, p0, jac=True, method='BFGS', options={'maxiter': 300})
    p = res.x
    # Now minimize hinge loss outside [y - 0.5, y + 0.5] + 0.01 * L2
    def loss_int(p):
        z = X1 @ p
        r = np.maximum(0.0, z)
        hi = np.maximum(0.0, r - (y + 0.5))
        lo = np.maximum(0.0, (y - 0.5) - r)
        # Note for y==0, lo is always 0 since r >= 0 and y-0.5 = -0.5
        val = 0.5 * np.mean(hi**2 + lo**2) + 1e-4 * 0.5 * np.mean((r - y)**2)
        d_r = (hi - lo + 1e-4 * (r - y)) / len(y)
        grad = X1.T @ (d_r * (z > 0))
        return val, grad

    res2 = minimize(loss_int, p, jac=True, method='BFGS', options={'maxiter': 500})
    p = res2.x
    r = np.maximum(0.0, X1 @ p)
    W_fit[k] = p
    rmses[k] = np.sqrt(np.mean((r - y)**2))
    max_errs[k] = np.max(np.abs(r - y))
    # Violation of [y-0.5, y+0.5]
    viol = np.maximum(0.0, np.maximum(r - (y + 0.5), (y - 0.5) - r))
    int_errs[k] = viol.max()

print(f'Max interval violation across ALL 87 units: {int_errs.max():.4f}')
print(f'Units with interval violation > 0.5: {(int_errs > 0.5).sum()}')
print(f'Units with interval violation > 0.2: {(int_errs > 0.2).sum()}')
print('\n=== Fitted weights (sorted by unit index, showing sign * ReLU(w.x + b)) ===')
for k in range(87):
    nz = np.count_nonzero(Y[:, k])
    if nz == 0:
        print(f'h{k:2d}: ZERO')
        continue
    p = W_fit[k]
    w_str = ' '.join(f'{v:+5.2f}' for v in p[:12])
    print(f'h{k:2d} ({signs[k]:+.0f}) nz={nz:4d} viol={int_errs[k]:.3f} w=[{w_str}] b={p[12]:+5.2f}')
"
```

## 第 25 步

```bash
python3 -c "
import json, glob, numpy as np

d = json.load(open('task.json'))
cur = np.array(d['current_output'], dtype=np.float64)
des = np.array(d['desired_output'], dtype=np.float64)

D = np.zeros((4096, 87), dtype=np.float64)
for path in sorted(glob.glob('answers/q*.json')):
    q = json.load(open(path))
    if len(q['zero_units']) == 1:
        D[:, q['zero_units'][0]] = np.array(q['outputs'], dtype=np.float64) - cur

s = D.sum(axis=1)
r = s + cur
print('cur range:', cur.min(), cur.max(), 'std:', cur.std())
print('sum(D) range:', s.min(), s.max(), 'std:', s.std())
print('sum(D) + cur range:', r.min(), r.max(), 'mean:', r.mean(), 'std:', r.std())
print('corr(sum(D), -cur):', np.corrcoef(s, -cur)[0, 1])

# Check correlation of D[:,k] with X for the 0/1 units that collapsed to constant 0.5 earlier
X = np.array(d['inputs'], dtype=np.float64)
for k in [0, 7, 9, 16, 28, 33, 39, 40, 51, 54, 56, 57, 61, 63, 65, 72, 77, 81, 84, 86]:
    y = D[:, k]
    pos = y != 0
    m1 = X[pos].mean(axis=0)
    m0 = X[~pos].mean(axis=0)
    diff = m1 - m0
    print(f'h{k:2d} nz={pos.sum():4d} min={y.min():+.0f} max={y.max():+.0f} m1-m0=[' + ' '.join(f'{v:+.2f}' for v in diff) + ']')
"
```

## 第 27 步

```bash
python3 -c "
import json
queries = [
    [19, 35],
    [19, 45],
    [0, 16],
    [0, 16, 56, 57, 65, 81],
    [54, 72],
]
with open('test_add.json', 'w') as f:
    json.dump(queries, f)
" && python3 query.py --file test_add.json
```

## 第 29 步

```bash
python3 -c "
import json, glob, numpy as np

d = json.load(open('task.json'))
cur = np.array(d['current_output'], dtype=int)

D = {}
for path in sorted(glob.glob('answers/q*.json')):
    q = json.load(open(path))
    D[tuple(q['zero_units'])] = np.array(q['outputs'], dtype=int) - cur

for S in [(19,35), (19,45), (0,16), (0,16,56,57,65,81), (54,72)]:
    obs = D[S]
    lin = sum(D[(k,)] for k in S)
    diff = obs - lin
    vals, cnts = np.unique(diff, return_counts=True)
    print(f'S={S}: diff=obs-sum(singles): min={diff.min()}, max={diff.max()}, mean={diff.mean():+.3f}, vals={dict(zip(vals.tolist(), cnts.tolist()))}')
"
```

## 第 31 步

```bash
python3 -c "
import numpy as np
rng = np.random.default_rng(42)

# Existing: 1 empty + 87 singles
rows = [np.zeros(87)]
for k in range(87):
    r = np.zeros(87); r[k] = 1
    rows.append(r)

# Add M=500 queries: say 450 of size 12, 50 of size 6, balanced
def make_balanced(M, size):
    # Each unit appears roughly M*size/87 times
    mat = np.zeros((M, 87))
    counts = np.zeros(87, dtype=int)
    for m in range(M):
        # pick size units with smallest counts (tie-broken randomly)
        order = np.argsort(counts + rng.uniform(0, 0.5, 87))
        chosen = order[:size]
        mat[m, chosen] = 1
        counts[chosen] += 1
    return mat

A_new = np.vstack([make_balanced(450, 12), make_balanced(50, 6)])
A = np.vstack([rows, A_new])
A_aug = np.hstack([np.ones((len(A), 1)), A]) # col 0 is eps(x), cols 1..87 are u_0..u_86

G = A_aug.T @ A_aug
invG = np.linalg.inv(G)
diag = np.diag(invG)
# With uniform(-0.5, 0.5) quantization noise, sigma = 1/sqrt(12) = 0.2887
sigma = 1.0 / np.sqrt(12)
print('Total queries:', len(A))
print('eps(x) std err:', sigma * np.sqrt(diag[0]))
print('u_k(x) std err: min=%.4f, median=%.4f, max=%.4f' % (
    sigma * np.sqrt(diag[1:].min()),
    sigma * np.sqrt(np.median(diag[1:])),
    sigma * np.sqrt(diag[1:].max()),
))
print('cond(A_aug):', np.linalg.cond(A_aug))
"
```

## 第 33 步

```bash
python3 -c "
import json, numpy as np
rng = np.random.default_rng(42)

def make_balanced(M, size):
    queries = []
    counts = np.zeros(87, dtype=int)
    for m in range(M):
        order = np.argsort(counts + rng.uniform(0, 0.5, 87))
        chosen = sorted(int(i) for i in order[:size])
        queries.append(chosen)
        counts[chosen] += 1
    return queries

queries = make_balanced(450, 12) + make_balanced(50, 6)
with open('batch1.json', 'w') as f:
    json.dump(queries, f)
print('Wrote batch1.json with', len(queries), 'queries')
" && python3 query.py --file batch1.json > batch1_out.txt && tail -n 5 batch1_out.txt
```

## 第 37 步

```bash
cat << 'EOF' > analyze_units.py
import json, glob, numpy as np
from scipy.optimize import lsq_linear, milp, LinearConstraint, Bounds

d = json.load(open('task.json'))
X = np.array(d['inputs'], dtype=np.float64) # (4096, 12)
cur = np.array(d['current_output'], dtype=np.float64)
des = np.array(d['desired_output'], dtype=np.float64)
target = des - cur # pat_001

paths = sorted(glob.glob('answers/q*.json'))
M = len(paths)
A = np.zeros((M, 87), dtype=np.float64)
Y = np.zeros((M, 4096), dtype=np.float64)

for m, p in enumerate(paths):
    q = json.load(open(p))
    for k in q['zero_units']:
        A[m, k] = 1.0
    Y[m] = np.array(q['outputs'], dtype=np.float64) - cur

A_aug = np.hstack([np.ones((M, 1)), A]) # (M, 88)
theta, _, _, _ = np.linalg.lstsq(A_aug, Y, rcond=None) # (88, 4096)
eps_hat = theta[0]        # (4096,)
U_hat = theta[1:].T       # (4096, 87)

Y_pred = A_aug @ theta
resid = Y - Y_pred
print(f"Loaded {M} queries.")
print(f"Residual (Y - A_aug@theta): std={resid.std():.4f} (ideal uniform={1/np.sqrt(12):.4f}), min={resid.min():.4f}, max={resid.max():.4f}, >0.55 frac={(np.abs(resid)>0.55).mean():.6f}")
print(f"Round accuracy on all {M}*4096 entries: {(np.round(Y_pred) == Y).mean():.6f}")
print(f"eps_hat range: [{eps_hat.min():.4f}, {eps_hat.max():.4f}], std={eps_hat.std():.4f}")

# Check sum_k U_hat + cur + eps_hat (should be constant = output bias c!)
c_est = U_hat.sum(axis=1) + cur + eps_hat
print(f"sum(U_hat) + cur + eps_hat: mean={c_est.mean():.4f}, std={c_est.std():.4f}, min={c_est.min():.4f}, max={c_est.max():.4f}")

# Check magnitudes of all 87 units (especially previously-zero units 3, 18, 26, 30, 82)
rms_u = np.sqrt(np.mean(U_hat**2, axis=0))
max_u = np.max(np.abs(U_hat), axis=0)
print("\nPreviously-zero units (3, 18, 26, 30, 82):")
for k in [3, 18, 26, 30, 82]:
    print(f"  h{k:2d}: rms={rms_u[k]:.4f}, min={U_hat[:,k].min():+.4f}, max={U_hat[:,k].max():+.4f}")

print(f"\nUnits with max_u < 0.2: {[int(k) for k in range(87) if max_u[k] < 0.2]}")
print(f"Units with max_u < 0.5: {[int(k) for k in range(87) if max_u[k] < 0.5]}")

# Save U_hat and eps_hat for fast reuse
np.savez('recovered.npz', U_hat=U_hat, eps_hat=eps_hat, A=A, Y=Y)

# 1. Unconstrained OLS of target on U_hat
coef, _, _, _ = np.linalg.lstsq(U_hat, target, rcond=None)
pred_ols = U_hat @ coef
print(f"\nOLS of target on U_hat: RMSE={np.sqrt(np.mean((pred_ols - target)**2)):.5f}, max_err={np.max(np.abs(pred_ols - target)):.5f}")
print("Top 20 OLS coefficients (by |coef|):")
for k in np.argsort(-np.abs(coef))[:20]:
    print(f"  h{k:2d}: coef={coef[k]:+.4f}, rms={rms_u[k]:.4f}, range=[{U_hat[:,k].min():+.3f}, {U_hat[:,k].max():+.3f}]")

# 2. [0,1]-bounded LS of target on U_hat
res = lsq_linear(U_hat, target, bounds=(0, 1))
pred_01 = U_hat @ res.x
print(f"\n[0,1]-bounded LS of target on U_hat: RMSE={np.sqrt(np.mean((pred_01 - target)**2)):.5f}, max_err={np.max(np.abs(pred_01 - target)):.5f}")
print("Units with w > 0.05:")
for k in np.argsort(-res.x):
    if res.x[k] > 0.05:
        print(f"  h{k:2d}: w={res.x[k]:.4f}, rms={rms_u[k]:.4f}, range=[{U_hat[:,k].min():+.3f}, {U_hat[:,k].max():+.3f}]")
EOF
python3 analyze_units.py
```

## 第 39 步

```bash
python3 query.py 1 20 22 23 29 36 40 54 63 68 72 83 && python3 -c "
import json, numpy as np
d = json.load(open('task.json'))
des = np.array(d['desired_output'])
cur = np.array(d['current_output'])
mask = np.array(d['target_mask'], dtype=bool)
q = json.load(open('answers/q00594.json'))
out = np.array(q['outputs'])
print('zero_units:', q['zero_units'])
print('Total exact matches:', np.sum(out == des), '/ 4096')
print('Target matches:', np.sum(out[mask] == des[mask]), '/', np.sum(mask))
print('Protect matches:', np.sum(out[~mask] == cur[~mask]), '/', np.sum(~mask))
diff = out - des
vals, cnts = np.unique(diff, return_counts=True)
print('out - desired distribution:', dict(zip(vals.tolist(), cnts.tolist())))
"
```

## 第 41 步

```bash
python3 -c "
import json, numpy as np
d = json.load(open('task.json'))
cur = np.array(d['current_output'])
des = np.array(d['desired_output'])
mask = np.array(d['target_mask'], dtype=bool)
q = json.load(open('answers/q00594.json'))
out = np.array(q['outputs'])

S = [1, 20, 22, 23, 29, 36, 40, 54, 63, 68, 72, 83]
assert q['zero_units'] == S
assert len(S) == 12 and len(set(S)) == 12
assert all(isinstance(x, int) and 0 <= x < 87 for x in S)
assert np.array_equal(out, des)
assert np.array_equal(out[mask], des[mask])
assert np.array_equal(out[~mask], cur[~mask])

rec = np.load('recovered.npz')
U = rec['U_hat']
eps = rec['eps_hat']
pred_cont = eps + U[:, S].sum(axis=1)
target = des - cur
err = pred_cont - target
print('Continuous sum error vs target: RMSE=%.4f, max|err|=%.4f' % (np.sqrt(np.mean(err**2)), np.max(np.abs(err))))
print('ALL ASSERTIONS PASSED!')
" && rm -f single_queries.json test_add.json batch1.json batch1_out.txt analyze_units.py recovered.npz && ls -la
```

