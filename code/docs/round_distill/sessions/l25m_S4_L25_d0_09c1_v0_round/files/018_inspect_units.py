import json
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=np.int32)
curr = np.array(task["current_output"], dtype=np.int32)
des = np.array(task["desired_output"], dtype=np.int32)
goal = des - curr  # pat_000(x)

y0 = np.array(json.load(open("answers/q00001.json"))["outputs"], dtype=np.int32)
D = np.zeros((89, 4096), dtype=np.int32)
for u in range(89):
    yu = np.array(json.load(open(f"answers/q{u+2:05d}.json"))["outputs"], dtype=np.int32)
    D[u] = yu - y0

# For each unit, check which input bits are constant on D[u] != 0, and fit linear model on D[u] != 0
print("=== Unit structure on active set (D[u] != 0) ===")
for u in range(89):
    d = D[u]
    nz = d != 0
    cnt = nz.sum()
    if cnt == 0:
        print(f"h{u:02d}: DEAD/SUB-0.5 (nz=0)")
        continue
    # Check constant bits on nz
    X_nz = X[nz]
    const_bits = []
    for b in range(12):
        vals = np.unique(X_nz[:, b])
        if len(vals) == 1:
            const_bits.append(f"x{b}={vals[0]}")
    # Fit linear model on nz ONLY
    A_nz = np.hstack([X_nz, np.ones((cnt, 1))])
    w, _, _, _ = np.linalg.lstsq(A_nz, d[nz], rcond=None)
    resid = d[nz] - A_nz @ w
    max_r = np.max(np.abs(resid))
    rmse_r = np.sqrt(np.mean(resid**2))
    # Also check how well it correlates with each pat_000 position
    pos_corrs = []
    for i in range(10):
        p = ((X[:, i]==0)&(X[:, i+1]==0)&(X[:, i+2]==0)).astype(np.float64)
        c = np.corrcoef(d, p)[0,1]
        if abs(c) > 0.2:
            pos_corrs.append(f"p{i}:{c:+.2f}")
    # Print compactly
    print(f"h{u:02d}: nz={cnt:4d} rng=[{d.min():3d},{d.max():2d}] on_nz_rmse={rmse_r:.3f} maxr={max_r:.2f} const={','.join(const_bits):22s} p000={','.join(pos_corrs)}")
