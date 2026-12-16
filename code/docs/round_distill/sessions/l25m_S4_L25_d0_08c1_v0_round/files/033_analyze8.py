import json
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)
y_curr = np.array(task["current_output"], dtype=int)
y_des = np.array(task["desired_output"], dtype=int)
diff_goal = y_curr - y_des

# Compute all 6 features
count_1 = X.sum(axis=1)
adj_01 = ((X[:, :-1] == 0) & (X[:, 1:] == 1)).sum(axis=1)
adj_11 = ((X[:, :-1] == 1) & (X[:, 1:] == 1)).sum(axis=1)
adj_10 = ((X[:, :-1] == 1) & (X[:, 1:] == 0)).sum(axis=1)
pat_100 = ((X[:, :-2] == 1) & (X[:, 1:-1] == 0) & (X[:, 2:] == 0)).sum(axis=1)
pat_011 = ((X[:, :-2] == 0) & (X[:, 1:-1] == 1) & (X[:, 2:] == 1)).sum(axis=1)

feats = {
    "count_1": count_1,
    "adj_01": adj_01,
    "adj_11": adj_11,
    "adj_10": adj_10,
    "pat_100": pat_100,
    "pat_011": pat_011,
    "y_curr": y_curr,
    "y_des": y_des,
}

for qid in [91, 95, 97, 100, 101, 106, 108]:
    q = json.load(open(f"answers/q{qid:05d}.json"))
    d = y_curr - np.array(q["outputs"], dtype=int)
    print(f"\nq{qid:05d} units={q['zero_units']} range=[{d.min()},{d.max()}]:")
    corrs = {k: round(float(np.corrcoef(d, v)[0, 1]), 3) for k, v in feats.items()}
    print("  corrs with feats:", corrs)
    # OLS on X
    A = np.column_stack([X, np.ones(len(X))])
    coef, _, _, _ = np.linalg.lstsq(A, d, rcond=None)
    pred = A @ coef
    r2 = 1 - np.var(d - pred) / np.var(d)
    print(f"  linear in X R^2={r2:.4f}, w={np.round(coef[:12], 3)}, b={coef[12]:.3f}, max_err={np.max(np.abs(d-pred)):.2f}")
    # Also OLS on the 6 features!
    F = np.column_stack([count_1, adj_01, adj_11, adj_10, pat_100, pat_011, np.ones(len(X))])
    cF, _, _, _ = np.linalg.lstsq(F, d, rcond=None)
    pF = F @ cF
    r2F = 1 - np.var(d - pF) / np.var(d)
    print(f"  linear in 6 feats R^2={r2F:.4f}, coefs(c1,a01,a11,a10,p100,p011,b)={np.round(cF, 3)}")
