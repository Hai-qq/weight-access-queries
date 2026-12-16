import json
import numpy as np

# First check signs of q00097..q00106 vs q00020 (h18 alone)
out18 = np.array(json.load(open("answers/q00020.json"))["outputs"])
for q in range(97, 107):
    p = json.load(open(f"answers/q{q:05d}.json"))
    d = out18 - np.array(p["outputs"])
    vals, cnts = np.unique(d, return_counts=True)
    print(f"q{q:05d} zero={p['zero_units']}: out18 - out vals = {dict(zip(vals.tolist(), cnts.tolist()))}")

# Build 600 balanced random queries: 100 of size 6, 500 of size 12
rng = np.random.default_rng(12345)
queries = []
counts = np.zeros(90, dtype=int)
for size, n_q in [(6, 100), (12, 500)]:
    for _ in range(n_q):
        # pick units preferentially from least-sampled with randomness
        noise = rng.uniform(0, 2.0, size=90)
        order = np.argsort(counts + noise)
        chosen = sorted(order[:size].tolist())
        for u in chosen:
            counts[u] += 1
        queries.append(chosen)

# Verify condition number including the 90 singletons already queried
A_singles = np.eye(90)
A_new = np.zeros((len(queries), 90))
for i, q in enumerate(queries):
    A_new[i, q] = 1.0
A = np.vstack([A_singles, A_new])
M = np.hstack([A, -np.ones((A.shape[0], 1))])
s = np.linalg.svd(M, compute_uv=False)
print(f"\nDesign matrix shape: {M.shape}, singular values: min={s[-1]:.2f}, max={s[0]:.2f}, cond={s[0]/s[-1]:.2f}")
print(f"Unit appearances in new queries: min={counts.min()}, max={counts.max()}")

# Compute theoretical noise std amplification diag((M^T M)^{-1})
cov = np.linalg.inv(M.T @ M)
se_c = np.sqrt(np.diag(cov)[:90] / 12.0)
se_r = np.sqrt(cov[90, 90] / 12.0)
print(f"Expected SE per input: c_k in [{se_c.min():.4f}, {se_c.max():.4f}], r = {se_r:.4f}")

with open("q_batch600.json", "w") as f:
    json.dump(queries, f)
print("Wrote q_batch600.json")
