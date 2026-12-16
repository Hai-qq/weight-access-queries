import json
import numpy as np

rng = np.random.default_rng(42)

# Load existing 115 queries so our design matrix accounts for them
existing = []
for qid in range(1, 116):
    q = json.load(open(f"answers/q{qid:05d}.json"))
    existing.append(q["zero_units"])

# Generate 600 new queries:
# Mix of sizes: 450 of size 12, 150 of size 6, balanced unit frequencies
new_queries = []
counts = np.zeros(89, dtype=int)
for i in range(600):
    k = 12 if i < 450 else 6
    # Bias slightly toward less-sampled units for perfect balance
    weights = 1.0 / (1.0 + counts - counts.min())
    probs = weights / weights.sum()
    chosen = sorted(rng.choice(89, size=k, replace=False, p=probs).tolist())
    new_queries.append(chosen)
    for u in chosen:
        counts[u] += 1

all_q = existing + new_queries
M = np.zeros((len(all_q), 90), dtype=float)
for r, units in enumerate(all_q):
    for u in units:
        M[r, u] = 1.0
    M[r, 89] = -1.0  # coefficient of eps(x)

cov = np.linalg.inv(M.T @ M)
se_units = np.sqrt(np.diag(cov)[:89]) * (1.0 / np.sqrt(12))
se_eps = np.sqrt(cov[89, 89]) * (1.0 / np.sqrt(12))
print(f"Total queries: {len(all_q)} (new: {len(new_queries)})")
print(f"Condition number of M: {np.linalg.cond(M):.2f}")
print(f"Expected per-x SE for f_u(x): min={se_units.min():.4f}, max={se_units.max():.4f}")
print(f"Expected per-x SE for eps(x): {se_eps:.4f}")
print(f"Unit count in new queries: min={counts.min()}, max={counts.max()}")

json.dump(new_queries, open("batch3.json", "w"))
