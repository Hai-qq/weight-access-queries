import json
import numpy as np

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

# Check if pat_000 can be represented as sum of D[u] for SOME subset S of size <= 12?
# Wait: before MILP, let's inspect the actual patterns computed by ALL units!
# Compute all 6 pattern families
def get_pats(X):
    pats = {}
    for name, pat in [('010', (0,1,0)), ('000', (0,0,0)), ('100', (1,0,0)), ('011', (0,1,1)), ('001', (0,0,1)), ('110', (1,1,0)), ('101', (1,0,1)), ('111', (1,1,1))]:
        arr = np.zeros((10, len(X)), dtype=np.int32)
        for i in range(10):
            arr[i] = ((X[:,i]==pat[0]) & (X[:,i+1]==pat[1]) & (X[:,i+2]==pat[2])).astype(np.int32)
        pats[name] = arr
    adj11 = np.zeros((11, len(X)), dtype=np.int32)
    for i in range(11):
        adj11[i] = ((X[:,i]==1) & (X[:,i+1]==1)).astype(np.int32)
    pats['11'] = adj11
    return pats

pats = get_pats(X)

# Check each unit's top correlation with individual patterns AND check the active-set linear weights
print("=== Top units correlated with goal (|corr| > 0.2) or large range ===")
for u in range(89):
    d = D[u]
    if np.all(d == 0):
        continue
    # Check correlation with each bit x_0..x_11
    bit_corrs = [np.corrcoef(d, X[:, b])[0,1] for b in range(12)]
    sig_bits = [f"x{b}:{c:+.2f}" for b, c in enumerate(bit_corrs) if abs(c) > 0.15]
    # Check sum over patterns
    pat_corrs = []
    for pname, parr in pats.items():
        s = parr.sum(axis=0)
        c = np.corrcoef(d, s)[0,1]
        if abs(c) > 0.25:
            pat_corrs.append(f"{pname}:{c:+.2f}")
    print(f"h{u:02d} [{d.min():3d},{d.max():2d}] nz={np.count_nonzero(d):4d} | bits: {' '.join(sig_bits):55s} | pats: {' '.join(pat_corrs)}")
