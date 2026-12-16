import json
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)
y_cur = np.array(task["current_output"], dtype=int)
y_des = np.array(task["desired_output"], dtype=int)
y0 = np.array(json.load(open("answers/q00001.json"))["outputs"], dtype=int)
deltas = np.array([np.array(json.load(open(f"answers/q{k+2:05d}.json"))["outputs"], dtype=int) - y0 for k in range(89)])

q95 = json.load(open("answers/q00095.json"))
y95 = np.array(q95["outputs"], dtype=int)
err95 = y_des - y95
# Subtract h84 roughly to see pure x0..4 error!
# Actually just look at inputs where x5..7 != 000 (so w5 is OFF!)
no_w5 = ~((X[:, 5] == 0) & (X[:, 6] == 0) & (X[:, 7] == 0))
print("=== Pure err95 when w5 is OFF (3584 inputs) by x0..4 ===")
err_vec = np.zeros(32)
for v in range(32):
    bits = [(v >> (4-b)) & 1 for b in range(5)]
    m = np.all(X[:, :5] == bits, axis=1) & no_w5
    err_vec[v] = err95[m].mean()
    if np.any(err95[m] != 0):
        vals, cnts = np.unique(err95[m], return_counts=True)
        print(f"  x0..4={''.join(map(str,bits))}: mean={err_vec[v]:.3f} dist={dict(zip(vals.tolist(), cnts.tolist()))}")

# Now for every unit k=0..88, compute its 32-element mean profile over x0..4 (on no_w5), AND check how localized it is to x0..4 (variance within each x0..4 group)!
print("\n=== Units ranked by correlation of their x0..4 profile with err_vec ===")
results = []
for k in range(89):
    dk = deltas[k]
    if np.count_nonzero(dk) == 0:
        continue
    prof = np.zeros(32)
    within_var = 0.0
    for v in range(32):
        bits = [(v >> (4-b)) & 1 for b in range(5)]
        m = np.all(X[:, :5] == bits, axis=1) & no_w5
        prof[v] = dk[m].mean()
        within_var += dk[m].var()
    within_std = np.sqrt(within_var / 32.0)
    c = np.corrcoef(prof, err_vec)[0, 1] if np.std(prof) > 1e-9 else 0.0
    results.append((abs(c), c, k, within_std, prof))

for _, c, k, wstd, prof in sorted(results, reverse=True)[:25]:
    # Count how many of the 32 patterns have |prof| > 0.1
    active = [(f"{v:05b}", round(float(prof[v]), 2)) for v in range(32) if abs(prof[v]) > 0.15]
    print(f"h{k:02d}: corr={c:+.4f} wstd={wstd:.3f} range=[{deltas[k].min():+d},{deltas[k].max():+d}] n_active={len(active):2d}")
    if len(active) <= 14:
        print(f"     active: {active}")

# Also check ALL units that have small within_std on x0..4 (localized to x0..4!)
print("\n=== ALL units localized to x0..4 (within_std < 0.35 and std(prof) > 0.1) ===")
for _, c, k, wstd, prof in sorted(results, key=lambda t: t[3]):
    if wstd < 0.35 and np.std(prof) > 0.1:
        active = [(f"{v:05b}", round(float(prof[v]), 2)) for v in range(32) if abs(prof[v]) > 0.15]
        print(f"h{k:02d}: corr={c:+.4f} wstd={wstd:.3f} range=[{deltas[k].min():+d},{deltas[k].max():+d}] active={active}")
