import json
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)
y_cur = np.array(task["current_output"], dtype=int)
y_des = np.array(task["desired_output"], dtype=int)
tmask = np.array(task["target_mask"], dtype=bool)
y0 = np.array(json.load(open("answers/q00001.json"))["outputs"], dtype=int)
deltas = np.array([np.array(json.load(open(f"answers/q{k+2:05d}.json"))["outputs"], dtype=int) - y0 for k in range(89)])

# Also we have d_on_S0[k] = y_{S0 + k} - y_{S0} for all 80 k not in S0!
S0 = [15, 25, 48, 60, 63, 65, 71, 84, 87]
y96 = np.array(json.load(open("answers/q00096.json"))["outputs"], dtype=int)
deltas_S0 = {}
for qid in range(97, 186):
    q = json.load(open(f"answers/q{qid:05d}.json"))
    S = set(q["zero_units"])
    if len(S) == 10:
        k = list(S - set(S0))[0]
        deltas_S0[k] = np.array(q["outputs"], dtype=int) - y96
    elif len(S) == 8:
        u = list(set(S0) - S)[0]
        deltas_S0[u] = y96 - np.array(q["outputs"], dtype=int)

# Inspect err of q00162 (S0 + 72)
y162 = np.array(json.load(open("answers/q00162.json"))["outputs"], dtype=int)
err162 = y_des - y162

print("=== Top units correlated with err162 (using BOTH single-unit delta and delta_on_S0!) ===")
rows = []
for k in range(89):
    d1 = deltas[k]
    d2 = deltas_S0[k]
    d_avg = 0.5 * (d1 + d2)
    if np.std(d_avg) < 1e-9:
        continue
    c = float(np.corrcoef(err162, d_avg)[0, 1])
    mse_add = float(np.mean((err162 - d_avg)**2)) if k not in S0 + [72] else float(np.mean((err162 + d_avg)**2))
    rows.append((mse_add, c, k, np.count_nonzero(d2), d2.min(), d2.max()))

mse162 = float(np.mean(err162**2))
print(f"Base MSE of S0+72: {mse162:.4f}")
for mse_new, c, k, nz2, mn2, mx2 in sorted(rows)[:20]:
    tag = "REM" if k in S0 + [72] else "ADD"
    print(f"  {tag} h{k:02d}: pred_mse={mse_new:.4f} corr={c:+.4f} nz_S0={nz2:4d} range_S0=[{mn2:+d},{mx2:+d}]")

# Also print exact bit correlations of h87, h72, h17, h56, h75, h48, h76 using delta_on_S0!
print("\n=== Bit correlations of key units (using delta_on_S0) ===")
for k in [87, 48, 72, 17, 56, 75, 76, 65, 84, 15, 71, 63, 60, 25]:
    d = deltas_S0[k]
    bc = [round(float(np.corrcoef(d, X[:, j])[0, 1]), 2) if np.std(d) > 0 else 0.0 for j in range(12)]
    vals, cnts = np.unique(d, return_counts=True)
    print(f"h{k:02d}: nz={np.count_nonzero(d):4d} bc={bc} vals={dict(zip(vals.tolist(), cnts.tolist()))}")

# Check ALL 89 units' delta_on_S0: which ones have strong x8/x9 correlation or negative values!
print("\n=== All negative units (delta_S0 <= 0) with bit correlations ===")
for k in range(89):
    d = deltas_S0[k]
    if d.min() < 0 and d.max() <= 0:
        bc = [round(float(np.corrcoef(d, X[:, j])[0, 1]), 2) for j in range(12)]
        print(f"h{k:02d}: nz={np.count_nonzero(d):4d} min={d.min():+3d} bc={bc}")
