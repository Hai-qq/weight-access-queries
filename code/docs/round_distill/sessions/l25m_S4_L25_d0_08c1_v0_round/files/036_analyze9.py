import json
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=float)
y_curr = np.array(task["current_output"], dtype=int)
y_des = np.array(task["desired_output"], dtype=int)
diff_goal = y_curr - y_des

A = np.column_stack([X, np.ones(len(X))])

res = {}
for qid in [91, 92, 93, 94, 95, 96, 97, 99, 100, 101]:
    q = json.load(open(f"answers/q{qid:05d}.json"))
    d = y_curr - np.array(q["outputs"], dtype=int)
    coef, _, _, _ = np.linalg.lstsq(A, d, rcond=None)
    pred = A @ coef
    err = pred - d  # should approximate eps(x) + round_err if linear!
    res[qid] = (coef, pred, err, d)
    # check errors where pred > 1 (away from ReLU clip at 0!)
    m = pred > 1.0
    print(f"q{qid:05d}: max|err|={np.max(np.abs(err)):.3f}, std(err)={np.std(err):.3f} | on pred>1 (n={m.sum()}): max|err|={np.max(np.abs(err[m])):.3f}, std={np.std(err[m]):.3f}, min_pred={pred.min():.3f}")

# Check correlations between err of q95, q97, q101!
print("\nCorrelations of (pred - d) across q95, q97, q101 (restricted to pred > 1 in all):")
m = (res[95][1] > 1.5) & (res[97][1] > 2.0) & (res[101][1] > 1.0)
print(f"n={m.sum()}")
for a in [95, 97, 101]:
    row = [f"{np.corrcoef(res[a][2][m], res[b][2][m])[0,1]:+.3f}" for b in [95, 97, 101]]
    print(f"  q{a}: " + " ".join(row))

# Check if err correlates with diff_goal or any feature!
for qid in [95, 97, 101]:
    err = res[qid][2]
    print(f"q{qid}: corr(err, diff_goal)={np.corrcoef(err, diff_goal)[0,1]:+.3f}")

# ALSO check if pred(q97) - pred(q95) is linear (units 12, 70, 33, 43) and compare d97 - d95!
d97_95 = res[97][3] - res[95][3]
c_diff = res[97][0] - res[95][0]
p_diff = A @ c_diff
print("\nd97 - d95 vs linear(q97 - q95): max_err=", np.max(np.abs(d97_95 - p_diff)), "std=", np.std(d97_95 - p_diff))

# Inspect extreme errors of q97 where |err| > 0.6!
err97 = res[97][2]
big_e = np.where(np.abs(err97) > 0.6)[0]
print(f"\nNumber of inputs with |err97| > 0.6: {len(big_e)}")
for idx in big_e[:15]:
    bits = "".join(str(int(b)) for b in X[idx])
    print(f"  x={bits}: d97={res[97][3][idx]:2d}, pred97={res[97][1][idx]:6.3f}, err97={err97[idx]:+.3f}, err101={res[101][2][idx]:+.3f}, goal={diff_goal[idx]}")
