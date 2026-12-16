import json
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)
y_curr = np.array(task["current_output"], dtype=int)
y_des = np.array(task["desired_output"], dtype=int)
diff_goal = y_curr - y_des

for qid in range(91, 116):
    q = json.load(open(f"answers/q{qid:05d}.json"))
    d = y_curr - np.array(q["outputs"], dtype=int)
    vals, cnts = np.unique(d, return_counts=True)
    vstr = ", ".join(f"{v}:{c}" for v, c in zip(vals, cnts))
    print(f"q{qid:05d} units={str(q['zero_units']):45s} | mean={d.mean():+.3f} | {vstr}")

# Also inspect h52, h55, h76, h26 with/without h59 and h73!
print("\n=== Comparing single vs paired for 52, 55, 76, 26 ===")
deltas = {}
for qid in range(2, 91):
    q = json.load(open(f"answers/q{qid:05d}.json"))
    deltas[tuple(q["zero_units"])] = y_curr - np.array(q["outputs"], dtype=int)
for qid in range(91, 116):
    q = json.load(open(f"answers/q{qid:05d}.json"))
    deltas[tuple(q["zero_units"])] = y_curr - np.array(q["outputs"], dtype=int)

pat011 = np.zeros((10, len(X)), dtype=int)
for i in range(10):
    pat011[i] = (X[:, i] == 0) & (X[:, i+1] == 1) & (X[:, i+2] == 1)

for u, p in [(52, 9), (55, 5), (76, 6), (26, 3)]:
    d_u = deltas[(u,)]
    d_u59 = deltas[(u, 59)]
    d_59 = deltas[(59,)]
    diff_59 = d_u59 - d_59
    print(f"\nh{u} vs pat011[{p}]:")
    print(f"  single h{u}:           vals={dict(zip(*[a.tolist() for a in np.unique(d_u, return_counts=True)]))} | corr_p={np.corrcoef(d_u, pat011[p])[0,1]:+.3f}")
    print(f"  (h{u}+h59) - h59:      vals={dict(zip(*[a.tolist() for a in np.unique(diff_59, return_counts=True)]))} | corr_p={np.corrcoef(diff_59, pat011[p])[0,1]:+.3f}")
    if (u, 73) in deltas:
        diff_73 = deltas[(u, 73)] - deltas[(73,)]
        print(f"  (h{u}+h73) - h73:      vals={dict(zip(*[a.tolist() for a in np.unique(diff_73, return_counts=True)]))} | corr_p={np.corrcoef(diff_73, pat011[p])[0,1]:+.3f}")
