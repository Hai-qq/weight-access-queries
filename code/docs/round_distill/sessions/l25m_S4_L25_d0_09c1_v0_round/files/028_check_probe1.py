import json
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=np.int32)
curr = np.array(task["current_output"], dtype=np.int32)
des = np.array(task["desired_output"], dtype=np.int32)
goal = des - curr

y0 = np.array(json.load(open("answers/q00001.json"))["outputs"], dtype=np.int32)
D = np.zeros((89, 4096), dtype=np.int32)
for u in range(89):
    yu = np.array(json.load(open(f"answers/q{u+2:05d}.json"))["outputs"], dtype=np.int32)
    D[u] = yu - y0

for qid in range(91, 111):
    q = json.load(open(f"answers/q{qid:05d}.json"))
    S = q["zero_units"]
    yS = np.array(q["outputs"], dtype=np.int32)
    diff_actual = yS - y0
    diff_sum = D[S].sum(axis=0)
    disc = diff_actual - diff_sum
    acc_des = np.mean(yS == des)
    nz_act = np.count_nonzero(diff_actual)
    print(f"q{qid:05d} |S|={len(S):2d} S={S}")
    print(f"   nz_actual={nz_act:4d}  actual_rng=[{diff_actual.min():3d},{diff_actual.max():3d}]  disc_rng=[{disc.min():3d},{disc.max():3d}]  disc_rmse={np.sqrt(np.mean(disc**2)):.3f}  acc_des={acc_des:.4f}")
