import json
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)
y_cur = np.array(task["current_output"], dtype=int)
y_des = np.array(task["desired_output"], dtype=int)
tmask = np.array(task["target_mask"], dtype=bool)
y0 = np.array(json.load(open("answers/q00001.json"))["outputs"], dtype=int)
deltas = np.array([np.array(json.load(open(f"answers/q{k+2:05d}.json"))["outputs"], dtype=int) - y0 for k in range(89)])

pat000 = np.array([((X[:, i] == 0) & (X[:, i+1] == 0) & (X[:, i+2] == 0)).astype(int) for i in range(10)])

# Check for each window i=0..9: on inputs where ONLY window i is active (no other 000 window!),
# what is delta_k for each unit k?!
print("=== Mean delta_k on inputs where ONLY pat000 window i is active (and on protected inputs) ===")
only_w = []
for i in range(10):
    mask = (pat000[i] == 1) & (pat000.sum(axis=0) == 1)
    only_w.append(mask)
    print(f"w{i}: count={mask.sum()}")

prot = ~tmask
print(f"prot: count={prot.sum()}")

print("\nUnit |  prot |   w0   w1   w2   w3   w4   w5   w6   w7   w8   w9 | max | nz")
for k in range(89):
    dk = deltas[k]
    if np.count_nonzero(dk) == 0:
        continue
    m_prot = dk[prot].mean()
    m_w = [dk[only_w[i]].mean() for i in range(10)]
    # Print if any w_i mean differs from prot mean by > 0.25
    diffs = [m_w[i] - m_prot for i in range(10)]
    if max(abs(d) for d in diffs) > 0.25:
        w_str = " ".join(f"{m:+5.2f}" for m in m_w)
        print(f"h{k:02d}  | {m_prot:+5.2f} | {w_str} | {dk.min():+3d}..{dk.max():+2d} | {np.count_nonzero(dk):4d}")
