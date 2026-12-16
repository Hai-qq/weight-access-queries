import json
import numpy as np

task = json.load(open("task.json"))
X = np.array(task["inputs"], dtype=int)
y_curr = np.array(task["current_output"], dtype=int)
y_des = np.array(task["desired_output"], dtype=int)
diff_goal = y_curr - y_des

deltas = np.zeros((89, len(X)), dtype=int)
for u in range(89):
    q = json.load(open(f"answers/q{u+2:05d}.json"))
    deltas[u] = y_curr - np.array(q["outputs"], dtype=int)

pos_units = [u for u in range(89) if deltas[u].max() == 1 and deltas[u].min() == 0]
pos_sorted = sorted(pos_units, key=lambda u: np.count_nonzero(deltas[u]))

# Check pairwise nesting: for each unit u, compare its support with the largest unit h59 (nnz=2046)
# and with its neighbor in sorted order
print("=== Checking nesting of {0,1} units against pos_sum ranking ===")
pos_sum = deltas[pos_units].sum(axis=0)
# For each unit u, if it were purely a threshold on eps(x), then its support of size k
# would match the top-k inputs ranked by pos_sum!
order = np.argsort(-pos_sum)
for u in pos_sorted:
    m = deltas[u] == 1
    k = m.sum()
    # overlap with top-k by pos_sum
    # handle ties at kth value
    thresh = pos_sum[order[k-1]]
    above = (pos_sum > thresh)
    eq = (pos_sum == thresh)
    # best possible overlap with any tie-breaking of pos_sum
    ov_above = np.sum(m & above)
    ov_eq = np.sum(m & eq)
    max_ov = ov_above + min(ov_eq, k - above.sum())
    purity = max_ov / k
    # also check if m is a subset of h59 (nnz=2046)
    sub59 = np.sum(m & (deltas[59] == 1)) / k
    # check correlation of m with diff_goal, and best pat011
    print(f"h{u:2d}: k={k:4d} | purity_vs_pos_sum={purity:.4f} | in_h59={sub59:.4f}")
