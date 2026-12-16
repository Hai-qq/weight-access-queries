import json
import numpy as np

y0 = np.array(json.load(open("answers/q00001.json"))["outputs"])
dense_units = []
for k in range(74):
    yk = np.array(json.load(open(f"answers/q{k+2:05d}.json"))["outputs"])
    if np.count_nonzero(y0 - yk) >= 1000:
        dense_units.append(k)

print(f"Dense units ({len(dense_units)}):", dense_units)

rng = np.random.default_rng(12345)
M = 12
backgrounds = []
for m in range(M):
    bg = sorted(rng.choice(dense_units, size=11, replace=False).tolist())
    backgrounds.append(bg)

# Build unique query list
queries = []
query_to_idx = {}
def add_q(u_list):
    key = tuple(sorted(u_list))
    if key not in query_to_idx:
        query_to_idx[key] = len(queries)
        queries.append(list(key))
    return query_to_idx[key]

bg_q_idx = []
unit_q_idx = [[None]*74 for _ in range(M)]
for m, bg in enumerate(backgrounds):
    bg_q_idx.append(add_q(bg))
    bg_set = set(bg)
    for k in range(74):
        if k in bg_set:
            q_other = sorted(bg_set - {k})
        else:
            q_other = sorted(bg_set | {k})
        unit_q_idx[m][k] = add_q(q_other)

print(f"Total unique queries in batch: {len(queries)}")
json.dump(queries, open("patches_dither1.json", "w"))
json.dump({
    "backgrounds": backgrounds,
    "bg_q_idx": bg_q_idx,
    "unit_q_idx": unit_q_idx,
}, open("dither1_meta.json", "w"))
