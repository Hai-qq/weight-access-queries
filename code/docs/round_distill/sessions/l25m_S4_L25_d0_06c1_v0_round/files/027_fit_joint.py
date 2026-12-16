import json
import numpy as np
import torch

task = json.load(open("task.json"))
X = torch.tensor(task["inputs"], dtype=torch.float32)
X1 = torch.cat([X, torch.ones(4096, 1)], dim=1)  # (4096, 13)
cur = np.array(task["current_output"], dtype=np.float32)
des = np.array(task["desired_output"], dtype=np.float32)
target = des - cur

# Load all 96 queries
queries = []
for qid in range(1, 97):
    q = json.load(open(f"answers/q{qid:05d}.json"))
    queries.append((q["zero_units"], np.array(q["outputs"], dtype=np.float32)))

D = np.zeros((89, 4096), dtype=np.float32)
signs = np.zeros(89, dtype=np.float32)
for k in range(89):
    yk = queries[k + 1][1]
    assert queries[k + 1][0] == [k]
    D[k] = yk - cur
    if np.any(D[k] != 0):
        signs[k] = 1.0 if D[k].max() > 0 else -1.0

active = [k for k in range(89) if signs[k] != 0]
silent = [k for k in range(89) if signs[k] == 0]
print(f"Active units: {len(active)}, Silent units: {silent}")

# Stage 1: Jointly fit P (13, 86) and shared eps (4096,) to all 86 single-unit + 6 multi-unit queries!
# Wait: f(x) = cur(x) + eps(x), where eps(x) in (-0.5, 0.5).
# For query S, output is round(cur + eps + sum_{k in S} s_k * ReLU(X1 @ p_k)) = y_S
# i.e. round(eps + sum_{k in S} g_k) = y_S - cur = D_S!
Yt = torch.tensor(D[active], dtype=torch.float32)  # (86, 4096), signed!
sgn_t = torch.tensor(signs[active], dtype=torch.float32).unsqueeze(1)  # (86, 1)

# Initialize P from signed least squares
P = torch.linalg.lstsq(X1, (Yt * sgn_t).T).solution.clone().detach().requires_grad_(True)
eps_raw = torch.zeros(4096, requires_grad=True)  # eps = 0.499 * tanh(eps_raw)

# Also prepare multi-unit queries (q91..q96)
active_map = {k: i for i, k in enumerate(active)}
multi_idx = []
multi_D = []
for us, y in queries[90:]:
    multi_idx.append([active_map[k] for k in us])
    multi_D.append(y - cur)
multi_D = torch.tensor(np.array(multi_D), dtype=torch.float32)

# Use smooth margin violation loss:
# We want pred = eps + g_k to lie in [D_k - 0.5 + margin, D_k + 0.5 - margin]
# Actually, let's first use probit NLL with annealing sigma, or exact hinge/squared-hinge loss!
# Wait: for exact feasibility, pred should be inside (D_k - 0.5, D_k + 0.5)!
# Squared violation outside [D_k - 0.48, D_k + 0.48] drives ALL violations to 0!
opt = torch.optim.Adam([P, eps_raw], lr=0.05)

for step in range(2000):
    opt.zero_grad()
    eps = 0.495 * torch.tanh(eps_raw)  # (4096,)
    G_act = sgn_t * torch.relu((X1 @ P).T)  # (86, 4096)
    pred = G_act + eps.unsqueeze(0)  # (86, 4096)

    margin = 0.46 if step < 1200 else 0.49
    v_hi = torch.relu(pred - (Yt + margin))
    v_lo = torch.relu((Yt - margin) - pred)
    loss_single = (v_hi**2 + v_lo**2).mean()

    # Multi-unit queries
    preds_m = torch.stack([G_act[idxs].sum(dim=0) + eps for idxs in multi_idx])
    vm_hi = torch.relu(preds_m - (multi_D + margin))
    vm_lo = torch.relu((multi_D - margin) - preds_m)
    loss_multi = (vm_hi**2 + vm_lo**2).mean()

    loss = loss_single + 2.0 * loss_multi
    loss.backward()
    opt.step()
    if step in [0, 200, 500, 1000, 1500, 1999]:
        with torch.no_grad():
            acc_s = (torch.round(pred) == Yt).float().mean().item()
            acc_m = (torch.round(preds_m) == multi_D).float().mean().item()
            min_u_acc = (torch.round(pred) == Yt).float().mean(dim=1).min().item()
            print(
                f"step {step:4d}: loss={loss.item():.6f} acc_single={acc_s:.5f} (min_unit={min_u_acc:.5f}) acc_multi={acc_m:.5f} eps_std={eps.std().item():.4f} eps_max={eps.abs().max().item():.4f}"
            )

with torch.no_grad():
    eps = (0.495 * torch.tanh(eps_raw)).numpy()
    G_act = (sgn_t * torch.relu((X1 @ P).T)).numpy()
    G = np.zeros((89, 4096), dtype=np.float64)
    for i, k in enumerate(active):
        G[k] = G_act[i]
    P_full = np.zeros((89, 13), dtype=np.float64)
    for i, k in enumerate(active):
        P_full[k] = P[:, i].numpy()

np.savez("fit_stage1.npz", G=G, P=P_full, signs=signs, eps=eps)

# Check OLS of cur + eps on G (with intercept)
G1 = np.vstack([G, np.ones((1, 4096))])
w_cur, _, rank_c, _ = np.linalg.lstsq(G1.T, cur + eps, rcond=None)
pred_cur = G1.T @ w_cur
print(f"\nOLS of (cur+eps) on G: rank={rank_c}, RMSE={np.sqrt(np.mean((pred_cur-(cur+eps))**2)):.5f}, max_err={np.max(np.abs(pred_cur-(cur+eps))):.5f}")

# Check OLS of target on G!
w_tgt, _, rank_t, _ = np.linalg.lstsq(G.T, target, rcond=None)
pred_tgt = G.T @ w_tgt
print(f"OLS of target on G: rank={rank_t}, RMSE={np.sqrt(np.mean((pred_tgt-target)**2)):.5f}, max_err={np.max(np.abs(pred_tgt-target)):.5f}")

idx = np.argsort(-np.abs(w_tgt))
print("\nTop 25 units by |w_tgt|:")
for k in idx[:25]:
    print(f"  u{k:2d}: w_tgt={w_tgt[k]:+.4f} w_cur={w_cur[k]:+.4f} sgn={signs[k]:+.0f} maxG={np.abs(G[k]).max():.2f} nnzD={int(np.count_nonzero(D[k])):4d}")

print("\nUnits with w_tgt close to +1 (0.5 < w_tgt < 1.5):")
cands = [k for k in range(89) if 0.5 < w_tgt[k] < 1.5]
for k in sorted(cands, key=lambda k: -w_tgt[k]):
    print(f"  u{k:2d}: w_tgt={w_tgt[k]:+.4f} w_cur={w_cur[k]:+.4f} sgn={signs[k]:+.0f} maxG={np.abs(G[k]).max():.2f}")
