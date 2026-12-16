import glob
import json
import numpy as np
import torch


def main():
    task = json.load(open("task.json"))
    X = np.array(task["inputs"], dtype=np.float32)
    y_curr = np.array(task["current_output"], dtype=np.float32)

    files = sorted(glob.glob("answers/q*.json"))
    M = len(files)
    S_mat = np.zeros((M, 92), dtype=np.float32)
    Y_raw = np.zeros((M, 4096), dtype=np.float32)
    for m, f in enumerate(files):
        d = json.load(open(f))
        for u in d["zero_units"]:
            S_mat[m, u] = 1.0
        Y_raw[m] = np.array(d["outputs"], dtype=np.float32)

    relu = np.load("relu_fit.npz")
    W_init = relu["W_relu"].astype(np.float32)
    b_init = relu["b_relu"].astype(np.float32)
    signs = relu["signs"].astype(np.float32)

    ols = np.load("tomography_ols.npz")
    G_relu = relu["G_relu"]
    b_out_init = float(np.mean(y_curr + ols["eps_est"] + G_relu.sum(axis=0)))

    Xt = torch.tensor(X)                          # (4096, 12)
    St = torch.tensor(S_mat)                      # (M, 92)
    Yt = torch.tensor(Y_raw)                      # (M, 4096)
    st = torch.tensor(signs).unsqueeze(1)         # (92, 1)

    W = torch.tensor(W_init, requires_grad=True)
    b = torch.tensor(b_init, requires_grad=True)
    b_out = torch.tensor([b_out_init], dtype=torch.float32, requires_grad=True)

    def eval_metrics():
        with torch.no_grad():
            G = st * torch.relu(W @ Xt.T + b)          # (92, 4096)
            y_base = b_out - G.sum(dim=0, keepdim=True) # (1, 4096)
            Y_pred = y_base + St @ G                    # (M, 4096)
            err = torch.abs(Y_pred - Yt)
            viol = torch.relu(err - 0.5)
            n_viol = int((err > 0.5).sum().item())
            max_err = float(err.max().item())
            acc = float((torch.round(Y_pred) == Yt).float().mean().item())
            return n_viol, max_err, acc

    print(f"Initial before refinement: n_viol={eval_metrics()[0]}, max_err={eval_metrics()[1]:.5f}, round_acc={eval_metrics()[2]*100:.4f}%")

    opt = torch.optim.Adam([W, b, b_out], lr=5e-3)
    for step in range(400):
        opt.zero_grad()
        G = st * torch.relu(W @ Xt.T + b)
        y_base = b_out - G.sum(dim=0, keepdim=True)
        Y_pred = y_base + St @ G
        # Hinge loss with tiny margin 0.495 first, then 0.499
        margin = 0.495 if step < 250 else 0.499
        viol = torch.relu(torch.abs(Y_pred - Yt) - margin)
        loss = (viol ** 2).mean()
        loss.backward()
        opt.step()
        if (step + 1) % 50 == 0:
            nv, me, acc = eval_metrics()
            print(f"Step {step+1:3d}: loss={loss.item():.3e}, n_viol={nv:6d}, max_err={me:.5f}, round_acc={acc*100:.4f}%")
            if nv == 0 and me < 0.499:
                break

    with torch.no_grad():
        G_ref = (st * torch.relu(W @ Xt.T + b)).numpy().astype(np.float64)
        b_out_val = float(b_out.item())
        y_base_ref = b_out_val - G_ref.sum(axis=0)
        eps_ref = y_base_ref - y_curr.astype(np.float64)
        print(f"\nRefined b_out={b_out_val:.6f}")
        print(f"Refined eps range=[{eps_ref.min():.5f}, {eps_ref.max():.5f}], max|eps|={np.max(np.abs(eps_ref)):.5f}")
        print(f"Baseline round match: {np.mean(np.round(y_base_ref) == y_curr)*100:.4f}%")

    np.savez(
        "relu_refined.npz",
        G_ref=G_ref,
        eps_ref=eps_ref,
        W_ref=W.detach().numpy(),
        b_ref=b.detach().numpy(),
        b_out=b_out_val,
        signs=signs,
    )


if __name__ == "__main__":
    main()
