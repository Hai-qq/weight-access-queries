"""可读性协变量（legibility_auc）：衡量单个隐藏单元与被删规则项的对齐程度。"""

from __future__ import annotations

import numpy as np

from wspb.tasks import EditTask


def unit_legibility_scores(task: EditTask, version_idx: int) -> np.ndarray:
    """计算指定版本每个隐藏单元贡献与被删项 (orig_fn - target_fn) 的皮尔逊相关绝对值。

    对单隐层标量输出网络：第 u 个隐藏单元的贡献为 a_u(x) = w_u * act(W_u * x + b_u)。
    若某单元在全部输入上贡献为常数（或被删项为常数），其得分记为 0.0。
    """
    if not (0 <= version_idx < len(task.versions)):
        raise IndexError(f"version_idx {version_idx} out of range [0, {len(task.versions)}).")

    net = task.versions[version_idx]
    if len(net.weights) != 2 or net.n_outputs != 1:
        raise ValueError(
            f"legibility_auc only supports single-hidden-layer scalar-output MLP, "
            f"got {len(net.weights)} layers and n_outputs={net.n_outputs}."
        )

    w0, b0 = net.weights[0], net.biases[0]
    w1 = net.weights[1]
    z0 = task.inputs @ w0.T + b0
    h0 = np.maximum(z0, 0.0) if net.act == "relu" else np.tanh(z0)
    contribs = h0 * w1[0, :]  # (N, H)

    n_hidden = contribs.shape[1]
    removed = (task.orig_fn - task.target_fn).astype(np.float64)
    y_c = removed - float(np.mean(removed))
    y_norm = float(np.linalg.norm(y_c))
    y_scale = max(1.0, float(np.max(np.abs(removed)))) if removed.size else 1.0
    if y_norm <= 1e-12 * y_scale:
        return np.zeros(n_hidden, dtype=np.float64)

    a_c = contribs - np.mean(contribs, axis=0, keepdims=True)
    a_norm = np.linalg.norm(a_c, axis=0)
    a_scale = np.maximum(1.0, np.max(np.abs(contribs), axis=0))
    a_ptp = np.ptp(contribs, axis=0)
    non_const = (a_ptp > 0.0) & (a_norm > 1e-12 * a_scale)

    scores = np.zeros(n_hidden, dtype=np.float64)
    if np.any(non_const):
        numer = np.abs(y_c @ a_c[:, non_const])
        denom = y_norm * a_norm[non_const]
        scores[non_const] = np.clip(numer / denom, 0.0, 1.0)
    return scores


def legibility_auc(task: EditTask, version_idx: int) -> float | None:
    """计算指定版本的可读性 AUC：随机取 G 中一单元与 K 中一单元，G 得分更高的概率（平局算 0.5）。

    - 要删的项的值 = orig_fn - target_fn（在 task.inputs 全部输入上）。
    - 删除组 G = task.solutions[version_idx]，保留组 K = 其余全部隐藏单元。
    - 没有 solutions 的任务（如 L3）返回 None。
    """
    if not (0 <= version_idx < len(task.versions)):
        raise IndexError(f"version_idx {version_idx} out of range [0, {len(task.versions)}).")
    if task.solutions is None:
        return None
    if version_idx >= len(task.solutions):
        return None

    scores = unit_legibility_scores(task, version_idx)
    n_hidden = len(scores)
    g_set = set(task.solutions[version_idx])
    g_idx = sorted(u for u in g_set if 0 <= u < n_hidden)
    k_idx = [u for u in range(n_hidden) if u not in g_set]
    if not g_idx or not k_idx:
        return None

    g_scores = scores[g_idx]
    k_scores = scores[k_idx]
    diff = g_scores[:, None] - k_scores[None, :]
    tol = 1e-12
    wins = float(np.sum(diff > tol))
    ties = float(np.sum(np.abs(diff) <= tol))
    return (wins + 0.5 * ties) / float(len(g_idx) * len(k_idx))


def task_legibility_aucs(task: EditTask) -> list[float] | None:
    """计算任务全部版本的 legibility_auc 列表；没有 solutions 时返回 None。"""
    if task.solutions is None:
        return None
    out: list[float] = []
    for v_idx in range(len(task.versions)):
        val = legibility_auc(task, v_idx)
        if val is None:
            return None
        out.append(val)
    return out
