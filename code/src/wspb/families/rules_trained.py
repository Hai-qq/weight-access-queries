"""rules_trained 任务族：在 CPU 上用 PyTorch 独立训练多个精确拟合原行为的单隐层 ReLU 网络。"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from wspb.families.rules_constructed import (
    PILOT_RULE_SPECS,
    RuleTaskSpec,
    constructed_hidden_dim,
    describe_rule_spec,
    eval_rule_spec,
)
from wspb.nets import MLP, bf16_round, permute_hidden
from wspb.patches import patch_to_json
from wspb.tasks import EditTask, build_candidates


def trained_hidden_dim(constructed_width: int) -> int:
    """计算训练网络的隐藏层宽度 H（严格落在构造宽度的 1.5–2.0 倍区间内）。"""
    if constructed_width <= 0:
        raise ValueError(f"constructed_width must be positive, got {constructed_width}.")
    lo = math.ceil(1.5 * constructed_width)
    hi = 2 * constructed_width
    if constructed_width <= 7:
        return hi
    target = int(round(1.6 * constructed_width))
    if target % 2 == 1:
        target += 1
    return max(lo, min(hi, target))


def _torch_to_mlp(layer0: nn.Linear, layer1: nn.Linear) -> MLP:
    """把双层 PyTorch 线性模块导出为纯 NumPy 的单隐层 ReLU MLP。"""
    w0 = layer0.weight.detach().cpu().numpy().astype(np.float64)
    b0 = layer0.bias.detach().cpu().numpy().astype(np.float64)
    w1 = layer1.weight.detach().cpu().numpy().astype(np.float64)
    b1 = layer1.bias.detach().cpu().numpy().astype(np.float64)
    return MLP(weights=[w0, w1], biases=[b0, b1], act="relu")


def _is_exact_on_all(net: MLP, inputs: np.ndarray, orig_fn: np.ndarray) -> bool:
    """检查网络在全部二值输入上的四舍五入输出是否精确等于 orig_fn。"""
    preds = np.rint(net.forward(inputs).reshape(-1)).astype(np.int64)
    return bool(np.array_equal(preds, orig_fn))


def train_single_mlp(
    inputs: np.ndarray,
    orig_fn: np.ndarray,
    hidden_dim: int,
    seed: int,
    *,
    max_steps: int = 8000,
    lr: float = 0.02,
    check_every: int = 200,
) -> MLP | None:
    """用全批量 Adam + MSE 在 CPU 上训练单个网络；bf16 舍入后仍精确才返回，否则返回 None。"""
    torch.manual_seed(seed)
    n_inputs = inputs.shape[1]

    x_t = torch.tensor(inputs, dtype=torch.float32)
    y_t = torch.tensor(orig_fn, dtype=torch.float32).unsqueeze(1)

    layer0 = nn.Linear(n_inputs, hidden_dim)
    layer1 = nn.Linear(hidden_dim, 1)
    optimizer = torch.optim.Adam(list(layer0.parameters()) + list(layer1.parameters()), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_steps, eta_min=1e-4
    )

    for step in range(1, max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        pred = layer1(torch.relu(layer0(x_t)))
        loss = torch.mean((pred - y_t) ** 2)
        loss.backward()
        optimizer.step()
        scheduler.step()

        if step % check_every == 0 or step == max_steps:
            with torch.no_grad():
                max_err = float(torch.max(torch.abs(pred - y_t)).item())
            if max_err < 0.48:
                raw_net = _torch_to_mlp(layer0, layer1)
                if _is_exact_on_all(raw_net, inputs, orig_fn):
                    rounded_net = bf16_round(raw_net)
                    if _is_exact_on_all(rounded_net, inputs, orig_fn):
                        return rounded_net

    return None


def train_rules_task_with_meta(
    spec: RuleTaskSpec,
    *,
    m: int = 8,
    base_seed: int = 1000,
    max_seed_tries: int = 64,
    max_steps: int = 8000,
    lr: float = 0.02,
    task_id: str | None = None,
) -> tuple[EditTask, dict]:
    """训练单个 rules_trained 任务，并返回 (EditTask, 训练元信息)。"""
    inputs, orig_fn, target_fn, target_mask = eval_rule_spec(spec)
    h_c = constructed_hidden_dim(spec)
    h_t = trained_hidden_dim(h_c)

    versions: list[MLP] = []
    version_kind: list[str] = []
    accepted_seeds: list[int] = []
    skipped_seeds: list[int] = []

    for offset in range(max_seed_tries):
        if len(versions) >= m:
            break
        seed = base_seed + offset
        net_bf16 = train_single_mlp(
            inputs,
            orig_fn,
            hidden_dim=h_t,
            seed=seed,
            max_steps=max_steps,
            lr=lr,
        )
        if net_bf16 is None:
            skipped_seeds.append(seed)
            continue

        # 每个收敛网络再随机排列一次隐藏单元，保持确定性可复现
        perm_rng = np.random.default_rng(seed * 100003 + 7)
        perm = perm_rng.permutation(h_t)
        permuted = permute_hidden(net_bf16, 0, perm)
        if not _is_exact_on_all(permuted, inputs, orig_fn):
            skipped_seeds.append(seed)
            continue

        versions.append(permuted)
        version_kind.append(f"seed{seed}+perm")
        accepted_seeds.append(seed)

    if len(versions) < m:
        raise RuntimeError(
            f"Only trained {len(versions)}/{m} valid versions for spec {spec.index} "
            f"after {max_seed_tries} seeds (skipped={skipped_seeds})."
        )

    allowed = {"zero_units_max": 4, "allow_zero_inputs": False}
    candidates = build_candidates(n_hidden=h_t, n_inputs=spec.n_inputs, allowed=allowed)
    rule_text, goal_text = describe_rule_spec(spec)
    tid = task_id or f"rules_trained_{spec.index:02d}"

    task = EditTask(
        task_id=tid,
        family="rules_trained",
        n_inputs=spec.n_inputs,
        inputs=inputs,
        orig_fn=orig_fn,
        target_fn=target_fn,
        target_mask=target_mask,
        versions=versions,
        version_kind=version_kind,
        goal_text=goal_text,
        rule_text=rule_text,
        allowed=allowed,
        candidates=candidates,
        target_acc=0.95,
        protect_acc=0.99,
    )
    meta = {
        "constructed_hidden_dim": h_c,
        "hidden_dim": h_t,
        "accepted_seeds": accepted_seeds,
        "skipped_seeds": skipped_seeds,
    }
    return task, meta


def make_rules_trained_task(
    spec: RuleTaskSpec,
    *,
    m: int = 8,
    base_seed: int = 1000,
    max_seed_tries: int = 64,
    max_steps: int = 8000,
    lr: float = 0.02,
    task_id: str | None = None,
) -> EditTask:
    """训练并返回单个 rules_trained 任务。"""
    task, _ = train_rules_task_with_meta(
        spec,
        m=m,
        base_seed=base_seed,
        max_seed_tries=max_seed_tries,
        max_steps=max_steps,
        lr=lr,
        task_id=task_id,
    )
    return task


def best_partial_per_version(task: EditTask) -> list[dict]:
    """对每个版本在全部候选补丁中寻找 target_acc * protect_acc 最大者。"""
    n_versions = len(task.versions)
    if n_versions == 0:
        return []
    if not task.candidates:
        raise ValueError("task.candidates must be non-empty.")

    t_mask = np.asarray(task.target_mask, dtype=bool)
    p_mask = ~t_mask
    has_t = bool(np.any(t_mask))
    has_p = bool(np.any(p_mask))
    target_vals = np.asarray(task.target_fn[t_mask], dtype=np.int64)[:, None]
    protect_vals = np.asarray(task.orig_fn[p_mask], dtype=np.int64)[:, None]
    expected_fn = np.where(t_mask, task.target_fn, task.orig_fn).astype(np.float64)[:, None]

    unit_only_indices = [i for i, p in enumerate(task.candidates) if not p.zero_inputs]
    other_indices = [i for i, p in enumerate(task.candidates) if p.zero_inputs]
    k = int(task.allowed["zero_units_max"])

    n_rows = max(len(task.inputs), 1)
    chunk_size = max(1, min(8192, (8 * 1024 * 1024) // n_rows))

    # 每个版本记录当前最优 (score, c_idx) 以及需要用 evaluate 复核的候选下标
    best_score = [-1.0] * n_versions
    best_cidx = [-1] * n_versions
    recheck: list[set[int]] = [set() for _ in range(n_versions)]

    fast_groups: dict[int, list[int]] = {}
    slow_versions: list[int] = []
    for v_idx, net in enumerate(task.versions):
        if len(net.weights) == 2 and net.n_outputs == 1:
            fast_groups.setdefault(int(net.weights[0].shape[0]), []).append(v_idx)
        else:
            slow_versions.append(v_idx)

    if unit_only_indices:
        for n_hidden, v_indices in fast_groups.items():
            contribs: list[np.ndarray] = []
            b1_vals: list[float] = []
            for v_idx in v_indices:
                net = task.versions[v_idx]
                w0, b0 = net.weights[0], net.biases[0]
                w1, b1 = net.weights[1], net.biases[1]
                z0 = task.inputs @ w0.T + b0
                h0 = np.maximum(z0, 0.0) if net.act == "relu" else np.tanh(z0)
                contribs.append(h0 * w1[0, :])
                b1_vals.append(float(b1[0]))

            by_arity: dict[int, list[int]] = {}
            for c_idx in unit_only_indices:
                u_tuple = task.candidates[c_idx].zero_units
                r = len(u_tuple)
                if r <= k and all(0 <= u < n_hidden for u in u_tuple):
                    by_arity.setdefault(r, []).append(c_idx)

            for r, c_indices in by_arity.items():
                for start in range(0, len(c_indices), chunk_size):
                    chunk = c_indices[start : start + chunk_size]
                    b_len = len(chunk)
                    keep = np.ones((n_hidden, b_len), dtype=np.float64)
                    if r > 0:
                        idx_mat = np.array(
                            [task.candidates[c_idx].zero_units for c_idx in chunk],
                            dtype=np.intp,
                        )
                        keep[idx_mat.T, np.arange(b_len)] = 0.0

                    for v_pos, v_idx in enumerate(v_indices):
                        outs = contribs[v_pos] @ keep + b1_vals[v_pos]
                        preds = np.rint(outs).astype(np.int64)
                        t_acc = (
                            np.mean(preds[t_mask, :] == target_vals, axis=0)
                            if has_t
                            else np.ones(b_len, dtype=np.float64)
                        )
                        p_acc = (
                            np.mean(preds[p_mask, :] == protect_vals, axis=0)
                            if has_p
                            else np.ones(b_len, dtype=np.float64)
                        )
                        scores = t_acc * p_acc
                        top_col = int(np.argmax(scores))
                        top_val = float(scores[top_col])
                        top_cidx = chunk[top_col]
                        if top_val > best_score[v_idx] + 1e-12 or (
                            abs(top_val - best_score[v_idx]) <= 1e-12
                            and (best_cidx[v_idx] == -1 or top_cidx < best_cidx[v_idx])
                        ):
                            best_score[v_idx] = top_val
                            best_cidx[v_idx] = top_cidx

                        # 对半整数边界且乐观分数可能追平/超过当前最优的候选，加入精确复核集合
                        diff = np.abs(outs - expected_fn)
                        near_half = np.any(np.abs(diff - 0.5) <= 1e-9, axis=0)
                        if np.any(near_half):
                            opt_match = diff <= (0.5 + 1e-9)
                            t_opt = (
                                np.mean(opt_match[t_mask, :], axis=0)
                                if has_t
                                else np.ones(b_len, dtype=np.float64)
                            )
                            p_opt = (
                                np.mean(opt_match[p_mask, :], axis=0)
                                if has_p
                                else np.ones(b_len, dtype=np.float64)
                            )
                            may_beat = near_half & ((t_opt * p_opt) >= best_score[v_idx] - 1e-12)
                            for col in np.flatnonzero(may_beat):
                                recheck[v_idx].add(chunk[int(col)])

    # 慢路径（多层网络、非标量输出、清零输入候选）直接逐条 evaluate
    for v_idx in slow_versions:
        for c_idx in unit_only_indices:
            recheck[v_idx].add(c_idx)
    if other_indices:
        for v_idx in range(n_versions):
            for c_idx in other_indices:
                recheck[v_idx].add(c_idx)

    results: list[dict] = []
    for v_idx in range(n_versions):
        to_verify = set(recheck[v_idx])
        if best_cidx[v_idx] >= 0:
            to_verify.add(best_cidx[v_idx])

        win_score = -1.0
        win_cidx = -1
        win_res: dict | None = None
        for c_idx in sorted(to_verify):
            cand = task.candidates[c_idx]
            if not task._is_patch_allowed(v_idx, cand):
                continue
            res = task.evaluate(v_idx, cand)
            score = float(res["target_acc"]) * float(res["protect_acc"])
            if score > win_score + 1e-12 or (
                abs(score - win_score) <= 1e-12 and (win_cidx == -1 or c_idx < win_cidx)
            ):
                win_score = score
                win_cidx = c_idx
                win_res = res

        assert win_res is not None and win_cidx >= 0
        results.append(
            {
                "target_acc": float(win_res["target_acc"]),
                "protect_acc": float(win_res["protect_acc"]),
                "patch": patch_to_json(task.candidates[win_cidx]),
            }
        )

    return results


def make_all_rules_trained(
    *,
    m: int = 8,
    base_seed: int = 1000,
    seed_stride: int = 100,
    max_seed_tries: int = 64,
    max_steps: int = 8000,
) -> list[tuple[EditTask, dict]]:
    """生成全部 12 个试点 rules_trained 任务及其训练元信息。"""
    results: list[tuple[EditTask, dict]] = []
    for idx, spec in enumerate(PILOT_RULE_SPECS):
        results.append(
            train_rules_task_with_meta(
                spec,
                m=m,
                base_seed=base_seed + idx * seed_stride,
                max_seed_tries=max_seed_tries,
                max_steps=max_steps,
            )
        )
    return results
