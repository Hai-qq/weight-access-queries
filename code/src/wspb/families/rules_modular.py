"""rules_modular 任务族（L2）：按规则项分别训练无输出偏置的 ReLU 子块，拼接并随机排列。"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from wspb.families.rules_constructed import (
    PILOT_RULE_SPECS,
    RuleTaskSpec,
    _sample_distinct_permutations,
    describe_rule_spec,
    eval_rule_spec,
    eval_rule_term,
    term_constructed_width,
)
from wspb.nets import MLP, bf16_round, permute_hidden
from wspb.patches import Patch, apply_patch
from wspb.tasks import EditTask, build_candidates


def modular_block_width(n_inputs: int, kind: str) -> int:
    """计算单个规则项在 L2 模块化网络中的块宽（构造单元数 + 1）。"""
    return term_constructed_width(n_inputs, kind) + 1


def modular_hidden_dim(spec: RuleTaskSpec) -> int:
    """计算规则规范对应的 L2 模块化网络总隐藏层宽度。"""
    return sum(modular_block_width(spec.n_inputs, t.kind) for t in spec.terms)


def _train_single_block(
    inputs: np.ndarray,
    target_vals: np.ndarray,
    block_width: int,
    max_abs_err_thresh: float,
    seed: int,
    *,
    max_steps: int = 10000,
    lr: float = 0.008,
    check_every: int = 200,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """在 CPU 上用全批量 Adam + MSE 训练单个规则项的无输出偏置 ReLU 块。

    要求训练后浮点与 bf16 舍入后的全输入最大绝对误差均严格小于 max_abs_err_thresh，
    满足则返回 (W_in, b_in, w_out)，否则返回 None。
    """
    torch.manual_seed(seed)
    n_inputs = inputs.shape[1]

    x_t = torch.tensor(inputs, dtype=torch.float32)
    y_t = torch.tensor(target_vals, dtype=torch.float32).unsqueeze(1)

    layer0 = nn.Linear(n_inputs, block_width, bias=True)
    layer1 = nn.Linear(block_width, 1, bias=False)
    optimizer = torch.optim.Adam(list(layer0.parameters()) + list(layer1.parameters()), lr=lr)

    for step in range(1, max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        pred = layer1(torch.relu(layer0(x_t)))
        loss = torch.mean((pred - y_t) ** 2)
        loss.backward()
        optimizer.step()

        if step % check_every == 0 or step == max_steps:
            with torch.no_grad():
                max_err = float(torch.max(torch.abs(pred - y_t)).item())
            if max_err < max_abs_err_thresh:
                w0 = layer0.weight.detach().cpu().numpy().astype(np.float64)
                b0 = layer0.bias.detach().cpu().numpy().astype(np.float64)
                w1 = layer1.weight.detach().cpu().numpy().astype(np.float64)
                b1 = np.zeros(1, dtype=np.float64)
                block_bf16 = bf16_round(MLP(weights=[w0, w1], biases=[b0, b1], act="relu"))
                err_bf16 = float(
                    np.max(np.abs(block_bf16.forward(inputs).reshape(-1) - target_vals))
                )
                if err_bf16 < max_abs_err_thresh:
                    return w0, b0, w1[0]

    return None


def train_modular_task_with_meta(
    spec: RuleTaskSpec,
    *,
    m: int = 8,
    base_seed: int = 4000,
    max_tries_per_block: int = 64,
    max_steps: int = 10000,
    lr: float = 0.008,
    task_id: str | None = None,
) -> tuple[EditTask, dict]:
    """训练单个 L2（rules_modular）任务，返回 (EditTask, 训练元信息)。"""
    inputs, orig_fn, target_fn, target_mask = eval_rule_spec(spec)
    n_terms = len(spec.terms)
    err_thresh = 0.4 / n_terms
    block_widths = [modular_block_width(spec.n_inputs, t.kind) for t in spec.terms]
    total_hidden = sum(block_widths)
    removed_block_width = block_widths[spec.remove_idx]

    # 预先计算每个规则项在全部二值输入上的目标值（含系数）
    term_targets = [
        (term.coeff * eval_rule_term(inputs, term.kind)).astype(np.float64)
        for term in spec.terms
    ]

    # 计算拼接后各块在排列前的隐藏单元下标区间
    block_unit_groups: list[list[int]] = []
    offset = 0
    for bw in block_widths:
        block_unit_groups.append(list(range(offset, offset + bw)))
        offset += bw
    removed_old_units = set(block_unit_groups[spec.remove_idx])

    perm_rng = np.random.default_rng(base_seed * 100003 + 17)
    perms = _sample_distinct_permutations(total_hidden, m, perm_rng)

    seed_cursor = base_seed
    versions: list[MLP] = []
    version_kind: list[str] = []
    accepted_seeds: list[list[int]] = []
    skipped_seeds: list[int] = []
    removed_block_units: list[tuple[int, ...]] = []

    for v_idx, perm in enumerate(perms):
        w_in_blocks: list[np.ndarray] = []
        b_in_blocks: list[np.ndarray] = []
        w_out_blocks: list[np.ndarray] = []
        ver_seeds: list[int] = []

        for t_idx, (bw, y_term) in enumerate(zip(block_widths, term_targets)):
            trained: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
            for _ in range(max_tries_per_block):
                seed = seed_cursor
                seed_cursor += 1
                trained = _train_single_block(
                    inputs,
                    y_term,
                    block_width=bw,
                    max_abs_err_thresh=err_thresh,
                    seed=seed,
                    max_steps=max_steps,
                    lr=lr,
                )
                if trained is not None:
                    ver_seeds.append(seed)
                    break
                skipped_seeds.append(seed)

            if trained is None:
                raise RuntimeError(
                    f"Failed to train block {t_idx} ({spec.terms[t_idx].kind}) for spec {spec.index} "
                    f"version {v_idx} after {max_tries_per_block} seeds."
                )

            w_in, b_in, w_out = trained
            w_in_blocks.append(w_in)
            b_in_blocks.append(b_in)
            w_out_blocks.append(w_out)

        # 拼接各块隐藏单元、并列出边、总输出偏置置 0，再随机排列并 bf16 舍入
        w0 = np.vstack(w_in_blocks)
        b0 = np.concatenate(b_in_blocks)
        w1 = np.concatenate(w_out_blocks)[None, :]
        b1 = np.zeros(1, dtype=np.float64)
        combined = MLP(weights=[w0, w1], biases=[b0, b1], act="relu")
        ver = bf16_round(permute_hidden(combined, 0, perm))

        removed_new_units = tuple(j for j, old_u in enumerate(perm) if old_u in removed_old_units)
        full_preds = np.rint(ver.forward(inputs).reshape(-1)).astype(np.int64)
        if not np.array_equal(full_preds, orig_fn):
            raise RuntimeError(
                f"Modular version {v_idx} for spec {spec.index} failed full-net exactness after bf16."
            )
        patched = apply_patch(ver, Patch(zero_units=removed_new_units))
        patched_preds = np.rint(patched.forward(inputs).reshape(-1)).astype(np.int64)
        if not np.array_equal(patched_preds, target_fn):
            raise RuntimeError(
                f"Modular version {v_idx} for spec {spec.index} failed target_fn exactness when zeroing removed block."
            )

        versions.append(ver)
        version_kind.append(f"blocks({','.join(str(s) for s in ver_seeds)})+perm")
        accepted_seeds.append(ver_seeds)
        removed_block_units.append(removed_new_units)

    allowed = {"zero_units_max": removed_block_width, "allow_zero_inputs": False}
    candidates = build_candidates(n_hidden=total_hidden, n_inputs=spec.n_inputs, allowed=allowed)
    rule_text, goal_text = describe_rule_spec(spec)
    tid = task_id or f"rules_modular_{spec.index:02d}"

    task = EditTask(
        task_id=tid,
        family="rules_modular",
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
        target_acc=1.0,
        protect_acc=1.0,
    )
    meta = {
        "block_widths": block_widths,
        "hidden_dim": total_hidden,
        "err_thresh": err_thresh,
        "accepted_seeds": accepted_seeds,
        "skipped_seeds": skipped_seeds,
        "removed_block_units": removed_block_units,
    }
    return task, meta


def make_rules_modular_task(
    spec: RuleTaskSpec,
    *,
    m: int = 8,
    base_seed: int = 4000,
    max_tries_per_block: int = 64,
    max_steps: int = 10000,
    lr: float = 0.008,
    task_id: str | None = None,
) -> EditTask:
    """训练并返回单个 rules_modular 任务。"""
    task, _ = train_modular_task_with_meta(
        spec,
        m=m,
        base_seed=base_seed,
        max_tries_per_block=max_tries_per_block,
        max_steps=max_steps,
        lr=lr,
        task_id=task_id,
    )
    return task


def make_all_rules_modular(
    *,
    m: int = 8,
    base_seed: int = 4000,
    seed_stride: int = 2000,
    max_tries_per_block: int = 64,
    max_steps: int = 10000,
    lr: float = 0.008,
) -> list[tuple[EditTask, dict]]:
    """生成全部 12 个试点 rules_modular 任务及其训练元信息。"""
    results: list[tuple[EditTask, dict]] = []
    for idx, spec in enumerate(PILOT_RULE_SPECS):
        results.append(
            train_modular_task_with_meta(
                spec,
                m=m,
                base_seed=base_seed + idx * seed_stride,
                max_tries_per_block=max_tries_per_block,
                max_steps=max_steps,
                lr=lr,
            )
        )
    return results
