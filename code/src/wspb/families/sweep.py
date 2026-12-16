"""难度扫描任务族（S1–S5 × L0–L2 × 诱饵 d0/d1）：构造、缩放、分块训练与诱饵注入。"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math

import numpy as np
import torch
from torch import nn

from wspb.families.patterns import (
    ALL_RULE_KINDS,
    PATTERN_BITS,
    PATTERN_KINDS,
    PatternTaskSpec,
    PatternTerm,
    compile_pattern_detector,
    compile_pattern_spec,
    constructed_pattern_hidden_dim,
    describe_pattern_spec,
    eval_pattern_spec,
    eval_pattern_term,
    is_removable_pattern_kind,
    pattern_term_width,
)
from wspb.nets import MLP, bf16_round, permute_hidden, scale_unit
from wspb.patches import Patch, apply_patch
from wspb.tasks import EditTask, build_candidates

# 与 DESIGN.md 第 5.2 节对应的规模档参数表
@dataclass(frozen=True)
class SweepScaleConfig:
    """难度扫描的单个规模档配置。"""

    name: str
    n_inputs: int
    n_terms: int
    spec_seed: int


SWEEP_SCALES: dict[str, SweepScaleConfig] = {
    "S1": SweepScaleConfig(name="S1", n_inputs=6, n_terms=2, spec_seed=202601),
    "S2": SweepScaleConfig(name="S2", n_inputs=8, n_terms=3, spec_seed=202602),
    "S3": SweepScaleConfig(name="S3", n_inputs=10, n_terms=4, spec_seed=202603),
    "S4": SweepScaleConfig(name="S4", n_inputs=12, n_terms=6, spec_seed=202604),
    "S5": SweepScaleConfig(name="S5", n_inputs=14, n_terms=8, spec_seed=202605),
}

SWEEP_LEVELS: tuple[str, ...] = ("L0", "L1", "L2")
TASKS_PER_SCALE: int = 4
COEFF_CHOICES: tuple[int, ...] = (-3, -2, -1, 1, 2, 3)
DECOY_COEFF_CHOICES: tuple[int, ...] = (1, 2, 3)
SCALE_MIN: float = 0.25
SCALE_MAX: float = 4.0
DEFAULT_M: int = 8

# 主扫描与诱饵扫描组合（DESIGN.md 第 5.2 节）
MAIN_SWEEP_SCALES: tuple[str, ...] = ("S1", "S2", "S3", "S4", "S5")
DECOY_SWEEP_SCALES: tuple[str, ...] = ("S2", "S4")


def _validate_scale(scale: str) -> SweepScaleConfig:
    if scale not in SWEEP_SCALES:
        raise ValueError(f"Unknown scale {scale!r}, expected one of {tuple(SWEEP_SCALES.keys())}.")
    return SWEEP_SCALES[scale]


def _validate_level(level: str) -> None:
    if level not in SWEEP_LEVELS:
        raise ValueError(f"Unknown readability level {level!r}, expected one of {SWEEP_LEVELS}.")


def sweep_task_id(scale: str, level: str, decoy_flag: int, idx: int) -> str:
    """生成标准难度扫描任务名：sweep_<S>_<L>_d<0|1>_<idx>（如 sweep_S3_L2_d0_02）。"""
    _validate_scale(scale)
    _validate_level(level)
    if decoy_flag not in (0, 1):
        raise ValueError(f"decoy_flag must be 0 or 1, got {decoy_flag!r}.")
    if idx < 1:
        raise ValueError(f"idx must be >= 1, got {idx!r}.")
    return f"sweep_{scale}_{level}_d{decoy_flag}_{idx:02d}"


def sweep_l2_block_width(n_inputs: int, kind: str) -> int:
    """计算 L2 分块训练的单块宽度：构造单元数 + 1，n >= 10 时 + 2。"""
    extra = 2 if n_inputs >= 10 else 1
    return pattern_term_width(n_inputs, kind) + extra


def sweep_l2_hidden_dim(spec: PatternTaskSpec) -> int:
    """计算 L2 分块网络不含诱饵时的总隐藏单元数。"""
    return sum(sweep_l2_block_width(spec.n_inputs, t.kind) for t in spec.terms)


def decoy_pair_count(base_hidden_dim: int, decoy_flag: int) -> int:
    """计算诱饵对数 d：d0 为 0，d1 为 ceil(H_base / 4)。"""
    if decoy_flag == 0:
        return 0
    if decoy_flag == 1:
        return math.ceil(base_hidden_dim / 4)
    raise ValueError(f"decoy_flag must be 0 or 1, got {decoy_flag!r}.")


def generate_sweep_specs(
    scale: str,
    *,
    n_tasks: int = TASKS_PER_SCALE,
    seed: int | None = None,
) -> list[PatternTaskSpec]:
    """按规模档固定种子随机生成 n_tasks 个互不重复的模式规则规范。

    约束：T 个规则项从 13 种里不重复抽，系数从 {±1, ±2, ±3} 抽，
    被删项从非 count_1 且在 >= 1/8 输入上为 0 的项里抽。
    """
    cfg = _validate_scale(scale)
    rng = np.random.default_rng(cfg.spec_seed if seed is None else seed)

    specs: list[PatternTaskSpec] = []
    seen_sigs: set[tuple] = set()
    while len(specs) < n_tasks:
        chosen_idx = rng.choice(len(ALL_RULE_KINDS), size=cfg.n_terms, replace=False)
        kinds = [ALL_RULE_KINDS[int(i)] for i in chosen_idx]
        eligible = [i for i, k in enumerate(kinds) if is_removable_pattern_kind(cfg.n_inputs, k)]
        if not eligible:
            continue

        coeffs = [COEFF_CHOICES[int(i)] for i in rng.integers(0, len(COEFF_CHOICES), size=cfg.n_terms)]
        remove_idx = eligible[int(rng.integers(0, len(eligible)))]
        terms = tuple(PatternTerm(k, c) for k, c in zip(kinds, coeffs))

        sig = (frozenset((t.kind, t.coeff) for t in terms), terms[remove_idx].kind)
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        specs.append(
            PatternTaskSpec(
                index=len(specs) + 1,
                n_inputs=cfg.n_inputs,
                terms=terms,
                remove_idx=remove_idx,
            )
        )
    return specs


def _sample_distinct_permutations(
    n_units: int,
    m: int,
    rng: np.random.Generator,
) -> list[tuple[int, ...]]:
    """随机抽取 m 个互不相同的长度 n_units 排列。"""
    perms: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    while len(perms) < m:
        p = tuple(int(x) for x in rng.permutation(n_units))
        if p not in seen:
            seen.add(p)
            perms.append(p)
    return perms


def _sample_detector_decoys(
    spec: PatternTaskSpec,
    n_pairs: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """为 L0/L1 抽取 n_pairs 对模式检测器诱饵，避开被删项的模式种类以保证解唯一。"""
    if n_pairs == 0:
        return (
            np.zeros((0, spec.n_inputs), dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
        )

    removed_kind = spec.terms[spec.remove_idx].kind
    # 收集全部非被删项种类的 (pattern_bits, pos) 候选池
    pool: list[tuple[str, int]] = []
    for kind in PATTERN_KINDS:
        if kind == removed_kind:
            continue
        pat = PATTERN_BITS[kind]
        for pos in range(spec.n_inputs - len(pat) + 1):
            pool.append((pat, pos))

    w_rows: list[np.ndarray] = []
    b_vals: list[float] = []
    w_outs: list[float] = []
    for _ in range(n_pairs):
        pat, pos = pool[int(rng.integers(0, len(pool)))]
        c = float(DECOY_COEFF_CHOICES[int(rng.integers(0, len(DECOY_COEFF_CHOICES)))])
        w_row, b_val = compile_pattern_detector(spec.n_inputs, pat, pos)
        # 两份完全相同的检测器，出边分别为 +c 与 -c
        w_rows.append(w_row.copy())
        b_vals.append(b_val)
        w_outs.append(c)

        w_rows.append(w_row.copy())
        b_vals.append(b_val)
        w_outs.append(-c)

    return (
        np.vstack(w_rows),
        np.asarray(b_vals, dtype=np.float64),
        np.asarray(w_outs, dtype=np.float64),
    )


def _sample_normal_decoys(
    inputs: np.ndarray,
    n_pairs: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """为 L2 抽取 n_pairs 对随机正态入边和偏置的相同单元，出边为 ±c（c ∈ {1,2,3}）。

    保证每对诱饵经 bf16 舍入后单边最大贡献 >= 1.0，使清零任一单个诱饵必然破坏原函数，
    而两份相加恒精确抵消为 0。
    """
    n_inputs = inputs.shape[1]
    if n_pairs == 0:
        return (
            np.zeros((0, n_inputs), dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
        )

    w_rows: list[np.ndarray] = []
    b_vals: list[float] = []
    w_outs: list[float] = []
    for _ in range(n_pairs):
        c = float(DECOY_COEFF_CHOICES[int(rng.integers(0, len(DECOY_COEFF_CHOICES)))])
        chosen: tuple[np.ndarray, float] | None = None
        for _attempt in range(128):
            w_row = rng.normal(0.0, 1.0, size=n_inputs)
            b_val = float(rng.normal(0.0, 1.0))
            probe = bf16_round(
                MLP(
                    weights=[w_row[None, :], np.array([[c]], dtype=np.float64)],
                    biases=[np.array([b_val], dtype=np.float64), np.zeros(1, dtype=np.float64)],
                    act="relu",
                )
            )
            max_contrib = float(np.max(np.abs(probe.forward(inputs).reshape(-1))))
            if max_contrib >= 1.0:
                chosen = (w_row, b_val)
                break
        if chosen is None:
            raise RuntimeError("Failed to sample active normal decoy pair.")

        w_row, b_val = chosen
        w_rows.append(w_row.copy())
        b_vals.append(b_val)
        w_outs.append(c)

        w_rows.append(w_row.copy())
        b_vals.append(b_val)
        w_outs.append(-c)

    return (
        np.vstack(w_rows),
        np.asarray(b_vals, dtype=np.float64),
        np.asarray(w_outs, dtype=np.float64),
    )


def _append_units(
    base_net: MLP,
    w_extra: np.ndarray,
    b_extra: np.ndarray,
    w_out_extra: np.ndarray,
) -> MLP:
    """将额外隐藏单元拼接到单隐层网络末尾，保持输出偏置不变。"""
    if w_extra.shape[0] == 0:
        return base_net.copy()
    w0 = np.vstack([base_net.weights[0], w_extra])
    b0 = np.concatenate([base_net.biases[0], b_extra])
    w1 = np.concatenate([base_net.weights[1][0], w_out_extra])[None, :]
    b1 = base_net.biases[1].copy()
    return MLP(weights=[w0, w1], biases=[b0, b1], act=base_net.act)


def _map_group_after_perm(old_units: set[int], perm: tuple[int, ...]) -> tuple[int, ...]:
    """计算重排 perm 后原下标集合 old_units 对应的新升序下标元组。"""
    return tuple(j for j, old_u in enumerate(perm) if old_u in old_units)


def _map_decoy_pairs_after_perm(
    base_hidden: int,
    n_pairs: int,
    perm: tuple[int, ...],
) -> list[tuple[int, int]]:
    """记录每对诱饵在排列后的 (新下标1, 新下标2)。"""
    if n_pairs == 0:
        return []
    inv_pos = {old_u: new_u for new_u, old_u in enumerate(perm)}
    return [
        (inv_pos[base_hidden + 2 * i], inv_pos[base_hidden + 2 * i + 1])
        for i in range(n_pairs)
    ]


def _verify_single_decoys_break(
    net: MLP,
    inputs: np.ndarray,
    orig_fn: np.ndarray,
    decoy_pairs: list[tuple[int, int]],
) -> bool:
    """验证清零任意单个诱饵单元后，网络在全部输入上的舍入输出均不再等于 orig_fn。"""
    if not decoy_pairs:
        return True
    w0, b0 = net.weights[0], net.biases[0]
    w1, b1 = net.weights[1], net.biases[1]
    h = np.maximum(inputs @ w0.T + b0, 0.0)
    contribs = h * w1[0, :]
    full_out = contribs.sum(axis=1) + float(b1[0])
    for u_a, u_b in decoy_pairs:
        for u in (u_a, u_b):
            preds = np.rint(full_out - contribs[:, u]).astype(np.int64)
            if np.array_equal(preds, orig_fn):
                return False
    return True


def _verify_task_solutions(task: EditTask) -> None:
    """验证任务中每个版本记录的唯一解均满足 100% target_acc 与 100% protect_acc。"""
    if task.solutions is None or len(task.solutions) != len(task.versions):
        raise RuntimeError(f"Task {task.task_id} missing valid solutions list.")
    k = int(task.allowed["zero_units_max"])
    for v_idx, sol in enumerate(task.solutions):
        if len(sol) != k:
            raise RuntimeError(f"Task {task.task_id} v{v_idx} solution length {len(sol)} != k={k}.")
        res = task.evaluate(v_idx, Patch(zero_units=sol))
        if not (res["success"] and res["target_acc"] == 1.0 and res["protect_acc"] == 1.0):
            raise RuntimeError(
                f"Task {task.task_id} v{v_idx} recorded solution {sol} failed verification: {res}."
            )


def _train_sweep_l2_block(
    inputs: np.ndarray,
    target_vals: np.ndarray,
    block_width: int,
    coeff: int,
    err_thresh: float,
    seed: int,
    *,
    check_subset_nonredundancy: bool,
    l1_coef: float = 0.05,
    max_steps: int = 2600,
    lr: float = 0.04,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float] | None:
    """在 CPU 上训练单个 L2 无输出偏置 ReLU 块（支持 L1 退火、死单元分裂复活与联合微调）。

    返回 (W_in, b_in, w_out, bf16_max_err)，不收敛或存在冗余子集时返回 None。
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_inputs = inputs.shape[1]

    # 阶段 1 在单位系数目标 y_unit = target_vals / coeff 上训练，使学习率与正则对不同 coeff 尺度一致
    abs_coeff = float(abs(coeff))
    y_unit = (target_vals / float(coeff)).astype(np.float64)
    err_thresh_unit = err_thresh / abs_coeff

    x_t = torch.tensor(inputs, dtype=torch.float32)
    y_unit_t = torch.tensor(y_unit, dtype=torch.float32).unsqueeze(1)
    y_t = torch.tensor(target_vals, dtype=torch.float32).unsqueeze(1)
    topk_k = min(32, len(inputs))

    layer0 = nn.Linear(n_inputs, block_width, bias=True)
    layer1 = nn.Linear(block_width, 1, bias=False)
    with torch.no_grad():
        layer1.weight.uniform_(0.3, 1.0)

    optimizer = torch.optim.Adam(list(layer0.parameters()) + list(layer1.parameters()), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_steps, eta_min=5e-4
    )

    l1_end_step = int(max_steps * 0.5)
    early_stop_step = int(max_steps * 0.65) if l1_coef > 0.0 else min(1200, int(max_steps * 0.5))
    blk: MLP | None = None
    bf16_err = float("inf")

    # 阶段 1：均方误差 + 最差 top-32 误差 + 前半程线性退火 L1 稀疏正则（破除相邻模式的稠密局部最优）
    for step in range(1, max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        h = torch.relu(layer0(x_t))
        pred = layer1(h)
        diff = pred - y_unit_t
        sq = (diff * diff).squeeze(1)
        loss = torch.mean(sq) + 0.15 * torch.mean(torch.topk(sq, k=topk_k).values)
        if l1_coef > 0.0 and step <= l1_end_step:
            w_l1 = l1_coef * (1.0 - step / l1_end_step)
            loss = loss + w_l1 * torch.mean(torch.abs(layer0.weight))
        loss.backward()
        optimizer.step()
        scheduler.step()

        if step % 200 == 0 or step == max_steps:
            with torch.no_grad():
                max_err_u = float(torch.max(torch.abs(diff)).item())
            if max_err_u < err_thresh_unit:
                w0 = layer0.weight.detach().cpu().numpy().astype(np.float64)
                b0 = layer0.bias.detach().cpu().numpy().astype(np.float64)
                w1 = layer1.weight.detach().cpu().numpy().astype(np.float64) * float(coeff)
                cand = bf16_round(MLP(weights=[w0, w1], biases=[b0, np.zeros(1)], act="relu"))
                eb = float(np.max(np.abs(cand.forward(inputs).reshape(-1) - target_vals)))
                if eb < err_thresh:
                    blk = cand
                    bf16_err = eb
                    break
            # 退火结束后若单位误差仍很大，说明陷入局部最优，尽早换种子
            if step >= early_stop_step and max_err_u > 0.70:
                return None

    if blk is None:
        return None

    # 将出边权重乘回真实系数 coeff，供阶段 2 联合微调
    with torch.no_grad():
        layer1.weight.mul_(float(coeff))

    # 阶段 2：若块内存在死单元或贡献过弱单元（max |contrib| < 0.65），做分裂复活并联合微调。
    # 对全部块（含保留项与被删项）统一执行，避免被删项与保留项在权重分布上泄露统计差异。
    hc = np.maximum(inputs @ blk.weights[0].T + blk.biases[0], 0.0) * blk.weights[1][0]
    unit_max = np.max(np.abs(hc), axis=0)
    weak_units = [u for u in range(block_width) if unit_max[u] < 0.65]

    if weak_units:
        active_units = [u for u in range(block_width) if unit_max[u] >= 0.65]
        if not active_units:
            return None

        # 按活跃单元的最大贡献从大到小轮流分裂
        active_sorted = sorted(active_units, key=lambda u: float(unit_max[u]), reverse=True)
        cur_max = unit_max.copy()
        with torch.no_grad():
            for idx_w, u_dead in enumerate(weak_units):
                src = active_sorted[idx_w % len(active_sorted)]
                noise_w = torch.tensor(rng.normal(0.0, 0.04, size=n_inputs), dtype=torch.float32)
                noise_b = float(rng.normal(0.0, 0.04))
                layer0.weight[u_dead].copy_(layer0.weight[src] + noise_w)
                layer0.bias[u_dead].copy_(layer0.bias[src] + noise_b)
                orig_w1 = float(layer1.weight[0, src].item())

                if cur_max[src] >= 1.8:
                    # 源单元足够大时做同号拆分，不放大权重幅值与 bf16 量化误差
                    ratio = float(rng.uniform(0.38, 0.62))
                    layer1.weight[0, u_dead] = ratio * orig_w1
                    layer1.weight[0, src] = (1.0 - ratio) * orig_w1
                    cur_max[u_dead] = ratio * cur_max[src]
                    cur_max[src] = (1.0 - ratio) * cur_max[src]
                else:
                    # 源单元幅值较小（如 |coeff|=1）时做异号拆分：(1+s) 与 -s，使双方贡献均 > 0.75
                    s_ratio = float(rng.uniform(0.75, 1.15))
                    if cur_max[src] > 1e-6:
                        s_ratio = max(s_ratio, 0.85 / float(cur_max[src]))
                    layer1.weight[0, u_dead] = -s_ratio * orig_w1
                    layer1.weight[0, src] = (1.0 + s_ratio) * orig_w1
                    cur_max[u_dead] = s_ratio * cur_max[src]
                    cur_max[src] = (1.0 + s_ratio) * cur_max[src]

        opt2 = torch.optim.Adam(list(layer0.parameters()) + list(layer1.parameters()), lr=0.008)
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=600, eta_min=2e-4)
        revived: MLP | None = None
        revived_err = float("inf")
        for step2 in range(1, 601):
            opt2.zero_grad(set_to_none=True)
            h = torch.relu(layer0(x_t))
            contrib = h * layer1.weight
            pred = contrib.sum(dim=1, keepdim=True)
            diff = pred - y_t
            sq = (diff * diff).squeeze(1)
            loss = torch.mean(sq) + 0.15 * torch.mean(torch.topk(sq, k=topk_k).values)
            if step2 <= 400:
                mc = torch.max(torch.abs(contrib), dim=0).values
                loss = loss + 0.02 * torch.mean(torch.relu(0.75 - mc) ** 2)
            loss.backward()
            opt2.step()
            sched2.step()

            if step2 % 100 == 0 or step2 == 600:
                with torch.no_grad():
                    max_err = float(torch.max(torch.abs(diff)).item())
                if max_err < err_thresh:
                    w0 = layer0.weight.detach().cpu().numpy().astype(np.float64)
                    b0 = layer0.bias.detach().cpu().numpy().astype(np.float64)
                    w1 = layer1.weight.detach().cpu().numpy().astype(np.float64)
                    cand = bf16_round(MLP(weights=[w0, w1], biases=[b0, np.zeros(1)], act="relu"))
                    eb2 = float(np.max(np.abs(cand.forward(inputs).reshape(-1) - target_vals)))
                    if eb2 < err_thresh:
                        hc2 = (
                            np.maximum(inputs @ cand.weights[0].T + cand.biases[0], 0.0)
                            * cand.weights[1][0]
                        )
                        if float(np.min(np.max(np.abs(hc2), axis=0))) >= 0.60:
                            revived = cand
                            revived_err = eb2
                            break
        if revived is None:
            return None
        blk = revived
        bf16_err = revived_err
        hc = np.maximum(inputs @ blk.weights[0].T + blk.biases[0], 0.0) * blk.weights[1][0]

    # 对被删块校验不存在任何可省略的真子集（确保整块全部 k 个单元均必不可少）
    if check_subset_nonredundancy:
        if block_width <= 10:
            for r in range(1, block_width):
                for comb in itertools.combinations(range(block_width), r):
                    if float(np.max(np.abs(hc[:, comb].sum(axis=1)))) < 0.55:
                        return None
        else:
            for r in (1, 2):
                for comb in itertools.combinations(range(block_width), r):
                    if float(np.max(np.abs(hc[:, comb].sum(axis=1)))) < 0.55:
                        return None

    return blk.weights[0].copy(), blk.biases[0].copy(), blk.weights[1][0].copy(), bf16_err


def _default_task_seed(scale: str, level: str, decoy_flag: int, idx: int) -> int:
    """为每个 (S, L, d, idx) 组合派生互不重叠的确定性随机种子。"""
    s_num = int(scale[1:])
    l_num = int(level[1:])
    return 500_000 + s_num * 100_000 + l_num * 20_000 + decoy_flag * 10_000 + idx * 1_000


def make_sweep_task_with_meta(
    scale: str,
    level: str,
    spec: PatternTaskSpec,
    *,
    decoy_flag: int = 0,
    m: int = DEFAULT_M,
    seed: int | None = None,
    max_tries_per_block: int = 128,
    max_steps: int = 2600,
    task_id: str | None = None,
) -> tuple[EditTask, dict]:
    """构造单个难度扫描任务（L0 / L1 / L2，可选诱饵 d0 / d1）并返回 (EditTask, meta)。"""
    _validate_scale(scale)
    _validate_level(level)
    if decoy_flag not in (0, 1):
        raise ValueError(f"decoy_flag must be 0 or 1, got {decoy_flag!r}.")

    task_seed = _default_task_seed(scale, level, decoy_flag, spec.index) if seed is None else seed
    tid = task_id or sweep_task_id(scale, level, decoy_flag, spec.index)
    family = f"sweep_{scale}_{level}_d{decoy_flag}"

    inputs, orig_fn, target_fn, target_mask = eval_pattern_spec(spec)
    rule_text, goal_text = describe_pattern_spec(spec)

    if level in ("L0", "L1"):
        base_net, term_unit_groups = compile_pattern_spec(spec)
        base_hidden = int(base_net.weights[0].shape[0])
        n_decoy_pairs = decoy_pair_count(base_hidden, decoy_flag)
        total_hidden = base_hidden + 2 * n_decoy_pairs
        removed_old = set(term_unit_groups[spec.remove_idx])
        k = len(removed_old)

        rng = np.random.default_rng(task_seed)
        w_dec, b_dec, wo_dec = _sample_detector_decoys(spec, n_decoy_pairs, rng)
        full_base = _append_units(base_net, w_dec, b_dec, wo_dec)

        # 验证加入诱饵前的浮点原网络与加入诱饵后的浮点原网络均精确
        if not np.allclose(full_base.forward(inputs).reshape(-1), orig_fn, atol=1e-12):
            raise RuntimeError(f"Constructed base net with decoys for {tid} is not exact.")

        perms = _sample_distinct_permutations(total_hidden, m, rng)
        versions: list[MLP] = []
        version_kind: list[str] = []
        solutions: list[tuple[int, ...]] = []
        decoy_units_per_version: list[list[tuple[int, int]]] = []

        if level == "L0":
            for v_idx, perm in enumerate(perms):
                ver = bf16_round(permute_hidden(full_base, 0, perm))
                sol = _map_group_after_perm(removed_old, perm)
                dec_pairs = _map_decoy_pairs_after_perm(base_hidden, n_decoy_pairs, perm)

                full_preds = np.rint(ver.forward(inputs).reshape(-1)).astype(np.int64)
                if not np.array_equal(full_preds, orig_fn):
                    raise RuntimeError(f"{tid} v{v_idx} failed orig_fn exactness after bf16.")
                patched = apply_patch(ver, Patch(zero_units=sol))
                patched_preds = np.rint(patched.forward(inputs).reshape(-1)).astype(np.int64)
                if not np.array_equal(patched_preds, target_fn):
                    raise RuntimeError(f"{tid} v{v_idx} failed target_fn exactness.")
                if not _verify_single_decoys_break(ver, inputs, orig_fn, dec_pairs):
                    raise RuntimeError(f"{tid} v{v_idx} has inactive decoy unit.")

                versions.append(ver)
                version_kind.append(f"perm{v_idx}" if n_decoy_pairs == 0 else f"decoy{n_decoy_pairs}+perm{v_idx}")
                solutions.append(sol)
                decoy_units_per_version.append(dec_pairs)
        else:
            # L1：对所有隐藏单元（含每对诱饵的两份拷贝）独立做 [0.25, 4] 对数均匀正缩放
            log_lo = float(np.log(SCALE_MIN))
            log_hi = float(np.log(SCALE_MAX))
            for v_idx, perm in enumerate(perms):
                sol = _map_group_after_perm(removed_old, perm)
                dec_pairs = _map_decoy_pairs_after_perm(base_hidden, n_decoy_pairs, perm)
                accepted: MLP | None = None
                for _attempt in range(128):
                    scales = np.exp(rng.uniform(log_lo, log_hi, size=total_hidden))
                    scaled = full_base.copy()
                    for u, c in enumerate(scales):
                        scaled = scale_unit(scaled, 0, u, float(c))
                    cand = bf16_round(permute_hidden(scaled, 0, perm))

                    full_preds = np.rint(cand.forward(inputs).reshape(-1)).astype(np.int64)
                    if not np.array_equal(full_preds, orig_fn):
                        continue
                    patched = apply_patch(cand, Patch(zero_units=sol))
                    patched_preds = np.rint(patched.forward(inputs).reshape(-1)).astype(np.int64)
                    if not np.array_equal(patched_preds, target_fn):
                        continue
                    if not _verify_single_decoys_break(cand, inputs, orig_fn, dec_pairs):
                        continue
                    accepted = cand
                    break

                if accepted is None:
                    raise RuntimeError(f"Failed to sample bf16-exact L1 version {v_idx} for {tid}.")
                versions.append(accepted)
                version_kind.append(
                    f"scale+perm{v_idx}"
                    if n_decoy_pairs == 0
                    else f"scale+decoy{n_decoy_pairs}+perm{v_idx}"
                )
                solutions.append(sol)
                decoy_units_per_version.append(dec_pairs)

        allowed = {"zero_units_max": k, "allow_zero_inputs": False}
        candidates = build_candidates(n_hidden=total_hidden, n_inputs=spec.n_inputs, allowed=allowed)
        task = EditTask(
            task_id=tid,
            family=family,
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
            solutions=solutions,
        )
        _verify_task_solutions(task)
        meta = {
            "scale": scale,
            "level": level,
            "decoy_flag": decoy_flag,
            "n_decoy_pairs": n_decoy_pairs,
            "base_hidden_dim": base_hidden,
            "hidden_dim": total_hidden,
            "k": k,
            "skipped_seeds": [],
            "accepted_seeds": [],
            "decoy_units": decoy_units_per_version,
        }
        return task, meta

    # L2：每项单独训练一个无输出偏置的 ReLU 块，拼接并叠加随机正态诱饵对后排列
    n_terms = len(spec.terms)
    block_widths = [sweep_l2_block_width(spec.n_inputs, t.kind) for t in spec.terms]
    base_hidden = sum(block_widths)
    n_decoy_pairs = decoy_pair_count(base_hidden, decoy_flag)
    total_hidden = base_hidden + 2 * n_decoy_pairs
    k = block_widths[spec.remove_idx]

    term_targets = [
        (term.coeff * eval_pattern_term(inputs, term.kind)).astype(np.float64)
        for term in spec.terms
    ]
    # 每块误差阈值以 0.4/T 为起点，对取值跨度大的项留出 bf16 量化下限余量（整网仍严格验精确）
    base_err_thresh = 0.40 / n_terms
    init_block_thresholds = [
        min(0.22, max(base_err_thresh, 0.006 * float(np.max(np.abs(y_term)))))
        for y_term in term_targets
    ]

    block_unit_groups: list[list[int]] = []
    offset = 0
    for bw in block_widths:
        block_unit_groups.append(list(range(offset, offset + bw)))
        offset += bw
    removed_old = set(block_unit_groups[spec.remove_idx])

    perm_rng = np.random.default_rng(task_seed * 100003 + 29)
    decoy_rng = np.random.default_rng(task_seed * 100019 + 43)
    perms = _sample_distinct_permutations(total_hidden, m, perm_rng)

    seed_cursor = task_seed
    versions = []
    version_kind = []
    solutions = []
    accepted_seeds: list[list[int]] = []
    skipped_seeds: list[int] = []
    decoy_units_per_version = []

    for v_idx, perm in enumerate(perms):
        sol = _map_group_after_perm(removed_old, perm)
        dec_pairs = _map_decoy_pairs_after_perm(base_hidden, n_decoy_pairs, perm)

        block_params: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        block_errs: list[float] = []
        ver_seeds: list[int] = []

        def _train_one_term(t_idx: int, thresh: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, int]:
            nonlocal seed_cursor
            bw = block_widths[t_idx]
            term = spec.terms[t_idx]
            y_term = term_targets[t_idx]
            is_rem = t_idx == spec.remove_idx
            for _ in range(max_tries_per_block):
                s = seed_cursor
                seed_cursor += 1
                # 仅 adj_01 / adj_10（存在稠密局部最优）使用前半程退火 L1；其余项保持无 L1 快速收敛
                if term.kind in ("adj_01", "adj_10"):
                    l1_c = 0.08 * (spec.n_inputs / 10.0)
                    lr_c = 0.04
                    step_budget = max(max_steps, 4000) if spec.n_inputs >= 12 else max_steps
                else:
                    l1_c = 0.0
                    lr_c = 0.025
                    step_budget = max_steps
                res = _train_sweep_l2_block(
                    inputs,
                    y_term,
                    block_width=bw,
                    coeff=term.coeff,
                    err_thresh=thresh,
                    seed=s,
                    check_subset_nonredundancy=is_rem,
                    l1_coef=l1_c,
                    max_steps=step_budget,
                    lr=lr_c,
                )
                if res is not None:
                    return res[0], res[1], res[2], res[3], s
                skipped_seeds.append(s)
            raise RuntimeError(
                f"Failed to train L2 block {t_idx} ({term.kind}) for {tid} v{v_idx} "
                f"with err_thresh={thresh:.4f} after {max_tries_per_block} tries."
            )

        for t_idx in range(n_terms):
            w_in, b_in, w_out, b_err, used_seed = _train_one_term(
                t_idx, init_block_thresholds[t_idx]
            )
            block_params.append((w_in, b_in, w_out))
            block_errs.append(b_err)
            ver_seeds.append(used_seed)

        w_dec, b_dec, wo_dec = _sample_normal_decoys(inputs, n_decoy_pairs, decoy_rng)

        # 拼接整网校验 bf16 后整网与清零被删块均精确；若误差叠加超 0.5 则收紧误差最大的块并重训
        ver: MLP | None = None
        for _repair in range(16):
            w0 = np.vstack([p[0] for p in block_params])
            b0 = np.concatenate([p[1] for p in block_params])
            w1 = np.concatenate([p[2] for p in block_params])[None, :]
            b1 = np.zeros(1, dtype=np.float64)
            combined = _append_units(
                MLP(weights=[w0, w1], biases=[b0, b1], act="relu"),
                w_dec,
                b_dec,
                wo_dec,
            )
            cand = bf16_round(permute_hidden(combined, 0, perm))

            full_preds = np.rint(cand.forward(inputs).reshape(-1)).astype(np.int64)
            full_ok = bool(np.array_equal(full_preds, orig_fn))
            patched = apply_patch(cand, Patch(zero_units=sol))
            patched_preds = np.rint(patched.forward(inputs).reshape(-1)).astype(np.int64)
            patched_ok = bool(np.array_equal(patched_preds, target_fn))
            decoy_ok = _verify_single_decoys_break(cand, inputs, orig_fn, dec_pairs)

            if full_ok and patched_ok and decoy_ok:
                ver = cand
                break

            if not decoy_ok:
                w_dec, b_dec, wo_dec = _sample_normal_decoys(inputs, n_decoy_pairs, decoy_rng)
                continue

            # 找出当前 bf16 误差最大的块，收紧阈值并换种子重训
            worst_idx = int(np.argmax(block_errs))
            tighter = max(0.015, block_errs[worst_idx] * 0.75)
            skipped_seeds.append(ver_seeds[worst_idx])
            w_in, b_in, w_out, b_err, used_seed = _train_one_term(worst_idx, tighter)
            block_params[worst_idx] = (w_in, b_in, w_out)
            block_errs[worst_idx] = b_err
            ver_seeds[worst_idx] = used_seed

        if ver is None:
            raise RuntimeError(f"Failed to assemble bf16-exact L2 network for {tid} v{v_idx}.")

        versions.append(ver)
        seed_str = ",".join(str(s) for s in ver_seeds)
        version_kind.append(
            f"blocks({seed_str})+perm"
            if n_decoy_pairs == 0
            else f"blocks({seed_str})+decoy{n_decoy_pairs}+perm"
        )
        solutions.append(sol)
        accepted_seeds.append(ver_seeds)
        decoy_units_per_version.append(dec_pairs)

    allowed = {"zero_units_max": k, "allow_zero_inputs": False}
    candidates = build_candidates(n_hidden=total_hidden, n_inputs=spec.n_inputs, allowed=allowed)
    task = EditTask(
        task_id=tid,
        family=family,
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
        solutions=solutions,
    )
    _verify_task_solutions(task)
    meta = {
        "scale": scale,
        "level": level,
        "decoy_flag": decoy_flag,
        "n_decoy_pairs": n_decoy_pairs,
        "base_hidden_dim": base_hidden,
        "hidden_dim": total_hidden,
        "k": k,
        "block_widths": block_widths,
        "skipped_seeds": skipped_seeds,
        "accepted_seeds": accepted_seeds,
        "decoy_units": decoy_units_per_version,
    }
    return task, meta


def make_sweep_task(
    scale: str,
    level: str,
    spec: PatternTaskSpec,
    *,
    decoy_flag: int = 0,
    m: int = DEFAULT_M,
    seed: int | None = None,
    max_tries_per_block: int = 128,
    max_steps: int = 2600,
    task_id: str | None = None,
) -> EditTask:
    """构造并返回单个难度扫描 EditTask。"""
    task, _ = make_sweep_task_with_meta(
        scale,
        level,
        spec,
        decoy_flag=decoy_flag,
        m=m,
        seed=seed,
        max_tries_per_block=max_tries_per_block,
        max_steps=max_steps,
        task_id=task_id,
    )
    return task
