"""L2.5 任务族（联合训练、只按要删的项分组）：对应 DESIGN.md 第 5.3 节。"""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import replace

import numpy as np
import torch
from torch import nn

from wspb.families.patterns import (
    PatternTaskSpec,
    describe_pattern_spec,
    eval_pattern_spec,
    pattern_term_width,
)
from wspb.families.sweep import (
    SWEEP_SCALES,
    _map_group_after_perm,
    _sample_distinct_permutations,
    _verify_task_solutions,
    sweep_l2_block_width,
)
from wspb.nets import MLP, bf16_round, permute_hidden
from wspb.patches import Patch, apply_patch
from wspb.tasks import EditTask, build_candidates

ROUTED_LEVEL: str = "L25"
ROUTED_SCALES: tuple[str, ...] = ("S2", "S3", "S4")
WIDTH_FACTORS: tuple[float, ...] = (1.5, 1.75, 2.0)
DEFAULT_ROUTED_M: int = 4
DEFAULT_MAX_TRIES_PER_VERSION: int = 64
DEFAULT_CHECK_EVERY: int = 200
DEFAULT_LR: float = 0.01
DEFAULT_ETA_MIN: float = 5e-4
DEFAULT_WARMUP_STEPS: int = 300
DEFAULT_REVIVAL_EVERY: int = 500
DEFAULT_REVIVAL_FRAC: float = 0.7
DEAD_UNIT_THRESHOLD: float = 0.05
REVIVAL_BIAS_LOW: float = 0.1
REVIVAL_BIAS_HIGH: float = 0.5
G_FLOOR_WEIGHT: float = 0.02
G_FLOOR_TARGET: float = 0.75
MAX_ABS_ERR_LIMIT: float = 0.45
MIN_G_UNIT_CONTRIB: float = 0.6

# 各规模档单个种子的训练步数上限（S2=6000，S3=10000）
DEFAULT_MAX_STEPS_BY_SCALE: dict[str, int] = {
    "S1": 4000,
    "S2": 6000,
    "S3": 10000,
    "S4": 14000,
    "S5": 16000,
}

# 穷举 <= k 唯一性检查的默认规模集合（DESIGN.md 5.3 节：S2 及更小规模做 full，其余做 swap2）
FULL_UNIQUENESS_SCALES: frozenset[str] = frozenset({"S1", "S2"})


def _validate_scale(scale: str) -> None:
    if scale not in SWEEP_SCALES:
        raise ValueError(f"Unknown scale {scale!r}, expected one of {tuple(SWEEP_SCALES.keys())}.")


def routed_task_id(scale: str, idx: int) -> str:
    """生成 L2.5 任务名：sweep_<S>_L25_d0_<idx:02d>。"""
    _validate_scale(scale)
    if idx < 1:
        raise ValueError(f"idx must be >= 1, got {idx!r}.")
    return f"sweep_{scale}_{ROUTED_LEVEL}_d0_{idx:02d}"


def with_removed_coef_magnitude(spec: PatternTaskSpec, magnitude: int) -> PatternTaskSpec:
    """保留被删项的符号，只替换其系数绝对值。"""
    if magnitude <= 0:
        raise ValueError(f"Coefficient magnitude must be positive, got {magnitude!r}.")
    idx = spec.remove_idx
    removed = spec.terms[idx]
    coeff = magnitude if removed.coeff > 0 else -magnitude
    terms = spec.terms[:idx] + (replace(removed, coeff=coeff),) + spec.terms[idx + 1 :]
    return replace(spec, terms=terms)


def routed_keep_width(spec: PatternTaskSpec, width_factor: float = 1.5) -> int:
    """计算保留组 K 的宽度：ceil(width_factor * sum(保留项的构造单元数))。"""
    if width_factor <= 0.0:
        raise ValueError(f"width_factor must be > 0, got {width_factor!r}.")
    kept_constructed = sum(
        pattern_term_width(spec.n_inputs, term.kind)
        for i, term in enumerate(spec.terms)
        if i != spec.remove_idx
    )
    return math.ceil(width_factor * kept_constructed)


def routed_delete_width(spec: PatternTaskSpec) -> int:
    """计算删除组 G 的宽度 k：与同规格 L2 中被删项块宽一致。"""
    return sweep_l2_block_width(spec.n_inputs, spec.terms[spec.remove_idx].kind)


def _default_routed_seed(scale: str, idx: int) -> int:
    """派生与 L0–L2 (_default_task_seed ~ 5e5..1.1e6) 互不重叠的 L2.5 确定性随机种子起点。"""
    _validate_scale(scale)
    s_num = int(scale[1:])
    return 9_000_000 + s_num * 100_000 + idx * 10_000


def _unit_contribs(net: MLP, inputs: np.ndarray) -> np.ndarray:
    """计算单隐层 ReLU 网络每个隐藏单元在全部输入上的出边加权贡献 (N, H)。"""
    w0, b0 = net.weights[0], net.biases[0]
    w1 = net.weights[1]
    h0 = np.maximum(inputs @ w0.T + b0, 0.0)
    return h0 * w1[0, :]


def _select_prescreen_indices(
    full_out: np.ndarray,
    expected_int: np.ndarray,
    n_rows: int,
    max_points: int = 16,
) -> np.ndarray:
    """选取少量具有区分度的输入点下标用于快速预筛（优先覆盖目标区与保护区）。"""
    m_pts = min(max_points, n_rows)
    if m_pts == n_rows:
        return np.arange(n_rows, dtype=np.intp)

    diff = np.abs(full_out - expected_int.astype(np.float64))
    tgt_idx = np.flatnonzero(diff > 0.5)
    prot_idx = np.flatnonzero(diff <= 0.5)

    chosen: list[int] = []
    # 第 0 个点选目标区中差值最大者，最大化单点预筛过滤率
    if tgt_idx.size > 0:
        order_t = tgt_idx[np.argsort(-diff[tgt_idx], kind="mergesort")]
        n_tgt = min(order_t.size, max(1, m_pts // 2))
        pick_t = np.linspace(0, order_t.size - 1, n_tgt, dtype=np.intp)
        chosen.extend(int(order_t[i]) for i in pick_t)

    rem = m_pts - len(chosen)
    if rem > 0 and prot_idx.size > 0:
        n_prot = min(prot_idx.size, rem)
        pick_p = np.linspace(0, prot_idx.size - 1, n_prot, dtype=np.intp)
        chosen.extend(int(prot_idx[i]) for i in pick_p)

    # 若仍不足则按均匀步长补足
    if len(chosen) < m_pts:
        chosen_set = set(chosen)
        for idx in np.linspace(0, n_rows - 1, m_pts * 2, dtype=np.intp):
            i = int(idx)
            if i not in chosen_set:
                chosen.append(i)
                chosen_set.add(i)
                if len(chosen) == m_pts:
                    break

    return np.asarray(chosen, dtype=np.intp)


def _exact_patch_matches(
    contribs: np.ndarray,
    b1: float,
    expected_int: np.ndarray,
    zero_units: tuple[int, ...],
) -> bool:
    """精确验证清零 zero_units 后在全部输入上四舍五入输出是否等于 expected_int（与 apply_patch 一致）。"""
    n_hidden = contribs.shape[1]
    keep_mask = np.ones(n_hidden, dtype=np.float64)
    if zero_units:
        keep_mask[list(zero_units)] = 0.0
    outs = contribs @ keep_mask + b1
    preds = np.rint(outs).astype(np.int64)
    return bool(np.array_equal(preds, expected_int))


def check_condition_1(
    net: MLP,
    inputs: np.ndarray,
    orig_fn: np.ndarray,
    target_fn: np.ndarray,
    g_indices: tuple[int, ...],
    *,
    max_err_limit: float = MAX_ABS_ERR_LIMIT,
) -> bool:
    """条件 1：round(f) == orig_fn 且 round(f_K) == target_fn，两者最大绝对误差均 < 0.45。"""
    contribs = _unit_contribs(net, inputs)
    b1 = float(net.biases[1][0])
    f_full = contribs.sum(axis=1) + b1

    keep_mask = np.ones(contribs.shape[1], dtype=np.float64)
    keep_mask[list(g_indices)] = 0.0
    f_keep = contribs @ keep_mask + b1

    err_full = float(np.max(np.abs(f_full - orig_fn)))
    if err_full >= max_err_limit:
        return False
    err_keep = float(np.max(np.abs(f_keep - target_fn)))
    if err_keep >= max_err_limit:
        return False

    pred_full = np.rint(f_full).astype(np.int64)
    if not np.array_equal(pred_full, orig_fn):
        return False
    pred_keep = np.rint(f_keep).astype(np.int64)
    return bool(np.array_equal(pred_keep, target_fn))


def check_condition_4(
    contribs: np.ndarray,
    g_indices: tuple[int, ...],
    *,
    min_contrib: float = MIN_G_UNIT_CONTRIB,
) -> bool:
    """条件 4：G 中每个单元在全部输入上的最大绝对贡献 max_x |w_u * h_u(x)| >= 0.6。"""
    if not g_indices:
        return True
    g_max = np.max(np.abs(contribs[:, list(g_indices)]), axis=0)
    return bool(float(np.min(g_max)) >= min_contrib)


def check_condition_2(
    contribs: np.ndarray,
    b1: float,
    expected_int: np.ndarray,
    g_indices: tuple[int, ...],
) -> bool:
    """条件 2：G 的任何真子集清零都不能在全部输入上得到 target_fn（k <= 14 穷举全部真子集）。"""
    k = len(g_indices)
    full_out = contribs.sum(axis=1) + b1
    if k == 0:
        return True
    if k == 1:
        return not _exact_patch_matches(contribs, b1, expected_int, ())

    n_rows = contribs.shape[0]
    g_list = list(g_indices)
    contribs_g = contribs[:, g_list]  # (N, k)
    sub_idx = _select_prescreen_indices(full_out, expected_int, n_rows)
    full_sub = full_out[sub_idx][:, None]
    exp_sub = expected_int[sub_idx].astype(np.float64)[:, None]
    cg_sub = contribs_g[sub_idx, :]  # (M, k)

    chunk_size = max(1, min(4096, (4 * 1024 * 1024) // max(n_rows, 1)))

    if k <= 14:
        # 整数掩码 0 .. (2^k - 2) 对应 G 的全部真子集（含空集，排除 G 自身）
        total_proper = (1 << k) - 1
        bit_shifts = np.arange(k, dtype=np.int64)
        for start in range(0, total_proper, chunk_size):
            end = min(total_proper, start + chunk_size)
            masks_int = np.arange(start, end, dtype=np.int64)
            zero_mask = ((masks_int[:, None] >> bit_shifts[None, :]) & 1).astype(np.float64).T
            outs_sub = full_sub - cg_sub @ zero_mask
            maybe = np.max(np.abs(outs_sub - exp_sub), axis=0) <= 0.51
            if np.any(maybe):
                for col in np.flatnonzero(maybe):
                    mask_val = int(masks_int[int(col)])
                    subset = tuple(g_list[bit] for bit in range(k) if (mask_val >> bit) & 1)
                    if _exact_patch_matches(contribs, b1, expected_int, subset):
                        return False
        return True

    # k > 14 的回退：检查空集与大小 1, 2, k-2, k-1 的真子集
    if _exact_patch_matches(contribs, b1, expected_int, ()):
        return False
    check_sizes = sorted({r for r in (1, 2, k - 2, k - 1) if 1 <= r < k})
    for r in check_sizes:
        for comb in itertools.combinations(g_list, r):
            if _exact_patch_matches(contribs, b1, expected_int, comb):
                return False
    return True


def check_condition_3_swap2(
    contribs: np.ndarray,
    b1: float,
    expected_int: np.ndarray,
    g_indices: tuple[int, ...],
) -> bool:
    """条件 3（swap2）：把 G 里 1 个或 2 个单元换成 K 里的单元，所有换出来的补丁均失败。"""
    n_rows, n_hidden = contribs.shape
    g_set = set(g_indices)
    g_list = sorted(g_set)
    k_list = [u for u in range(n_hidden) if u not in g_set]
    k = len(g_list)
    n_k = len(k_list)
    if k == 0 or n_k == 0:
        return True

    keep_mask_g = np.ones(n_hidden, dtype=np.float64)
    keep_mask_g[g_list] = 0.0
    f_keep = contribs @ keep_mask_g + b1
    full_out = contribs.sum(axis=1) + b1

    sub_idx = _select_prescreen_indices(full_out, expected_int, n_rows)
    m_pts = len(sub_idx)
    base_err_sub = (f_keep[sub_idx] - expected_int[sub_idx].astype(np.float64)).astype(np.float64)
    cg_sub = contribs[np.ix_(sub_idx, g_list)]  # (M, k)
    ck_sub = contribs[np.ix_(sub_idx, k_list)]  # (M, K)

    # 1. swap1：保留 1 个 g，清零 1 个 u in K
    for gi, g_u in enumerate(g_list):
        need = (base_err_sub + cg_sub[:, gi])[:, None]  # (M, 1)
        maybe = np.max(np.abs(need - ck_sub), axis=0) <= 0.51
        if np.any(maybe):
            for ki in np.flatnonzero(maybe):
                patch_u = tuple(sorted((g_set - {g_u}) | {k_list[int(ki)]}))
                if _exact_patch_matches(contribs, b1, expected_int, patch_u):
                    return False

    # 2. swap2：保留 2 个 g，清零 2 个 u in K
    if k >= 2 and n_k >= 2:
        k_i, k_j = np.triu_indices(n_k, k=1)
        ck_sub_f32 = ck_sub.astype(np.float32)
        k_pair_sub = ck_sub_f32[:, k_i] + ck_sub_f32[:, k_j]  # (M, C(K, 2))
        g_i, g_j = np.triu_indices(k, k=1)
        base_f32 = base_err_sub.astype(np.float32)
        cg_f32 = cg_sub.astype(np.float32)

        for pair_idx in range(len(g_i)):
            gi1, gi2 = int(g_i[pair_idx]), int(g_j[pair_idx])
            need = base_f32 + cg_f32[:, gi1] + cg_f32[:, gi2]  # (M,)
            cand = np.flatnonzero(np.abs(need[0] - k_pair_sub[0]) <= 0.51)
            for p in range(1, m_pts):
                if cand.size == 0:
                    break
                cand = cand[np.abs(need[p] - k_pair_sub[p, cand]) <= 0.51]
            if cand.size > 0:
                g_u1, g_u2 = g_list[gi1], g_list[gi2]
                g_rem = g_set - {g_u1, g_u2}
                for ci in cand:
                    c_int = int(ci)
                    patch_u = tuple(sorted(g_rem | {k_list[int(k_i[c_int])], k_list[int(k_j[c_int])]}))
                    if _exact_patch_matches(contribs, b1, expected_int, patch_u):
                        return False

    return True


def _combinations_matrix(n: int, r: int) -> np.ndarray:
    """以字典序生成全部 C(n, r) 个组合，返回形状 (C(n, r), r) 的 intp 矩阵。"""
    if r == 0:
        return np.empty((1, 0), dtype=np.intp)
    if r == 1:
        return np.arange(n, dtype=np.intp)[:, None]
    if r == 2:
        i, j = np.triu_indices(n, k=1)
        return np.column_stack([i, j]).astype(np.intp, copy=False)
    count = math.comb(n, r)
    if count == 0:
        return np.empty((0, r), dtype=np.intp)
    return np.fromiter(
        itertools.chain.from_iterable(itertools.combinations(range(n), r)),
        dtype=np.intp,
        count=count * r,
    ).reshape(count, r)


def _sum_selected_columns(mat_mh: np.ndarray, combs: np.ndarray) -> np.ndarray:
    """按组合下标矩阵批量求和 mat_mh (M, H) 的对应列，返回 (M, len(combs)) float32。"""
    out = np.zeros((mat_mh.shape[0], combs.shape[0]), dtype=np.float32)
    for col in range(combs.shape[1]):
        out += mat_mh[:, combs[:, col]]
    return out


def check_condition_3_full(
    contribs: np.ndarray,
    b1: float,
    expected_int: np.ndarray,
    g_indices: tuple[int, ...],
    max_units: int | None = None,
) -> bool:
    """条件 3（full）：穷举全部大小 <= k 的单元清零补丁，确认只有 G 成功。

    采用固定隐藏激活 + 分块矩阵运算：r <= 3 直接批量预筛，r >= 4 按中点拆分为前后两半
    做分块外和预筛（零漏检），所有预筛幸存补丁均在全部输入上用 float64 精确复核。
    """
    n_rows, n_hidden = contribs.shape
    g_sorted = tuple(sorted(g_indices))
    k = len(g_sorted) if max_units is None else int(max_units)

    # 先跑极快的 swap1/swap2 剪枝，尽早淘汰不唯一的候选
    if k == len(g_sorted) and not check_condition_3_swap2(contribs, b1, expected_int, g_sorted):
        return False

    full_out = contribs.sum(axis=1) + b1
    # r = 0（空补丁）
    if g_sorted != () and _exact_patch_matches(contribs, b1, expected_int, ()):
        return False

    sub_idx = _select_prescreen_indices(full_out, expected_int, n_rows)
    m_pts = len(sub_idx)
    c_sub = contribs[sub_idx, :].astype(np.float32)  # (M, H)
    need_sub = (full_out[sub_idx] - expected_int[sub_idx].astype(np.float64)).astype(np.float32)
    tol = np.float32(0.51)

    max_r = min(k, n_hidden)
    # 缓存已算好的小规模组合矩阵及其在预筛点上的列和，供 r >= 4 拆分复用
    half_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def _get_half(size: int) -> tuple[np.ndarray, np.ndarray]:
        cached = half_cache.get(size)
        if cached is not None:
            return cached
        combs = _combinations_matrix(n_hidden, size)
        sums = _sum_selected_columns(c_sub, combs)
        half_cache[size] = (combs, sums)
        return combs, sums

    # 1. r = 1, 2, 3：直接批量算
    for r in range(1, min(3, max_r) + 1):
        combs, sums = _get_half(r)
        cand = np.flatnonzero(np.abs(sums[0] - need_sub[0]) <= tol)
        for p in range(1, m_pts):
            if cand.size == 0:
                break
            cand = cand[np.abs(sums[p, cand] - need_sub[p]) <= tol]
        for ci in cand:
            patch_u = tuple(int(x) for x in combs[int(ci)])
            if patch_u == g_sorted:
                continue
            if _exact_patch_matches(contribs, b1, expected_int, patch_u):
                return False

    # 2. r >= 4：拆为前缀 r1 = r // 2 与后缀 r2 = r - r1，按前缀最大下标 m 精确拼接（双射无遗漏无重复）
    block_budget = 2_000_000  # 单块外和矩阵 <= 2M 个 float32 (~8 MB)
    for r in range(4, max_r + 1):
        r1 = r // 2
        r2 = r - r1
        head_raw, head_sums_raw = _get_half(r1)
        tail_combs, tail_sums = _get_half(r2)

        # 前缀按最大元素升序分组；后缀字典序天然按最小元素升序
        order_h = np.argsort(head_raw[:, -1], kind="mergesort")
        head_combs = head_raw[order_h]
        head_sums = head_sums_raw[:, order_h]

        head_bounds = np.searchsorted(head_combs[:, -1], np.arange(n_hidden + 1))
        tail_bounds = np.searchsorted(tail_combs[:, 0], np.arange(n_hidden + 1))
        n_tail_total = tail_combs.shape[0]

        for m_val in range(r1 - 1, n_hidden - r2):
            hs0 = int(head_bounds[m_val])
            hs1 = int(head_bounds[m_val + 1])
            ts0 = int(tail_bounds[m_val + 1])
            if hs0 >= hs1 or ts0 >= n_tail_total:
                continue

            n_t = n_tail_total - ts0
            t_step = min(n_t, 16384)
            h_step = max(1, block_budget // max(t_step, 1))

            for t_start in range(ts0, n_tail_total, t_step):
                t_end = min(n_tail_total, t_start + t_step)
                t0 = tail_sums[0, t_start:t_end]
                for h_start in range(hs0, hs1, h_step):
                    h_end = min(hs1, h_start + h_step)
                    h0 = head_sums[0, h_start:h_end]
                    diff0 = np.abs((h0[:, None] + t0[None, :]) - need_sub[0])
                    hi, ti = np.nonzero(diff0 <= tol)
                    if hi.size == 0:
                        continue
                    gh = h_start + hi
                    gt = t_start + ti
                    for p in range(1, m_pts):
                        keep = np.abs(head_sums[p, gh] + tail_sums[p, gt] - need_sub[p]) <= tol
                        gh = gh[keep]
                        gt = gt[keep]
                        if gh.size == 0:
                            break
                    for gh_i, gt_i in zip(gh, gt):
                        patch_u = tuple(int(x) for x in head_combs[int(gh_i)]) + tuple(
                            int(x) for x in tail_combs[int(gt_i)]
                        )
                        if patch_u == g_sorted:
                            continue
                        if _exact_patch_matches(contribs, b1, expected_int, patch_u):
                            return False

    return True


def _compute_routed_lr(
    step: int,
    max_steps: int,
    *,
    lr: float = DEFAULT_LR,
    eta_min: float = DEFAULT_ETA_MIN,
    warmup_steps: int = DEFAULT_WARMUP_STEPS,
) -> float:
    """计算第 step 步（1-based）的学习率：前 warmup_steps 步从 0 线性升到 lr，之后余弦退火到 eta_min。"""
    if max_steps <= 0:
        return eta_min
    warmup = max(0, min(warmup_steps, max_steps))
    if warmup > 0 and step <= warmup:
        return lr * (step / warmup)
    decay_steps = max(1, max_steps - warmup)
    progress = min(1.0, max(0.0, (step - warmup) / decay_steps))
    return eta_min + 0.5 * (lr - eta_min) * (1.0 + math.cos(math.pi * progress))


def _revive_dead_units(
    layer0: nn.Linear,
    layer1: nn.Linear,
    optimizer: torch.optim.Optimizer,
    x_t: torch.Tensor,
    *,
    threshold: float = DEAD_UNIT_THRESHOLD,
    bias_low: float = REVIVAL_BIAS_LOW,
    bias_high: float = REVIVAL_BIAS_HIGH,
) -> int:
    """检查全部隐藏单元（G 和 K 都查），复活 max_x |w_u * relu(W_u * x + b_u)| < threshold 的死单元。

    复活策略：
    - 入边按 nn.Linear 默认分布（kaiming_uniform_, a=sqrt(5)）重抽；
    - 偏置从 U(bias_low, bias_high) 抽，保证在多数输入上激活；
    - 出边置 0，不改变当前函数；
    - 将复活参数在 Adam 中的一阶、二阶矩清零（不改动其他单元与全局 step）。
    返回本次复活的单元数量。
    """
    with torch.no_grad():
        h = torch.relu(layer0(x_t))
        max_contrib = (h * layer1.weight[0]).abs().max(dim=0).values
        dead_idx = torch.nonzero(max_contrib < threshold, as_tuple=False).squeeze(1)
        n_dead = int(dead_idx.numel())
        if n_dead == 0:
            return 0

        # 入边按 nn.Linear 默认分布重抽：kaiming_uniform_(a=sqrt(5)) 等价于 U(-1/sqrt(in), 1/sqrt(in))
        new_w0 = torch.empty(
            (n_dead, layer0.in_features),
            dtype=layer0.weight.dtype,
            device=layer0.weight.device,
        )
        nn.init.kaiming_uniform_(new_w0, a=math.sqrt(5))
        layer0.weight[dead_idx] = new_w0

        # 偏置从 U(0.1, 0.5) 抽，保证复活单元在多数输入上激活
        new_b0 = torch.empty(
            (n_dead,),
            dtype=layer0.bias.dtype,
            device=layer0.bias.device,
        ).uniform_(bias_low, bias_high)
        layer0.bias[dead_idx] = new_b0

        # 出边置 0，保持当前函数不变
        layer1.weight[0, dead_idx] = 0.0

        # 清零这些参数在 Adam 中的一阶、二阶矩
        st_w0 = optimizer.state.get(layer0.weight)
        if st_w0 is not None:
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if key in st_w0:
                    st_w0[key][dead_idx] = 0.0

        st_b0 = optimizer.state.get(layer0.bias)
        if st_b0 is not None:
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if key in st_b0:
                    st_b0[key][dead_idx] = 0.0

        st_w1 = optimizer.state.get(layer1.weight)
        if st_w1 is not None:
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if key in st_w1:
                    st_w1[key][:, dead_idx] = 0.0

    return n_dead


def _train_one_routed_seed(
    inputs: np.ndarray,
    orig_fn: np.ndarray,
    target_fn: np.ndarray,
    *,
    k_width: int,
    g_width: int,
    seed: int,
    max_steps: int,
    full_uniqueness: bool,
    lr: float = DEFAULT_LR,
    eta_min: float = DEFAULT_ETA_MIN,
    warmup_steps: int = DEFAULT_WARMUP_STEPS,
    revival_every: int = DEFAULT_REVIVAL_EVERY,
    revival_frac: float = DEFAULT_REVIVAL_FRAC,
    check_every: int = DEFAULT_CHECK_EVERY,
) -> tuple[MLP | None, str, int]:
    """用单个种子按 DESIGN.md 5.3 节训练并检验条件 1–4；返回 (bf16_net | None, status, n_revivals)。

    网络未重排前，隐藏单元 0..k_width-1 为保留组 K，k_width..H-1 为删除组 G。
    """
    torch.manual_seed(seed)
    n_inputs = inputs.shape[1]
    hidden_dim = k_width + g_width
    g_indices = tuple(range(k_width, hidden_dim))
    topk_k = min(32, len(inputs))

    x_t = torch.tensor(inputs, dtype=torch.float32)
    y_orig_t = torch.tensor(orig_fn, dtype=torch.float32)
    y_target_t = torch.tensor(target_fn, dtype=torch.float32)

    # 默认初始化，无输出偏置，无稀疏正则
    layer0 = nn.Linear(n_inputs, hidden_dim, bias=True)
    layer1 = nn.Linear(hidden_dim, 1, bias=False)

    optimizer = torch.optim.Adam(list(layer0.parameters()) + list(layer1.parameters()), lr=lr)

    revival_end_step = int(max_steps * revival_frac)
    revival_count = 0
    cand_bf16: MLP | None = None
    last_cond1_bf16: MLP | None = None

    for step in range(1, max_steps + 1):
        cur_lr = _compute_routed_lr(
            step,
            max_steps,
            lr=lr,
            eta_min=eta_min,
            warmup_steps=warmup_steps,
        )
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        h = torch.relu(layer0(x_t))
        w_out = layer1.weight[0]
        contrib = h * w_out
        f_keep = contrib[:, :k_width].sum(dim=1)
        f_full = f_keep + contrib[:, k_width:].sum(dim=1)

        sq_full = (f_full - y_orig_t) ** 2
        sq_keep = (f_keep - y_target_t) ** 2
        loss = (
            torch.mean(sq_full)
            + 0.15 * torch.mean(torch.topk(sq_full, k=topk_k).values)
            + torch.mean(sq_keep)
            + 0.15 * torch.mean(torch.topk(sq_keep, k=topk_k).values)
        )
        # 全程对 G 单元施加贡献下界惩罚（K 不加），直接对应条件 4 的 0.6 门槛
        if g_width > 0:
            g_max_contrib = contrib[:, k_width:].abs().max(dim=0).values
            loss = loss + G_FLOOR_WEIGHT * torch.mean(torch.relu(G_FLOOR_TARGET - g_max_contrib) ** 2)

        loss.backward()
        optimizer.step()

        # 先检查早停（条件 1 与条件 4 同时达标才提前退出）；未结束则按节拍复活死单元
        if step % check_every == 0 or step == max_steps:
            with torch.no_grad():
                h_cur = torch.relu(layer0(x_t))
                contrib_cur = h_cur * layer1.weight[0]
                f_keep_cur = contrib_cur[:, :k_width].sum(dim=1)
                f_full_cur = f_keep_cur + contrib_cur[:, k_width:].sum(dim=1)
                max_e_full = float(torch.max(torch.abs(f_full_cur - y_orig_t)).item())
                max_e_keep = float(torch.max(torch.abs(f_keep_cur - y_target_t)).item())
            if max_e_full < 0.50 and max_e_keep < 0.50:
                w0 = layer0.weight.detach().cpu().numpy().astype(np.float64)
                b0 = layer0.bias.detach().cpu().numpy().astype(np.float64)
                w1 = layer1.weight.detach().cpu().numpy().astype(np.float64)
                net_bf16 = bf16_round(
                    MLP(weights=[w0, w1], biases=[b0, np.zeros(1, dtype=np.float64)], act="relu")
                )
                if check_condition_1(net_bf16, inputs, orig_fn, target_fn, g_indices):
                    last_cond1_bf16 = net_bf16
                    if check_condition_4(_unit_contribs(net_bf16, inputs), g_indices):
                        cand_bf16 = net_bf16
                        break

        if revival_every > 0 and step <= revival_end_step and step % revival_every == 0:
            revival_count += _revive_dead_units(layer0, layer1, optimizer, x_t)

    if cand_bf16 is None:
        if last_cond1_bf16 is None:
            return None, "fail_cond1", revival_count
        cand_bf16 = last_cond1_bf16

    contribs = _unit_contribs(cand_bf16, inputs)
    b1 = float(cand_bf16.biases[1][0])

    # 按计算开销从小到大依次检查条件 4 -> 条件 2 -> 条件 3
    if not check_condition_4(contribs, g_indices):
        return None, "fail_cond4", revival_count
    if not check_condition_2(contribs, b1, target_fn, g_indices):
        return None, "fail_cond2", revival_count
    if full_uniqueness:
        if not check_condition_3_full(contribs, b1, target_fn, g_indices):
            return None, "fail_cond3_full", revival_count
    else:
        if not check_condition_3_swap2(contribs, b1, target_fn, g_indices):
            return None, "fail_cond3_swap2", revival_count

    return cand_bf16, "ok", revival_count


def make_routed_task_with_meta(
    scale: str,
    spec: PatternTaskSpec,
    *,
    m: int = DEFAULT_ROUTED_M,
    seed: int | None = None,
    width_factors: tuple[float, ...] = WIDTH_FACTORS,
    max_tries_per_version: int = DEFAULT_MAX_TRIES_PER_VERSION,
    max_steps: int | None = None,
    full_uniqueness: bool | None = None,
    check_every: int = DEFAULT_CHECK_EVERY,
    task_id: str | None = None,
    timeout_seconds: float | None = None,
    verbose: bool = False,
) -> tuple[EditTask, dict]:
    """构造单个 L2.5 联合训练分组任务并返回 (EditTask, meta)。

    同一任务所有版本共享同一个 K 宽度系数；任一版本试满 max_tries_per_version 个种子仍失败时，
    放宽一档 width_factor 并从头重生成整个任务。
    """
    _validate_scale(scale)
    if m < 1:
        raise ValueError(f"m must be >= 1, got {m!r}.")
    if not width_factors:
        raise ValueError("width_factors must be non-empty.")

    t_start = time.perf_counter()
    task_seed = _default_routed_seed(scale, spec.index) if seed is None else int(seed)
    tid = task_id or routed_task_id(scale, spec.index)
    family = f"sweep_{scale}_{ROUTED_LEVEL}_d0"
    step_budget = DEFAULT_MAX_STEPS_BY_SCALE[scale] if max_steps is None else int(max_steps)
    do_full = (scale in FULL_UNIQUENESS_SCALES) if full_uniqueness is None else bool(full_uniqueness)
    uniqueness_label = "full" if do_full else "swap2"

    inputs, orig_fn, target_fn, target_mask = eval_pattern_spec(spec)
    rule_text, goal_text = describe_pattern_spec(spec)
    g_width = routed_delete_width(spec)

    seed_cursor = task_seed
    all_skipped_seeds: list[int] = []
    fail_counts: dict[str, int] = {}

    for wf_idx, wf in enumerate(width_factors):
        k_width = routed_keep_width(spec, wf)
        total_hidden = k_width + g_width
        g_old = set(range(k_width, total_hidden))

        perm_rng = np.random.default_rng(task_seed * 100003 + wf_idx * 997 + 71)
        perms = _sample_distinct_permutations(total_hidden, m, perm_rng)

        versions: list[MLP] = []
        version_kind: list[str] = []
        solutions: list[tuple[int, ...]] = []
        accepted_seeds: list[int] = []
        train_attempts: list[int] = []
        revivals: list[int] = []
        wf_failed = False

        for v_idx, perm in enumerate(perms):
            sol = _map_group_after_perm(g_old, perm)
            attempts = 0
            found: tuple[MLP, int, int] | None = None

            for _ in range(max_tries_per_version):
                if timeout_seconds is not None and (time.perf_counter() - t_start) > timeout_seconds:
                    raise TimeoutError(
                        f"Task {tid} exceeded timeout {timeout_seconds:.1f}s at "
                        f"width_factor={wf}, version={v_idx}, attempt={attempts}, "
                        f"fail_counts={fail_counts}."
                    )
                s = seed_cursor
                seed_cursor += 1
                attempts += 1

                net_bf16, status, n_rev = _train_one_routed_seed(
                    inputs,
                    orig_fn,
                    target_fn,
                    k_width=k_width,
                    g_width=g_width,
                    seed=s,
                    max_steps=step_budget,
                    full_uniqueness=do_full,
                    check_every=check_every,
                )
                if net_bf16 is None:
                    all_skipped_seeds.append(s)
                    fail_counts[status] = fail_counts.get(status, 0) + 1
                    continue

                permuted = permute_hidden(net_bf16, 0, perm)
                # 重排后再次核对条件 1（避免浮点加法顺序影响边界）
                if not check_condition_1(permuted, inputs, orig_fn, target_fn, sol):
                    all_skipped_seeds.append(s)
                    fail_counts["fail_post_perm"] = fail_counts.get("fail_post_perm", 0) + 1
                    continue

                found = (permuted, s, n_rev)
                break

            if found is None:
                if verbose:
                    print(
                        f"  [{tid}] wf={wf} (K={k_width}, k={g_width}, H={total_hidden}) "
                        f"v{v_idx} failed after {attempts} tries; fail_counts={fail_counts} "
                        f"({time.perf_counter() - t_start:.1f}s)",
                        flush=True,
                    )
                wf_failed = True
                break

            ver_net, used_seed, used_revivals = found
            versions.append(ver_net)
            version_kind.append(f"routed(seed{used_seed})+perm")
            solutions.append(sol)
            accepted_seeds.append(used_seed)
            train_attempts.append(attempts)
            revivals.append(used_revivals)
            if verbose:
                print(
                    f"  [{tid}] wf={wf} v{v_idx}/{m} ok (seed={used_seed}, attempts={attempts}, "
                    f"revivals={used_revivals}, elapsed={time.perf_counter() - t_start:.1f}s)",
                    flush=True,
                )

        if not wf_failed:
            allowed = {"zero_units_max": g_width, "allow_zero_inputs": False}
            candidates = build_candidates(
                n_hidden=total_hidden, n_inputs=spec.n_inputs, allowed=allowed
            )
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
                "level": ROUTED_LEVEL,
                "decoy_flag": 0,
                "n_decoy_pairs": 0,
                "base_hidden_dim": total_hidden,
                "hidden_dim": total_hidden,
                "K_width": k_width,
                "k": g_width,
                "width_factor": float(wf),
                "uniqueness_check": uniqueness_label,
                "train_attempts": train_attempts,
                "revivals": revivals,
                "skipped_seeds": all_skipped_seeds,
                "accepted_seeds": accepted_seeds,
                "fail_counts": fail_counts,
            }
            return task, meta

    raise RuntimeError(
        f"Failed to generate L2.5 task {tid} across width_factors={width_factors} "
        f"(max_tries_per_version={max_tries_per_version}, max_steps={step_budget}, "
        f"fail_counts={fail_counts})."
    )


def make_routed_task(
    scale: str,
    spec: PatternTaskSpec,
    *,
    m: int = DEFAULT_ROUTED_M,
    seed: int | None = None,
    width_factors: tuple[float, ...] = WIDTH_FACTORS,
    max_tries_per_version: int = DEFAULT_MAX_TRIES_PER_VERSION,
    max_steps: int | None = None,
    full_uniqueness: bool | None = None,
    check_every: int = DEFAULT_CHECK_EVERY,
    task_id: str | None = None,
    timeout_seconds: float | None = None,
) -> EditTask:
    """构造并返回单个 L2.5 EditTask。"""
    task, _ = make_routed_task_with_meta(
        scale,
        spec,
        m=m,
        seed=seed,
        width_factors=width_factors,
        max_tries_per_version=max_tries_per_version,
        max_steps=max_steps,
        full_uniqueness=full_uniqueness,
        check_every=check_every,
        task_id=task_id,
        timeout_seconds=timeout_seconds,
    )
    return task
