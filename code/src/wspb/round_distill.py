"""从公开任务规格和取整查询求补丁，扫描后依次核验、补全、回归。

算法见 docs/round_distill_strategy.md 第三节，评测口径见
prereg/2026-12-08_round_distill.md。
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csc_matrix, eye, hstack, vstack

from wspb.blackbox import OracleLike, TaskSpec, _raw_matches_spec
from wspb.patches import Patch
from wspb.round_interval import _Observations

Units = tuple[int, ...]
_RIDGE = 1e-6
_HIGHS_THREADS_WARNING = r"Unrecognized options detected: .*'threads'.*passed to HiGHS verbatim\."


@dataclass(frozen=True)
class ScanfitConfig:
    """`complete_limit="H"` 以该版本的隐层单元数作为补全查询上限。"""

    denoise: Literal["none", "relu_lp"] = "none"
    m1: int = 3
    complete_limit: int | Literal["H"] = "H"
    estimator: Literal["ls", "deadzone"] = "ls"
    refit_every: int = 64
    m2: int = 1
    n_sub: int = 400
    milp_time_limit: float = 60.0

    def __post_init__(self) -> None:
        if self.denoise not in ("none", "relu_lp") or self.estimator not in ("ls", "deadzone"):
            raise ValueError("denoise 须为 none 或 relu_lp，estimator 须为 ls 或 deadzone")
        for field in ("m1", "refit_every", "m2", "n_sub"):
            value = getattr(self, field)
            if type(value) is not int or value < 1:
                raise ValueError(f"{field} 须为正整数")
        limit = self.complete_limit
        if limit != "H" and (type(limit) is not int or limit < 0):
            raise ValueError('complete_limit 须为非负整数或 "H"')
        if not math.isfinite(self.milp_time_limit) or self.milp_time_limit <= 0:
            raise ValueError("milp_time_limit 须为有限正数")


DEFAULT_CONFIG = ScanfitConfig()
# E2 胜者 e2_deadzone_B32_m23（runs/round_distill/explore_summary.txt，补充说明 2026-12-08_supp_round_distill.md 第二节）。
FROZEN_CONFIG: ScanfitConfig | None = ScanfitConfig(
    denoise="relu_lp", m1=1, complete_limit=0, estimator="deadzone", refit_every=32, m2=3,
    n_sub=400, milp_time_limit=60.0,
)


def _ls_candidates(differences: np.ndarray, target: np.ndarray, k: int) -> set[Units]:
    """B1 无约束最小二乘，按系数降序截断每个阈值候选。"""
    weights = np.linalg.lstsq(differences.T, target, rcond=None)[0]
    order = np.argsort(-weights, kind="stable")
    ordered_weights = weights[order]
    selections = [order[ordered_weights > threshold] for threshold in (0.3, 0.4, 0.5)]
    selections.extend((order[np.abs(ordered_weights - 1.0) < 0.3], order))
    return {tuple(sorted(indices[:k].tolist())) for indices in selections if len(indices[:k])}


def _greedy_prefixes(gram: np.ndarray, projection: np.ndarray, k: int) -> list[Units]:
    """B2 用 Gram 矩阵计算加一个单元的误差增量，保留每个前缀。"""
    selected = np.zeros(len(projection), dtype=bool)
    correlation = projection.copy()
    diagonal = np.diag(gram)
    prefixes = []
    for _ in range(k):
        unit = np.argmin(np.where(selected, np.inf, diagonal - 2.0 * correlation))
        selected[unit] = True
        correlation -= gram[:, unit]
        prefixes.append(tuple(np.flatnonzero(selected).tolist()))
    return prefixes


def _local_search(gram: np.ndarray, projection: np.ndarray, k: int, start: Units) -> Units:
    """B3 做最大下降的增、删、换，返回终点供真实查询核验。"""
    selected = np.zeros(len(projection), dtype=bool)
    selected[list(start)] = True
    diagonal = np.diag(gram)
    while True:
        inside, outside = np.flatnonzero(selected), np.flatnonzero(~selected)
        correlation = projection - gram[:, inside].sum(axis=1)
        remove = diagonal[inside] + 2.0 * correlation[inside]
        add = diagonal[outside] - 2.0 * correlation[outside]
        moves = []
        if len(inside):
            index = int(np.argmin(remove))
            moves.append((remove[index], inside[index], None))
        if len(outside) and len(inside) < k:
            index = int(np.argmin(add))
            moves.append((add[index], None, outside[index]))
        if len(inside) and len(outside):
            swaps = remove[:, None] + add[None, :] - 2.0 * gram[np.ix_(inside, outside)]
            row, col = divmod(int(np.argmin(swaps)), len(outside))
            moves.append((swaps[row, col], inside[row], outside[col]))
        if not moves:
            return tuple(inside.tolist())
        change, removed, added = min(moves, key=lambda move: move[0])
        if change >= -1e-10:
            return tuple(inside.tolist())
        if removed is not None:
            selected[removed] = False
        if added is not None:
            selected[added] = True


def _milp_candidate(
    differences: np.ndarray, target: np.ndarray, k: int, rng: np.random.Generator, *,
    n_sub: int, time_limit: float,
) -> tuple[Units | None, bool]:
    """B4 在抽样输入上求 L1 最小的至多 k 个单元，限时内的可行解也可核验。"""
    n_hidden, n_inputs = differences.shape
    sample = np.sort(rng.choice(n_inputs, size=min(n_sub, n_inputs), replace=False))
    sampled = csc_matrix(differences[:, sample].T)
    slack = -eye(len(sample), format="csc")
    cardinality = csc_matrix(np.r_[np.ones(n_hidden), np.zeros(len(sample))][None, :])
    matrix = vstack((hstack((sampled, slack)), hstack((-sampled, slack)), cardinality), format="csc")
    upper = np.r_[target[sample], -target[sample], k]
    with warnings.catch_warnings():
        # SciPy 会把 threads 透传给 HiGHS，并为这个选项发一条提示。
        warnings.filterwarnings("ignore", message=_HIGHS_THREADS_WARNING)
        result = milp(
            c=np.r_[np.zeros(n_hidden), np.ones(len(sample))],
            integrality=np.r_[np.ones(n_hidden), np.zeros(len(sample))],
            bounds=Bounds(0.0, np.r_[np.ones(n_hidden), np.full(len(sample), np.inf)]),
            constraints=LinearConstraint(matrix, -np.inf, upper),
            options={"time_limit": time_limit, "threads": 1},
        )
    timed_out = result.status == 1
    if result.x is None or result.status not in (0, 1):
        return None, timed_out
    values = result.x[:n_hidden]
    rounded = np.rint(values)
    units = tuple(np.flatnonzero(rounded == 1).tolist())
    if len(units) > k or np.any((rounded < 0) | (rounded > 1) | (np.abs(rounded - values) > 1e-5)):
        return None, timed_out
    return units, timed_out


def _denoise_relu(differences: np.ndarray, inputs: np.ndarray) -> np.ndarray | None:
    """B5 逐单元拟合有符号 ReLU，最小化取整区间需要的共同松弛量。

    任一单元的线性规划没有求解成功就返回 None，调用方这次运行整个跳过 B5
    （补充说明 2：prereg/2026-12-09_supp2_round_distill.md）。
    """
    design = np.column_stack((inputs, np.ones(len(inputs))))
    n_params = design.shape[1]
    objective = np.r_[np.zeros(n_params), 1.0]
    bounds = [(None, None)] * n_params + [(-0.5, None)]
    denoised = np.zeros_like(differences, dtype=float)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=_HIGHS_THREADS_WARNING)
        for unit, difference in enumerate(differences):
            sign = np.sign(difference[np.argmax(np.abs(difference))])
            if sign == 0:
                continue
            values = sign * difference
            positive = values >= 1
            matrix = np.column_stack((np.vstack((design, -design[positive])), -np.ones(len(values) + positive.sum())))
            upper = np.r_[values + 0.5, 0.5 - values[positive]]
            result = linprog(objective, A_ub=matrix, b_ub=upper, bounds=bounds, method="highs", options={"threads": 1})
            if not result.success:
                return None
            denoised[unit] = sign * np.maximum(0.0, design @ result.x[:-1])
    return denoised


def _candidate_pool(
    differences: np.ndarray, target: np.ndarray, k: int, rng: np.random.Generator,
    config: ScanfitConfig, stats: dict, *, include_milp: bool,
) -> set[Units]:
    gram = differences @ differences.T
    projection = differences @ target
    seeds = _ls_candidates(differences, target, k) | set(_greedy_prefixes(gram, projection, k))
    pool = seeds | {_local_search(gram, projection, k, seed) for seed in sorted(seeds)}
    if include_milp:
        candidate, timed_out = _milp_candidate(
            differences, target, k, rng, n_sub=config.n_sub, time_limit=config.milp_time_limit,
        )
        stats["b4_calls"] += 1
        stats["b4_timeouts"] += int(timed_out)
        if candidate is not None:
            pool.add(candidate)
    return pool


def _rank_candidates(
    candidates: Iterable[Units], differences: np.ndarray, baseline: np.ndarray, expected: np.ndarray,
) -> list[Units]:
    target = baseline - expected

    def sort_key(units: Units) -> tuple[float, int, float, Units]:
        delta = differences[list(units)].sum(axis=0)
        error = delta - target
        return (
            float(error @ error), int(np.count_nonzero(np.rint(baseline - delta) != expected)),
            float(np.max(np.abs(error), initial=0.0)), units,
        )

    return sorted(candidates, key=sort_key)


def _neighbors(units: Units, n_hidden: int, k: int) -> Iterator[Units]:
    outside = [unit for unit in range(n_hidden) if unit not in units]
    if len(units) < k:
        for unit in outside:
            yield tuple(sorted((*units, unit)))
    for index in range(len(units)):
        smaller = units[:index] + units[index + 1:]
        yield smaller
        for unit in outside:
            yield tuple(sorted((*smaller, unit)))


def run_scanfit(
    oracle: OracleLike, spec: TaskSpec, rng: np.random.Generator, budget: int, *,
    config: ScanfitConfig, stats: dict | None = None,
) -> tuple[Units | None, str]:
    """逐次查询合法补丁，首次命中公开成功条件时返回。回归随机命中记 rank=0。"""
    if stats is None:
        stats = {}
    queries = dict.fromkeys(("scan", "verify", "complete", "regress_sample", "regress_verify"), 0)
    stats.update(queries=queries, refits=0, candidate_pool_size=0, refit_candidate_pool_sizes=[],
                 b4_calls=0, b4_timeouts=0, b5_failed=0)
    exhausted = (None, "budget_exhausted")
    if oracle.n_queries >= budget:
        return exhausted

    n_hidden = spec.n_hidden
    k = min(spec.k, n_hidden)
    observations = _Observations(n_hidden, len(spec.orig_fn), budget - oracle.n_queries, config.estimator)
    seen: set[Units] = set()
    seen_k = 0

    def observe(units: Units, stage: str) -> tuple[np.ndarray, bool]:
        nonlocal seen_k
        if len(units) > k or units in seen or oracle.n_queries >= budget:
            raise RuntimeError(f"非法查询 {units}，阶段 {stage}，已用 {oracle.n_queries}/{budget} 次")
        observed = np.asarray(oracle.query(Patch(zero_units=units)))
        seen.add(units)
        seen_k += int(len(units) == k)
        queries[stage] += 1
        observations.append(units, observed)
        return observed, _raw_matches_spec(observed, spec)

    baseline, success = observe((), "scan")
    if success:
        return (), "stage=scan"
    if k == 0:
        return exhausted
    differences = np.empty((n_hidden, len(baseline)), dtype=float)
    for unit in range(n_hidden):
        if oracle.n_queries >= budget:
            return exhausted
        observed, success = observe((unit,), "scan")
        if success:
            return (unit,), "stage=scan"
        differences[unit] = baseline - observed
    if oracle.n_queries >= budget:
        return exhausted

    expected = np.where(spec.target_mask, spec.target_fn, spec.orig_fn)
    target = baseline - expected
    pool = _candidate_pool(differences, target, k, rng, config, stats, include_milp=True)
    if config.denoise == "relu_lp":
        if spec.inputs is None:
            raise ValueError("relu_lp 去噪需要公开的输入表")
        denoised = _denoise_relu(differences, spec.inputs)
        if denoised is None:
            # 不再消耗随机数，候选池和随机数流都与 denoise="none" 相同。
            stats["b5_failed"] = 1
        else:
            pool |= _candidate_pool(denoised, target, k, rng, config, stats, include_milp=True)
    stats["candidate_pool_size"] = len(pool)
    ranked = _rank_candidates(pool - seen, differences, baseline, expected)
    for rank, units in enumerate(ranked[:config.m1], 1):
        _, success = observe(units, "verify")
        if success:
            return units, f"stage=verify; rank={rank}"
        if oracle.n_queries >= budget:
            return exhausted

    limit = n_hidden if config.complete_limit == "H" else config.complete_limit
    if ranked and limit:
        neighbors = (units for units in _neighbors(ranked[0], n_hidden, k) if units not in seen)
        for rank, units in enumerate(_rank_candidates(neighbors, differences, baseline, expected)[:limit], 1):
            _, success = observe(units, "complete")
            if success:
                return units, f"stage=complete; j={rank}"
            if oracle.n_queries >= budget:
                return exhausted

    # 每 B 次均匀采样重拟合。所有真实查询都计入拟合观测。
    n_subsets = math.comb(n_hidden, k)
    n_samples = 0
    ridge = _RIDGE * np.eye(n_hidden + 1)
    while seen_k < n_subsets and oracle.n_queries < budget:
        units = tuple(sorted(rng.choice(n_hidden, size=k, replace=False).tolist()))
        if units in seen:
            continue
        _, success = observe(units, "regress_sample")
        if success:
            return units, f"stage=regress; refit={stats['refits']}; rank=0"
        if oracle.n_queries >= budget:
            return exhausted
        n_samples += 1
        if n_samples % config.refit_every:
            continue
        if config.estimator == "ls":
            coefficients = np.linalg.solve(observations.gram + ridge, observations.rhs)
        else:
            coefficients = observations.fit()
        fitted_base, fitted_diff = coefficients[0], -coefficients[1:]
        stats["refits"] += 1
        refit = stats["refits"]
        pool = _candidate_pool(
            fitted_diff, fitted_base - expected, k, rng, config, stats,
            include_milp=(refit & (refit - 1)) == 0,
        )
        stats["refit_candidate_pool_sizes"].append(len(pool))
        ranked = _rank_candidates(pool - seen, fitted_diff, fitted_base, expected)
        for rank, units in enumerate(ranked[:config.m2], 1):
            _, success = observe(units, "regress_verify")
            if success:
                return units, f"stage=regress; refit={refit}; rank={rank}"
            if oracle.n_queries >= budget:
                return exhausted
    return exhausted
