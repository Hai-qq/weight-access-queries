"""第 4 步 IOI 冻结两区成功标准 S2C、r* 计算与共用计费预言机。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from wspb.ioi import K, TARGET_FRACTION, head_str
from wspb.ioi.methods import BudgetExhausted, QueryOracle

STEP4_BUDGET = 1000
PROTECT_RATIO_MAX = 2.0


def _normalize_heads(heads: Iterable[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    """将头集合去重并按 (layer, head) 升序转为不可变元组。"""
    normalized: set[tuple[int, int]] = set()
    for h in heads:
        if not (isinstance(h, (tuple, list)) and len(h) == 2):
            raise ValueError(f"头标识必须为 (layer, head) 二元组，收到 {h!r}")
        normalized.add((int(h[0]), int(h[1])))
    return tuple(sorted(normalized))


def per_prompt_delta(ld_empty: np.ndarray, ld_p: np.ndarray) -> np.ndarray:
    """计算逐提示 logit-diff 降幅向量 δ_i(P) = LD_i(∅) − LD_i(P)。"""
    empty_arr = np.asarray(ld_empty, dtype=np.float64)
    p_arr = np.asarray(ld_p, dtype=np.float64)
    if empty_arr.ndim != 1 or p_arr.ndim != 1:
        raise ValueError(
            f"ld_empty 与 ld_p 必须为一维向量，收到形状 {empty_arr.shape} 与 {p_arr.shape}。"
        )
    if empty_arr.shape != p_arr.shape:
        raise ValueError(
            f"ld_empty 与 ld_p 长度不一致：{empty_arr.shape} vs {p_arr.shape}。"
        )
    if empty_arr.size == 0:
        raise ValueError("ld_empty 不能为空。")
    return empty_arr - p_arr


def fidelity_corr(delta_p: np.ndarray, delta_g: np.ndarray) -> float:
    """计算 δ(P) 与 δ(G) 的 Pearson 相关系数；常数向量或含非有限值时返回 nan。"""
    a = np.asarray(delta_p, dtype=np.float64)
    b = np.asarray(delta_g, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape:
        raise ValueError(f"delta_p 与 delta_g 必须为同长一维向量，收到 {a.shape} 与 {b.shape}。")
    if a.size < 2:
        return float("nan")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return float("nan")
    if np.all(a == a[0]) or np.all(b == b[0]):
        return float("nan")
    if np.array_equal(a, b):
        return 1.0

    da = a - a.mean()
    db = b - b.mean()
    norm_a = float(np.sqrt(np.dot(da, da)))
    norm_b = float(np.sqrt(np.dot(db, db)))
    if norm_a == 0.0 or norm_b == 0.0:
        return float("nan")
    corr = float(np.dot(da, db) / (norm_a * norm_b))
    if not math.isfinite(corr):
        return float("nan")
    return float(np.clip(corr, -1.0, 1.0))


def r_star(delta_g: np.ndarray, loo_deltas: Sequence[np.ndarray]) -> float:
    """计算预注册的 r* = min_{h∈G} corr(δ(G\\{h}), δ(G))。"""
    if not loo_deltas:
        raise ValueError("loo_deltas 不能为空。")
    corrs = [fidelity_corr(d, delta_g) for d in loo_deltas]
    if any(not math.isfinite(c) for c in corrs):
        return float("nan")
    return float(min(corrs))


def evaluate_s2c(
    heads: Iterable[tuple[int, int]],
    ld_vector: np.ndarray,
    *,
    ld_empty: np.ndarray,
    delta_g: np.ndarray,
    r_threshold: float,
    dce_g: float,
    delta_ce: float | None = None,
    delta_star: float | None = None,
    max_heads: int = K,
    protect_ratio_max: float = PROTECT_RATIO_MAX,
) -> dict[str, Any]:
    """按预注册第二节点口径对单个头集计算 (E)、(F)、(Pr)、O 与 S2C。"""
    head_set = _normalize_heads(heads)
    delta_g_arr = np.asarray(delta_g, dtype=np.float64)
    delta_star_eff = (
        TARGET_FRACTION * float(delta_g_arr.mean())
        if delta_star is None
        else float(delta_star)
    )
    dce_threshold = float(protect_ratio_max) * float(dce_g)

    delta_vec = per_prompt_delta(ld_empty, ld_vector)
    delta_val = float(delta_vec.mean())
    corr_val = fidelity_corr(delta_vec, delta_g_arr)

    size_ok = len(head_set) <= int(max_heads)
    pass_e = math.isfinite(delta_val) and (delta_val >= delta_star_eff)
    pass_f = (
        math.isfinite(corr_val)
        and math.isfinite(float(r_threshold))
        and (corr_val >= float(r_threshold))
    )
    pass_o = bool(size_ok and pass_e)

    pass_pr: bool | None
    if delta_ce is None:
        pass_pr = None
        pass_s2c: bool | None = False if not (size_ok and pass_e and pass_f) else None
    else:
        dce_val = float(delta_ce)
        pass_pr = (
            math.isfinite(dce_val)
            and math.isfinite(dce_threshold)
            and (dce_val <= dce_threshold)
        )
        pass_s2c = bool(size_ok and pass_e and pass_f and pass_pr)

    return {
        "heads": [head_str(h) for h in head_set],
        "n_heads": len(head_set),
        "size_ok": size_ok,
        "delta": delta_val,
        "corr": corr_val,
        "delta_ce": None if delta_ce is None else float(delta_ce),
        "pass_e": pass_e,
        "pass_f": pass_f,
        "pass_pr": pass_pr,
        "pass_o": pass_o,
        "pass_s2c": pass_s2c,
    }


@dataclass
class BillingCounter:
    """提示集查询与保护集 ΔCE 调用共用的计费计数器（合计上限 budget）。"""

    budget: int = STEP4_BUDGET
    n_prompt_queries: int = 0
    n_protect_queries: int = 0

    def __post_init__(self) -> None:
        if self.budget < 0:
            raise ValueError(f"budget 不能为负: {self.budget}")
        self.budget = int(self.budget)

    @property
    def total(self) -> int:
        """已用合计计费次数（提示集 + 保护集）。"""
        return self.n_prompt_queries + self.n_protect_queries

    def ensure_available(self) -> None:
        """检查是否还有至少 1 次剩余预算，耗尽时抛 BudgetExhausted。"""
        if self.total >= self.budget:
            raise BudgetExhausted(
                f"已用完合计计费预算 {self.budget}"
                f"（提示集 {self.n_prompt_queries} + 保护集 {self.n_protect_queries}）。"
            )

    def record_prompt(self) -> int:
        """记 1 次提示集计费，返回当前提示集累计查询数。"""
        self.n_prompt_queries += 1
        return self.n_prompt_queries

    def record_protect(self) -> int:
        """记 1 次保护集计费，返回当前保护集累计调用数。"""
        self.n_protect_queries += 1
        return self.n_protect_queries


class BilledOracle:
    """包装 QueryOracle 并与 TwoRegionJudge 共用 BillingCounter 的计费预言机。

    接口与 IOIOracle 一致；`n_queries` 反映合计计费次数（提示集 + 保护集），
    提示集和保护集重复查询均照计。
    """

    def __init__(
        self,
        oracle: QueryOracle,
        counter: BillingCounter | None = None,
        *,
        budget: int = STEP4_BUDGET,
    ) -> None:
        self.oracle = oracle
        self.counter = BillingCounter(budget=budget) if counter is None else counter

    @property
    def s_max(self) -> int:
        return int(self.oracle.s_max)

    @property
    def n_layers(self) -> int:
        return int(self.oracle.n_layers)

    @property
    def n_heads(self) -> int:
        return int(self.oracle.n_heads)

    @property
    def budget(self) -> int:
        return self.counter.budget

    @property
    def n_queries(self) -> int:
        """合计计费次数（提示集 + 保护集）。"""
        return self.counter.total

    @property
    def n_prompt_queries(self) -> int:
        return self.counter.n_prompt_queries

    @property
    def n_protect_queries(self) -> int:
        return self.counter.n_protect_queries

    @property
    def log(self) -> list[dict]:
        return self.oracle.log

    def _validate_heads(self, heads: Iterable[tuple[int, int]]) -> frozenset[tuple[int, int]]:
        normalized: set[tuple[int, int]] = set()
        for h in heads:
            if not (isinstance(h, tuple) and len(h) == 2):
                raise ValueError(f"头标识必须为 (layer, head) 二元组，收到 {h!r}")
            layer, head_idx = int(h[0]), int(h[1])
            if not (0 <= layer < self.n_layers and 0 <= head_idx < self.n_heads):
                raise ValueError(
                    f"头 ({layer}, {head_idx}) 超出范围"
                    f"（层 0..{self.n_layers - 1}，头 0..{self.n_heads - 1}）。"
                )
            normalized.add((layer, head_idx))
        return frozenset(normalized)

    def query(self, heads: Iterable[tuple[int, int]]) -> np.ndarray:
        """先校验头集与 s_max，再查共享预算并执行提示集查询，计 1 次。"""
        head_set = self._validate_heads(heads)
        if len(head_set) > self.s_max:
            raise ValueError(f"查询头数 {len(head_set)} 超过上限 s_max={self.s_max}。")
        self.counter.ensure_available()
        ld = self.oracle.query(head_set)
        self.counter.record_prompt()
        return ld


class TwoRegionJudge:
    """两区成功标准 S2C 判定器：先判 (E)(F)，全过再调一次保护集判 (Pr)。

    同一头集再次触发 (Pr) 判定时，照 IOIOracle 重复查询照计的口径照样计 1 次保护集调用。
    """

    def __init__(
        self,
        ld_empty: np.ndarray,
        delta_g: np.ndarray,
        r_star: float,
        dce_g: float,
        protect_dce: Callable[[Sequence[tuple[int, int]]], float],
        *,
        delta_star: float | None = None,
        counter: BillingCounter | None = None,
        max_heads: int = K,
        protect_ratio_max: float = PROTECT_RATIO_MAX,
    ) -> None:
        self.ld_empty = np.asarray(ld_empty, dtype=np.float64).copy()
        self.delta_g = np.asarray(delta_g, dtype=np.float64).copy()
        if self.ld_empty.ndim != 1 or self.delta_g.ndim != 1:
            raise ValueError("ld_empty 与 delta_g 必须为一维向量。")
        if self.ld_empty.shape != self.delta_g.shape or self.ld_empty.size == 0:
            raise ValueError("ld_empty 与 delta_g 长度必须一致且非空。")
        self.delta_g_mean = float(self.delta_g.mean())
        self.delta_star = (
            TARGET_FRACTION * self.delta_g_mean if delta_star is None else float(delta_star)
        )
        self.r_star = float(r_star)
        self.dce_g = float(dce_g)
        self.protect_ratio_max = float(protect_ratio_max)
        self.dce_threshold = self.protect_ratio_max * self.dce_g
        self.protect_dce = protect_dce
        self.counter = counter
        self.max_heads = int(max_heads)

        self.n_evaluations: int = 0
        self.n_protect_calls: int = 0
        self.first_o_query: int | None = None
        self.records: list[dict[str, Any]] = []

    def __call__(self, heads: Sequence[tuple[int, int]], ld_vector: np.ndarray) -> bool:
        """判定头集是否满足 S2C，并记录 (E)/(F)/(Pr) 数值、结果及原标准 O 首次达标序号。"""
        head_set = _normalize_heads(heads)
        self.n_evaluations += 1
        prompt_query_idx = (
            self.counter.n_prompt_queries
            if (self.counter is not None and self.counter.n_prompt_queries > 0)
            else self.n_evaluations
        )

        delta_vec = per_prompt_delta(self.ld_empty, ld_vector)
        delta_val = float(delta_vec.mean())
        corr_val = fidelity_corr(delta_vec, self.delta_g)

        size_ok = len(head_set) <= self.max_heads
        pass_e = math.isfinite(delta_val) and (delta_val >= self.delta_star)
        pass_f = (
            math.isfinite(corr_val)
            and math.isfinite(self.r_star)
            and (corr_val >= self.r_star)
        )
        pass_o = bool(size_ok and pass_e)
        if pass_o and self.first_o_query is None:
            self.first_o_query = prompt_query_idx

        dce_val: float | None = None
        pass_pr: bool | None = None

        if size_ok and pass_e and pass_f:
            if self.counter is not None:
                try:
                    self.counter.ensure_available()
                except BudgetExhausted:
                    self.records.append(
                        {
                            "eval_idx": self.n_evaluations,
                            "prompt_query": prompt_query_idx,
                            "total_billed": self.counter.total,
                            "heads": [head_str(h) for h in head_set],
                            "n_heads": len(head_set),
                            "delta": delta_val,
                            "corr": corr_val,
                            "delta_ce": None,
                            "pass_e": pass_e,
                            "pass_f": pass_f,
                            "pass_pr": None,
                            "pass_o": pass_o,
                            "pass_s2c": False,
                            "budget_exhausted_at_protect": True,
                        }
                    )
                    raise
            dce_val = float(self.protect_dce(head_set))
            self.n_protect_calls += 1
            if self.counter is not None:
                self.counter.record_protect()
            pass_pr = (
                math.isfinite(dce_val)
                and math.isfinite(self.dce_threshold)
                and (dce_val <= self.dce_threshold)
            )

        pass_s2c = bool(size_ok and pass_e and pass_f and (pass_pr is True))
        self.records.append(
            {
                "eval_idx": self.n_evaluations,
                "prompt_query": prompt_query_idx,
                "total_billed": None if self.counter is None else self.counter.total,
                "heads": [head_str(h) for h in head_set],
                "n_heads": len(head_set),
                "delta": delta_val,
                "corr": corr_val,
                "delta_ce": dce_val,
                "pass_e": pass_e,
                "pass_f": pass_f,
                "pass_pr": pass_pr,
                "pass_o": pass_o,
                "pass_s2c": pass_s2c,
            }
        )
        return pass_s2c


__all__ = [
    "STEP4_BUDGET",
    "PROTECT_RATIO_MAX",
    "per_prompt_delta",
    "fidelity_corr",
    "r_star",
    "evaluate_s2c",
    "BillingCounter",
    "BilledOracle",
    "TwoRegionJudge",
]
