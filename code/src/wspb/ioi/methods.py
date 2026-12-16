"""查询预言机与四个找头方法（scan_topk、scan_greedy、group_split、weight_score）。"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Callable, Iterable, Protocol, Sequence

import numpy as np

from wspb.ioi import K, QUERY_BUDGET, head_str
from wspb.ioi.model import IOIRunner


class BudgetExhausted(RuntimeError):
    """查询次数达到预算上限时抛出。"""


class QueryOracle(Protocol):
    """找头方法使用的统一查询接口。"""

    n_queries: int
    s_max: int
    n_layers: int
    n_heads: int
    log: list[dict]

    def query(self, heads: Iterable[tuple[int, int]]) -> np.ndarray: ...


class IOIOracle:
    """包装 IOIRunner 的查询预言机：严格计数、校验 s_max 与预算上限。"""

    def __init__(
        self,
        runner: IOIRunner,
        mode: str = "mean",
        s_max: int = K,
        budget: int = QUERY_BUDGET,
    ) -> None:
        if mode not in ("mean", "zero"):
            raise ValueError(f"不支持的消融模式: {mode!r}")
        if s_max < 0:
            raise ValueError(f"s_max 不能为负: {s_max}")
        if budget < 0:
            raise ValueError(f"budget 不能为负: {budget}")
        self.runner = runner
        self.mode = mode
        self.s_max = int(s_max)
        self.budget = int(budget)
        self.n_layers = runner.n_layers
        self.n_heads = runner.n_heads
        self.n_queries: int = 0
        self.log: list[dict] = []

    def query(self, heads: Iterable[tuple[int, int]]) -> np.ndarray:
        """执行一次整套提示查询，重复查询照计，超 s_max 抛 ValueError 且不计数。"""
        head_set = self.runner._validate_heads(heads)
        if len(head_set) > self.s_max:
            raise ValueError(
                f"查询头数 {len(head_set)} 超过上限 s_max={self.s_max}。"
            )
        if self.n_queries >= self.budget:
            raise BudgetExhausted(f"已用完查询预算 {self.budget}。")
        res = self.runner.run(head_set, mode=self.mode, capture=False)
        self.n_queries += 1
        mean_ld = float(res.ld.mean())
        self.log.append(
            {
                "i": self.n_queries,
                "heads": [head_str(h) for h in sorted(head_set)],
                "mean_ld": mean_ld,
            }
        )
        return res.ld


class SyntheticOracle:
    """单元测试用的合成查询预言机，接口与 IOIOracle 完全一致。"""

    def __init__(
        self,
        fn: Callable[[frozenset[tuple[int, int]]], float],
        n_layers: int = 12,
        n_heads: int = 12,
        s_max: int = K,
        budget: int = QUERY_BUDGET,
    ) -> None:
        if n_layers <= 0 or n_heads <= 0:
            raise ValueError("n_layers 和 n_heads 必须为正整数。")
        if s_max < 0:
            raise ValueError(f"s_max 不能为负: {s_max}")
        if budget < 0:
            raise ValueError(f"budget 不能为负: {budget}")
        self.fn = fn
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.s_max = int(s_max)
        self.budget = int(budget)
        self.n_queries: int = 0
        self.log: list[dict] = []

    def _validate_heads(self, heads: Iterable[tuple[int, int]]) -> frozenset[tuple[int, int]]:
        normalized: set[tuple[int, int]] = set()
        for h in heads:
            if not (isinstance(h, tuple) and len(h) == 2):
                raise ValueError(f"头标识必须为 (layer, head) 二元组，收到 {h!r}")
            layer, head_idx = int(h[0]), int(h[1])
            if not (0 <= layer < self.n_layers and 0 <= head_idx < self.n_heads):
                raise ValueError(
                    f"头 ({layer}, {head_idx}) 超出范围（层 0..{self.n_layers - 1}，头 0..{self.n_heads - 1}）。"
                )
            normalized.add((layer, head_idx))
        return frozenset(normalized)

    def query(self, heads: Iterable[tuple[int, int]]) -> np.ndarray:
        """返回长度 1 的数组 [fn(head_set)]，严格遵循计数与上限校验。"""
        head_set = self._validate_heads(heads)
        if len(head_set) > self.s_max:
            raise ValueError(
                f"查询头数 {len(head_set)} 超过上限 s_max={self.s_max}。"
            )
        if self.n_queries >= self.budget:
            raise BudgetExhausted(f"已用完查询预算 {self.budget}。")
        val = float(self.fn(head_set))
        self.n_queries += 1
        self.log.append(
            {
                "i": self.n_queries,
                "heads": [head_str(h) for h in sorted(head_set)],
                "mean_ld": val,
            }
        )
        return np.array([val], dtype=np.float64)


@dataclass
class MethodResult:
    """单个找头方法一次运行的完整结果。"""

    method: str
    s: int
    seed: int | None
    success: bool
    n_queries: int
    final_set: list[str]
    final_delta: float | None
    stage: str | None = None
    trace: list[dict] = field(default_factory=list)
    query_log: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        """转为可 JSON 序列化的字典。"""
        return {
            "method": self.method,
            "s": int(self.s),
            "seed": None if self.seed is None else int(self.seed),
            "success": bool(self.success),
            "n_queries": int(self.n_queries),
            "final_set": list(self.final_set),
            "final_delta": None if self.final_delta is None else float(self.final_delta),
            "stage": self.stage,
            "trace": list(self.trace),
            "query_log": list(self.query_log),
        }


def _all_heads(oracle: QueryOracle) -> list[tuple[int, int]]:
    """按 (layer, head) 升序生成全部注意力头列表。"""
    return [(l, h) for l in range(oracle.n_layers) for h in range(oracle.n_heads)]


def scan_topk(
    oracle: QueryOracle,
    delta_star: float,
    *,
    k: int = K,
    accept: Callable[[Sequence[tuple[int, int]], np.ndarray], bool] | None = None,
) -> MethodResult:
    """方法 1：基线 1 次 + 逐头单消融 H 次 + 取前 k 个核实 1 次（共 H + 2 次）。"""
    heads = _all_heads(oracle)
    k_eff = min(int(k), len(heads))
    trace: list[dict] = []
    final_heads: list[tuple[int, int]] = []
    final_delta: float | None = None
    try:
        base_ld = float(oracle.query(()).mean())
        trace.append({"event": "baseline", "mean_ld": base_ld, "n_queries": oracle.n_queries})

        single_deltas: dict[tuple[int, int], float] = {}
        for h in heads:
            ld = float(oracle.query((h,)).mean())
            single_deltas[h] = base_ld - ld

        ranked = sorted(heads, key=lambda h: (-single_deltas[h], h[0], h[1]))
        final_heads = ranked[:k_eff]
        verify_ld_vec = oracle.query(final_heads)
        verify_ld = float(verify_ld_vec.mean())
        final_delta = base_ld - verify_ld
        success = (
            final_delta >= delta_star
            if accept is None
            else bool(accept(final_heads, verify_ld_vec))
        )
        trace.append(
            {
                "event": "verify",
                "delta": final_delta,
                "success": success,
                "n_queries": oracle.n_queries,
            }
        )
        return MethodResult(
            method="scan_topk",
            s=oracle.s_max,
            seed=None,
            success=success,
            n_queries=oracle.n_queries,
            final_set=[head_str(h) for h in final_heads],
            final_delta=final_delta,
            stage=None,
            trace=trace,
            query_log=list(oracle.log),
        )
    except BudgetExhausted:
        return MethodResult(
            method="scan_topk",
            s=oracle.s_max,
            seed=None,
            success=False,
            n_queries=oracle.n_queries,
            final_set=[head_str(h) for h in final_heads],
            final_delta=final_delta,
            stage=None,
            trace=trace,
            query_log=list(oracle.log),
        )


def scan_greedy(
    oracle: QueryOracle,
    delta_star: float,
    *,
    k: int = K,
    accept: Callable[[Sequence[tuple[int, int]], np.ndarray], bool] | None = None,
) -> MethodResult:
    """方法 2：逐轮贪心加头；每次查询后立即检查是否达标。"""
    heads = _all_heads(oracle)
    k_eff = min(int(k), len(heads))
    selected: list[tuple[int, int]] = []
    selected_set: set[tuple[int, int]] = set()
    current_delta: float | None = None
    trace: list[dict] = []

    try:
        base_ld = float(oracle.query(()).mean())
        trace.append({"event": "baseline", "mean_ld": base_ld, "n_queries": oracle.n_queries})

        for round_idx in range(1, k_eff + 1):
            best_h: tuple[int, int] | None = None
            best_d = -math.inf
            for h in heads:
                if h in selected_set:
                    continue
                cand = (*selected, h)
                ld_vec = oracle.query(cand)
                ld = float(ld_vec.mean())
                d = base_ld - ld
                if (d >= delta_star) if accept is None else bool(accept(cand, ld_vec)):
                    trace.append(
                        {
                            "event": "hit",
                            "round": round_idx,
                            "added": head_str(h),
                            "delta": d,
                            "n_queries": oracle.n_queries,
                        }
                    )
                    return MethodResult(
                        method="scan_greedy",
                        s=oracle.s_max,
                        seed=None,
                        success=True,
                        n_queries=oracle.n_queries,
                        final_set=[head_str(x) for x in cand],
                        final_delta=d,
                        stage=None,
                        trace=trace,
                        query_log=list(oracle.log),
                    )
                if d > best_d:
                    best_d = d
                    best_h = h

            if best_h is None:
                break
            selected.append(best_h)
            selected_set.add(best_h)
            current_delta = best_d
            trace.append(
                {
                    "event": "round",
                    "round": round_idx,
                    "added": head_str(best_h),
                    "delta": best_d,
                    "n_queries": oracle.n_queries,
                }
            )

        return MethodResult(
            method="scan_greedy",
            s=oracle.s_max,
            seed=None,
            success=False,
            n_queries=oracle.n_queries,
            final_set=[head_str(x) for x in selected],
            final_delta=current_delta,
            stage=None,
            trace=trace,
            query_log=list(oracle.log),
        )
    except BudgetExhausted:
        return MethodResult(
            method="scan_greedy",
            s=oracle.s_max,
            seed=None,
            success=False,
            n_queries=oracle.n_queries,
            final_set=[head_str(x) for x in selected],
            final_delta=current_delta,
            stage=None,
            trace=trace,
            query_log=list(oracle.log),
        )


def group_split(
    oracle: QueryOracle,
    delta_star: float,
    s: int,
    seed: int,
    *,
    k: int = K,
    accept: Callable[[Sequence[tuple[int, int]], np.ndarray], bool] | None = None,
) -> MethodResult:
    """方法 3：随机分块 + 最佳优先随机二分定位，已定位 ≥ k 且前 k 集合变化时核实。"""
    if s <= 0:
        raise ValueError(f"块大小 s 必须为正整数，收到 {s}。")
    heads = _all_heads(oracle)
    k_eff = min(int(k), len(heads))
    rng = np.random.default_rng(seed)

    located: dict[tuple[int, int], tuple[float, int]] = {}
    last_verified_set: frozenset[tuple[int, int]] | None = None
    last_verified_list: list[tuple[int, int]] = []
    last_verified_delta: float | None = None
    trace: list[dict] = []

    try:
        base_ld = float(oracle.query(()).mean())
        trace.append({"event": "baseline", "mean_ld": base_ld, "n_queries": oracle.n_queries})

        # 随机打乱全部头后顺序切块（每块大小 ≤ s）
        perm_idx = rng.permutation(len(heads))
        shuffled = [heads[int(i)] for i in perm_idx]
        heap: list[tuple[float, int, tuple[tuple[int, int], ...]]] = []
        push_seq = 0

        for start in range(0, len(shuffled), s):
            chunk = tuple(shuffled[start : start + s])
            ld = float(oracle.query(chunk).mean())
            delta = base_ld - ld
            heapq.heappush(heap, (-delta, push_seq, chunk))
            push_seq += 1

        trace.append(
            {
                "event": "init_chunks",
                "n_chunks": len(heap),
                "n_queries": oracle.n_queries,
            }
        )

        while heap:
            neg_delta, _seq, group = heapq.heappop(heap)
            delta = -neg_delta
            if len(group) == 1:
                head = group[0]
                located[head] = (delta, len(located))
                if len(located) >= k_eff:
                    ranked = sorted(
                        located.items(),
                        key=lambda kv: (-kv[1][0], kv[1][1]),
                    )
                    top_k = [h for h, _ in ranked[:k_eff]]
                    top_k_set = frozenset(top_k)
                    if top_k_set != last_verified_set:
                        v_ld_vec = oracle.query(top_k)
                        v_ld = float(v_ld_vec.mean())
                        v_delta = base_ld - v_ld
                        last_verified_set = top_k_set
                        last_verified_list = top_k
                        last_verified_delta = v_delta
                        success = (
                            v_delta >= delta_star
                            if accept is None
                            else bool(accept(top_k, v_ld_vec))
                        )
                        trace.append(
                            {
                                "event": "verify",
                                "n_located": len(located),
                                "delta": v_delta,
                                "success": success,
                                "n_queries": oracle.n_queries,
                            }
                        )
                        if success:
                            return MethodResult(
                                method="group_split",
                                s=int(s),
                                seed=int(seed),
                                success=True,
                                n_queries=oracle.n_queries,
                                final_set=[head_str(h) for h in top_k],
                                final_delta=v_delta,
                                stage=None,
                                trace=trace,
                                query_log=list(oracle.log),
                            )
            else:
                n = len(group)
                sub_order = rng.permutation(n)
                sub_shuffled = [group[int(i)] for i in sub_order]
                mid = (n + 1) // 2  # ceil(n / 2)，后半段为 floor(n / 2)
                for half in (tuple(sub_shuffled[:mid]), tuple(sub_shuffled[mid:])):
                    h_ld = float(oracle.query(half).mean())
                    h_delta = base_ld - h_ld
                    heapq.heappush(heap, (-h_delta, push_seq, half))
                    push_seq += 1

        return MethodResult(
            method="group_split",
            s=int(s),
            seed=int(seed),
            success=False,
            n_queries=oracle.n_queries,
            final_set=[head_str(h) for h in last_verified_list],
            final_delta=last_verified_delta,
            stage=None,
            trace=trace,
            query_log=list(oracle.log),
        )
    except BudgetExhausted:
        return MethodResult(
            method="group_split",
            s=int(s),
            seed=int(seed),
            success=False,
            n_queries=oracle.n_queries,
            final_set=[head_str(h) for h in last_verified_list],
            final_delta=last_verified_delta,
            stage=None,
            trace=trace,
            query_log=list(oracle.log),
        )


def weight_score(
    oracle: QueryOracle,
    delta_star: float,
    ranking: Sequence[tuple[int, int]],
    *,
    k: int = K,
    accept: Callable[[Sequence[tuple[int, int]], np.ndarray], bool] | None = None,
) -> MethodResult:
    """方法 4：按权重 OV 复制分排序执行 W0–W3 分级找头（全程最多 190 次查询）。"""
    rank_list = [tuple(h) for h in ranking]
    if not rank_list:
        raise ValueError("ranking 不能为空。")
    k_eff = min(int(k), len(rank_list))
    candidates = rank_list[: min(2 * k_eff, len(rank_list))]
    cand_rank = {h: idx for idx, h in enumerate(candidates)}

    last_set: list[tuple[int, int]] = []
    last_delta: float | None = None
    trace: list[dict] = []

    try:
        # W0：基线 1 次
        base_ld = float(oracle.query(()).mean())
        trace.append({"stage": "W0", "mean_ld": base_ld, "n_queries": oracle.n_queries})

        # W1：复制分前 k 个直接核实 1 次
        w1_set = rank_list[:k_eff]
        w1_ld_vec = oracle.query(w1_set)
        w1_ld = float(w1_ld_vec.mean())
        w1_delta = base_ld - w1_ld
        last_set, last_delta = list(w1_set), w1_delta
        w1_success = (
            w1_delta >= delta_star
            if accept is None
            else bool(accept(w1_set, w1_ld_vec))
        )
        trace.append(
            {
                "stage": "W1",
                "delta": w1_delta,
                "success": w1_success,
                "n_queries": oracle.n_queries,
            }
        )
        if w1_success:
            return MethodResult(
                method="weight_score",
                s=oracle.s_max,
                seed=None,
                success=True,
                n_queries=oracle.n_queries,
                final_set=[head_str(h) for h in w1_set],
                final_delta=w1_delta,
                stage="W1",
                trace=trace,
                query_log=list(oracle.log),
            )

        # W2：单头消融复制分前 2k 个候选，按实测单头降幅（同降幅按复制分名次）取前 k 个核实
        single_deltas: dict[tuple[int, int], float] = {}
        single_lds: dict[tuple[int, int], np.ndarray] = {}
        for c in candidates:
            c_ld_vec = oracle.query((c,))
            single_lds[c] = c_ld_vec
            single_deltas[c] = base_ld - float(c_ld_vec.mean())

        sorted_cands = sorted(candidates, key=lambda c: (-single_deltas[c], cand_rank[c]))
        w2_set = sorted_cands[:k_eff]
        w2_ld_vec = oracle.query(w2_set)
        w2_ld = float(w2_ld_vec.mean())
        w2_delta = base_ld - w2_ld
        last_set, last_delta = list(w2_set), w2_delta
        w2_success = (
            w2_delta >= delta_star
            if accept is None
            else bool(accept(w2_set, w2_ld_vec))
        )
        trace.append(
            {
                "stage": "W2",
                "delta": w2_delta,
                "success": w2_success,
                "n_queries": oracle.n_queries,
            }
        )
        if w2_success:
            return MethodResult(
                method="weight_score",
                s=oracle.s_max,
                seed=None,
                success=True,
                n_queries=oracle.n_queries,
                final_set=[head_str(h) for h in w2_set],
                final_delta=w2_delta,
                stage="W2",
                trace=trace,
                query_log=list(oracle.log),
            )

        # W3：在前 2k 候选内贪心加头；第 1 轮直接复用 W2 的单头结果（若单头已达标直接成功）
        best_c1 = sorted_cands[0]
        best_d1 = single_deltas[best_c1]
        w3_r1_success = (
            best_d1 >= delta_star
            if accept is None
            else bool(accept((best_c1,), single_lds[best_c1]))
        )
        if w3_r1_success:
            trace.append(
                {
                    "stage": "W3",
                    "round": 1,
                    "added": head_str(best_c1),
                    "delta": best_d1,
                    "success": True,
                    "n_queries": oracle.n_queries,
                }
            )
            return MethodResult(
                method="weight_score",
                s=oracle.s_max,
                seed=None,
                success=True,
                n_queries=oracle.n_queries,
                final_set=[head_str(best_c1)],
                final_delta=best_d1,
                stage="W3",
                trace=trace,
                query_log=list(oracle.log),
            )

        selected = [best_c1]
        selected_set = {best_c1}
        last_set = list(selected)
        last_delta = best_d1
        trace.append(
            {
                "stage": "W3",
                "round": 1,
                "added": head_str(best_c1),
                "delta": best_d1,
                "n_queries": oracle.n_queries,
            }
        )

        # 第 2..k 轮按复制分名次顺序尝试加入剩余候选，同降幅取复制分靠前者
        for round_idx in range(2, k_eff + 1):
            best_c: tuple[int, int] | None = None
            best_d = -math.inf
            for c in candidates:
                if c in selected_set:
                    continue
                cand = (*selected, c)
                ld_vec = oracle.query(cand)
                ld = float(ld_vec.mean())
                d = base_ld - ld
                if (d >= delta_star) if accept is None else bool(accept(cand, ld_vec)):
                    trace.append(
                        {
                            "stage": "W3",
                            "round": round_idx,
                            "added": head_str(c),
                            "delta": d,
                            "success": True,
                            "n_queries": oracle.n_queries,
                        }
                    )
                    return MethodResult(
                        method="weight_score",
                        s=oracle.s_max,
                        seed=None,
                        success=True,
                        n_queries=oracle.n_queries,
                        final_set=[head_str(x) for x in cand],
                        final_delta=d,
                        stage="W3",
                        trace=trace,
                        query_log=list(oracle.log),
                    )
                if d > best_d:
                    best_d = d
                    best_c = c

            if best_c is None:
                break
            selected.append(best_c)
            selected_set.add(best_c)
            last_set = list(selected)
            last_delta = best_d
            trace.append(
                {
                    "stage": "W3",
                    "round": round_idx,
                    "added": head_str(best_c),
                    "delta": best_d,
                    "n_queries": oracle.n_queries,
                }
            )

        return MethodResult(
            method="weight_score",
            s=oracle.s_max,
            seed=None,
            success=False,
            n_queries=oracle.n_queries,
            final_set=[head_str(x) for x in last_set],
            final_delta=last_delta,
            stage="fail",
            trace=trace,
            query_log=list(oracle.log),
        )
    except BudgetExhausted:
        return MethodResult(
            method="weight_score",
            s=oracle.s_max,
            seed=None,
            success=False,
            n_queries=oracle.n_queries,
            final_set=[head_str(x) for x in last_set],
            final_delta=last_delta,
            stage="fail",
            trace=trace,
            query_log=list(oracle.log),
        )


__all__ = [
    "BudgetExhausted",
    "QueryOracle",
    "IOIOracle",
    "SyntheticOracle",
    "MethodResult",
    "scan_topk",
    "scan_greedy",
    "group_split",
    "weight_score",
]
