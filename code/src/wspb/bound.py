"""不看权重的编辑者精确盲改上限（记忆化动态规划）与相关指标。"""

from __future__ import annotations

from fractions import Fraction
import math


def _build_unique_cover_sets(
    success_sets: list[frozenset[int]],
    n_candidates: int,
) -> list[frozenset[int]]:
    """构造每个候选补丁的成功版本集合 T_a，去重并剪掉空集与被严格支配的集合。"""
    m = len(success_sets)
    if m == 0:
        raise ValueError("success_sets must be non-empty.")
    if n_candidates < 0:
        raise ValueError(f"n_candidates must be >= 0, got {n_candidates}.")

    # 按补丁聚合其覆盖的版本集合 T_a = {i : a in S_i}
    cover_by_action: dict[int, list[int]] = {}
    for v_idx, s_i in enumerate(success_sets):
        for a in s_i:
            if not (0 <= a < n_candidates):
                raise ValueError(
                    f"Candidate index {a} in success_sets[{v_idx}] out of range [0, {n_candidates})."
                )
            cover_by_action.setdefault(a, []).append(v_idx)

    # 等价补丁去重（T_a 完全相同的补丁对状态转移完全等价）
    unique_sets = list({frozenset(vs) for vs in cover_by_action.values() if vs})
    # 按集合大小降序排列，便于去支配与尽早触发上界剪枝
    unique_sets.sort(key=len, reverse=True)

    # 剪掉被其他 T_b 严格包含的 T_a（T_a ⊂ T_b 时选 T_b 总不劣于选 T_a）
    maximal: list[frozenset[int]] = []
    for t_a in unique_sets:
        if not any(t_a < t_b for t_b in maximal):
            maximal.append(t_a)
    return maximal


def _solve_dp(
    maximal_covers: list[frozenset[int]],
    all_versions: frozenset[int],
    q: int,
    memo: dict[tuple[frozenset[int], int], int],
) -> int:
    """精确 DP：返回在均匀先验下状态 C 剩余 q 次试改时最多能成功覆盖的版本数 W(C, q) = |C| * V(C, q)。"""

    def dp(remaining: frozenset[int], budget: int) -> int:
        n_rem = len(remaining)
        if n_rem == 0 or not maximal_covers:
            return 0

        key = (remaining, budget)
        cached = memo.get(key)
        if cached is not None:
            return cached

        if budget == 0:
            best = 0
            for t_a in maximal_covers:
                hit = len(remaining & t_a)
                if hit > best:
                    best = hit
                    if best == n_rem:
                        break
            memo[key] = best
            return best

        # 在当前状态上按交集去重，只保留能区分 remaining 的动作
        seen_hits: set[frozenset[int]] = set()
        best = 0
        for t_a in maximal_covers:
            hit_set = remaining & t_a
            if not hit_set or hit_set in seen_hits:
                continue
            seen_hits.add(hit_set)

            hit_count = len(hit_set)
            if hit_count == n_rem:
                best = n_rem
                break

            # 精确递推：W(C, q) = max_a [ |C ∩ T_a| + W(C \ T_a, q - 1) ]
            val = hit_count + dp(remaining - hit_set, budget - 1)
            if val > best:
                best = val
                if best == n_rem:
                    break

        memo[key] = best
        return best

    return dp(all_versions, q)


def blind_bound(success_sets: list[frozenset[int]], n_candidates: int, q: int) -> float:
    """计算不看权重的编辑者在 q 次二值反馈试改下的精确最高成功率 p*_blind(q)。"""
    if q < 0:
        raise ValueError(f"q must be >= 0, got {q}.")
    maximal_covers = _build_unique_cover_sets(success_sets, n_candidates)
    m = len(success_sets)
    if not maximal_covers:
        return 0.0

    all_versions = frozenset(range(m))
    memo: dict[tuple[frozenset[int], int], int] = {}
    covered = _solve_dp(maximal_covers, all_versions, q, memo)
    return covered / m


def blind_curve(
    success_sets: list[frozenset[int]],
    n_candidates: int,
    q_max: int,
) -> list[float]:
    """计算 q = 0, 1, ..., q_max 的精确盲改上限曲线。"""
    if q_max < 0:
        raise ValueError(f"q_max must be >= 0, got {q_max}.")
    maximal_covers = _build_unique_cover_sets(success_sets, n_candidates)
    m = len(success_sets)
    if not maximal_covers:
        return [0.0] * (q_max + 1)

    all_versions = frozenset(range(m))
    memo: dict[tuple[frozenset[int], int], int] = {}
    return [_solve_dp(maximal_covers, all_versions, q, memo) / m for q in range(q_max + 1)]


def query_equivalent(p_white: float, curve: list[float]) -> int | None:
    """返回最小的 q 使 curve[q] >= p_white；若全曲线均达不到则返回 None。"""
    for q, val in enumerate(curve):
        if val >= p_white:
            return q
    return None


def oracle_rate(success_sets: list[frozenset[int]]) -> float:
    """计算存在至少一个合格补丁的版本比例（看权重编辑者的理论上限）。"""
    if not success_sets:
        raise ValueError("success_sets must be non-empty.")
    return sum(1 for s in success_sets if len(s) > 0) / len(success_sets)


def _validate_symmetric_args(n_hidden: int, k: int, n_solutions: int) -> int:
    """校验对称解析上限参数并返回精确整数 C(n_hidden, k)。"""
    if isinstance(n_hidden, bool) or not isinstance(n_hidden, int) or n_hidden < 0:
        raise ValueError(f"n_hidden must be a non-negative int, got {n_hidden!r}.")
    if isinstance(k, bool) or not isinstance(k, int) or not (0 <= k <= n_hidden):
        raise ValueError(f"k must satisfy 0 <= k <= n_hidden ({n_hidden}), got {k!r}.")
    if isinstance(n_solutions, bool) or not isinstance(n_solutions, int) or n_solutions < 0:
        raise ValueError(f"n_solutions must be a non-negative int, got {n_solutions!r}.")
    return math.comb(n_hidden, k)


def blind_bound_symmetric(
    n_hidden: int,
    k: int,
    q: int,
    n_solutions: int = 1,
) -> float:
    """对称先验下的解析盲改上限：min(1, n_solutions * (q + 1) / C(H, k))。

    用 Python 精确整数计算组合数，避免大数溢出。
    """
    total = _validate_symmetric_args(n_hidden, k, n_solutions)
    if isinstance(q, bool) or not isinstance(q, int) or q < 0:
        raise ValueError(f"q must be a non-negative int, got {q!r}.")
    if n_solutions == 0:
        return 0.0
    num = n_solutions * (q + 1)
    if num >= total:
        return 1.0
    return float(Fraction(num, total))


def query_equivalent_symmetric(
    p_white: float,
    n_hidden: int,
    k: int,
    n_solutions: int = 1,
) -> int:
    """返回最小非负整数 q 使 blind_bound_symmetric(H, k, q, n_solutions) >= p_white；p_white=0 返回 0。

    用 Python 精确整数与有理数计算，支持任意大组合数不溢出。
    """
    total = _validate_symmetric_args(n_hidden, k, n_solutions)
    if not math.isfinite(p_white) or p_white < 0.0 or p_white > 1.0:
        raise ValueError(f"p_white must be finite and in [0, 1], got {p_white!r}.")
    if p_white == 0.0:
        return 0
    if n_solutions == 0:
        raise ValueError("n_solutions must be >= 1 when p_white > 0.")
    if p_white == 1.0:
        # 最小 q 使 n_solutions * (q + 1) >= C(H, k)
        return max(0, (total + n_solutions - 1) // n_solutions - 1)

    p_frac = Fraction(p_white)
    num = p_frac.numerator * total
    den = p_frac.denominator * n_solutions
    # m = ceil(p_white * C(H, k) / n_solutions)
    m = (num + den - 1) // den
    q = max(0, m - 1)

    # 浮点舍入边界修正（如 total=10、p_white=0.1 时 Fraction(0.1) 略大于 1/10，但 float(1/10) == 0.1）
    if total <= (1 << 52) and q > 0 and blind_bound_symmetric(n_hidden, k, q - 1, n_solutions) >= p_white:
        q -= 1
    return q
