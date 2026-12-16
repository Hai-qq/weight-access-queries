"""隐藏分组查询的精确动态规划、界和采样定位模拟。"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import cache, lru_cache
from itertools import combinations
from math import comb, factorial, prod
from time import monotonic
from typing import Callable
from zlib import compress

import numpy as np


def _choose(a: int, b: int) -> int:
    return comb(a, b) if 0 <= b <= a else 0


def _validate(U: int, r: int, d: int, s: int) -> None:
    if U < 1 or r < 1 or not 0 <= d <= U or not r * d <= s <= r * U:
        raise ValueError("需满足 U、r ≥ 1，0 ≤ d ≤ U，rd ≤ s ≤ rU")


def _masks(units: tuple[int, ...], size: int) -> tuple[int, ...]:
    return tuple(sum(1 << unit for unit in group) for group in combinations(units, size))


def enumerate_partitions(U: int, r: int) -> np.ndarray:
    """每行一个带标签划分，第 w 列是 R_w 的单元位图。"""
    if U < 1 or r < 1 or U * r > 63:
        raise ValueError("枚举需要 1 ≤ rU ≤ 63 且 U、r 为正")

    def visit(units: tuple[int, ...]):
        if len(units) == r:
            yield (sum(1 << unit for unit in units),)
            return
        for group in combinations(units, r):
            group_mask = sum(1 << unit for unit in group)
            remaining = tuple(unit for unit in units if not group_mask & (1 << unit))
            for tail in visit(remaining):
                yield (group_mask, *tail)

    total = factorial(U * r) // factorial(r) ** U
    values = (mask for partition in visit(tuple(range(U * r))) for mask in partition)
    return np.fromiter(values, dtype=np.uint64, count=total * U).reshape(total, U)


def bound_first_signal(U: int, r: int, s: int, T: int) -> float:
    return float(min(1, Fraction((T + 1) * U * _choose(s, r), _choose(r * U, r))))


def genie_terms(U: int, r: int, d: int, s: int, T: int) -> tuple[Fraction, ...]:
    """按 m=1,…,U 返回未截断的 B_m(T)。"""
    label_choices = _choose(U, d)
    multiplier = Fraction(1)
    terms = []
    for j in range(U):
        multiplier *= Fraction((T + 1) * (U - j) * _choose(s, r), (j + 1) * _choose(r * (U - j), r))
        terms.append(Fraction(_choose(j, d), label_choices) + multiplier)
    return tuple(terms)


def bound_genie(U: int, r: int, d: int, s: int, T: int) -> tuple[float, int]:
    terms = genie_terms(U, r, d, s, T)
    index = min(range(U), key=terms.__getitem__)
    return float(min(1, terms[index])), index + 1


def expected_lower_bound(U: int, r: int, d: int, s: int) -> Fraction:
    _validate(U, r, d, s)
    lower_bound = Fraction()
    T = 0
    while (bound := min(genie_terms(U, r, d, s, T))) < 1:
        lower_bound += 1 - bound
        T += 1
    return lower_bound


def upper_bound_sample_localize(U: int, r: int, d: int, s: int) -> Fraction:
    _validate(U, r, d, s)
    if d == 0:
        return Fraction(1)
    sampling = Fraction()
    for g in range(1, U + 1):
        q = min(s, r * g)
        hit_numerator = sum(
            (-1) ** (j + 1) * _choose(g, j) * _choose(r * (g - j), q - r * j)
            for j in range(1, g + 1)
        )
        probability = Fraction(hit_numerator, _choose(r * g, q))
        reached = 1 - Fraction(_choose(U - g, d), _choose(U, d))
        sampling += reached / probability
    localization = Fraction(r * (s - 1).bit_length() * d * (U + 1), d + 1)
    return sampling + localization + 1


@cache
def first_hit_relaxation(U: int, r: int, d: int, s: int, n_max: int) -> tuple[Fraction, ...]:
    """独立的概率上界。首个非空响应免费给出组内单元，并放宽后续先验。"""
    if d == 0 or d == U:
        return (Fraction(0),) + (Fraction(1),) * n_max
    by_size = []
    for q in range(r, s + 1):
        events = []
        contains = Fraction(1)
        for found in range(1, min(U, q // r) + 1):
            remaining = U - found
            q_left = q - found * r
            contains *= Fraction(_choose(q_left + r, r), _choose((remaining + 1) * r, r))
            no_extra = Fraction(
                sum((-1) ** j * _choose(remaining, j) * _choose((remaining - j) * r, q_left - j * r)
                    for j in range(remaining + 1)),
                _choose(remaining * r, q_left),
            )
            for targets_found in range(max(0, found - (U - d)), min(d, found) + 1):
                weight = _choose(d, targets_found) * _choose(U - d, found - targets_found) * contains
                if targets_found == d:
                    continuation = (Fraction(q == r * d),) + (Fraction(1),) * n_max
                else:
                    continuation = first_hit_relaxation(remaining, r, d - targets_found, min(s, r * remaining), n_max)
                events.append((weight, no_extra, continuation))
        by_size.append(events)

    bounds = [Fraction(0)]
    for remaining_queries in range(n_max):
        if bounds[-1] == 1:
            break
        contribution = max(
            sum(weight * min(no_extra, continuation[remaining_queries]) for weight, no_extra, continuation in events)
            for events in by_size
        )
        bounds.append(min(Fraction(1), bounds[-1] + contribution))
    return (*bounds, *(Fraction(1),) * (n_max + 1 - len(bounds)))


def simulate_sample_localize(
    U: int, r: int, d: int, s: int, rng: np.random.Generator, n_runs: int,
    *, on_query: Callable[[int, int], None] | None = None,
) -> np.ndarray:
    """返回各试次首次提交 G 的查询数。回调接收查询与 G 的单元位图。"""
    _validate(U, r, d, s)
    units = tuple(range(r * U))
    counts = np.empty(n_runs, dtype=np.int64)

    def trial() -> int:
        shuffled = rng.permutation(len(units)).tolist()
        groups = tuple(sum(1 << unit for unit in shuffled[w * r:(w + 1) * r]) for w in range(U))
        remaining = list(units)
        active = set(range(U))
        targets = set(range(d))
        goal = sum(groups[:d])
        located_goal = 0
        queries = 0

        def query(mask: int) -> int:
            nonlocal queries
            queries += 1
            if on_query is not None:
                on_query(mask, goal)
            return sum(1 << w for w, group in enumerate(groups) if mask & group == group)

        def succeeds(mask: int, response: int) -> bool:
            target_labels = (1 << d) - 1
            return mask.bit_count() == r * d and response & target_labels == target_labels

        while targets:
            q = min(s, len(remaining))
            sample = sorted(rng.choice(remaining, q, replace=False).tolist()) if q < len(remaining) else remaining
            prefixes = [0]
            for unit in sample:
                prefixes.append(prefixes[-1] | (1 << unit))
            response = query(prefixes[-1])
            if succeeds(prefixes[-1], response):
                return queries
            hits = {w for w in active if response & (1 << w)}
            removed = 0
            for w in sorted(targets if targets <= hits else hits):
                known = 0
                upper = q
                for _ in range(r):
                    lower = 1
                    while lower < upper:
                        middle = (lower + upper) // 2
                        probe = prefixes[middle] | known
                        response = query(probe)
                        if succeeds(probe, response):
                            return queries
                        if response & (1 << w):
                            upper = middle
                        else:
                            lower = middle + 1
                    known |= 1 << sample[upper - 1]
                    upper -= 1
                removed |= known
                active.remove(w)
                if w in targets:
                    targets.remove(w)
                    located_goal |= known
            if removed:
                remaining = [unit for unit in remaining if not removed & (1 << unit)]
        query(located_goal)
        return queries

    for run in range(n_runs):
        counts[run] = trial()
    return counts


def effective_query_size(U: int, r: int, d: int, s: int, feedback: str) -> int:
    """去掉必然只给出常量反馈且无法成功的最大查询尺寸。"""
    if feedback == "binary":
        return min(s, max(r * d, r * U - U))
    if feedback == "labels":
        return min(s, max(r * d, r * U - 1))
    raise ValueError("feedback 必须是 labels 或 binary")


def _bitmap(values: np.ndarray) -> int:
    return int.from_bytes(np.packbits(values, bitorder="little").tobytes(), "little")


def validate_success_prefix(counts: list[int], total: int, goal_count: int) -> None:
    """检查均匀根先验下的概率前缀格式和确定性下界。"""
    mass, remainder = divmod(total, goal_count)
    if remainder or (counts and counts[0] != mass) or any(
        type(count) is not int or not min(n, goal_count) * mass <= count <= total
        for n, count in enumerate(counts, 1)
    ) or any(first > second for first, second in zip(counts, counts[1:])):
        raise ValueError("已有概率前缀的计数与当前查询空间不一致")


class SolveTimeout(Exception):
    """达到本次求解的截止时间。"""


@dataclass(frozen=True, slots=True)
class _Action:
    query: int
    hits: int
    departure: int
    children: tuple[int, ...] | None


class ExactDP:
    """缓存条件信念，目标函数都用隐藏划分的整数计数。"""

    def __init__(self, U: int, r: int, d: int, s: int, feedback: str, *, deadline: float | None = None):
        _validate(U, r, d, s)
        self.deadline = deadline
        self.H = r * U
        self.k = r * d
        self.feedback = feedback
        self.s = effective_query_size(U, r, d, s, feedback)
        self.units = tuple(range(self.H))
        self.visited: set[int | bytes] = set()
        self.success_cache: dict[tuple[int | bytes, int], int] = {}
        self._success_ceiling: dict[tuple[int | bytes, int], int] = {}
        self._longest_horizon: dict[int | bytes, int] = {}
        self._raw_state_keys: dict[int, int | bytes] = {}
        self.expected_cache: dict[int | bytes, int] = {}
        self._expected_floor: dict[int | bytes, int] = {}
        self.best_action: dict[int | bytes, tuple[int, _Action]] = {}
        self._certain_action: dict[int | bytes, tuple[int, _Action]] = {}
        self.phase = "precompute"
        self._check_time()

        # binary 下目标标签内、非目标标签内的重排在所有查询上等价。
        full_partitions = enumerate_partitions(U, r)
        self._check_time()
        partitions = full_partitions
        if feedback == "binary":
            keep = np.ones(len(partitions), dtype=bool)
            for start, stop in ((0, d), (d, U)):
                for w in range(start + 1, stop):
                    keep &= partitions[:, w - 1] < partitions[:, w]
            partitions = partitions[keep]
        self.partitions = partitions
        self.total = len(partitions)
        self.full = (1 << self.total) - 1
        goal_masks = np.bitwise_or.reduce(partitions[:, :d], axis=1, initial=np.uint64(0))
        self.goals = goal_masks.tolist()
        target_masks = _masks(self.units, self.k)
        self.goal_beliefs = {mask: _bitmap(goal_masks == mask) for mask in target_masks}
        if self.H > 9:
            target_index = np.zeros(1 << self.H, dtype=np.int32)
            target_index[list(target_masks)] = np.arange(len(target_masks))
            self._goal_ids = target_index[goal_masks]
        self.possible_queries = tuple(
            mask for size in range(r, self.s + 1)
            if feedback == "labels" or size <= self.H - U or size == self.k
            for mask in _masks(self.units, size)
        )
        self.root_queries = tuple(mask for mask in self.possible_queries if mask & (mask + 1) == 0)
        label_dtype = np.uint8 if U <= 8 else np.uint64
        self._labels = 1 << np.arange(U, dtype=label_dtype)

        # 用紧凑组标签编码查找重编号后的划分。binary 使用每个等价类的同一下标。
        self._bits = max(1, (U - 1).bit_length())
        self._digits = (1 << self._bits) - 1
        if self.H * self._bits > 32:
            raise ValueError("精确求解器的划分编码需要至多 32 位")
        self._subset_codes = np.zeros(1 << self.H, dtype=np.uint32)
        for unit in self.units:
            split = 1 << unit
            self._subset_codes[split:2 * split] = self._subset_codes[:split] | (1 << (unit * self._bits))
        label_codes = np.arange(U, dtype=np.uint32)
        self._codes = self._subset_codes[partitions] @ label_codes
        codes = self._subset_codes[full_partitions] @ label_codes
        if feedback == "binary":
            marked = full_partitions.copy()
            marked[:, :d].sort(axis=1)
            marked[:, d:].sort(axis=1)
            code_order = np.argsort(self._codes)
            marked_codes = self._subset_codes[marked] @ label_codes
            indices = code_order[np.searchsorted(self._codes[code_order], marked_codes)]
        else:
            indices = np.arange(self.total)
        if self.H * self._bits <= 24:
            self._code_lookup = np.empty(1 << (self.H * self._bits), dtype=np.int32)
            self._code_lookup[codes] = indices
        else:
            code_order = np.argsort(codes)
            self._code_lookup = None
            self._sorted_codes = codes[code_order]
            self._sorted_indices = indices[code_order]

        self._n_bytes = (self.total + 7) // 8
        self._unit_beliefs = tuple(
            tuple(_bitmap((partitions[:, w] & (1 << unit)) != 0) for w in range(U))
            if feedback == "labels" else (_bitmap((goal_masks & (1 << unit)) != 0),)
            for unit in self.units
        )
        self._pair_beliefs = {
            (i, j): tuple(
                _bitmap(np.any((partitions[:, start:stop] & pair) == pair, axis=1))
                for start, stop in ((0, d), (d, U))
            )
            for i, j in combinations(self.units, 2)
            for pair in ((1 << i) | (1 << j),)
        }
        self._response = lru_cache(maxsize=None if self.H <= 9 else 256)(self._response)
        self._permutation = lru_cache(maxsize=max(8, min(1024, 12_000_000 // (4 * self.total))))(
            self._permutation
        )
        self._canonical = lru_cache(maxsize=max(256, min(100_000, 16_000_000 // self._n_bytes)))(self._canonical)
        self._profiles = lru_cache(maxsize=max(256, min(100_000, 12_000_000 // self._n_bytes)))(self._profiles)
        self._state_key = lru_cache(maxsize=max(256, min(1024, 8_000_000 // self._n_bytes)))(self._state_key)
        self._policy_cost = lru_cache(maxsize=max(256, min(16_000, 8_000_000 // self._n_bytes)))(self._policy_cost)
        self._actions = lru_cache(maxsize=max(8, min(1024, 12_000_000 // (self._n_bytes * 20))))(self._actions)
        self._query_orbits = lru_cache(maxsize=256)(self._query_orbits)
        if self.H <= 9:
            for mask in self.possible_queries:
                self._check_time()
                self._response(mask)
        self._check_time()

    @property
    def state_count(self) -> int:
        return len(self.visited)

    def _check_time(self) -> None:
        if self.deadline is not None and monotonic() >= self.deadline:
            raise SolveTimeout

    def _state_key(self, belief: int) -> int | bytes:
        # 大实例把规范位图无损压缩后再放入长期缓存。
        if self.H <= 9:
            return belief
        return compress(belief.to_bytes((belief.bit_length() + 7) // 8, "little"), level=1)

    def _response(self, mask: int) -> tuple[int, ...]:
        contained = (self.partitions & mask) == self.partitions
        remaining = self.full ^ self.goal_beliefs.get(mask, 0)
        if self.feedback == "binary":
            positive = _bitmap(np.any(contained, axis=1)) & remaining
            return positive, remaining ^ positive
        labels = contained @ self._labels
        present = np.flatnonzero(np.bincount(labels.astype(np.intp, copy=False)))
        return tuple(
            bits for label in present
            if (bits := _bitmap(labels == label) & remaining)
        )

    def _permuted_codes(self, permutation: tuple[int, ...], codes: np.ndarray) -> np.ndarray:
        transformed = np.zeros_like(codes)
        fixed = sum(self._digits << (old * self._bits) for old, new in enumerate(permutation) if old == new)
        transformed |= codes & fixed
        for old, new in enumerate(permutation):
            if old != new:
                transformed |= ((codes >> (old * self._bits)) & self._digits) << (new * self._bits)
        if self._code_lookup is not None:
            return self._code_lookup[transformed]
        return self._sorted_indices[np.searchsorted(self._sorted_codes, transformed)]

    def _permutation(self, permutation: tuple[int, ...]) -> np.ndarray:
        return self._permuted_codes(permutation, self._codes)

    def _indices(self, belief: int) -> np.ndarray:
        packed = np.frombuffer(belief.to_bytes((belief.bit_length() + 7) // 8, "little"), dtype=np.uint8)
        return np.flatnonzero(np.unpackbits(packed, bitorder="little"))

    def _canonical(self, belief: int) -> tuple[int, tuple[tuple[int, ...], ...]]:
        if belief == self.full:
            return belief, (self.units,)

        # 颜色按不变量排序，再用带权的同组关系统计逐步细分。
        colors: dict[tuple[int, ...], list[int]] = {}
        for unit, memberships in enumerate(self._unit_beliefs):
            color = tuple((belief & members).bit_count() for members in memberships)
            colors.setdefault(color, []).append(unit)
        cells = tuple(tuple(colors[color]) for color in sorted(colors))
        indices = self._indices(belief)
        buffer = np.zeros(self.total, dtype=bool)

        def transform(order: tuple[int, ...]) -> int:
            if order == self.units:
                return belief
            if self.H <= 9 or len(indices) * 4 >= self.total:
                mapped = self._permutation(order)[indices]
            else:
                mapped = self._permuted_codes(order, self._codes[indices])
            buffer[mapped] = True
            result = _bitmap(buffer)
            buffer[mapped] = False
            return result

        pair_colors = {}
        if any(len(cell) > 1 for cell in cells):
            for (i, j), memberships in self._pair_beliefs.items():
                color = tuple((belief & members).bit_count() for members in memberships)
                pair_colors[i, j] = pair_colors[j, i] = color
            for unit in self.units:
                pair_colors[unit, unit] = (-1, -1)

        def refine(groups: tuple[tuple[int, ...], ...]) -> tuple[tuple[int, ...], ...]:
            while True:
                refined = []
                for cell in groups:
                    if len(cell) == 1:
                        refined.append(cell)
                        continue
                    splits: dict[tuple, list[int]] = {}
                    for unit in cell:
                        signature = tuple(tuple(sorted(pair_colors[unit, other] for other in others)) for others in groups)
                        splits.setdefault(signature, []).append(unit)
                    refined.extend(tuple(splits[key]) for key in sorted(splits))
                if len(refined) == len(groups):
                    return tuple(refined)
                groups = tuple(refined)

        cells = refine(cells)
        # 只有单元对换确实保持整个位图不变时，才把它们视为可互换。
        twins: list[list[int]] = []
        twin_ids = [0] * self.H
        for cell in cells:
            offset = len(twins)
            for unit in cell:
                for index in range(offset, len(twins)):
                    other = twins[index][0]
                    swap = list(self.units)
                    swap[unit], swap[other] = other, unit
                    if transform(tuple(swap)) == belief:
                        twins[index].append(unit)
                        twin_ids[unit] = index
                        break
                else:
                    twin_ids[unit] = len(twins)
                    twins.append([unit])

        def minimize(groups: tuple[tuple[int, ...], ...]) -> tuple[int, tuple[int, ...]]:
            self._check_time()
            for index, cell in enumerate(groups):
                representatives = {}
                for unit in cell:
                    representatives.setdefault(twin_ids[unit], unit)
                if len(representatives) > 1:
                    return min(
                        minimize(refine((*groups[:index], (unit,), tuple(x for x in cell if x != unit), *groups[index + 1:])))
                        for unit in representatives.values()
                    )
            order = [0] * self.H
            for new, old in enumerate(unit for cell in groups for unit in cell):
                order[old] = new
            permutation = tuple(order)
            return transform(permutation), permutation

        canonical, order = minimize(cells)
        blocks = tuple(sorted(tuple(sorted(order[unit] for unit in cell)) for cell in twins if len(cell) > 1))
        return canonical, blocks

    def _query_orbits(self, blocks: tuple[tuple[int, ...], ...]) -> tuple[int, ...]:
        forbidden = tuple(((1 << a) | (1 << b), 1 << b) for cell in blocks for a, b in zip(cell, cell[1:]))
        return tuple(mask for mask in self.possible_queries if all(mask & pair != later for pair, later in forbidden))

    def _known_units(self, belief: int) -> int:
        if self.feedback == "binary":
            return 0
        first = (belief & -belief).bit_length() - 1
        known = 0
        for w, mask in enumerate(self.partitions[first].tolist()):
            if all(belief & self._unit_beliefs[unit][w] == belief for unit in self.units if mask & (1 << unit)):
                known |= mask
        return known

    def _split(self, belief: int, query: int) -> tuple[int, tuple[int, ...]]:
        hit = belief & self.goal_beliefs.get(query, 0)
        misses = tuple(sorted(part for branch in self._response(query) if (part := belief & branch)))
        return hit, misses

    def _children(self, belief: int, action: _Action) -> tuple[int, ...]:
        if action.children is not None:
            return action.children
        return tuple(sorted(self._split(belief, action.query)[1], key=int.bit_count, reverse=True))

    def _actions(self, belief: int, blocks: tuple[tuple[int, ...], ...]) -> tuple[_Action, ...]:
        self._check_time()
        size = belief.bit_count()
        queries = self.root_queries if belief == self.full else self._query_orbits(blocks)
        known = self._known_units(belief)
        actions = []
        keys: dict[tuple, list[int]] = {}
        for index, mask in enumerate(queries):
            if index % 64 == 0:
                self._check_time()
            hit = belief & self.goal_beliefs.get(mask, 0)
            if not hit and mask & known:
                continue
            hit, misses = self._split(belief, mask)
            if not hit and len(misses) == 1:
                continue
            if self.H <= 9:
                key = hit, misses
                if key in keys:
                    continue
            else:
                key = (hash(hit), *(hash(child) for child in misses))
                if any(self._split(belief, other) == (hit, misses) for other in keys.get(key, ())):
                    continue
            keys.setdefault(key, []).append(mask)
            children = tuple(sorted(misses, key=int.bit_count, reverse=True))
            departure = size - (children[0].bit_count() if children else 0)
            actions.append(_Action(mask, hit.bit_count(), departure, children if self.H <= 9 else None))
        return tuple(sorted(actions, key=lambda action: (action.departure, action.hits), reverse=True))

    def _profiles(self, belief: int) -> tuple[int, ...]:
        if belief.bit_count() * 4 < len(self.goal_beliefs):
            remaining = belief
            masses = []
            while remaining:
                first = (remaining & -remaining).bit_length() - 1
                matches = remaining & self.goal_beliefs[self.goals[first]]
                masses.append(matches.bit_count())
                remaining ^= matches
        elif self.H > 9:
            counts = np.bincount(self._goal_ids[self._indices(belief)])
            masses = counts[counts != 0].tolist()
        else:
            masses = [count for states in self.goal_beliefs.values() if (count := (belief & states).bit_count())]
        return tuple(sorted(masses, reverse=True))

    def _expand(self, belief: int) -> tuple[int, tuple[tuple[int, ...], ...]]:
        self._check_time()
        canonical, blocks = self._canonical(belief)
        state = self._state_key(canonical)
        if self.H <= 9 and len(self._raw_state_keys) < 80_000:
            self._raw_state_keys[belief] = state
        self.visited.add(state)
        return canonical, blocks

    def _success(self, belief: int, n: int, threshold: int = -1) -> int:
        # 阈值允许返回不超过阈值的上界。高于阈值时，返回值一定精确。
        masses = self._profiles(belief)
        if n == 1:
            return masses[0]
        size = belief.bit_count()
        if n >= len(masses):
            return size
        belief, blocks = self._expand(belief)
        state = self._state_key(belief)
        self._longest_horizon[state] = max(n, self._longest_horizon.get(state, 0))
        certain = self._certain_action.get(state)
        if certain is not None and n >= certain[0]:
            return size
        key = state, n
        if key in self.success_cache:
            return self.success_cache[key]
        if self._success_ceiling.get(key, size) <= threshold:
            return self._success_ceiling.get(key, size)
        actions = self._actions(belief, blocks)
        incumbent = max(sum(masses[:n]), self.success_cache.get((state, n - 1), 0))
        best = max(incumbent, threshold)
        ceiling = min(size, n * actions[0].departure)
        previous = self.best_action.get(state)
        if previous is not None:
            actions = (previous[1], *(action for action in actions if action != previous[1]))
        for action in actions:
            if best >= ceiling:
                break
            attainable = size
            for child in self._children(belief, action):
                child_size = child.bit_count()
                needed = best - (attainable - child_size)
                attainable -= child_size - self._success(child, n - 1, needed)
                if attainable <= best:
                    break
            if attainable > best:
                best = attainable
                if previous is None or n >= previous[0]:
                    self.best_action[state] = n, action
                if best == size:
                    self._certain_action[state] = n, action
        if best > incumbent and best == threshold:
            self._success_ceiling[key] = min(ceiling, threshold)
            return self._success_ceiling[key]
        self.success_cache[key] = best
        return best

    def _known_state_key(self, belief: int) -> int | bytes:
        if self.H <= 9:
            return self._raw_state_keys.get(belief, belief)
        return self._state_key(belief)

    def _lower_cost(self, belief: int) -> int:
        size = belief.bit_count()
        lower = 2 * size - self._profiles(belief)[0]
        state = self._known_state_key(belief)
        upper = size
        for horizon in range(self._longest_horizon.get(state, 1), 1, -1):
            key = state, horizon
            score = self.success_cache.get(key)
            if score is None:
                score = self._success_ceiling.get(key, size)
            upper = min(upper, score)
            lower += size - upper
        return max(lower, self._expected_floor.get(state, 0))

    def _policy_cost(self, belief: int) -> int:
        """沿概率 DP 已找到的必胜动作，计算一个可行策略的总查询数。"""
        masses = self._profiles(belief)
        direct = sum(n * mass for n, mass in enumerate(masses, 1))
        if len(masses) <= 2:
            return direct
        canonical, _ = self._canonical(belief)
        certain = self._certain_action.get(self._state_key(canonical))
        if certain is None:
            return direct
        return min(direct, belief.bit_count() + sum(self._policy_cost(child) for child in self._children(canonical, certain[1])))

    def _expected(self, belief: int, cutoff: int | None = None) -> int:
        masses = self._profiles(belief)
        direct = sum(n * mass for n, mass in enumerate(masses, 1))
        if len(masses) <= 2:
            return direct
        belief, blocks = self._expand(belief)
        state = self._state_key(belief)
        if state in self.expected_cache:
            return self.expected_cache[state]
        size = belief.bit_count()
        incumbent = self._policy_cost(belief) if state in self._certain_action else direct
        lower = self._lower_cost(belief)
        if cutoff is not None and cutoff <= lower:
            return lower
        best = min(incumbent, cutoff) if cutoff is not None else incumbent
        if best > lower:
            actions = self._actions(belief, blocks)
            # 沿固定默认响应路径，每次至多排除这么多当前信念中的划分。
            departure_lower = sum(range(size, 0, -actions[0].departure))
            lower = max(lower, departure_lower)
            hopeful = []
            for action in actions:
                children = self._children(belief, action)
                child_lowers = tuple(self.expected_cache.get(self._known_state_key(child)) or self._lower_cost(child) for child in children)
                estimate = size + sum(child_lowers)
                if estimate < best:
                    hopeful.append((estimate, action, child_lowers))
            hopeful.sort(key=lambda item: item[0])
            for estimate, action, child_lowers in hopeful:
                if best == lower or estimate >= best:
                    break
                for child, child_lower in zip(self._children(belief, action), child_lowers):
                    estimate += self._expected(child, best - estimate + child_lower) - child_lower
                    if estimate >= best:
                        break
                best = min(best, estimate)
        if best == incumbent or best != cutoff:
            self.expected_cache[state] = best
        else:
            # 该分支不能改善调用方的可行策略，留住已证明的代价下界以供后续剪枝。
            self._expected_floor[state] = max(best, lower)
        return best

    def success_count(self, n: int) -> int:
        if n < 1:
            raise ValueError("查询次数 n 必须为正")
        self.phase = f"P*({n})"
        self.visited.add(self._state_key(self.full))
        return self._success(self.full, n)

    def restore_success_prefix(self, counts: list[int], *, witness_seconds: float = 0) -> None:
        """复用同一查询空间已证明的根信念概率，可限时恢复一个可行策略。"""
        if not counts:
            return
        validate_success_prefix(counts, self.total, len(self.goal_beliefs))
        root = self._state_key(self.full)
        self._longest_horizon[root] = len(counts)
        for n, count in enumerate(counts, 1):
            if count == self.total:
                if witness_seconds > 0:
                    self.phase = f"P*({n}) 的必胜策略"
                    deadline = self.deadline
                    witness_deadline = monotonic() + witness_seconds
                    self.deadline = witness_deadline if deadline is None else min(deadline, witness_deadline)
                    try:
                        if self._success(self.full, n, self.total - 1) != self.total:
                            raise ValueError("已有必胜概率与当前查询空间不一致")
                    except SolveTimeout:
                        pass
                    finally:
                        self.deadline = deadline
                self.success_cache[root, n] = count
                break
            self.success_cache[root, n] = count

    def expected_value(self) -> Fraction:
        self.phase = "V*"
        self.visited.add(self._state_key(self.full))
        return Fraction(self._expected(self.full), self.total)


def solve_expected(U: int, r: int, d: int, s: int, feedback: str) -> tuple[Fraction, int]:
    solver = ExactDP(U, r, d, s, feedback)
    expected = solver.expected_value()
    return expected, solver.state_count


def solve_success_curve(U: int, r: int, d: int, s: int, feedback: str, n_max: int) -> list[float]:
    solver = ExactDP(U, r, d, s, feedback)
    return [solver.success_count(n) / solver.total for n in range(1, n_max + 1)]
