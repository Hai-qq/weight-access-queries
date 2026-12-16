"""只用两区正确率搜索至多 k 个清零单元。"""

from __future__ import annotations

from itertools import combinations, count
from math import ceil, comb, exp

import numpy as np

from wspb.blackbox import OracleLike, TaskSpec
from wspb.patches import Patch

DEFAULT_ALGO = "tabu-medium"
ALGOS = (
    "tabu", "cem", "pair", "relink", "relink-target", "repair", "anneal", "tabu-short", "tabu-medium", "tabu-soft",
    "tabu-ranked",
)
_RELINK_WEIGHTS = {"relink": 1, "relink-target": 4}
_TABU_SETTINGS = {"tabu-short": (1, 0), "tabu-medium": (3, 0), "tabu-soft": (1, 4)}
_ENUMERATION_LIMIT = 512
_PLATEAU_MOVES = 3
_PLATEAU_WAIT = 24
_CEM_POPULATION = 128
_CEM_ELITES = 16
_CEM_UPDATE = 0.35
_CEM_RESET = 24
_SWAPS_PER_REMOVAL = 6
_DOUBLE_SWAP_TRIALS = 192
_ARCHIVE_SIZE = 8
_ARCHIVE_DISTANCE = 4


class _Solved(Exception):
    def __init__(self, units: tuple[int, ...]) -> None:
        self.units = units


class _BudgetExhausted(Exception):
    pass


def _members(mask: int) -> tuple[int, ...]:
    """从低位到高位取出集合元素，得到 Patch 所需的有序下标。"""
    units = []
    while mask:
        bit = mask & -mask
        units.append(bit.bit_length() - 1)
        mask ^= bit
    return tuple(units)


class _Search:
    def __init__(
        self, oracle: OracleLike, spec: TaskSpec, rng: np.random.Generator, budget: int, target_weight: int,
    ) -> None:
        self.oracle = oracle
        self.rng = rng
        self.remaining = budget - oracle.n_queries
        self.n = spec.n_hidden
        self.k = min(spec.k, self.n)
        self.bits = tuple(1 << unit for unit in range(self.n))
        self.n_target = int(np.count_nonzero(spec.target_mask))
        self.n_protect = spec.target_mask.size - self.n_target
        self.target_required = ceil(self.n_target * (spec.target_acc - 1e-12))
        self.protect_required = ceil(self.n_protect * (spec.protect_acc - 1e-12))
        self.target_weight = target_weight
        self.losses: dict[int, int] = {}
        self.best = 0

    def loss(self, mask: int) -> int:
        cached = self.losses.get(mask)
        if cached is not None:
            return cached
        if self.remaining <= 0:
            raise _BudgetExhausted
        patch = Patch(zero_units=_members(mask))
        result = self.oracle.query(patch)
        self.remaining -= 1
        assert isinstance(result, dict)
        if result["success"]:
            raise _Solved(patch.zero_units)
        target_correct = round(self.n_target * result["target_acc"])
        protect_correct = round(self.n_protect * result["protect_acc"])
        loss = self.target_weight * max(0, self.target_required - target_correct)
        loss += max(0, self.protect_required - protect_correct)
        self.losses[mask] = loss
        if loss < self.losses.get(self.best, loss):
            self.best = mask
        return loss

    def sample(self, size: int, mask: int = 0) -> int:
        available = [bit for bit in self.bits if not mask & bit]
        return sum(available[index] for index in self.rng.choice(len(available), size, replace=False))

    def enumerate(self) -> None:
        for size in range(self.k + 1):
            for bits in combinations(self.bits, size):
                self.loss(sum(bits))


def _fill(search: _Search, mask: int, sample_size: int | None = None) -> int:
    """逐个加入损失最小的单元，同分由候选顺序决定。"""
    available = [search.bits[i] for i in search.rng.permutation(search.n) if not mask & search.bits[i]]
    while mask.bit_count() < search.k:
        candidates = available
        if sample_size is not None and len(available) > sample_size:
            candidates = [available[i] for i in search.rng.choice(len(available), sample_size, replace=False)]
        chosen = min(candidates, key=lambda bit: search.loss(mask | bit))
        available.remove(chosen)
        mask |= chosen
    return mask


def _ordered_neighbors(search: _Search, mask: int, gains: np.ndarray | None) -> tuple[list[int], np.ndarray]:
    inside, outside = [], []
    for bit in search.bits:
        (inside if mask & bit else outside).append(bit)
    removed = [mask ^ bit for bit in inside]
    neighbors = [partial | bit for partial in removed for bit in outside]
    neighbors.extend(removed)
    if len(inside) < search.k:
        neighbors.extend(mask | bit for bit in outside)
    if gains is None or search.rng.random() < 0.25:
        return neighbors, search.rng.permutation(len(neighbors))

    drop_losses = [search.loss(partial) for partial in removed]
    add_losses = [-gains[bit.bit_length() - 1] for bit in outside]
    drop_ranks = np.searchsorted(sorted(drop_losses), drop_losses) / max(1, len(inside))
    add_ranks = np.searchsorted(sorted(add_losses), add_losses) / max(1, len(outside))
    ranks = [(drop_ranks[:, None] + add_ranks).ravel(), drop_ranks + 0.5]
    if len(inside) < search.k:
        ranks.append(add_ranks + 0.5)
    priority = np.concatenate(ranks) + search.rng.random(len(neighbors))
    return neighbors, np.argsort(priority)


def _descend(
    search: _Search,
    mask: int,
    visited: set[int],
    max_neighbors: int | None = None,
    tolerance: int = 0,
    gains: np.ndarray | None = None,
) -> int:
    """优先走首次改进，短暂等待后允许移到未访问的等损失点。"""
    current_loss = search.loss(mask)
    lowest_loss = current_loss
    plateau_moves = 0
    visited.add(mask)
    while search.remaining:
        sideways = None
        neighbors, indices = _ordered_neighbors(search, mask, gains)
        for attempt, index in enumerate(indices[:max_neighbors], start=1):
            candidate = neighbors[index]
            loss = search.loss(candidate)
            if loss < current_loss:
                if gains is not None:
                    gains *= 0.985
                    gains[list(_members(candidate & ~mask))] += 1
                mask, current_loss = candidate, loss
                if loss <= lowest_loss:
                    plateau_moves = 0
                    lowest_loss = loss
                break
            if (
                plateau_moves < _PLATEAU_MOVES and sideways is None
                and loss <= lowest_loss + tolerance and candidate not in visited
            ):
                sideways = candidate, loss
            if sideways is not None and attempt >= _PLATEAU_WAIT:
                mask, current_loss = sideways
                plateau_moves += 1
                break
        else:
            if sideways is None:
                return mask
            mask, current_loss = sideways
            plateau_moves += 1
        visited.add(mask)
    raise _BudgetExhausted


def _drop(search: _Search, mask: int, count: int) -> int:
    inside = _members(mask)
    chosen = search.rng.choice(len(inside), min(count, len(inside)), replace=False)
    return mask ^ sum(search.bits[inside[index]] for index in chosen)


def _pair_model(search: _Search) -> tuple[np.ndarray, np.ndarray]:
    """记录相对空集的单单元效应与二阶差分。"""
    empty_loss = search.loss(0)
    single = np.array([search.loss(bit) - empty_loss for bit in search.bits], dtype=float)
    interaction = np.zeros((search.n, search.n))
    for i, j in combinations(range(search.n), 2):
        diff = search.loss(search.bits[i] | search.bits[j]) - empty_loss - single[i] - single[j]
        interaction[i, j] = interaction[j, i] = diff
    return single, interaction


def _pair_fill(search: _Search, mask: int, model: tuple[np.ndarray, np.ndarray]) -> int:
    single, interaction = model
    noise = max(4.0, float(np.quantile(single, 0.75) - np.quantile(single, 0.25)) / 2)
    while mask.bit_count() < search.k:
        inside = list(_members(mask))
        # 二阶差分在两单元时精确。集合增大时取均值，减弱相同输入反复计错的叠加。
        marginal = single + interaction[inside].sum(axis=0) / max(1, len(inside))
        proposal = marginal - noise * search.rng.gumbel(size=search.n)
        proposal[inside] = np.inf
        mask |= search.bits[int(proposal.argmin())]
    return mask


def _iterated(
    search: _Search,
    *,
    pair_model: tuple[np.ndarray, np.ndarray] | None = None,
    neighbor_factor: int | None = None,
    tolerance: int = 0,
    ranked: bool = False,
) -> None:
    visited: set[int] = set()
    mask = _fill(search, 0, sample_size=48 if ranked else None) if pair_model is None else _pair_fill(search, 0, pair_model)
    gains = np.zeros(search.n) if ranked else None
    stalled = 0
    for restart in count():
        if not search.remaining:
            raise _BudgetExhausted
        before = search.remaining
        # 每四轮完整扫描一次，补查短扫描可能错过的移动。
        limit = search.n * neighbor_factor if neighbor_factor is not None and restart % 4 != 3 else None
        local_best = _descend(search, mask, visited, limit, tolerance, gains)
        stalled = stalled + 1 if before == search.remaining else 0
        if not search.remaining:
            raise _BudgetExhausted
        if stalled >= 8:
            return
        if restart % 8 == 7:
            mask = search.sample(search.k)
            continue

        anchor = local_best if restart % 4 == 2 else search.best
        width = (2, 3, 2, 4)[restart % 4]
        kept = _drop(search, anchor, width)
        if pair_model is not None:
            mask = _pair_fill(search, kept if restart % 4 != 3 else 0, pair_model)
        elif restart % 4 == 3 and anchor.bit_count() < search.n:
            start = kept | search.sample(1, anchor)
            mask = _fill(search, start, sample_size=24)
        else:
            # 加入不同的单元，尽量保持原集合大小。空集也能向外探索。
            size = min(max(1, anchor.bit_count() - kept.bit_count()), search.n - anchor.bit_count())
            mask = kept | search.sample(size, anchor)


def _cross_entropy(search: _Search) -> None:
    single = np.array([search.loss(bit) for bit in search.bits], dtype=float)
    spread = max(1.0, float(np.quantile(single, 0.75) - np.quantile(single, 0.25)))
    preference = np.exp(-np.clip((single - single.min()) / spread, 0, 2))
    initial = np.clip(search.k * preference / preference.sum(), 0.03, 0.95)
    prob = initial.copy()
    stale = 0
    empty_generations = 0
    while search.remaining:
        old_best, before = search.best, search.remaining
        logits = np.log(prob / (1 - prob))
        draws = logits + search.rng.gumbel(size=(_CEM_POPULATION, search.n))
        # 八分之一的样本试较小集合，其余取满 k 个。
        sizes = search.rng.integers(1, search.k + 1, size=_CEM_POPULATION // 8)
        candidates = np.argpartition(draws, search.n - search.k, axis=1)[:, -search.k:]
        smaller = np.argsort(draws[:len(sizes)], axis=1)
        population = {}
        for i, units in enumerate(candidates):
            if i < len(sizes):
                units = smaller[i, -sizes[i]:]
            mask = sum(search.bits[unit] for unit in units)
            population[mask] = search.loss(mask)
        elites = sorted(population, key=population.__getitem__)[:_CEM_ELITES]
        counts = np.zeros(search.n)
        for mask in elites:
            counts[list(_members(mask))] += 1
        prob = np.clip((1 - _CEM_UPDATE) * prob + _CEM_UPDATE * (counts / len(elites)), 0.03, 0.95)
        stale = stale + 1 if search.best == old_best else 0
        if stale == _CEM_RESET:
            prob = initial.copy()
            stale = 0
        empty_generations = empty_generations + 1 if before == search.remaining else 0
        if empty_generations >= 8:
            return


def _double_swap(search: _Search, mask: int) -> int | None:
    """用当前补丁附近的单交换损失排序，再实查双交换。"""
    removed = [search.bits[i] for i in _members(mask)]
    outside = [search.bits[i] for i in search.rng.permutation(search.n) if not mask & search.bits[i]]
    if min(len(removed), len(outside)) < 2:
        return None
    moves = {}
    for drop in removed:
        partial = mask ^ drop
        ranked = sorted(((bit, search.loss(partial | bit)) for bit in outside), key=lambda item: item[1])
        moves[drop] = ranked[:_SWAPS_PER_REMOVAL]
    predictions: dict[int, int] = {}
    for first, second in combinations(removed, 2):
        partial = mask ^ first ^ second
        for add_first, loss_first in moves[first]:
            for add_second, loss_second in moves[second]:
                if add_first == add_second:
                    continue
                candidate = partial | add_first | add_second
                score = loss_first + loss_second
                if score < predictions.get(candidate, score + 1):
                    predictions[candidate] = score

    current_loss = search.loss(mask)
    for candidate in sorted(predictions, key=predictions.__getitem__)[:_DOUBLE_SWAP_TRIALS]:
        if search.loss(candidate) < current_loss:
            return candidate
    return None


def _remember(search: _Search, archive: list[int], mask: int) -> None:
    loss = search.loss(mask)
    if archive:
        nearest = min(archive, key=lambda other: (mask ^ other).bit_count())
        if (mask ^ nearest).bit_count() <= _ARCHIVE_DISTANCE:
            if loss < search.loss(nearest):
                archive[archive.index(nearest)] = mask
            return
    archive.append(mask)
    if len(archive) > _ARCHIVE_SIZE:
        archive.remove(max(archive, key=search.loss))


def _link(search: _Search, mask: int, other: int) -> int:
    """在两个已有补丁间每步只走向对方，返回实测最好的中间点。"""
    best = mask
    best_loss = float("inf")
    while mask != other:
        surplus = _members(mask & ~other)
        missing = _members(other & ~mask)
        if surplus and missing:
            candidates = (mask ^ search.bits[u] ^ search.bits[v] for u in surplus for v in missing)
        else:
            candidates = (mask ^ search.bits[unit] for unit in surplus or missing)
        mask = min(candidates, key=search.loss)
        if mask != other and search.loss(mask) < best_loss:
            best, best_loss = mask, search.loss(mask)
    return best


def _relink(search: _Search) -> None:
    archive: list[int] = []
    visited: set[int] = set()
    checked: set[int] = set()
    mask = _fill(search, 0)
    stalled = restart = 0
    while search.remaining:
        before = search.remaining
        local_best = _descend(search, mask, visited)
        _remember(search, archive, local_best)
        if local_best not in checked:
            checked.add(local_best)
            better = _double_swap(search, local_best)
            if better is not None:
                mask = better
                continue
        stalled = stalled + 1 if before == search.remaining else 0
        if stalled >= 8:
            return

        restart += 1
        anchor = search.best if restart % 4 != 2 else local_best
        if restart % 8 == 0:
            mask = search.sample(search.k)
        elif restart % 4 == 2 and any(other != anchor for other in archive):
            others = [other for other in archive if other != anchor]
            other = others[int(search.rng.integers(len(others)))]
            linked = _link(search, anchor, other)
            kept = _drop(search, linked, 1)
            mask = kept | search.sample(min(1, search.n - linked.bit_count()), linked)
        else:
            width = (2, 3, 4)[restart % 3]
            kept = _drop(search, anchor, width)
            if anchor.bit_count() < search.n:
                kept |= search.sample(1, anchor)
            mask = _fill(search, kept, sample_size=24)


def _coordinate_descent(search: _Search, mask: int, visited: set[int]) -> int:
    """先查移除单元的损失，按优先顺序把一个位置重新选到最好。"""
    visited.add(mask)
    plateau = 0
    while search.remaining:
        loss = search.loss(mask)
        order = [search.bits[i] for i in search.rng.permutation(search.n)]
        partials = sorted((mask ^ bit for bit in order if mask & bit), key=search.loss)
        if mask.bit_count() < search.k:
            partials.insert(0, mask)
        for index, partial in enumerate(partials):
            candidates = [partial | bit for bit in order if not mask & bit]
            candidates.append(partial)
            best = min(candidates, key=search.loss)
            best_loss = search.loss(best)
            if best_loss < loss:
                mask, plateau = best, 0
                break
            if plateau < _PLATEAU_MOVES and index < 2 and best_loss == loss:
                equal = next((item for item in candidates if item not in visited and search.loss(item) == loss), None)
                if equal is not None:
                    mask, plateau = equal, plateau + 1
                    break
        else:
            return mask
        visited.add(mask)
    raise _BudgetExhausted


def _repair(search: _Search) -> None:
    visited: set[int] = set()
    mask = _fill(search, 0)
    stalled = 0
    for restart in count():
        if not search.remaining:
            raise _BudgetExhausted
        before = search.remaining
        local = _coordinate_descent(search, mask, visited)
        stalled = stalled + 1 if before == search.remaining else 0
        if stalled >= 8:
            return
        if restart % 8 == 7:
            kept = search.sample(search.k // 2)
        else:
            anchor = local if restart % 4 == 2 else search.best
            width = (2, 3, 4, 5)[restart % 4]
            kept = _drop(search, anchor, width)
            if anchor.bit_count() < search.n:
                kept |= search.sample(1, anchor)
        mask = _fill(search, kept, sample_size=24)


def _anneal(search: _Search) -> None:
    mask = _fill(search, 0)
    temperatures = np.geomspace(32, 1, 2048)
    stalled = 0
    for restart in count():
        if not search.remaining:
            raise _BudgetExhausted
        before = search.remaining
        if restart % 8 == 7:
            mask = search.sample(search.k)
        elif restart % 2:
            mask = search.best
        loss = search.loss(mask)
        for temperature in temperatures:
            size = mask.bit_count()
            outside = search.n - size
            move = int(search.rng.integers(8))
            if (move == 0 and size < search.k) or size == 0:
                candidate = mask | search.sample(1, mask)
            elif move == 1 or outside == 0:
                candidate = _drop(search, mask, 1)
            else:
                width = min(2 if move == 2 else 1, size, outside)
                candidate = _drop(search, mask, width) | search.sample(width, mask)
            next_loss = search.loss(candidate)
            difference = next_loss - loss
            if difference <= 0 or search.rng.random() < exp(-difference / temperature):
                mask, loss = candidate, next_loss
        stalled = stalled + 1 if before == search.remaining else 0
        if stalled >= 8:
            return


def run_acc_search(
    oracle: OracleLike,
    spec: TaskSpec,
    rng: np.random.Generator,
    budget: int,
    *,
    algo: str = DEFAULT_ALGO,
) -> tuple[tuple[int, ...] | None, str]:
    """首次观察到成功便返回。所有真实查询，包括空集，均耗用预算。"""
    if algo not in ALGOS:
        raise ValueError(f"未知 accuracy 搜索变体：{algo}")
    if spec.k < 0 or spec.n_hidden < 0:
        raise ValueError("单元数与清零上限须为非负整数")
    search = _Search(oracle, spec, rng, budget, _RELINK_WEIGHTS.get(algo, 1))
    try:
        search.loss(0)
        space_size = sum(comb(search.n, size) for size in range(search.k + 1))
        if space_size > _ENUMERATION_LIMIT:
            if algo == "cem":
                _cross_entropy(search)
            elif algo == "pair" and search.k >= 2:
                _iterated(search, pair_model=_pair_model(search))
            elif algo in _RELINK_WEIGHTS:
                _relink(search)
            elif algo == "repair":
                _repair(search)
            elif algo == "anneal":
                _anneal(search)
            elif algo in _TABU_SETTINGS:
                neighbor_factor, tolerance = _TABU_SETTINGS[algo]
                _iterated(search, neighbor_factor=neighbor_factor, tolerance=tolerance)
            elif algo == "tabu-ranked":
                _iterated(search, neighbor_factor=3, ranked=True)
            else:
                _iterated(search)
        search.enumerate()
    except _Solved as solved:
        return solved.units, ""
    except _BudgetExhausted:
        best = search.losses.get(search.best)
        return None, "budget_exhausted" if best is None else f"budget_exhausted; best_loss={best}"
    return None, "search_space_exhausted"
