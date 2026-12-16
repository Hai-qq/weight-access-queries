from collections import defaultdict
from fractions import Fraction
from functools import cache
from itertools import combinations
from math import comb, factorial

import numpy as np
import pytest

from scripts.run_exact_dp import load_records, run_group
from wspb.exact_dp import (
    ExactDP,
    SolveTimeout,
    bound_first_signal,
    bound_genie,
    enumerate_partitions,
    expected_lower_bound,
    first_hit_relaxation,
    genie_terms,
    simulate_sample_localize,
    solve_expected,
    solve_success_curve,
    upper_bound_sample_localize,
)


@pytest.mark.parametrize(("U", "r"), [(2, 2), (3, 2), (4, 2), (2, 3), (3, 3), (4, 3)])
def test_enumeration(U, r):
    rows = enumerate_partitions(U, r)
    size = factorial(U * r) // factorial(r) ** U
    assert rows.shape == (size, U)
    assert np.unique(rows, axis=0).shape == rows.shape
    assert np.all(np.bitwise_or.reduce(rows, axis=1) == (1 << (U * r)) - 1)
    assert all(int(mask).bit_count() == r for mask in np.unique(rows))


def test_two_pairs_by_hand():
    expected, states = solve_expected(2, 2, 1, 2, "labels")
    assert expected == Fraction(5, 2)
    assert states > 0
    assert solve_success_curve(2, 2, 1, 2, "labels", 4) == [1 / 6, 1 / 2, 5 / 6, 1.0]


def test_exhausted_budget_skips_enumeration(monkeypatch):
    def fail_if_called(*args):
        pytest.fail("耗尽预算后不应启动划分枚举")

    monkeypatch.setattr("wspb.exact_dp.enumerate_partitions", fail_if_called)
    with pytest.raises(SolveTimeout):
        ExactDP(4, 3, 1, 3, "labels", deadline=0)


def test_restore_rejects_inconsistent_probability_counts():
    solver = ExactDP(2, 2, 1, 2, "labels")
    with pytest.raises(ValueError, match="概率前缀"):
        solver.restore_success_prefix([1, 0, 0])


@pytest.mark.parametrize("status", ["complete", "timeout"])
def test_runner_validates_checkpoint_before_reuse_or_solving(status):
    previous = {"status": status, "partition_count": 6, "denominator": 6, "p_numerators": [1, 0, 0]}
    with pytest.raises(ValueError, match="概率前缀"):
        run_group((2, 2, 1), "binary", 2, [(2, None)], 0, previous)


def test_resume_repairs_only_an_incomplete_json_tail(tmp_path):
    path = tmp_path / "results.jsonl"
    complete = b'{"instance":"U2_r2_d1","s":2,"feedback":"labels"}\n'
    path.write_bytes(complete + b'{"instance"')
    assert list(load_records(path, repair_tail=True)) == [("U2_r2_d1", 2, "labels")]
    assert path.read_bytes() == complete
    incompatible = complete + b'{"schema":2}'
    path.write_bytes(incompatible)
    with pytest.raises(ValueError, match="结果键"):
        load_records(path, repair_tail=True)
    assert path.read_bytes() == incompatible


def _brute_force(U, r, d, s, feedback):
    """用单元集合和未约简的响应分支，独立验证小实例的 Bellman 值。"""
    units = tuple(range(U * r))

    def partition(remaining, count):
        if count == 0:
            yield ()
            return
        for group in combinations(remaining, r):
            group = frozenset(group)
            for tail in partition(tuple(unit for unit in remaining if unit not in group), count - 1):
                yield (group, *tail)

    states = list(partition(units, U))
    goals = [frozenset.union(*groups[:d]) for groups in states]
    queries = [frozenset(group) for size in range(r, s + 1) for group in combinations(units, size)]
    response_table = []
    for query in queries:
        row = []
        for groups in states:
            labels = tuple(w for w, group in enumerate(groups) if group <= query)
            row.append(labels if feedback == "labels" else bool(labels))
        response_table.append(row)

    @cache
    def dp(belief):
        size = len(belief)
        best_cost = size**2
        best_curve = [0] * size
        for query, responses in zip(queries, response_table):
            hits = 0
            branches = defaultdict(list)
            for state in belief:
                if goals[state] == query:
                    hits += 1
                else:
                    branches[responses[state]].append(state)
            if any(len(branch) == size for branch in branches.values()):
                continue
            children = [dp(tuple(branch)) for branch in branches.values()]
            best_cost = min(best_cost, size + sum(cost for cost, _ in children))
            for n in range(size):
                score = hits + sum(curve[min(n, len(curve) - 1)] for _, curve in children)
                best_curve[n] = max(best_curve[n], score)
        return best_cost, (0, *best_curve)

    cost, curve = dp(tuple(range(len(states))))
    return Fraction(cost, len(states)), [count / len(states) for count in curve[1:]]


@pytest.mark.parametrize("feedback", ["labels", "binary"])
def test_reduced_dp_matches_unreduced_oracle(feedback):
    args = (3, 2, 1, 3, feedback)
    expected, curve = _brute_force(*args)
    assert solve_expected(*args)[0] == expected
    assert solve_success_curve(*args, len(curve)) == curve
    relaxation = first_hit_relaxation(*args[:-1], len(curve))
    assert all(p <= float(upper) for p, upper in zip(curve, relaxation[1:]))
    resumed = ExactDP(*args)
    certainty = curve.index(1) + 1
    resumed.restore_success_prefix([round(p * resumed.total) for p in curve[:certainty]], witness_seconds=1)
    assert resumed.expected_value() == expected


def test_full_size_labels_is_at_least_as_informative():
    args = (3, 2, 1, 6)
    labels = solve_success_curve(*args, "labels", 9)
    binary = solve_success_curve(*args, "binary", 9)
    assert labels[0] == binary[0] == 1 / 15
    assert all(label_score >= binary_score for label_score, binary_score in zip(labels, binary))
    assert solve_expected(*args, "labels")[0] < solve_expected(*args, "binary")[0]
    assert binary == solve_success_curve(3, 2, 1, 3, "binary", 9)


@pytest.mark.parametrize("T", range(5))
def test_bounds(T):
    U, r, d, s = 4, 2, 1, 2
    terms = genie_terms(U, r, d, s, T)
    assert min(1, terms[0]) == pytest.approx(bound_first_signal(U, r, s, T))
    assert terms[1] == Fraction(1, 4) + Fraction((T + 1)**2 * 4 * 3, 2 * comb(8, 2) * comb(6, 2))
    value, m = bound_genie(U, r, d, s, T)
    assert value == pytest.approx(min(1, *terms))
    assert terms[m - 1] == min(terms)
    assert expected_lower_bound(2, 2, 1, 2) == 1
    assert upper_bound_sample_localize(2, 2, 1, 2) == Fraction(15, 2)


@pytest.mark.parametrize("feedback", ["labels", "binary"])
def test_canonical_belief_is_invariant_under_unit_permutation(feedback):
    solver = ExactDP(3, 2, 1, 4, feedback)
    first = ((solver.partitions & 0b110101) == solver.partitions).any(axis=1)
    second = ((solver.partitions & 0b100011) == solver.partitions).any(axis=1)
    indices = np.flatnonzero(first & ~second)
    old_to_new = (4, 2, 3, 5, 1, 0)
    mapped = solver._permutation(old_to_new)[indices]
    mask = sum(1 << int(index) for index in indices)
    permuted = sum(1 << int(index) for index in mapped)
    assert mask != permuted
    assert solver._canonical(mask)[0] == solver._canonical(permuted)[0]


@pytest.mark.parametrize("args", [(4, 2, 1, 2), (3, 3, 2, 6), (3, 3, 2, 9)])
def test_simulation_is_reproducible_and_stops_at_first_goal(args):
    traces = []

    def record(query, goal):
        traces.append((query, goal))

    counts = simulate_sample_localize(*args, np.random.default_rng(199), 64, on_query=record)
    repeated = simulate_sample_localize(*args, np.random.default_rng(199), 64)
    assert np.array_equal(counts, repeated)
    start = 0
    for count in counts:
        trial = traces[start:start + count]
        goal = trial[-1][1]
        assert goal.bit_count() == args[1] * args[2]
        assert all(query.bit_count() <= args[3] and current_goal == goal for query, current_goal in trial)
        assert all(query != goal for query, _ in trial[:-1])
        assert trial[-1][0] == goal
        start += count
    assert start == len(traces)
