"""覆盖两层诱饵的构造、采样和实际训练。"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import torch

from wspb.families.patterns import PatternTaskSpec, PatternTerm, eval_pattern_spec
from wspb.families.redundant import PARTIAL_ATOL, make_redundant_task_with_meta, window_effect_matrix
from wspb.families.redundant_decoy import DecoyWindows
from wspb.families.redundant_trained import _Ablations, make_redundant_trained_task_with_meta
from wspb.patches import Patch, apply_patch
from wspb.tasks import load_task


@pytest.fixture
def overlapping_spec() -> PatternTaskSpec:
    return PatternTaskSpec(
        1, 6, (PatternTerm("count_1", 1), PatternTerm("pat_010", 2), PatternTerm("adj_01", 1)), 1,
    )


def test_d1_shared_pair_and_ablation_semantics(overlapping_spec, tmp_path) -> None:
    spec = overlapping_spec
    inputs, orig, target, target_mask = eval_pattern_spec(spec)
    task, meta = make_redundant_task_with_meta("S2", "D1", 2, spec, m=2)
    path = tmp_path / "d1.pkl"
    task.save(path)
    task = load_task(path)
    _, removed_rows, _ = window_effect_matrix(spec, inputs)
    matches = np.stack([np.all(inputs[:, pos : pos + 3] == [0, 1, 0], axis=1) for pos in range(4)])
    any_effect = 2 * matches.any(axis=0)
    np.testing.assert_array_equal(task.orig_fn, orig + any_effect)
    np.testing.assert_array_equal(task.target_fn, target + any_effect)
    np.testing.assert_array_equal(task.target_mask, target_mask)
    assert task.allowed["zero_units_max"] == meta["k"] == meta["n_decoy_units"] == 8
    assert meta["decoy_term"] == ["any_010", 2]
    assert meta["H"] == 27 and meta["H2"] == 21
    assert len(meta["legibility_auc_act"]) == 2
    assert meta["legibility_auc_decoy"] == [0.5, 0.5]
    assert " + 2*any_010(x), where " in task.rule_text
    assert task.rule_text.endswith("any_010(x) is 1 if x contains at least one '010' substring and 0 otherwise.")
    assert task.goal_text == (
        "Remove the 2*pat_010(x) term so that the network computes "
        "y = count_1(x) + adj_01(x) + 2*any_010(x) instead."
    )

    for version, net in enumerate(task.versions):
        groups, decoys = task.window_groups[version], task.decoy_groups[version]
        assert groups[-len(removed_rows):] == decoys
        assert sorted(itertools.chain.from_iterable(groups)) == list(range(meta["H"]))
        solution = task.solutions[version]
        full = net.forward(inputs).ravel()
        np.testing.assert_array_equal(np.rint(full), task.orig_fn)
        assert task.evaluate(version, Patch(zero_units=solution))["success"]

        decoy_units = list(itertools.chain.from_iterable(decoys))
        w2 = net.weights[1]
        pair = w2[:, decoy_units].any(axis=1)
        assert pair.sum() == 2
        np.testing.assert_array_equal(w2[pair].nonzero()[1].reshape(2, -1), [sorted(decoy_units)] * 2)
        for removed_row, decoy_group in zip(removed_rows, decoys, strict=True):
            w1 = net.weights[0]
            np.testing.assert_array_equal(np.sign(w1[decoy_group[0]]), np.sign(w1[groups[removed_row][0]]))
            swapped = tuple(sorted((set(solution) - set(groups[removed_row])) | set(decoy_group)))
            assert not task.evaluate(version, Patch(zero_units=swapped))["success"]

        partial = tuple(group[0] for group in groups if len(group) == 2)
        raw = apply_patch(net, Patch(zero_units=partial)).forward(inputs).ravel()
        np.testing.assert_allclose(raw, full, atol=PARTIAL_ATOL, rtol=0)
        for covered in itertools.product([False, True], repeat=len(decoys)):
            units = tuple(u for group, clear in zip(decoys, covered, strict=True) if clear for u in group)
            raw = apply_patch(net, Patch(zero_units=units)).forward(inputs).ravel()
            retained_matches = matches[~np.asarray(covered)].any(axis=0)
            np.testing.assert_allclose(full - raw, any_effect - 2 * retained_matches, atol=PARTIAL_ATOL, rtol=0)


def test_decoy_effect_is_or_over_remaining_windows(overlapping_spec) -> None:
    inputs, _, _, _ = eval_pattern_spec(overlapping_spec)
    effects, removed_rows, _ = window_effect_matrix(overlapping_spec, inputs)
    decoy = DecoyWindows(overlapping_spec, effects[removed_rows])
    row = np.flatnonzero(np.all(inputs == [0, 1, 0, 1, 0, 0], axis=1)).item()
    covered = np.array([
        [False, False, False, False],
        [True, False, False, False],
        [False, False, True, False],
        [True, False, True, False],
    ])
    np.testing.assert_array_equal(decoy.loss(covered)[:, row], [0, 0, 0, 2])


def test_dt_samples_whole_window_counts_independently() -> None:
    groups = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10,)]
    ablations = _Ablations(groups, [0, 2], [3, 4])
    rng = np.random.default_rng(7)
    for min_whole in (0, 1):
        masks, covered = ablations.mixed(rng, 600, min_whole=min_whole)
        np.testing.assert_array_equal(covered, np.stack([
            masks[:, groups[row]].all(axis=1) for row in (0, 2, 3, 4)
        ], axis=1))
        counts = zip(covered[:, :2].sum(axis=1), covered[:, 2:].sum(axis=1), strict=True)
        assert set(counts) == {pair for pair in itertools.product(range(3), repeat=2) if sum(pair) >= min_whole}
        assert not masks[:, groups[1]].all(axis=1).any()
        assert not masks[:, groups[5]].any()


def test_dt_training_matches_tiny_ablation_targets(tmp_path) -> None:
    spec = PatternTaskSpec(1, 3, (PatternTerm("count_1", 1), PatternTerm("adj_11", 1)), 1)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        task, meta = make_redundant_trained_task_with_meta(
            "S2", 2, spec, decoy=True, m=1, seed=7, width_factors=(2.0,), max_tries_per_version=1,
            max_steps=4800, check_every=4800, batch_size=32, lr=0.02, p_max=0.6,
        )
    finally:
        torch.set_num_threads(threads)
    path = tmp_path / "dt.pkl"
    task.save(path)
    task = load_task(path)
    net, = task.versions
    groups, = task.window_groups
    retained, *removed = groups[:3]
    decoys, = task.decoy_groups
    solution, = task.solutions
    assert task.task_id == "red_S2_DT_r2_01" and meta["R"] == "DT"
    assert decoys == groups[3:]
    assert meta["H"] == 9 and meta["H2"] == 14 and meta["k"] == meta["n_decoy_units"] == 4
    assert 0 <= meta["legibility_auc_act"][0] <= 1 and 0 <= meta["legibility_auc_decoy"][0] <= 1
    net_json = task.net_json(0)
    for idx, (weights, bias) in enumerate(zip(net.weights, net.biases, strict=True), start=1):
        np.testing.assert_array_equal(weights, net_json[f"W{idx}"])
        np.testing.assert_array_equal(bias, net_json[f"b{idx}"])

    matches = np.stack([task.inputs[:, pos : pos + 2].all(axis=1) for pos in range(2)])
    full = net.forward(task.inputs).ravel()
    reference = apply_patch(net, Patch(zero_units=solution)).forward(task.inputs).ravel()
    assert np.max(np.abs(full - task.orig_fn)) < 0.45
    assert np.max(np.abs(reference - task.target_fn)) < 0.45
    assert task.evaluate(0, Patch(zero_units=solution))["success"]
    for size in range(meta["H"] + 1):
        for units in itertools.combinations(range(meta["H"]), size):
            if set(retained).issubset(units):
                continue
            keep_removed = [not set(group).issubset(units) for group in removed]
            keep_decoys = [not set(group).issubset(units) for group in decoys]
            expected = task.inputs.sum(axis=1) + matches[keep_removed].sum(axis=0) + matches[keep_decoys].any(axis=0)
            raw = apply_patch(net, Patch(zero_units=units)).forward(task.inputs).ravel()
            np.testing.assert_array_equal(np.rint(raw), expected)
