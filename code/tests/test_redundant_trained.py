"""核对实际训练的 RT 版本及其序列化后的消融语义。"""

from __future__ import annotations

import itertools
import pickle

import numpy as np
import pytest
import torch

from wspb.families.patterns import PatternTaskSpec, PatternTerm
from wspb.families.redundant import window_effect_matrix
from wspb.families.redundant_trained import _Ablations, make_redundant_trained_task_with_meta
from wspb.patches import Patch, apply_patch
from wspb.tasks import load_task


@pytest.mark.parametrize("r", [1, 2, 3])
def test_mixed_masks_can_cover_all_removed_windows_and_no_retained_window(r: int) -> None:
    groups = [tuple(range(row * r, (row + 1) * r)) for row in range(5)] + [(5 * r,)]
    removed_rows = [0, 2, 3, 4]
    sampler = _Ablations(groups, removed_rows)
    rng = np.random.default_rng(7)

    for min_whole in (0, 1):
        masks, covered = sampler.mixed(rng, 600, min_whole=min_whole)
        np.testing.assert_array_equal(covered, np.stack([masks[:, groups[row]].all(axis=1) for row in removed_rows], axis=1))
        assert set(covered.sum(axis=1)) == set(range(min_whole, len(removed_rows) + 1))
        assert not masks[:, groups[1]].all(axis=1).any()
        assert not masks[:, groups[-1]].any()
        if r == 1:
            assert not masks[:, groups[1]].any()


def test_trained_version_matches_every_tiny_ablation_after_serialization(tmp_path) -> None:
    spec = PatternTaskSpec(1, 2, (PatternTerm("count_1", 1), PatternTerm("adj_11", 1)), 1)
    config = {
        "m": 1, "seed": 9, "width_factors": (2.0,), "max_tries_per_version": 1,
        "max_steps": 2400, "check_every": 2400, "batch_size": 32, "lr": 0.02, "p_max": 0.6,
    }
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        task, meta = make_redundant_trained_task_with_meta("S2", 2, spec, **config)
        explicit, explicit_meta = make_redundant_trained_task_with_meta("S2", 2, spec, decoy=False, **config)
    finally:
        torch.set_num_threads(threads)

    assert pickle.dumps(task) == pickle.dumps(explicit)
    assert not hasattr(task, "decoy_groups")
    for entry in (meta, explicit_meta):
        entry.pop("gen_seconds")
        entry["train_attempts"][0]["versions"][0].pop("seconds")
    assert meta == explicit_meta

    path = tmp_path / f"{task.task_id}.pkl"
    task.save(path)
    task = load_task(path)
    (net,) = task.versions
    (groups,) = task.window_groups
    effects, removed_rows, _ = window_effect_matrix(spec, task.inputs)
    (solution,) = task.solutions
    assert solution == tuple(sorted(u for row in removed_rows for u in groups[row]))
    assert sorted(itertools.chain.from_iterable(groups)) == list(range(meta["H"]))
    displayed = task.net_json(0)
    for idx, (weights, bias) in enumerate(zip(net.weights, net.biases, strict=True), start=1):
        np.testing.assert_array_equal(weights, displayed[f"W{idx}"])
        np.testing.assert_array_equal(bias, displayed[f"b{idx}"])

    full = net.forward(task.inputs).ravel()
    out_without_g = apply_patch(net, Patch(zero_units=solution)).forward(task.inputs).ravel()
    assert np.max(np.abs(full - task.orig_fn)) < 0.45
    assert np.max(np.abs(out_without_g - task.target_fn)) < 0.45

    # 穷举语义约束内的补丁，并检查保留组整组清零后可以偏离构造语义。
    partial_leak = 0.0
    saw_unconstrained_output = False
    for size in range(meta["H"] + 1):
        for units in itertools.combinations(range(meta["H"]), size):
            covered = [idx for idx, group in enumerate(groups) if set(group).issubset(units)]
            raw = apply_patch(net, Patch(zero_units=units)).forward(task.inputs).ravel()
            expected = task.orig_fn - effects[covered].sum(axis=0)
            if set(covered).issubset(removed_rows):
                np.testing.assert_array_equal(np.rint(raw), expected)
            else:
                saw_unconstrained_output |= not np.array_equal(np.rint(raw), expected)
            if not covered:
                partial_leak = max(partial_leak, float(np.max(np.abs(full - raw))))
            if size <= meta["k"]:
                assert task.evaluate(0, Patch(zero_units=units))["success"] == (units == solution)
    assert saw_unconstrained_output
    assert meta["leak_partial_max"] == pytest.approx([partial_leak])
    assert 0 <= meta["legibility_auc_act"][0] <= 1
