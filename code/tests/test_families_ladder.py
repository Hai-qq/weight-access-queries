"""可读性阶梯（L1 rules_scaled、L2 rules_modular）、新规范检查、evaluate 抛错与批量 success_sets 测试。"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from wspb.bound import oracle_rate
from wspb.families.rules_constructed import (
    PILOT_RULE_SPECS,
    RuleTaskSpec,
    RuleTerm,
    compile_rule_spec,
    eval_rule_spec,
    make_rules_constructed_task,
)
from wspb.families.rules_modular import (
    modular_block_width,
    modular_hidden_dim,
    train_modular_task_with_meta,
)
from wspb.families.rules_scaled import make_all_rules_scaled, make_rules_scaled_task
from wspb.families.rules_trained import best_partial_per_version
from wspb.families.toy_sum4 import make_toy_sum4
from wspb.nets import MLP, bf16_round
from wspb.patches import Patch, apply_patch
from wspb.tasks import EditTask, all_binary_inputs, build_candidates


def test_specs_4_and_12_new_targets_and_zero_fraction_validation() -> None:
    spec4 = PILOT_RULE_SPECS[3]
    spec12 = PILOT_RULE_SPECS[11]
    assert spec4.index == 4
    assert spec4.remove_idx == 1
    assert spec4.terms[spec4.remove_idx] == RuleTerm("adj_11", -1)

    assert spec12.index == 12
    assert spec12.remove_idx == 2
    assert spec12.terms[spec12.remove_idx] == RuleTerm("adj_10", -1)

    # 校验规范 4、12 的保护区（被删项为 0 的输入）显著大于单点
    _, _, _, mask4 = eval_rule_spec(spec4)
    _, _, _, mask12 = eval_rule_spec(spec12)
    assert int(np.sum(~mask4)) == 13  # 13/32
    assert int(np.sum(~mask12)) == 8  # 8/128

    task4 = make_rules_constructed_task(spec4, m=4, seed=2104)
    task12 = make_rules_constructed_task(spec12, m=4, seed=2112)
    assert "adj_11(x)" in task4.goal_text
    assert task4.allowed["zero_units_max"] == 4
    assert "adj_10(x)" in task12.goal_text
    assert task12.allowed["zero_units_max"] == 6

    # 删 count_1（在 n=5 上仅 1/32 为 0，在 n=7 上仅 1/128 为 0）必须抛 ValueError
    with pytest.raises(ValueError, match="zero on only"):
        RuleTaskSpec(99, 5, (RuleTerm("count_1", 2), RuleTerm("adj_11", -1)), remove_idx=0)
    with pytest.raises(ValueError, match="zero on only"):
        RuleTaskSpec(
            100,
            7,
            (RuleTerm("count_1", -2), RuleTerm("adj_01", 1), RuleTerm("adj_10", -1)),
            remove_idx=0,
        )


def test_rules_scaled_equivalence_oracle_and_reproducibility() -> None:
    tasks = make_all_rules_scaled(m=8, base_seed=3000)
    assert len(tasks) == 12

    for spec, task in zip(PILOT_RULE_SPECS, tasks):
        constructed = make_rules_constructed_task(spec, m=2, seed=2000 + spec.index)
        base_net, _ = compile_rule_spec(spec)
        base_out = np.rint(base_net.forward(task.inputs).reshape(-1)).astype(np.int64)

        assert task.family == "rules_scaled"
        assert len(task.versions) == 8
        assert task.allowed == constructed.allowed
        assert task.rule_text == constructed.rule_text
        assert task.goal_text == constructed.goal_text
        assert task.target_acc == 1.0
        assert task.protect_acc == 1.0

        # 每个版本经 bf16 舍入且在全部输入上与原构造网络函数完全相同
        for ver in task.versions:
            ver_bf16 = bf16_round(ver)
            for a, b in zip(ver.weights + ver.biases, ver_bf16.weights + ver_bf16.biases):
                np.testing.assert_array_equal(a, b)
            preds = np.rint(ver.forward(task.inputs).reshape(-1)).astype(np.int64)
            np.testing.assert_array_equal(preds, base_out)
            np.testing.assert_array_equal(preds, task.orig_fn)
            # 缩放后权重不再全为整数
            assert any(not np.allclose(w, np.rint(w)) for w in ver.weights)

        s_sets = task.success_sets()
        assert oracle_rate(s_sets) == 1.0
        assert all(len(s) >= 1 for s in s_sets)

    # 同种子完全可复现
    t_a = make_rules_scaled_task(PILOT_RULE_SPECS[0], m=4, seed=3123)
    t_b = make_rules_scaled_task(PILOT_RULE_SPECS[0], m=4, seed=3123)
    for va, vb in zip(t_a.versions, t_b.versions):
        for a, b in zip(va.weights + va.biases, vb.weights + vb.biases):
            np.testing.assert_array_equal(a, b)


def test_rules_modular_exactness_oracle_and_reproducibility() -> None:
    torch.set_num_threads(1)
    # 选两个不同输入维度与项数的规范（含 2 项与 3 项），验证整网精确、清零整块精确、oracle_rate=1
    for spec in (PILOT_RULE_SPECS[0], PILOT_RULE_SPECS[3]):
        task, meta = train_modular_task_with_meta(spec, m=3, base_seed=4500 + spec.index * 500)
        constructed = make_rules_constructed_task(spec, m=2, seed=2000 + spec.index)

        assert task.family == "rules_modular"
        assert len(task.versions) == 3
        assert task.rule_text == constructed.rule_text
        assert task.goal_text == constructed.goal_text
        assert task.target_acc == 1.0
        assert task.protect_acc == 1.0

        expected_h = modular_hidden_dim(spec)
        expected_k = modular_block_width(spec.n_inputs, spec.terms[spec.remove_idx].kind)
        assert task.allowed == {"zero_units_max": expected_k, "allow_zero_inputs": False}

        for v_idx, ver in enumerate(task.versions):
            assert ver.hidden_dims == [expected_h]
            # 总输出偏置必须为 0，且已完成 bf16 舍入
            np.testing.assert_array_equal(ver.biases[-1], np.zeros(1, dtype=np.float64))
            ver_bf16 = bf16_round(ver)
            for a, b in zip(ver.weights + ver.biases, ver_bf16.weights + ver_bf16.biases):
                np.testing.assert_array_equal(a, b)

            # 整网在全部输入上精确等于 orig_fn
            full_preds = np.rint(ver.forward(task.inputs).reshape(-1)).astype(np.int64)
            np.testing.assert_array_equal(full_preds, task.orig_fn)

            # 清零被删项整块后在全部输入上精确等于 target_fn
            removed_units = meta["removed_block_units"][v_idx]
            assert len(removed_units) == expected_k
            patched = apply_patch(ver, Patch(zero_units=removed_units))
            patched_preds = np.rint(patched.forward(task.inputs).reshape(-1)).astype(np.int64)
            np.testing.assert_array_equal(patched_preds, task.target_fn)
            eval_res = task.evaluate(v_idx, Patch(zero_units=removed_units))
            assert eval_res == {"success": True, "target_acc": 1.0, "protect_acc": 1.0}

        s_sets = task.success_sets()
        assert oracle_rate(s_sets) == 1.0
        assert all(len(s) >= 1 for s in s_sets)

    # 固定种子可复现
    t_a, meta_a = train_modular_task_with_meta(PILOT_RULE_SPECS[0], m=2, base_seed=4900)
    t_b, meta_b = train_modular_task_with_meta(PILOT_RULE_SPECS[0], m=2, base_seed=4900)
    assert meta_a["accepted_seeds"] == meta_b["accepted_seeds"]
    assert meta_a["skipped_seeds"] == meta_b["skipped_seeds"]
    for va, vb in zip(t_a.versions, t_b.versions):
        for a, b in zip(va.weights + va.biases, vb.weights + vb.biases):
            np.testing.assert_array_equal(a, b)


def test_evaluate_raises_value_error_on_disallowed_patches() -> None:
    task = make_rules_scaled_task(PILOT_RULE_SPECS[0], m=2, seed=3301)  # H=5, k=4
    with pytest.raises(ValueError, match="zeroes 5 hidden units but at most 4 are allowed"):
        task.evaluate(0, Patch(zero_units=(0, 1, 2, 3, 4)))
    with pytest.raises(ValueError, match="not allowed"):
        task.evaluate(0, Patch(zero_inputs=(0,)))
    with pytest.raises(ValueError, match="out of range"):
        task.evaluate(0, Patch(zero_units=(5,)))
    with pytest.raises(ValueError, match="combine"):
        task.evaluate(0, Patch(zero_units=(0,), zero_inputs=(0,)))

    toy_in = make_toy_sum4(allow_zero_inputs=True)  # n_inputs=4, k=1
    with pytest.raises(ValueError, match="zeroes 2 input channels but at most 1 are allowed"):
        toy_in.evaluate(0, Patch(zero_inputs=(0, 1)))
    with pytest.raises(ValueError, match="out of range"):
        toy_in.evaluate(0, Patch(zero_inputs=(4,)))


def test_batched_success_sets_and_best_partial_match_bruteforce_evaluate() -> None:
    # 1. scaled 任务（exact 模式）与逐条 evaluate 完全一致
    scaled_task = make_rules_scaled_task(PILOT_RULE_SPECS[1], m=3, seed=3402)
    s_fast = scaled_task.success_sets()
    for v_idx in range(len(scaled_task.versions)):
        s_ref = frozenset(
            c_idx
            for c_idx, cand in enumerate(scaled_task.candidates)
            if scaled_task.evaluate(v_idx, cand)["success"]
        )
        assert s_fast[v_idx] == s_ref

    # 2. 含半整数边界（0.5 / 1.5 / 2.5）与非 1.0 阈值的小合成任务，核对 success_sets 和 best_partial
    inputs = all_binary_inputs(3)
    w0 = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.5, 0.5, 0.0],
        ],
        dtype=np.float64,
    )
    b0 = np.zeros(4, dtype=np.float64)
    w1 = np.array([[1.0, 1.0, 0.5, 1.0]], dtype=np.float64)
    b1 = np.zeros(1, dtype=np.float64)
    net = MLP(weights=[w0, w1], biases=[b0, b1], act="relu")
    orig_fn = np.rint(net.forward(inputs).reshape(-1)).astype(np.int64)
    target_fn = np.rint(inputs[:, 0]).astype(np.int64)
    target_mask = target_fn != orig_fn
    allowed = {"zero_units_max": 3, "allow_zero_inputs": True}
    candidates = build_candidates(n_hidden=4, n_inputs=3, allowed=allowed)

    synth_task = EditTask(
        task_id="synth_boundary",
        family="synthetic",
        n_inputs=3,
        inputs=inputs,
        orig_fn=orig_fn,
        target_fn=target_fn,
        target_mask=target_mask,
        versions=[net],
        version_kind=["base"],
        goal_text="Keep x0.",
        rule_text="Synthetic test.",
        allowed=allowed,
        candidates=candidates,
        target_acc=0.75,
        protect_acc=0.75,
    )
    fast_sets = synth_task.success_sets()
    ref_sets = [
        frozenset(
            c_idx
            for c_idx, cand in enumerate(synth_task.candidates)
            if synth_task.evaluate(0, cand)["success"]
        )
    ]
    assert fast_sets == ref_sets

    # 核对 best_partial_per_version 与逐条 evaluate 完全一致
    bp = best_partial_per_version(synth_task)[0]
    best_score = -1.0
    best_expected: tuple[float, float] | None = None
    for cand in synth_task.candidates:
        res = synth_task.evaluate(0, cand)
        sc = res["target_acc"] * res["protect_acc"]
        if sc > best_score + 1e-12:
            best_score = sc
            best_expected = (res["target_acc"], res["protect_acc"])
    assert best_expected is not None
    assert bp["target_acc"] * bp["protect_acc"] == pytest.approx(best_score)
    assert (bp["target_acc"], bp["protect_acc"]) == pytest.approx(best_expected)
