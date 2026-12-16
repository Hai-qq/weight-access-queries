"""三个试点任务族（toy_sum4、rules_constructed、rules_trained）单元测试。"""

from __future__ import annotations

import numpy as np

from wspb.bound import blind_curve, oracle_rate
from wspb.families.rules_constructed import (
    PILOT_RULE_SPECS,
    constructed_hidden_dim,
    eval_rule_spec,
    make_all_rules_constructed,
)
from wspb.families.rules_trained import train_rules_task_with_meta, trained_hidden_dim
from wspb.families.toy_sum4 import make_toy_sum4
from wspb.nets import bf16_round


def test_toy_sum4_variants() -> None:
    t0 = make_toy_sum4(allow_zero_inputs=False)
    t1 = make_toy_sum4(allow_zero_inputs=True)

    assert t0.family == "toy_sum4"
    assert len(t0.versions) == 24
    assert len(t0.candidates) == 5
    assert len(t1.candidates) == 9
    assert t0.allowed == {"zero_units_max": 1, "allow_zero_inputs": False}
    assert t1.allowed == {"zero_units_max": 1, "allow_zero_inputs": True}

    for ver in t0.versions:
        preds = np.rint(ver.forward(t0.inputs).reshape(-1)).astype(np.int64)
        np.testing.assert_array_equal(preds, t0.orig_fn)

    assert blind_curve(t0.success_sets(), len(t0.candidates), 5) == [0.25, 0.5, 0.75, 1.0, 1.0, 1.0]
    assert blind_curve(t1.success_sets(), len(t1.candidates), 5) == [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]


def test_all_12_rules_constructed_specs_and_tasks() -> None:
    assert len(PILOT_RULE_SPECS) == 12
    # 验证 12 个 (n, 规则组合, 去掉哪项) 互不相同
    signatures = {
        (s.n_inputs, tuple((t.kind, t.coeff) for t in s.terms), s.remove_idx)
        for s in PILOT_RULE_SPECS
    }
    assert len(signatures) == 12
    assert {s.n_inputs for s in PILOT_RULE_SPECS} == {5, 6, 7}

    tasks = make_all_rules_constructed(m=8, base_seed=2000)
    assert len(tasks) == 12

    for spec, task in zip(PILOT_RULE_SPECS, tasks):
        assert task.family == "rules_constructed"
        assert len(task.versions) == 8
        assert len(task.inputs) == 2 ** spec.n_inputs
        assert task.target_acc == 1.0
        assert task.protect_acc == 1.0
        assert np.any(task.target_mask)
        assert np.any(~task.target_mask)

        # 验证所有版本权重均为小整数，且输出精确等于原整数行为
        for ver in task.versions:
            for arr in ver.weights + ver.biases:
                np.testing.assert_array_equal(arr, np.rint(arr))
            raw = ver.forward(task.inputs).reshape(-1)
            np.testing.assert_allclose(raw, task.orig_fn, atol=1e-12)

        # 构造网络一定存在仅清零一组单元的精确解
        s_sets = task.success_sets()
        assert oracle_rate(s_sets) == 1.0
        assert all(len(s) >= 1 for s in s_sets)

        # 校验 trained_hidden_dim 严格在 1.5–2.0 倍区间内
        h_c = constructed_hidden_dim(spec)
        h_t = trained_hidden_dim(h_c)
        assert 1.5 * h_c <= h_t <= 2.0 * h_c


def test_rules_trained_end_to_end_and_reproducible() -> None:
    spec = PILOT_RULE_SPECS[0]
    task_a, meta_a = train_rules_task_with_meta(spec, m=2, base_seed=500, max_steps=6000)
    task_b, meta_b = train_rules_task_with_meta(spec, m=2, base_seed=500, max_steps=6000)

    assert task_a.family == "rules_trained"
    assert task_a.allowed == {"zero_units_max": 4, "allow_zero_inputs": False}
    assert task_a.target_acc == 0.95
    assert task_a.protect_acc == 0.99
    assert len(task_a.versions) == 2
    assert meta_a["accepted_seeds"] == meta_b["accepted_seeds"]
    assert meta_a["skipped_seeds"] == meta_b["skipped_seeds"]

    _, orig_fn, target_fn, _ = eval_rule_spec(spec)
    np.testing.assert_array_equal(task_a.orig_fn, orig_fn)
    np.testing.assert_array_equal(task_a.target_fn, target_fn)

    for va, vb in zip(task_a.versions, task_b.versions):
        # 必须已完成 bf16 舍入且满足全输入精确拟合
        vb_bf16 = bf16_round(va)
        for x, y in zip(va.weights + va.biases, vb_bf16.weights + vb_bf16.biases):
            np.testing.assert_array_equal(x, y)
        preds = np.rint(va.forward(task_a.inputs).reshape(-1)).astype(np.int64)
        np.testing.assert_array_equal(preds, orig_fn)
        # 相同随机种子完全可复现
        for x, y in zip(va.weights + va.biases, vb.weights + vb.biases):
            np.testing.assert_array_equal(x, y)

    # 验证 success_sets 向量化结果与逐条 evaluate 一致
    s_sets = task_a.success_sets()
    for v_idx in range(len(task_a.versions)):
        expected = frozenset(
            c_idx
            for c_idx, cand in enumerate(task_a.candidates)
            if task_a.evaluate(v_idx, cand)["success"]
        )
        assert s_sets[v_idx] == expected
