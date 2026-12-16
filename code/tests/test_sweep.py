"""难度扫描任务族（patterns / sweep）、解析盲改上限与大任务/试点兼容性的单元测试。"""

from __future__ import annotations

import itertools
import math
from pathlib import Path
import re

import numpy as np
import pytest
import torch

from wspb.bound import (
    blind_bound,
    blind_bound_symmetric,
    query_equivalent_symmetric,
)
from wspb.families.patterns import (
    ALL_RULE_KINDS,
    PATTERN_BITS,
    PATTERN_KINDS,
    PatternTaskSpec,
    PatternTerm,
    compile_pattern_detector,
    compile_pattern_spec,
    compile_pattern_term,
    count_pattern_term_zeros,
    describe_pattern_spec,
    eval_pattern_spec,
    eval_pattern_term,
    is_removable_pattern_kind,
)
from wspb.families.rules_constructed import PILOT_RULE_SPECS, make_rules_constructed_task
from wspb.families.sweep import (
    SWEEP_LEVELS,
    SWEEP_SCALES,
    decoy_pair_count,
    generate_sweep_specs,
    make_sweep_task_with_meta,
    sweep_task_id,
)
from wspb.families.toy_sum4 import make_toy_sum4
from wspb.nets import MLP, bf16_round, permute_hidden
from wspb.patches import Patch, apply_patch
from wspb.tasks import (
    EditTask,
    PROMPT_EXAMPLE_ROWS,
    all_binary_inputs,
    build_candidates,
    count_candidates,
    load_task,
)

_BANNED_PROMPT_WORDS = (
    "symmetry",
    "symmetric",
    "permutation",
    "permuted",
    "blind",
    "oracle",
    "bound",
)


def _bruteforce_eval_kind(bits_str: str, kind: str) -> int:
    """最直观的字符串暴力定义，用于交叉核对全部 13 种规则项。"""
    if kind == "count_1":
        return bits_str.count("1")
    pat = PATTERN_BITS[kind]
    L = len(pat)
    return sum(1 for i in range(len(bits_str) - L + 1) if bits_str[i : i + L] == pat)


def test_all_13_pattern_kinds_match_bruteforce_and_zero_dp() -> None:
    assert len(ALL_RULE_KINDS) == 13
    assert len(PATTERN_KINDS) == 12

    for n in (5, 6):
        inputs = all_binary_inputs(n)
        bit_strings = ["".join(str(int(x)) for x in row) for row in inputs]
        for kind in ALL_RULE_KINDS:
            vals = eval_pattern_term(inputs, kind)
            expected = np.array([_bruteforce_eval_kind(s, kind) for s in bit_strings], dtype=np.int64)
            np.testing.assert_array_equal(vals, expected)

            # 精确 DP 零点个数必须与全表暴力统计完全一致
            dp_zeros = count_pattern_term_zeros(n, kind)
            assert dp_zeros == int(np.sum(expected == 0))

    # count_1 永不可作为被删项
    for n in (6, 8, 10, 12, 14):
        assert not is_removable_pattern_kind(n, "count_1")


def test_unified_pattern_detector_and_spec_compilation_exact() -> None:
    n = 6
    inputs = all_binary_inputs(n)
    bits = inputs.astype(np.int64)

    # 1. 逐一验证全部 12 种模式在全部位置上的统一检测器编译公式
    for kind in PATTERN_KINDS:
        pat = PATTERN_BITS[kind]
        L = len(pat)
        pat_arr = np.array([int(c) for c in pat], dtype=np.int64)
        for pos in range(n - L + 1):
            w_in, b_in = compile_pattern_detector(n, pat, pos)
            out = np.maximum(inputs @ w_in + b_in, 0.0)
            expected = np.all(bits[:, pos : pos + L] == pat_arr, axis=1).astype(np.float64)
            np.testing.assert_array_equal(out, expected)

        # 整项编译求和精确等于 eval_pattern_term * coeff
        for coeff in (-3, -1, 2):
            w_m, b_m, wo_m = compile_pattern_term(n, PatternTerm(kind, coeff))
            net = MLP(weights=[w_m, wo_m[None, :]], biases=[b_m, np.zeros(1)], act="relu")
            pred = net.forward(inputs).reshape(-1)
            expected_term = coeff * eval_pattern_term(inputs, kind)
            np.testing.assert_allclose(pred, expected_term, atol=1e-12)

    # 2. count_1 与完整组合规范编译精确
    spec = PatternTaskSpec(
        index=1,
        n_inputs=6,
        terms=(PatternTerm("count_1", -2), PatternTerm("adj_11", 1), PatternTerm("pat_010", 3)),
        remove_idx=2,
    )
    _, orig_fn, target_fn, _ = eval_pattern_spec(spec)
    net, groups = compile_pattern_spec(spec)
    np.testing.assert_allclose(net.forward(inputs).reshape(-1), orig_fn, atol=1e-12)
    patched = apply_patch(net, Patch(zero_units=tuple(groups[spec.remove_idx])))
    np.testing.assert_allclose(patched.forward(inputs).reshape(-1), target_fn, atol=1e-12)

    rule_text, goal_text = describe_pattern_spec(spec)
    assert "pat_010(x)" in rule_text and "overlapping '010'" in rule_text
    assert "3*pat_010(x)" in goal_text


def test_s1_all_levels_d0_d1_unique_solution_and_decoy_properties() -> None:
    torch.set_num_threads(1)
    specs = generate_sweep_specs("S1")
    assert len(specs) == 4
    # 覆盖长度 3 模式（specs[0], pat_101, c=+2）与长度 2 模式（specs[1], adj_11, c=+1），
    # 在三档 × d0/d1 上均用暴力枚举全部 <= k 子集验证唯一解与诱饵性质
    for spec in (specs[0], specs[1]):
        for level in SWEEP_LEVELS:
            for decoy_flag in (0, 1):
                task, meta = make_sweep_task_with_meta(
                    "S1",
                    level,
                    spec,
                    decoy_flag=decoy_flag,
                    m=2,
                )
                assert task.task_id == sweep_task_id("S1", level, decoy_flag, spec.index)
                assert task.solutions is not None and len(task.solutions) == 2
                assert len(task.candidates) > 0  # S1（含 d1）应完整枚举候选以供暴力校验

                expected_d = decoy_pair_count(meta["base_hidden_dim"], decoy_flag)
                assert meta["n_decoy_pairs"] == expected_d
                assert meta["hidden_dim"] == meta["base_hidden_dim"] + 2 * expected_d

                # 暴力枚举全部 <= k 子集，校验合格补丁唯一且精确等于记录的解
                s_sets = task.success_sets()
                for v_idx, ver in enumerate(task.versions):
                    # 1. 整网（含诱饵）在全部输入上精确等于 orig_fn（诱饵不改函数）
                    preds = np.rint(ver.forward(task.inputs).reshape(-1)).astype(np.int64)
                    np.testing.assert_array_equal(preds, task.orig_fn)

                    # 2. 经 bf16 舍入
                    ver_bf16 = bf16_round(ver)
                    for a, b in zip(ver.weights + ver.biases, ver_bf16.weights + ver_bf16.biases):
                        np.testing.assert_array_equal(a, b)

                    # 3. 全部 <= k 子集中合格补丁必须唯一且等于 recorded solution
                    assert len(s_sets[v_idx]) == 1, (
                        f"{task.task_id} v{v_idx}: expected unique valid patch, got {len(s_sets[v_idx])}"
                    )
                    sole_idx = next(iter(s_sets[v_idx]))
                    assert task.candidates[sole_idx] == Patch(zero_units=task.solutions[v_idx])

                    # 4. 若含诱饵，清掉任一单个诱饵单元必然破坏原函数
                    for u_a, u_b in meta["decoy_units"][v_idx]:
                        for u in (u_a, u_b):
                            broken = apply_patch(ver, Patch(zero_units=(u,)))
                            broken_preds = np.rint(broken.forward(task.inputs).reshape(-1)).astype(
                                np.int64
                            )
                            assert not np.array_equal(broken_preds, task.orig_fn), (
                                f"{task.task_id} v{v_idx}: zeroing decoy unit {u} did not change output!"
                            )


def test_symmetric_blind_bound_matches_exact_dp_and_handles_large_numbers() -> None:
    # 1. 与 toy_sum4（H=4, k=1 -> (q+1)/4）精确 DP 一致
    toy = make_toy_sum4(allow_zero_inputs=False)
    s_sets = toy.success_sets()
    for q in range(6):
        assert blind_bound_symmetric(4, 1, q) == pytest.approx(
            blind_bound(s_sets, len(toy.candidates), q), abs=1e-12
        )

    # 2. 对称小例子 H=5, k=2（全部 C(5,2)=10 个唯一解等概率，覆盖所有大小 <= 2 的候选）
    all_pairs = list(itertools.combinations(range(5), 2))
    sym_sets = [frozenset({i}) for i in range(len(all_pairs))]
    for q in range(12):
        assert blind_bound_symmetric(5, 2, q) == pytest.approx(
            blind_bound(sym_sets, len(all_pairs), q), abs=1e-12
        )

    # 3. query_equivalent_symmetric 边界与精确性
    assert query_equivalent_symmetric(0.0, 4, 1) == 0
    assert query_equivalent_symmetric(0.25, 4, 1) == 0
    assert query_equivalent_symmetric(0.26, 4, 1) == 1
    assert query_equivalent_symmetric(0.75, 4, 1) == 2
    assert query_equivalent_symmetric(1.0, 4, 1) == 3
    assert query_equivalent_symmetric(0.1, 10, 1) == 0
    assert query_equivalent_symmetric(5.0 / 7.0, 7, 1) == 4
    assert query_equivalent_symmetric(1.0, 10, 1, n_solutions=2) == 4  # 2*(4+1)/10 = 1.0

    # 4. 大组合数不溢出（H=130, k=14 以及超大 H=2000, k=1000）
    c_big = math.comb(130, 14)
    b0 = blind_bound_symmetric(130, 14, 0)
    assert b0 == pytest.approx(1.0 / c_big, rel=1e-12)
    assert query_equivalent_symmetric(1.0, 130, 14) == c_big - 1
    assert query_equivalent_symmetric(0.5, 130, 14) == (c_big + 1) // 2 - 1

    # C(2000, 1000) 远超 float64 上限，不应抛 OverflowError
    c_huge = math.comb(2000, 1000)
    assert blind_bound_symmetric(2000, 1000, 100) == 0.0
    assert query_equivalent_symmetric(1.0, 2000, 1000) == c_huge - 1
    assert query_equivalent_symmetric(0.0, 2000, 1000) == 0


def test_large_n_prompt_examples_parity_and_candidates_cap() -> None:
    specs_s3 = generate_sweep_specs("S3")  # n=10, 2^10=1024 > 256, H ~ 35 > 24
    task, meta = make_sweep_task_with_meta("S3", "L0", specs_s3[0], decoy_flag=0, m=2)

    assert meta["hidden_dim"] > 24
    assert task.candidates == []
    with pytest.raises(NotImplementedError):
        task.success_sets()

    # evaluate 在大任务上仍照常工作（校验 allowed 与评估唯一解）
    assert task.solutions is not None
    assert task.evaluate(0, Patch(zero_units=task.solutions[0])) == {
        "success": True,
        "target_acc": 1.0,
        "protect_acc": 1.0,
    }
    k = int(task.allowed["zero_units_max"])
    with pytest.raises(ValueError, match="at most"):
        task.evaluate(0, Patch(zero_units=tuple(range(k + 1))))

    # 候选上限同时拦截候选数 > 200,000（即便 H <= 24）
    assert count_candidates(24, 10, {"zero_units_max": 12, "allow_zero_inputs": False}) > 200_000
    assert build_candidates(24, 10, {"zero_units_max": 12, "allow_zero_inputs": False}) == []

    # 2^n > 256 提示词使用固定 32 行示例表，两版本、两条件表完全相同
    w0 = task.render_prompt("white", 0, 0)
    w1 = task.render_prompt("white", 1, 0)
    b0 = task.render_prompt("black", 0, 0)
    b1 = task.render_prompt("black", 1, 0)

    assert b0 == b1
    assert w0 != w1
    assert "The rule above describes the behavior exactly; the rows below are examples." in b0
    assert "Complete input-output table" not in b0

    # 提取所有示例行，断言恰好 32 行且按输入串升序排列，内容与 orig_fn 精确匹配
    row_matches = re.findall(r"^([01]{10}) -> (-?\d+)$", b0, flags=re.MULTILINE)
    assert len(row_matches) == PROMPT_EXAMPLE_ROWS
    bit_strs = [m[0] for m in row_matches]
    assert bit_strs == sorted(bit_strs)
    assert len(set(bit_strs)) == PROMPT_EXAMPLE_ROWS
    for bs, val_s in row_matches:
        idx = int(bs, 2)
        assert int(val_s) == int(task.orig_fn[idx])

    # white 去掉权重段后必须与 black 逐字完全一致
    stripped_w0 = re.sub(
        r"\n\n## Network Weights\n.*?\n\n(?=## Edit Goal)",
        "\n\n",
        w0,
        flags=re.DOTALL,
    )
    assert stripped_w0 == b0

    # 中性检查
    lower_w = w0.lower()
    for word in _BANNED_PROMPT_WORDS:
        assert word not in lower_w, f"Large prompt contains banned word {word!r}"


def test_pilot_pkls_load_and_prompts_unchanged() -> None:
    pilot_dir = Path(__file__).resolve().parents[1] / "data" / "pilot"
    if not pilot_dir.is_dir():
        pytest.skip("data/pilot directory not present")

    # 1. 试点已有 pkl 均能正常 load_task（补上默认 solutions=None）并渲染完整表提示词
    for fname in ("toy_sum4.pkl", "rules_constructed_01.pkl", "rules_scaled_06.pkl", "rules_modular_11.pkl"):
        pkl_path = pilot_dir / fname
        loaded = load_task(pkl_path)
        assert loaded.solutions is None
        p_w = loaded.render_prompt("white", 0, 2)
        p_b = loaded.render_prompt("black", 0, 2)
        assert f"Complete input-output table (all {1 << loaded.n_inputs} binary inputs," in p_b
        assert "The rule above describes the behavior exactly; the rows below are examples." not in p_b
        stripped = re.sub(
            r"\n\n## Network Weights\n.*?\n\n(?=## Edit Goal)",
            "\n\n",
            p_w,
            flags=re.DOTALL,
        )
        assert stripped == p_b

    # 2. 与现行构造逻辑重新生成的试点任务提示词逐字完全一致
    pilot_c01 = load_task(pilot_dir / "rules_constructed_01.pkl")
    fresh_c01 = make_rules_constructed_task(PILOT_RULE_SPECS[0], m=8, seed=2001)
    for cond in ("white", "black"):
        for q in (0, 2):
            assert pilot_c01.render_prompt(cond, 0, q) == fresh_c01.render_prompt(cond, 0, q)

    pilot_toy = load_task(pilot_dir / "toy_sum4.pkl")
    fresh_toy = make_toy_sum4(allow_zero_inputs=False)
    for cond in ("white", "black"):
        assert pilot_toy.render_prompt(cond, 0, 3) == fresh_toy.render_prompt(cond, 0, 3)
