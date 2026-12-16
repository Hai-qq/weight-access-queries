"""L2.5 任务族（sweep_routed）与唯一性/条件检验的单元测试。"""

from __future__ import annotations

import itertools
import math
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from wspb.families.patterns import PatternTaskSpec, PatternTerm, compile_pattern_spec, eval_pattern_spec
from wspb.families.sweep import (
    SWEEP_LEVELS,
    SWEEP_SCALES,
    _default_task_seed,
    generate_sweep_specs,
    sweep_l2_block_width,
)
from wspb.families.sweep_routed import (
    DEFAULT_ETA_MIN,
    DEFAULT_LR,
    DEFAULT_WARMUP_STEPS,
    REVIVAL_BIAS_HIGH,
    REVIVAL_BIAS_LOW,
    ROUTED_LEVEL,
    _compute_routed_lr,
    _default_routed_seed,
    _revive_dead_units,
    _unit_contribs,
    check_condition_1,
    check_condition_2,
    check_condition_3_full,
    check_condition_3_swap2,
    check_condition_4,
    make_routed_task_with_meta,
    routed_delete_width,
    routed_keep_width,
    routed_task_id,
    with_removed_coef_magnitude,
)
from wspb.legibility import legibility_auc
from wspb.nets import MLP, bf16_round
from wspb.patches import Patch, apply_patch


@pytest.mark.parametrize("original_coef", [-2, 2])
@pytest.mark.parametrize("magnitude", [1, 3])
def test_with_removed_coef_magnitude(original_coef: int, magnitude: int) -> None:
    terms = (PatternTerm("adj_11", 3), PatternTerm("pat_101", original_coef), PatternTerm("pat_100", -1))
    spec = PatternTaskSpec(index=5, n_inputs=6, terms=terms, remove_idx=1)
    variant = with_removed_coef_magnitude(spec, magnitude)

    assert (variant.index, variant.n_inputs, variant.remove_idx) == (5, 6, 1)
    assert variant.terms[1] == PatternTerm("pat_101", -magnitude if original_coef < 0 else magnitude)
    assert variant.terms[0] is terms[0]
    assert variant.terms[2] is terms[2]
    assert spec.terms[1].coeff == original_coef


def test_pair_task_ids_and_seeds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from make_routed_pairs import pair_task_id_and_seed

    assert pair_task_id_and_seed(5, 1) == ("sweep_S4_L25_d0_05c1", 9_751_000)
    assert pair_task_id_and_seed(5, 3) == ("sweep_S4_L25_d0_05c3", 9_753_000)
    assert pair_task_id_and_seed(14, 3) == ("sweep_S4_L25_d0_14c3", 9_843_000)


def test_routed_widths_ids_and_disjoint_seeds() -> None:
    specs_s2 = generate_sweep_specs("S2")
    spec = specs_s2[0]
    assert routed_task_id("S2", 1) == "sweep_S2_L25_d0_01"
    assert routed_delete_width(spec) == sweep_l2_block_width(
        spec.n_inputs, spec.terms[spec.remove_idx].kind
    )
    # K 宽度随系数单调不减，且等于 ceil(factor * 保留项构造宽度之和)
    k15 = routed_keep_width(spec, 1.5)
    k175 = routed_keep_width(spec, 1.75)
    k20 = routed_keep_width(spec, 2.0)
    assert k15 <= k175 <= k20

    # 默认随机种子区间与 L0–L2 的 _default_task_seed 互不重叠（留足每任务 1000 间隔）
    l012_seeds: set[int] = set()
    for s in SWEEP_SCALES:
        for lv in SWEEP_LEVELS:
            for d in (0, 1):
                for idx in range(1, 5):
                    l012_seeds.add(_default_task_seed(s, lv, d, idx))

    routed_seeds: set[int] = set()
    for s in SWEEP_SCALES:
        for idx in range(1, 5):
            rs = _default_routed_seed(s, idx)
            assert rs >= 9_000_000
            assert rs not in routed_seeds
            routed_seeds.add(rs)
            assert all(abs(rs - old) >= 10_000 for old in l012_seeds)


def test_conditions_catch_violations_and_full_matches_bruteforce() -> None:
    # 构造一个小规范（n=5，两个模式项）
    spec = PatternTaskSpec(
        index=1,
        n_inputs=5,
        terms=(PatternTerm("pat_101", 2), PatternTerm("adj_11", 1)),
        remove_idx=0,  # pat_101 有 3 个检测器，adj_11 有 4 个检测器
    )
    inputs, orig_fn, target_fn, _ = eval_pattern_spec(spec)
    base_net, groups = compile_pattern_spec(spec)
    g_units = tuple(groups[0])  # (0, 1, 2)
    contribs = _unit_contribs(base_net, inputs)
    b1 = float(base_net.biases[1][0])

    # 基准构造网络满足全部 4 个条件
    assert check_condition_1(base_net, inputs, orig_fn, target_fn, g_units)
    assert check_condition_2(contribs, b1, target_fn, g_units)
    assert check_condition_3_swap2(contribs, b1, target_fn, g_units)
    assert check_condition_3_full(contribs, b1, target_fn, g_units)
    assert check_condition_4(contribs, g_units)

    # 1. 往 G 加一个近乎死掉的单元（贡献 0.2）-> 条件 4 失败，条件 2 也失败（去掉它真子集依然成功）
    w0_dead = np.vstack([base_net.weights[0], np.zeros((1, 5))])
    b0_dead = np.concatenate([base_net.biases[0], [1.0]])
    w1_dead = np.concatenate([base_net.weights[1][0], [0.2]])[None, :]
    net_dead = MLP(weights=[w0_dead, w1_dead], biases=[b0_dead, np.zeros(1)], act="relu")
    g_dead = g_units + (base_net.weights[0].shape[0],)
    c_dead = _unit_contribs(net_dead, inputs)
    assert not check_condition_4(c_dead, g_dead)
    assert not check_condition_2(c_dead, 0.0, target_fn, g_dead)

    # 2. 在 K 中复制一个与 G[0] 完全相同的单元，并把两者各放 +1/-1 诱饵或替换 -> 检验 swap1 和 full 均抓出多解
    #    给网络额外加两个相同单元（出边 +2 和 -2），若 G 里把原 unit 0 拆成 u0(+2) 并在 K 加一对 (+2, -2)，
    #    则清零 (u_plus_copy, u1, u2) 同样等价于清零 (u0, u1, u2) 吗？
    #    更直接：K 中加一个全零贡献的单元 u_zero，若 G 里删掉 u0 再清 u_zero 不行，但如果 G 包含 (u0, u1, u2, u_zero_a)
    #    且 K 包含 u_zero_b（都为 0），则 swap1 把 u_zero_a 换成 u_zero_b 也成功！
    n_base = base_net.weights[0].shape[0]
    w0_dup = np.vstack([base_net.weights[0], np.zeros((2, 5))])
    b0_dup = np.concatenate([base_net.biases[0], [0.0, 0.0]])
    w1_dup = np.concatenate([base_net.weights[1][0], [0.0, 0.0]])[None, :]
    net_dup = MLP(weights=[w0_dup, w1_dup], biases=[b0_dup, np.zeros(1)], act="relu")
    c_dup = _unit_contribs(net_dup, inputs)
    g_dup = g_units + (n_base,)
    assert not check_condition_3_swap2(c_dup, 0.0, target_fn, g_dup)
    assert not check_condition_3_full(c_dup, 0.0, target_fn, g_dup)

    # 3. 交叉校验 check_condition_3_full（覆盖 r >= 4 的前后拆半路径）与纯暴力枚举 100% 一致
    rng = np.random.default_rng(12345)
    n_rows, n_h, k_test = 32, 11, 5
    # 构造一个小随机贡献矩阵，使唯一解为 G=(1, 3, 5, 7, 9)，再注入一个额外大小为 4 或 5 的解测试
    c_rand = rng.normal(0.0, 1.5, size=(n_rows, n_h))
    g_test = (1, 3, 5, 7, 9)
    full_rand = c_rand.sum(axis=1)
    keep_mask = np.ones(n_h)
    keep_mask[list(g_test)] = 0.0
    target_rand = np.rint(c_rand @ keep_mask).astype(np.int64)

    def _bruteforce_unique(contribs_mat: np.ndarray, expected: np.ndarray, g_sol: tuple[int, ...], k_max: int) -> bool:
        for r in range(k_max + 1):
            for comb in itertools.combinations(range(contribs_mat.shape[1]), r):
                if comb == g_sol:
                    continue
                km = np.ones(contribs_mat.shape[1])
                if comb:
                    km[list(comb)] = 0.0
                if np.array_equal(np.rint(contribs_mat @ km).astype(np.int64), expected):
                    return False
        return True

    assert check_condition_3_full(c_rand, 0.0, target_rand, g_test, max_units=k_test) == _bruteforce_unique(
        c_rand, target_rand, g_test, k_test
    )

    # 强制令子集 (0, 2, 4, 6) 的列和完全等于 g_test 的列和 -> 存在大小为 4 的第二解（r=4 拆半必须抓出）
    c_alt = c_rand.copy()
    g_sum = c_alt[:, list(g_test)].sum(axis=1)
    c_alt[:, 6] = g_sum - c_alt[:, 0] - c_alt[:, 2] - c_alt[:, 4]
    # 重算 target_rand 使 g_test 仍为解
    target_alt = np.rint(c_alt @ keep_mask).astype(np.int64)
    assert not _bruteforce_unique(c_alt, target_alt, g_test, k_test)
    assert not check_condition_3_full(c_alt, 0.0, target_alt, g_test, max_units=k_test)

    # 强制令大小为 5 的不相交子集 (0, 2, 4, 6, 8) 列和等于 g_test（swap2 查不到，但 full 拆半 r=5 必须抓出）
    c_alt5 = c_rand.copy()
    g_sum5 = c_alt5[:, list(g_test)].sum(axis=1)
    c_alt5[:, 8] = g_sum5 - c_alt5[:, 0] - c_alt5[:, 2] - c_alt5[:, 4] - c_alt5[:, 6]
    target_alt5 = np.rint(c_alt5 @ keep_mask).astype(np.int64)
    assert check_condition_3_swap2(c_alt5, 0.0, target_alt5, g_test)
    assert not check_condition_3_full(c_alt5, 0.0, target_alt5, g_test, max_units=k_test)


def test_make_routed_task_s1_end_to_end_and_summary() -> None:
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from make_routed_tasks import summarize_routed_task

    torch.set_num_threads(1)
    spec = generate_sweep_specs("S1")[0]  # n=6, pat_101(2) + pat_100(1)，删 pat_101
    task, meta = make_routed_task_with_meta(
        "S1",
        spec,
        m=2,
        seed=9_110_000,
        max_steps=3000,
    )
    assert task.task_id == "sweep_S1_L25_d0_01"
    assert task.family == "sweep_S1_L25_d0"
    assert meta["level"] == ROUTED_LEVEL
    assert meta["uniqueness_check"] == "full"
    assert meta["width_factor"] in (1.5, 1.75, 2.0)
    assert meta["hidden_dim"] == meta["K_width"] + meta["k"]
    assert len(meta["train_attempts"]) == 2
    assert all(a >= 1 for a in meta["train_attempts"])
    assert len(meta["revivals"]) == 2
    assert all(isinstance(r, int) and r >= 0 for r in meta["revivals"])
    assert task.solutions is not None and len(task.solutions) == 2

    # S1 规模较小，应完整枚举候选补丁并用 EditTask.success_sets() 交叉验证唯一解
    assert len(task.candidates) > 0
    s_sets = task.success_sets()
    for v_idx, ver in enumerate(task.versions):
        sol = task.solutions[v_idx]
        # 1. 无输出偏置，且已 bf16_round
        assert float(ver.biases[1][0]) == 0.0
        ver_bf16 = bf16_round(ver)
        for a, b in zip(ver.weights + ver.biases, ver_bf16.weights + ver_bf16.biases):
            np.testing.assert_array_equal(a, b)

        # 2. 满足条件 1–4
        assert check_condition_1(ver, task.inputs, task.orig_fn, task.target_fn, sol)
        contribs = _unit_contribs(ver, task.inputs)
        assert check_condition_4(contribs, sol)
        assert check_condition_2(contribs, 0.0, task.target_fn, sol)
        assert check_condition_3_full(contribs, 0.0, task.target_fn, sol)

        # 3. 暴力 success_sets 与唯一解精确匹配
        assert len(s_sets[v_idx]) == 1
        sole_idx = next(iter(s_sets[v_idx]))
        assert task.candidates[sole_idx] == Patch(zero_units=sol)

        # 4. evaluate 与 legibility_auc 正常
        res = task.evaluate(v_idx, Patch(zero_units=sol))
        assert res == {"success": True, "target_acc": 1.0, "protect_acc": 1.0}
        auc = legibility_auc(task, v_idx)
        assert auc is not None and 0.0 <= auc <= 1.0

    # 5. 验证 summarize_routed_task 全部字段
    entry = summarize_routed_task(
        task,
        scale="S1",
        spec_terms=[[t.kind, t.coeff] for t in spec.terms],
        removed_term=[spec.terms[spec.remove_idx].kind, spec.terms[spec.remove_idx].coeff],
        meta=meta,
        gen_seconds=1.234,
    )
    required_keys = {
        "task_id",
        "family",
        "S",
        "L",
        "d_flag",
        "d",
        "n",
        "T",
        "H_base",
        "H",
        "k",
        "m",
        "C_H_k",
        "log10_C_H_k",
        "blind_bound",
        "oracle",
        "white_prompt_chars",
        "black_prompt_chars",
        "skipped_seeds",
        "n_candidates",
        "gen_seconds",
        "terms",
        "removed_term",
        "K_width",
        "width_factor",
        "uniqueness_check",
        "train_attempts",
        "revivals",
    }
    assert required_keys.issubset(entry.keys())
    assert entry["L"] == "L25"
    assert entry["d_flag"] == 0 and entry["d"] == 0
    assert entry["H_base"] == entry["H"] == entry["K_width"] + entry["k"]
    assert entry["C_H_k"] == math.comb(entry["H"], entry["k"])
    assert entry["oracle"] == 1.0
    assert entry["uniqueness_check"] == "full"
    assert len(entry["train_attempts"]) == 2
    assert len(entry["revivals"]) == 2

    # 6. 验证大规模时 build_candidates 保持与 sweep.py 一致（H > 24 时不枚举候选补丁）
    spec_s3 = generate_sweep_specs("S3")[0]
    h_s3 = routed_keep_width(spec_s3, 1.5) + routed_delete_width(spec_s3)
    assert h_s3 > 24
    from wspb.tasks import build_candidates

    assert (
        build_candidates(
            n_hidden=h_s3,
            n_inputs=spec_s3.n_inputs,
            allowed={"zero_units_max": routed_delete_width(spec_s3), "allow_zero_inputs": False},
        )
        == []
    )


def test_width_relaxation_regenerates_whole_task_uniform_width(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证某版本需要放宽宽度时，丢弃旧宽度版本并按新宽度统一重生成全部版本。"""
    import wspb.families.sweep_routed as sr

    spec = generate_sweep_specs("S1")[0]  # pat_101(2) + pat_100(1)，删 pat_101
    base_net, groups = compile_pattern_spec(spec)
    g_base = groups[spec.remove_idx]
    k_base = [u for u in range(base_net.weights[0].shape[0]) if u not in g_base]

    def _build_valid_net(k_width: int, g_width: int) -> MLP:
        # 构造 K 在前 k_width、G 在后 g_width 的精确网络（多出单元补零，仅测外层宽度放宽逻辑）
        w0_k = np.zeros((k_width, spec.n_inputs), dtype=np.float64)
        b0_k = np.zeros(k_width, dtype=np.float64)
        w1_k = np.zeros(k_width, dtype=np.float64)
        w0_k[: len(k_base)] = base_net.weights[0][k_base]
        b0_k[: len(k_base)] = base_net.biases[0][k_base]
        w1_k[: len(k_base)] = base_net.weights[1][0, k_base]

        w0_g = np.zeros((g_width, spec.n_inputs), dtype=np.float64)
        b0_g = np.zeros(g_width, dtype=np.float64)
        w1_g = np.zeros(g_width, dtype=np.float64)
        w0_g[: len(g_base)] = base_net.weights[0][g_base]
        b0_g[: len(g_base)] = base_net.biases[0][g_base]
        w1_g[: len(g_base)] = base_net.weights[1][0, g_base]

        w0 = np.vstack([w0_k, w0_g])
        b0 = np.concatenate([b0_k, b0_g])
        w1 = np.concatenate([w1_k, w1_g])[None, :]
        return bf16_round(MLP(weights=[w0, w1], biases=[b0, np.zeros(1)], act="relu"))

    k15 = routed_keep_width(spec, 1.5)
    k175 = routed_keep_width(spec, 1.75)
    calls_by_k: dict[int, int] = {}

    def _fake_train(inputs, orig_fn, target_fn, *, k_width, g_width, seed, **kwargs):
        calls_by_k[k_width] = calls_by_k.get(k_width, 0) + 1
        # 在 1.5 档：第 1 次调用成功（v0 成功），但之后全失败（v1 试满 3 次失败）
        if k_width == k15:
            if calls_by_k[k_width] == 1:
                return _build_valid_net(k_width, g_width), "ok", 2
            return None, "fail_cond4", 1
        # 在 1.75 档：全部版本成功
        return _build_valid_net(k_width, g_width), "ok", calls_by_k[k_width]

    monkeypatch.setattr(sr, "_train_one_routed_seed", _fake_train)

    task, meta = make_routed_task_with_meta(
        "S1",
        spec,
        m=3,
        seed=9_190_000,
        width_factors=(1.5, 1.75, 2.0),
        max_tries_per_version=3,
    )
    assert meta["width_factor"] == 1.75
    assert meta["K_width"] == k175
    assert meta["hidden_dim"] == k175 + routed_delete_width(spec)
    assert meta["train_attempts"] == [1, 1, 1]
    assert meta["revivals"] == [1, 2, 3]
    assert len(meta["skipped_seeds"]) == 3
    # 全部 3 个版本必须统一使用放宽后的新宽度（不能混杂 1.5 档的 v0）
    assert all(ver.weights[0].shape[0] == meta["hidden_dim"] for ver in task.versions)
    assert calls_by_k[k15] == 4  # v0 成功 1 次 + v1 失败 3 次
    assert calls_by_k[k175] == 3  # 整任务 3 个版本重新生成


def test_dead_unit_revival_and_lr_schedule() -> None:
    """覆盖死单元复活逻辑与热身+余弦学习率调度。"""
    # 1. 学习率调度：前 300 步从 0 线性升到 0.01，之后余弦退火到 5e-4
    max_steps = 6000
    lr_1 = _compute_routed_lr(1, max_steps)
    lr_150 = _compute_routed_lr(150, max_steps)
    lr_peak = _compute_routed_lr(DEFAULT_WARMUP_STEPS, max_steps)
    lr_mid = _compute_routed_lr(DEFAULT_WARMUP_STEPS + (max_steps - DEFAULT_WARMUP_STEPS) // 2, max_steps)
    lr_end = _compute_routed_lr(max_steps, max_steps)
    assert math.isclose(lr_1, DEFAULT_LR / DEFAULT_WARMUP_STEPS, rel_tol=1e-9)
    assert math.isclose(lr_150, DEFAULT_LR * 0.5, rel_tol=1e-9)
    assert math.isclose(lr_peak, DEFAULT_LR, rel_tol=1e-9)
    assert math.isclose(lr_mid, 0.5 * (DEFAULT_LR + DEFAULT_ETA_MIN), rel_tol=1e-9)
    assert math.isclose(lr_end, DEFAULT_ETA_MIN, rel_tol=1e-9)
    assert 0.0 < lr_1 < lr_150 < lr_peak
    assert lr_peak > lr_mid > lr_end

    # 2. 死单元复活：人为弄死两个单元（涵盖 K 区间与 G 区间），验证复活后出边=0、函数不变、多数输入激活、Adam矩清零
    torch.manual_seed(7)
    n_inputs = 6
    n_hidden = 8
    inputs = np.array(list(itertools.product([0.0, 1.0], repeat=n_inputs)), dtype=np.float32)
    x_t = torch.from_numpy(inputs)

    layer0 = torch.nn.Linear(n_inputs, n_hidden, bias=True)
    layer1 = torch.nn.Linear(n_hidden, 1, bias=False)
    optimizer = torch.optim.Adam(list(layer0.parameters()) + list(layer1.parameters()), lr=DEFAULT_LR)

    # 先令所有单元明显活跃，并跑几步 Adam 以填充一阶/二阶矩状态
    with torch.no_grad():
        layer0.bias.fill_(1.0)
        layer1.weight.fill_(1.0)
    target_dummy = torch.zeros(len(inputs), dtype=torch.float32)
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        out = layer1(torch.relu(layer0(x_t))).squeeze(1)
        loss = torch.mean((out - target_dummy) ** 2)
        loss.backward()
        optimizer.step()

    # 人为弄死 2 个单元：unit 1（极负偏置导致全输入恒不激活，死 ReLU）与 unit 6（出边为 0）
    dead_units = [1, 6]
    alive_units = [u for u in range(n_hidden) if u not in dead_units]
    with torch.no_grad():
        layer0.bias[1] = -100.0
        layer1.weight[0, 6] = 0.0
        # 给被弄死的单元保留非零 Adam 状态，便于验证清零生效
        optimizer.state[layer0.weight]["exp_avg"][dead_units] = 0.75
        optimizer.state[layer0.weight]["exp_avg_sq"][dead_units] = 0.50
        optimizer.state[layer0.bias]["exp_avg"][dead_units] = -0.25
        optimizer.state[layer0.bias]["exp_avg_sq"][dead_units] = 0.30
        optimizer.state[layer1.weight]["exp_avg"][:, dead_units] = 0.40
        optimizer.state[layer1.weight]["exp_avg_sq"][:, dead_units] = 0.20

        out_before = layer1(torch.relu(layer0(x_t))).squeeze(1).clone()
        alive_w0_before = layer0.weight[alive_units].clone()
        alive_b0_before = layer0.bias[alive_units].clone()
        alive_w1_before = layer1.weight[:, alive_units].clone()
        alive_m0_before = optimizer.state[layer0.weight]["exp_avg"][alive_units].clone()
        alive_v0_before = optimizer.state[layer0.weight]["exp_avg_sq"][alive_units].clone()

    revived = _revive_dead_units(layer0, layer1, optimizer, x_t)
    assert revived == 2

    with torch.no_grad():
        out_after = layer1(torch.relu(layer0(x_t))).squeeze(1)
        # 函数完全不变
        assert torch.allclose(out_after, out_before, atol=1e-6, rtol=0.0)
        # 复活单元出边精确置 0
        assert torch.all(layer1.weight[0, dead_units] == 0.0)
        # 复活单元入边符合 nn.Linear 默认均匀分布范围，偏置在 [0.1, 0.5]
        bound = 1.0 / math.sqrt(n_inputs)
        assert float(layer0.weight[dead_units].abs().max().item()) <= bound + 1e-6
        assert float(layer0.bias[dead_units].min().item()) >= REVIVAL_BIAS_LOW - 1e-6
        assert float(layer0.bias[dead_units].max().item()) <= REVIVAL_BIAS_HIGH + 1e-6
        # 复活单元在多数输入（> 50%）上激活
        h_after = torch.relu(layer0(x_t))
        for u in dead_units:
            active_frac = float((h_after[:, u] > 0.0).float().mean().item())
            assert active_frac > 0.5, f"revived unit {u} active_frac={active_frac}"

        # 复活单元在 Adam 中的一阶、二阶矩全部清零
        for param, idx_slice in (
            (layer0.weight, (dead_units,)),
            (layer0.bias, (dead_units,)),
            (layer1.weight, (slice(None), dead_units)),
        ):
            st = optimizer.state[param]
            assert torch.all(st["exp_avg"][idx_slice] == 0.0)
            assert torch.all(st["exp_avg_sq"][idx_slice] == 0.0)

        # 活单元权重与 Adam 矩不受影响
        assert torch.equal(layer0.weight[alive_units], alive_w0_before)
        assert torch.equal(layer0.bias[alive_units], alive_b0_before)
        assert torch.equal(layer1.weight[:, alive_units], alive_w1_before)
        assert torch.equal(optimizer.state[layer0.weight]["exp_avg"][alive_units], alive_m0_before)
        assert torch.equal(optimizer.state[layer0.weight]["exp_avg_sq"][alive_units], alive_v0_before)

    # 3. 批量统计验证：复活 32 个死单元后平均激活比例显著高于 50%
    layer0_batch = torch.nn.Linear(n_inputs, 32, bias=True)
    layer1_batch = torch.nn.Linear(32, 1, bias=False)
    opt_batch = torch.optim.Adam(list(layer0_batch.parameters()) + list(layer1_batch.parameters()), lr=DEFAULT_LR)
    with torch.no_grad():
        layer0_batch.bias.fill_(-100.0)
    assert _revive_dead_units(layer0_batch, layer1_batch, opt_batch, x_t) == 32
    with torch.no_grad():
        mean_active = float((torch.relu(layer0_batch(x_t)) > 0.0).float().mean().item())
        assert mean_active > 0.65, f"mean_active={mean_active}"
