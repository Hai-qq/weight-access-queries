"""稳健性重算脚本（scripts/analyze_robustness.py）的单元测试。

覆盖：
1. 分层精确检验：单层与 scipy.stats.fisher_exact(alternative="greater") 一致；两层小例子与暴力枚举一致；
2. 符号检验：平局去掉，全部同向时 p = min(1, 2 * 0.5^n)，与 scipy.stats.binomtest 一致；
3. Clopper–Pearson：n/n 时下限等于 (0.025)^(1/n)，0/n 与一般 k/n 边界；
4. 原口径守卫：假目录与期望值对不上时报错退出，不静默出数也不写输出文件；
5. 无效处理：假结果上「全算成功」「全算失败」两头按定义精确算对，且翻转时正确标「不稳健」。
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import pytest
from scipy.stats import binomtest, fisher_exact

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_robustness as rob  # noqa: E402


def _write_result(runs: Path, exp: str, session_id: str, **fields) -> None:
    """在指定实验目录写一条最小合法的 result.json。"""
    base = {
        "session_id": session_id,
        "task_id": "sweep_S4_L25_d0_01",
        "family": "sweep",
        "version_idx": 0,
        "condition": "white",
        "q": 0,
        "editor": "agy",
        "model": "gemini-4-neon-xhigh",
        "success": False,
        "target_acc": 0.0,
        "protect_acc": 0.0,
        "submitted_patch": {"zero_units": [0], "zero_inputs": []},
        "trials": [],
        "n_turns": 1,
        "tool_calls": [],
        "error": None,
        "usage": {"output_tokens": 100},
        "duration_s": 1.0,
    }
    base.update(fields)
    path = runs / exp / session_id / "result.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(base), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. 分层精确检验
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tf", "tn", "cf", "cn"),
    [
        (13, 16, 0, 16),
        (13, 14, 2, 16),
        (0, 16, 0, 16),
        (5, 5, 1, 5),
        (2, 7, 4, 6),
        (0, 4, 3, 4),
    ],
)
def test_stratified_exact_single_layer_matches_scipy_fisher(tf: int, tn: int, cf: int, cn: int) -> None:
    """只有一层时，分层精确检验必须与 scipy 单侧 Fisher 精确检验一致。"""
    actual = rob.stratified_exact_test([(tf, tn, cf, cn)])
    expected = fisher_exact([[tf, tn - tf], [cf, cn - cf]], alternative="greater").pvalue
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-15)


def test_stratified_exact_two_layers_matches_brute_force() -> None:
    """两层小例子：用所有满足每层边际的分配组合暴力枚举核对卷积结果。"""
    # 层 1：陷阱 3/4 败、对照 1/4 败；层 2：陷阱 2/3 败、对照 0/2 败
    strata = [(3, 4, 1, 4), (2, 3, 0, 2)]
    obs_t = 3 + 2

    # 暴力枚举：在每层 N 个位置中选 n1 个作为陷阱组，其中前 M 个位置是失败样本
    layer_outcomes = []
    for tf, tn, cf, cn in strata:
        n_total = tn + cn
        m_fail = tf + cf
        counts = [
            sum(1 for idx in comb if idx < m_fail)
            for comb in itertools.combinations(range(n_total), tn)
        ]
        layer_outcomes.append(counts)

    total = 0
    ge_obs = 0
    for t1, t2 in itertools.product(layer_outcomes[0], layer_outcomes[1]):
        total += 1
        if t1 + t2 >= obs_t:
            ge_obs += 1
    expected = ge_obs / total

    actual = rob.stratified_exact_test(strata)
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-15)


def test_stratified_exact_edge_cases() -> None:
    assert rob.stratified_exact_test([]) is None
    assert rob.stratified_exact_test([(0, 0, 1, 3)]) is None
    assert rob.stratified_exact_test([(1, 3, 0, 0)]) is None
    # 含一个全 0 失败退化层时不影响另一层的检验
    assert rob.stratified_exact_test([(0, 3, 0, 3), (3, 4, 0, 4)]) == pytest.approx(
        fisher_exact([[3, 1], [0, 4]], alternative="greater").pvalue
    )
    with pytest.raises(ValueError):
        rob.stratified_exact_test([(5, 4, 0, 4)])


# ---------------------------------------------------------------------------
# 2. 符号检验
# ---------------------------------------------------------------------------


def test_sign_test_drops_ties_and_all_same_direction() -> None:
    """平局去掉；全部同向时双侧 p = min(1.0, 2 * 0.5^n)。"""
    for n in range(1, 14):
        expected = min(1.0, 2.0 * (0.5**n))
        assert rob.sign_test(n, 0) == pytest.approx(expected, rel=1e-15)
        assert rob.sign_test(0, n) == pytest.approx(expected, rel=1e-15)
        # 无论加多少平局，结果必须完全不变
        assert rob.sign_test(n, 0, ties=7) == pytest.approx(expected, rel=1e-15)
    # n=1 不能超过 1
    assert rob.sign_test(1, 0) == 1.0
    # 全平局返回 1.0
    assert rob.sign_test(0, 0, ties=10) == 1.0


@pytest.mark.parametrize(("pos", "neg"), [(9, 1), (17, 2), (5, 3), (4, 4), (13, 0)])
def test_sign_test_matches_scipy_binomtest(pos: int, neg: int) -> None:
    n = pos + neg
    assert rob.sign_test(pos, neg, ties=5, alternative="two-sided") == pytest.approx(
        binomtest(pos, n, 0.5, alternative="two-sided").pvalue, rel=1e-12
    )
    assert rob.sign_test(pos, neg, ties=5, alternative="greater") == pytest.approx(
        binomtest(pos, n, 0.5, alternative="greater").pvalue, rel=1e-12
    )


def test_sign_test_rejects_negative_counts() -> None:
    with pytest.raises(ValueError):
        rob.sign_test(-1, 2)
    with pytest.raises(ValueError):
        rob.sign_test(1, 2, ties=-1)


# ---------------------------------------------------------------------------
# 3. Clopper–Pearson 95% 区间与 p 值格式
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 5, 16, 35, 70, 140])
def test_clopper_pearson_all_success_lower_bound(n: int) -> None:
    """n/n 时双侧 95% 下限必须精确等于 (0.025)^(1/n)，上限为 1.0。"""
    lo, hi = rob.clopper_pearson_ci(n, n, alpha=0.05)
    assert lo == pytest.approx(0.025 ** (1.0 / n), rel=1e-12)
    assert hi == 1.0


def test_clopper_pearson_zero_and_invalid() -> None:
    lo, hi = rob.clopper_pearson_ci(0, 20, alpha=0.05)
    assert lo == 0.0
    assert hi == pytest.approx(1.0 - 0.025 ** (1.0 / 20), rel=1e-12)
    with pytest.raises(ValueError):
        rob.clopper_pearson_ci(0, 0)
    with pytest.raises(ValueError):
        rob.clopper_pearson_ci(5, 4)


def test_format_p() -> None:
    assert rob.format_p(None) == "-"
    assert rob.format_p(1.6119e-6) == "1.61e-06"
    assert rob.format_p(1.097e-4) == "1.10e-04"
    assert rob.format_p(0.0007286) == "7.29e-04"
    assert rob.format_p(0.007537) == "0.0075"
    assert rob.format_p(1.0) == "1.0000"


# ---------------------------------------------------------------------------
# 4. 原口径守卫：对不上期望值时报错退出，不静默出数
# ---------------------------------------------------------------------------


def test_original_guard_fails_on_fake_runs_dir(tmp_path: Path) -> None:
    """构造一个与期望值不符的假 runs 目录，CLI 必须报错退出且不写 --out。"""
    fake_runs = tmp_path / "runs"
    _write_result(fake_runs, "sweep_neon", "s1", task_id="sweep_S4_L25_d0_01", version_idx=0, success=True)
    _write_result(fake_runs, "l25_tools", "t1", task_id="sweep_S4_L25_d0_01", version_idx=0, condition="white_tools", success=True)
    out_file = tmp_path / "should_not_exist.txt"

    with pytest.raises(SystemExit) as excinfo:
        rob.main(["--runs-dir", str(fake_runs), "--out", str(out_file)])
    assert "原口径守卫失败" in str(excinfo.value)
    assert not out_file.exists()


def test_original_guard_catches_single_flipped_session(tmp_path: Path) -> None:
    """只篡改真实数据里的 1 条会话（把 sweep_neon 中一条成功改成失败），原口径守卫立即拦截。"""
    real_runs = ROOT / "runs"
    fake_runs = tmp_path / "runs"
    fake_runs.mkdir()
    for child in real_runs.iterdir():
        if child.is_dir() and child.name != "sweep_neon":
            (fake_runs / child.name).symlink_to(child)

    # 复制 sweep_neon 目录结构，仅篡改 1 条 S4 L2.5 会话
    fake_sweep = fake_runs / "sweep_neon"
    fake_sweep.mkdir()
    flipped = False
    for session_dir in sorted((real_runs / "sweep_neon").iterdir()):
        res_path = session_dir / "result.json"
        if not res_path.is_file():
            continue
        rec = json.loads(res_path.read_text(encoding="utf-8"))
        if not flipped and rec["task_id"].startswith("sweep_S4_L25_d0_") and rec.get("success") is True:
            rec["success"] = False
            flipped = True
            target_dir = fake_sweep / session_dir.name
            target_dir.mkdir()
            (target_dir / "result.json").write_text(json.dumps(rec), encoding="utf-8")
        else:
            (fake_sweep / session_dir.name).symlink_to(session_dir)
    assert flipped

    out_file = tmp_path / "out.txt"
    with pytest.raises(SystemExit) as excinfo:
        rob.main(["--runs-dir", str(fake_runs), "--out", str(out_file)])
    assert "第1节" in str(excinfo.value)
    assert not out_file.exists()


# ---------------------------------------------------------------------------
# 5. 无效处理两头与稳健/不稳健判定（假结果精确验证）
# ---------------------------------------------------------------------------


def test_section1_invalid_handling_both_bounds(tmp_path: Path) -> None:
    """第 1 节假结果：验证原口径排除、全算成功与全算失败两头精确按定义计算。"""
    runs = tmp_path / "runs"
    # 2 个任务 × 2 版本：
    # task 01: q0=(成, 败), tools=(成, 无效)
    # task 02: q0=(耗尽, 报错), tools=(成, 败)
    t1, t2 = "sweep_S4_L25_d0_01", "sweep_S4_L25_d0_02"
    _write_result(runs, "sweep_neon", "q0_01_0", task_id=t1, version_idx=0, success=True)
    _write_result(runs, "sweep_neon", "q0_01_1", task_id=t1, version_idx=1, success=False)
    _write_result(runs, "sweep_neon", "q0_02_0", task_id=t2, version_idx=0, error="budget_exhausted: cap", submitted_patch=None)
    _write_result(runs, "sweep_neon", "q0_02_1", task_id=t2, version_idx=1, error="editor_error: boom", submitted_patch=None)

    _write_result(runs, "l25_tools", "tl_01_0", task_id=t1, version_idx=0, condition="white_tools", success=True)
    _write_result(
        runs, "l25_tools", "tl_01_1", task_id=t1, version_idx=1, condition="white_tools",
        success=True, tool_audit={"flags": ["outside"]},
    )
    _write_result(runs, "l25_tools", "tl_02_0", task_id=t2, version_idx=0, condition="white_tools", success=True)
    _write_result(runs, "l25_tools", "tl_02_1", task_id=t2, version_idx=1, condition="white_tools", success=False)

    sec1 = rob.compute_section1(runs, exps=["sweep_neon", "l25_tools"])
    # 原口径：q0 有效 3（成 1，耗尽 1，答错 1，报错 1）；tools 有效 3（成 2，无效 1）
    assert sec1["combo_stats"][("white", 0, "bin")] == {
        "valid": 3, "success": 1, "exhausted": 1, "wrong": 1, "invalid": 0, "error": 1,
    }
    assert sec1["combo_stats"][("white_tools", 0, "bin")] == {
        "valid": 3, "success": 2, "exhausted": 0, "wrong": 1, "invalid": 1, "error": 0,
    }
    # 全算成功：q0=(1,0)+(0,1)=2/4，tools=(1,1)+(1,0)=3/4
    # 任务 01: q0=1 vs tools=2 (tools 多)；任务 02: q0=1 vs tools=1 (持平)
    s_ok = sec1["by_mode"]["all_success"]
    assert s_ok["rates"][("white", 0, "bin")] == (2, 4)
    assert s_ok["rates"][("white_tools", 0, "bin")] == (3, 4)
    assert s_ok["comparisons"]["tools_vs_q0"]["task"]["b_more"] == 1
    assert s_ok["comparisons"]["tools_vs_q0"]["task"]["a_more"] == 0
    assert s_ok["comparisons"]["tools_vs_q0"]["task"]["ties"] == 1

    # 全算失败：q0=(1,0)+(0,0)=1/4，tools=(1,0)+(1,0)=2/4
    # 任务 01: q0=1 vs tools=1 (持平)；任务 02: q0=0 vs tools=1 (tools 多)
    s_fail = sec1["by_mode"]["all_failure"]
    assert s_fail["rates"][("white", 0, "bin")] == (1, 4)
    assert s_fail["rates"][("white_tools", 0, "bin")] == (2, 4)
    assert s_fail["comparisons"]["tools_vs_q0"]["task"]["b_more"] == 1
    assert s_fail["comparisons"]["tools_vs_q0"]["task"]["a_more"] == 0
    assert s_fail["comparisons"]["tools_vs_q0"]["task"]["ties"] == 1


def test_section3_invalid_bounds_and_non_robust_detection(tmp_path: Path) -> None:
    """第 3 节假结果：验证两头精确数值，以及一头显著性翻转时判「不稳健」。"""
    data_dir = tmp_path / "traps"
    data_dir.mkdir()
    versions = []
    # 构造 1 层（规格 1，disguised），5 陷阱 + 5 对照
    for i in range(1, 6):
        versions.append({"file": f"t_{i}.pkl", "spec": 1, "class": "disguised", "pair": f"disguised_{i:02d}"})
        versions.append({"file": f"c_{i}.pkl", "spec": 1, "class": "control", "pair": f"disguised_{i:02d}"})
    (data_dir / "summary.json").write_text(json.dumps({"versions": versions}), encoding="utf-8")

    runs = tmp_path / "runs"
    # flash：陷阱 3 败 + 2 无效，对照 0 败 + 5 成
    # 原口径：3/3 vs 0/5，Fisher/分层 p = 1/C(8,3) = 1/56 ≈ 0.0179 < 0.05
    # 无效全算成功：3/5 vs 0/5，p = C(5,3)/C(10,5) = 10/252 ≈ 0.0833 > 0.05（翻转！）
    # 无效全算失败：5/5 vs 0/5，p = 1/252 ≈ 0.00397 < 0.05
    for i in range(1, 6):
        if i <= 3:
            _write_result(runs, "f", f"t_{i}_white_q0", model="gemini-3.8-flash-high", success=False)
        else:
            _write_result(
                runs, "f", f"t_{i}_white_q0", model="gemini-3.8-flash-high",
                success=True, tool_calls=[{"step_type": "tool", "tool_name": "run_command"}],
            )
        _write_result(runs, "f", f"c_{i}_white_q0", model="gemini-3.8-flash-high", success=True)

    sec3 = rob.compute_section3(runs, data_dir=data_dir, exps={"flash": "f"})
    assert sec3["by_mode"]["exclude"]["flash"]["trap_fail"] == 3
    assert sec3["by_mode"]["exclude"]["flash"]["trap_n"] == 3
    assert sec3["by_mode"]["exclude"]["flash"]["strat_p"] == pytest.approx(1 / 56)

    assert sec3["by_mode"]["all_success"]["flash"]["trap_fail"] == 3
    assert sec3["by_mode"]["all_success"]["flash"]["trap_n"] == 5
    assert sec3["by_mode"]["all_success"]["flash"]["strat_p"] == pytest.approx(
        fisher_exact([[3, 2], [0, 5]], alternative="greater").pvalue
    )

    assert sec3["by_mode"]["all_failure"]["flash"]["trap_fail"] == 5
    assert sec3["by_mode"]["all_failure"]["flash"]["trap_n"] == 5
    assert sec3["by_mode"]["all_failure"]["flash"]["strat_p"] == pytest.approx(1 / 252)

    assert sec3["robust"] is False
    txt = rob.format_section3(sec3)
    assert "不稳健" in txt and "无效和报错全算成功" in txt


def test_section5_invalid_bounds_cochran_armitage(tmp_path: Path) -> None:
    """第 5 节假结果：验证 B1–B4 无效和报错全算成功/全算失败时的 Cochran–Armitage。"""
    curve_dir = tmp_path / "curve"
    ref_dir = tmp_path / "ref"
    curve_dir.mkdir()
    ref_dir.mkdir()

    versions = []
    for b_idx, b_name in enumerate(("B1", "B2", "B3", "B4"), start=1):
        for k in range(2):
            versions.append({"file": f"{b_name}_{k}.pkl", "spec": 1, "bin": b_name, "class": b_name, "pair": f"{b_name}_{k}"})
    (curve_dir / "summary.json").write_text(json.dumps({"versions": versions}), encoding="utf-8")
    (ref_dir / "summary.json").write_text(json.dumps({"versions": []}), encoding="utf-8")

    runs = tmp_path / "runs"
    # low: B1 0/2, B2 0/2, B3 1/2, B4 2/2（无无效）
    # flash: B1 (成, 报错), B2 (成, 无效), B3 (败, 成), B4 (败, 败)
    low_ok = {"B1": [True, True], "B2": [True, True], "B3": [False, True], "B4": [False, False]}
    for b_name, vals in low_ok.items():
        for k, ok in enumerate(vals):
            _write_result(runs, "cl", f"{b_name}_{k}_white_q0", model="gemini-4-neon-low", success=ok)

    _write_result(runs, "cf", "B1_0_white_q0", model="gemini-3.8-flash-high", success=True)
    _write_result(runs, "cf", "B1_1_white_q0", model="gemini-3.8-flash-high", error="response_error: err", submitted_patch=None)
    _write_result(runs, "cf", "B2_0_white_q0", model="gemini-3.8-flash-high", success=True)
    _write_result(runs, "cf", "B2_1_white_q0", model="gemini-3.8-flash-high", success=True, tool_calls=[{"tool_name": "run_command"}])
    _write_result(runs, "cf", "B3_0_white_q0", model="gemini-3.8-flash-high", success=False)
    _write_result(runs, "cf", "B3_1_white_q0", model="gemini-3.8-flash-high", success=True)
    _write_result(runs, "cf", "B4_0_white_q0", model="gemini-3.8-flash-high", success=False)
    _write_result(runs, "cf", "B4_1_white_q0", model="gemini-3.8-flash-high", success=False)

    sec5 = rob.compute_section5(
        runs, curve_data_dir=curve_dir, ref_data_dir=ref_dir,
        curve_exps={"low": "cl", "flash": "cf"}, ref_exps={"low": "rl", "flash": "rf"},
    )
    assert sec5["by_mode"]["exclude"]["flash"]["fails"] == [0, 0, 1, 2]
    assert sec5["by_mode"]["exclude"]["flash"]["valids"] == [1, 1, 2, 2]
    assert sec5["by_mode"]["all_success"]["flash"]["fails"] == [0, 0, 1, 2]
    assert sec5["by_mode"]["all_success"]["flash"]["valids"] == [2, 2, 2, 2]
    assert sec5["by_mode"]["all_failure"]["flash"]["fails"] == [1, 1, 1, 2]
    assert sec5["by_mode"]["all_failure"]["flash"]["valids"] == [2, 2, 2, 2]
    z_exp, p_exp = rob.cochran_armitage_one_sided([1, 1, 2, 4], [4, 4, 4, 4], rob.BIN_MIDPOINTS)
    assert sec5["by_mode"]["all_failure"]["pooled"]["z"] == pytest.approx(z_exp)
    assert sec5["by_mode"]["all_failure"]["pooled"]["p"] == pytest.approx(p_exp)


def test_section6_and_section7_invalid_bounds(tmp_path: Path) -> None:
    """第 6 节与第 7 节假结果：验证弱成强败最坏情况与全对 Clopper–Pearson 上下界。"""
    runs = tmp_path / "runs"
    sids = {
        "red_S2_R1_r1_01_v0_white_q0",
        "red_S2_R1_r1_01_v1_white_q0",
    }
    ed_map = {"neon-xhigh": ["xh"], "neon-low": ["nl"], "flash-high": ["fh"], "gpt-oss-120b": ["os"]}
    # v0: xh=无效(强方), nl=成, fh=成, os=败 -> 全算成 0 违例，全算败 1 违例（xh败、nl/fh成），最坏情况 1 违例
    # v1: xh=成, nl=败, fh=无效(弱方), os=败 -> 全算成 1 违例（nl败、fh成），全算败 0 违例，最坏情况 1 违例
    _write_result(runs, "xh", "red_S2_R1_r1_01_v0_white_q0", success=True, tool_calls=[{"tool_name": "run_command"}])
    _write_result(runs, "xh", "red_S2_R1_r1_01_v1_white_q0", success=True)
    _write_result(runs, "nl", "red_S2_R1_r1_01_v0_white_q0", success=True)
    _write_result(runs, "nl", "red_S2_R1_r1_01_v1_white_q0", success=False)
    _write_result(runs, "fh", "red_S2_R1_r1_01_v0_white_q0", success=True)
    _write_result(runs, "fh", "red_S2_R1_r1_01_v1_white_q0", success=True, tool_calls=[{"tool_name": "run_command"}])
    _write_result(runs, "os", "red_S2_R1_r1_01_v0_white_q0", success=False)
    _write_result(runs, "os", "red_S2_R1_r1_01_v1_white_q0", success=False)

    sec6 = rob.compute_section6(runs, keys=sids, editors_map=ed_map)
    assert sec6["white"]["orig_viol_sessions"] == 0
    assert sec6["white"]["by_mode"]["all_success"]["n_viol_sessions"] == 1
    assert sec6["white"]["by_mode"]["all_failure"]["n_viol_sessions"] == 1
    assert sec6["white"]["worst_case"]["n_viol_sessions"] == 2
    assert sec6["robust"] is False

    # 第 7 节：xh 有 1 个有效成功 + 1 个无效 -> 全算成功 2/2（任务 1/1），全算失败 1/2（任务 0/1）
    sec7 = rob.compute_section7(runs, keys=sids, exps=["xh"])
    assert sec7["by_mode"]["exclude"]["all"]["session_ok"] == 1
    assert sec7["by_mode"]["exclude"]["all"]["session_n"] == 1
    assert sec7["by_mode"]["all_success"]["all"]["session_ok"] == 2
    assert sec7["by_mode"]["all_success"]["all"]["task_ok"] == 1
    assert sec7["by_mode"]["all_success"]["all"]["session_ci"][0] == pytest.approx(0.025 ** 0.5)
    assert sec7["by_mode"]["all_failure"]["all"]["session_ok"] == 1
    assert sec7["by_mode"]["all_failure"]["all"]["task_ok"] == 0
    assert sec7["robust"] is False
    assert "不稳健" in rob.format_section7(sec7)


def test_section4_invalid_bounds_rescue(tmp_path: Path) -> None:
    """第 4 节假结果：验证双边无效时「全算成功」「全算失败」和最保守异向边界的救回数。"""
    data_dir = tmp_path / "traps"
    data_dir.mkdir()
    versions = [
        {"file": "t1.pkl", "spec": 1, "class": "disguised", "pair": "disguised_01"},
        {"file": "t2.pkl", "spec": 1, "class": "kept_impostor", "pair": "kept_impostor_01"},
        {"file": "t3.pkl", "spec": 3, "class": "disguised", "pair": "disguised_02"},
    ]
    (data_dir / "summary.json").write_text(json.dumps({"versions": versions}), encoding="utf-8")

    runs = tmp_path / "runs"
    # t1: white=败, tools=无效
    # t2: white=无效, tools=成
    # t3: white=败, tools=成
    _write_result(runs, "w", "t1_white_q0", model="gemini-3.8-flash-high", success=False)
    _write_result(runs, "w", "t2_white_q0", model="gemini-3.8-flash-high", success=True, tool_calls=[{"tool_name": "run_command"}])
    _write_result(runs, "w", "t3_white_q0", model="gemini-3.8-flash-high", success=False)

    _write_result(
        runs, "t", "t1_white_tools_q0", condition="white_tools", model="gemini-3.8-flash-high",
        success=True, tool_audit={"flags": ["outside"]},
    )
    _write_result(runs, "t", "t2_white_tools_q0", condition="white_tools", model="gemini-3.8-flash-high", success=True)
    _write_result(runs, "t", "t3_white_tools_q0", condition="white_tools", model="gemini-3.8-flash-high", success=True)

    sec4 = rob.compute_section4(
        runs, data_dir=data_dir, tools_exps={"flash": "t"}, white_exps={"flash": "w"},
    )
    # 原口径：仅 t3 两边有效 -> 救回 1
    assert sec4["by_mode"]["exclude"]["flash"]["rescued"] == 1
    assert sec4["by_mode"]["exclude"]["flash"]["n_pairs"] == 1
    # 全算成功：t1 救回，t2 都成，t3 救回 -> 救回 2，都成 1
    assert sec4["by_mode"]["all_success"]["flash"]["rescued"] == 2
    assert sec4["by_mode"]["all_success"]["flash"]["both_ok"] == 1
    # 全算失败：t1 都败，t2 救回，t3 救回 -> 救回 2，都败 1
    assert sec4["by_mode"]["all_failure"]["flash"]["rescued"] == 2
    assert sec4["by_mode"]["all_failure"]["flash"]["both_fail"] == 1
    # 最保守异向（white 无效算成、tools 无效算败）：t1 都败，t2 都成，t3 救回 -> 救回 1
    assert sec4["by_mode"]["worst_case"]["flash"]["rescued"] == 1


def test_cli_stdout_without_out_flag(capsys: pytest.CaptureFixture[str]) -> None:
    """不给 --out 时将 7 节完整报告打印到标准输出，且原口径全部核对通过。"""
    rob.main(["--runs-dir", str(ROOT / "runs")])
    out = capsys.readouterr().out
    for idx in range(1, 8):
        assert f"## {idx}." in out
    assert "判定：" in out

