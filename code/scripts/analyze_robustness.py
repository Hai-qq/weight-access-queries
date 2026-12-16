"""稳健性重算脚本：将现有主结果改按任务（规格）聚合，并给出无效/报错会话的上下界（DESIGN 5.13 节）。

涵盖 7 节：
1. S4 L2.5 单隐层（q=0 对 white_tools、q=2 bin、q=2 acc）；
2. 系数配对（两批 12 个规格对，c1 对 c3）；
3. 陷阱批不用工具（按规格、类别分层精确检验）；
4. 陷阱批用工具救回（符号检验与无效上下界）；
5. 冒充 margin 曲线（Cochran–Armitage 趋势检验、无效上下界与各档规格构成）；
6. 编辑者嵌套（四家编辑者最坏情况下的「弱成强败」）；
7. 冗余族 Neon xhigh 全对（会话级与任务级 Clopper–Pearson 95% 下限）。

每一节固定四部分：
- 原口径：复现现有汇总中的数值，并与脚本中写死的期望值逐个核对，对不上立即报错退出；
- 按任务聚合的检验；
- 无效和报错全算成功时的结果；
- 无效和报错全算失败时的结果；
并按两种无效处理下结论方向是否保持不变打印「稳健」或「不稳健」（说明哪一头翻了）。

用法：
    python scripts/analyze_robustness.py [--runs-dir runs] [--out runs/robustness_summary.txt]
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Literal, Sequence

from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from analyze_coef_mechanism import session_outcome  # noqa: E402
from analyze_l25_q import (  # noqa: E402
    BASELINE as L25_BASELINE,
    feedback_of,
    load_results as load_l25_results,
    mcnemar_exact_p,
    outcome as l25_outcome,
)
from analyze_sweep import classify_result  # noqa: E402
from analyze_trap_batch import (  # noqa: E402
    TRAP_CLASSES,
    fisher_one_sided,
    load_outcomes as load_trap_outcomes,
    pooled as pool_trap_tallies,
    rescue as trap_rescue,
    session_id_of,
    sign_p_one_sided,
    tally as tally_trap_outcomes,
)
from analyze_trap_curve import (  # noqa: E402
    BIN_MIDPOINTS,
    BIN_NAMES,
    CURVE_EDITORS,
    cochran_armitage_one_sided,
    curve_tallies,
    extract_ref_groups,
    load_curve_outcomes,
)

InvalidMode = Literal["exclude", "all_success", "all_failure"]

# 与 compare_redundant_editors.EDITORS 一致的强弱顺序
EDITOR_ORDER: tuple[str, ...] = ("neon-xhigh", "neon-low", "flash-high", "gpt-oss-120b")

# S4 L2.5 涉及的 4 个实验与条件组合
L25_EXPS: list[str] = ["sweep_neon", "l25_tools", "l25_q2", "l25_q2acc"]
L25_PREFIX = "sweep_S4_L25_d0_"
L25_CONDITIONS: list[str] = ["white", "white_tools"]
L25_COMBOS: tuple[tuple[str, int, str, str], ...] = (
    ("white", 0, "bin", "white q=0"),
    ("white_tools", 0, "bin", "white_tools q=0"),
    ("white", 2, "bin", "white q=2(bin)"),
    ("white", 2, "acc", "white q=2(acc)"),
)

# 陷阱批默认实验
TRAP_WHITE_EXPS: dict[str, str] = {
    "xhigh": "trapbatch_xhigh",
    "low": "trapbatch_low",
    "flash": "trapbatch_flash",
}
TRAP_TOOLS_EXPS: dict[str, str] = {
    "low": "trapbatch_low_tools",
    "flash": "trapbatch_flash_tools",
}
TRAP_TOOLS_WHITE_EXPS: dict[str, str] = {
    "low": "trapbatch_low",
    "flash": "trapbatch_flash",
}

# 现有汇总文件里的原口径期望值（逐个核对，对不上立即报错退出，不允许静默改口径）
EXPECTED_ORIGINAL: dict[str, Any] = {
    "sec1": {
        "n_tasks": 16,
        "combos": {
            ("white", 0, "bin"): {"valid": 32, "success": 16, "exhausted": 14, "wrong": 2, "invalid": 0, "error": 0},
            ("white_tools", 0, "bin"): {"valid": 31, "success": 31, "exhausted": 0, "wrong": 0, "invalid": 1, "error": 0},
            ("white", 2, "bin"): {"valid": 32, "success": 19, "exhausted": 6, "wrong": 7, "invalid": 0, "error": 0},
            ("white", 2, "acc"): {"valid": 32, "success": 19, "exhausted": 6, "wrong": 7, "invalid": 0, "error": 0},
        },
        "version_pairs": {
            "tools_vs_q0": {"n": 31, "both_ok": 16, "only_b": 15, "only_a": 0, "both_fail": 0},
            "q2bin_vs_q0": {"n": 32, "both_ok": 16, "only_b": 3, "only_a": 0, "both_fail": 13},
            "q2acc_vs_q0": {"n": 32, "both_ok": 16, "only_b": 3, "only_a": 0, "both_fail": 13},
            "q2acc_vs_q2bin": {"n": 32, "both_ok": 19, "only_b": 0, "only_a": 0, "both_fail": 13},
        },
    },
    "sec2": {
        "n_specs": 12,
        "n_version_pairs": 24,
        "c1_ok": 6,
        "c3_ok": 21,
        "both_ok": 4,
        "only_c3": 17,
        "only_c1": 2,
        "both_fail": 1,
        "invalid": 0,
        "error": 0,
        "mcnemar_p": 382 / 524288,  # 7.29e-04（四位小数 0.0007）
        "batch1": {"n_pairs": 12, "c1_ok": 3, "c3_ok": 10, "only_c3": 8, "only_c1": 1},
        "batch2": {"n_pairs": 12, "c1_ok": 3, "c3_ok": 11, "only_c3": 9, "only_c1": 1},
    },
    "sec3": {
        "xhigh": {"trap_fail": 0, "trap_n": 16, "ctrl_fail": 0, "ctrl_n": 16, "fisher_p": 1.0, "fisher_p_str": "1.0000", "invalid": 0, "error": 0},
        "low": {"trap_fail": 13, "trap_n": 16, "ctrl_fail": 0, "ctrl_n": 16, "fisher_p": 969 / 601080390, "fisher_p_str": "1.61e-06", "invalid": 0, "error": 0},
        "flash": {"trap_fail": 13, "trap_n": 14, "ctrl_fail": 2, "ctrl_n": 16, "fisher_p": 1590 / 145422675, "fisher_p_str": "1.09e-05", "invalid": 2, "error": 0},
    },
    "sec4": {
        "low": {
            "n_pairs": 16, "white_fail": 13, "rescued": 13, "worse": 0, "both_fail": 0, "both_ok": 3,
            "sign_p_1s": 1 / 8192, "sign_p_1s_str": "1.22e-04",
            "tools_trap_fail": 0, "tools_trap_n": 16, "tools_ctrl_fail": 0, "tools_ctrl_n": 16,
            "tools_invalid": 0, "tools_error": 0,
        },
        "flash": {
            "n_pairs": 13, "white_fail": 12, "rescued": 12, "worse": 0, "both_fail": 0, "both_ok": 1,
            "sign_p_1s": 1 / 4096, "sign_p_1s_str": "2.44e-04",
            "tools_trap_fail": 0, "tools_trap_n": 15, "tools_ctrl_fail": 0, "tools_ctrl_n": 13,
            "tools_invalid": 4, "tools_error": 0,
        },
    },
    "sec5": {
        "low": {"fails": [0, 0, 3, 3], "valids": [8, 8, 8, 8], "z_str": "2.4306", "p_str": "0.0075", "invalid": 0, "error": 0},
        "flash": {"fails": [0, 0, 2, 4], "valids": [7, 6, 8, 7], "z_str": "2.7968", "p_str": "0.0026", "invalid": 2, "error": 2},
        "pooled": {"fails": [0, 0, 5, 7], "valids": [15, 14, 16, 15], "z_str": "3.6955", "p_str": "1.10e-04"},
        "ref_b0_pooled": (1, 16),
        "ref_b5_pooled": (12, 14),
    },
    "sec6": {
        "all_total": 140,
        # 11-27 工具会话审计（DESIGN 5.15）把 gpt-oss 用工具的 2 个会话改判无效（调了 search_web）：
        # 四家都有效 125 → 123，成成成败 87 → 86、成成成成 33 → 32；不用工具部分不变。
        "all_valid_four": 123,
        "all_weak_win_strong_fail": 0,
        "all_patterns": {"成成成败": 86, "成成成成": 32, "成败败败": 4, "成成败败": 1},
        "white_total": 70,
        "white_valid_four": 67,
        "white_weak_win_strong_fail": 0,
    },
    "sec7": {
        "n_sessions": 140,
        "n_success": 140,
        "white_success": 70,
        "white_total": 70,
        "tools_success": 70,
        "tools_total": 70,
        "invalid": 0,
        "error": 0,
        "n_tasks": 35,
        "tasks_all_ok": 35,
    },
}

_COMPARE_MOD: Any = None


def _get_compare_editors_module() -> Any:
    """延迟并静默导入 compare_redundant_editors（避免其顶层 print 和 chdir 副作用）。"""
    global _COMPARE_MOD
    if _COMPARE_MOD is None:
        old_cwd = os.getcwd()
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                import compare_redundant_editors as mod  # noqa: E402
        finally:
            os.chdir(old_cwd)
        _COMPARE_MOD = mod
    return _COMPARE_MOD


def _load_redundant_with_compare(
    runs_dir: Path, exps: list[str], keys: set[str] | None = None,
) -> dict[str, dict]:
    """复用 compare_redundant_editors.load 读取冗余族结果；支持自定义 runs_dir。"""
    mod = _get_compare_editors_module()
    target_keys = mod.keys if keys is None else keys
    if runs_dir.name == "runs" and target_keys is mod.keys:
        old_cwd = os.getcwd()
        try:
            os.chdir(runs_dir.parent)
            return mod.load(exps)
        finally:
            os.chdir(old_cwd)
    out: dict[str, dict] = {}
    for exp in exps:
        exp_dir = runs_dir / exp
        if not exp_dir.is_dir():
            continue
        for path in sorted(exp_dir.glob("*/result.json")):
            rec = json.loads(path.read_text(encoding="utf-8"))
            if rec["session_id"] in target_keys:
                out[rec["session_id"]] = rec
    return out


# ---------------------------------------------------------------------------
# 独立统计函数
# ---------------------------------------------------------------------------


def format_p(p: float | None) -> str:
    """格式化 p 值：小于 0.001 用科学计数保留 3 位有效数字，否则保留 4 位小数。"""
    if p is None:
        return "-"
    if p == 0.0:
        return "0.00e+00"
    if p < 0.001:
        return f"{p:.2e}"
    return f"{p:.4f}"


def sign_test(
    pos: int, neg: int, ties: int = 0, *, alternative: Literal["two-sided", "greater", "less"] = "two-sided",
) -> float:
    """精确二项符号检验（去掉平局，默认双侧）。

    pos 为正向个数，neg 为反向个数，ties 为平局个数（仅校验非负后剔除）。
    全部同向（pos 或 neg 为 0）且双侧时返回 min(1.0, 2 * 0.5^n)。
    """
    if pos < 0 or neg < 0 or ties < 0:
        raise ValueError(f"计数不能为负：pos={pos}, neg={neg}, ties={ties}")
    n = pos + neg
    if n == 0:
        return 1.0
    denom = 1 << n
    if alternative == "two-sided":
        k = min(pos, neg)
        tail = sum(math.comb(n, i) for i in range(k + 1))
        return min(1.0, (2 * tail) / denom)
    if alternative == "greater":
        tail = sum(math.comb(n, i) for i in range(pos, n + 1))
        return tail / denom
    if alternative == "less":
        tail = sum(math.comb(n, i) for i in range(0, pos + 1))
        return tail / denom
    raise ValueError(f"不支持的备择方向：{alternative!r}")


def stratified_exact_test(strata: Sequence[tuple[int, int, int, int]]) -> float | None:
    """分层精确检验：各层边际固定，对各层超几何分布作精确整数卷积，返回单侧 p = P(T >= 观测值)。

    strata 中每项为 (trap_fail, trap_n, ctrl_fail, ctrl_n)。
    总陷阱数或总对照数为 0 时返回 None。
    """
    if not strata:
        return None
    total_trap_n = 0
    total_ctrl_n = 0
    obs_t = 0
    dist: dict[int, int] = {0: 1}
    total_ways = 1

    for trap_fail, trap_n, ctrl_fail, ctrl_n in strata:
        if trap_n < 0 or ctrl_n < 0 or not (0 <= trap_fail <= trap_n) or not (0 <= ctrl_fail <= ctrl_n):
            raise ValueError(
                f"非法分层计数：trap={trap_fail}/{trap_n}, ctrl={ctrl_fail}/{ctrl_n}"
            )
        total_trap_n += trap_n
        total_ctrl_n += ctrl_n
        obs_t += trap_fail
        n_total = trap_n + ctrl_n
        m_fail = trap_fail + ctrl_fail
        if n_total == 0:
            continue
        lo = max(0, m_fail - ctrl_n)
        hi = min(m_fail, trap_n)
        layer_ways = {
            k: math.comb(m_fail, k) * math.comb(n_total - m_fail, trap_n - k)
            for k in range(lo, hi + 1)
        }
        total_ways *= math.comb(n_total, trap_n)
        next_dist: dict[int, int] = defaultdict(int)
        for s_val, w_prev in dist.items():
            for k, w_cur in layer_ways.items():
                next_dist[s_val + k] += w_prev * w_cur
        dist = next_dist

    if total_trap_n == 0 or total_ctrl_n == 0:
        return None
    tail_ways = sum(w for t_val, w in dist.items() if t_val >= obs_t)
    return tail_ways / total_ways


def stratified_cochran_armitage_one_sided(
    strata_fails: Sequence[Sequence[int]],
    strata_valids: Sequence[Sequence[int]],
    scores: Sequence[float] = BIN_MIDPOINTS,
) -> tuple[float | None, float | None]:
    """按层汇总的单侧 Cochran–Armitage 趋势检验（与 analyze_trap_curve 同口径方差，单层时与之完全一致）。"""
    if len(strata_fails) != len(strata_valids):
        raise ValueError("strata_fails 与 strata_valids 层数必须一致")
    total_t = 0.0
    total_v = 0.0
    for fails, valids in zip(strata_fails, strata_valids):
        if not (len(fails) == len(valids) == len(scores)):
            raise ValueError("每层 fails、valids、scores 长度必须一致")
        for x, n in zip(fails, valids):
            if n < 0 or x < 0 or x > n:
                raise ValueError(f"非法计数：fail={x}, valid={n}")
        n_layer = sum(valids)
        x_layer = sum(fails)
        if n_layer == 0 or x_layer == 0 or x_layer == n_layer:
            continue
        p_bar = x_layer / n_layer
        t_bar = sum(n * t for n, t in zip(valids, scores)) / n_layer
        s_tt = sum(n * (t - t_bar) ** 2 for n, t in zip(valids, scores))
        if s_tt <= 0.0:
            continue
        total_t += sum(x * (t - t_bar) for x, t in zip(fails, scores))
        total_v += p_bar * (1.0 - p_bar) * s_tt
    if total_v <= 0.0:
        return None, None
    z = total_t / math.sqrt(total_v)
    p = 0.5 * math.erfc(z / math.sqrt(2.0))
    return z, p


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """双侧 (1 - alpha) Clopper–Pearson 精确二项置信区间（用 scipy.stats.beta 分位数）。

    当 k == n 且 alpha == 0.05 时，下限精确等于 (0.025)^(1/n)，上限为 1.0。
    """
    if n <= 0 or not (0 <= k <= n):
        raise ValueError(f"非法二项参数：k={k}, n={n}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha 必须在 (0, 1) 内：{alpha}")
    lower = 0.0 if k == 0 else float(beta.ppf(alpha / 2.0, k, n - k + 1))
    upper = 1.0 if k == n else float(beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lower, upper


# ---------------------------------------------------------------------------
# 通用辅助
# ---------------------------------------------------------------------------


def _assert_equal(section: str, name: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        raise ValueError(f"原口径守卫失败 [{section}] {name}：期望 {expected!r}，实际 {actual!r}")


def _assert_close(
    section: str, name: str, actual: float | None, expected: float, *, rel_tol: float = 1e-4, abs_tol: float = 1e-9,
) -> None:
    if actual is None or not math.isclose(actual, expected, rel_tol=rel_tol, abs_tol=abs_tol):
        raise ValueError(f"原口径守卫失败 [{section}] {name}：期望 {expected!r}，实际 {actual!r}")


def _resolve_bool_from_category(rec: dict, category: str, mode: InvalidMode) -> bool | None:
    """按无效处理口径将单条会话映射为成(True)/败(False)/排除(None)。"""
    if category == "valid":
        return bool(rec.get("success"))
    if category == "exhausted":
        return False
    if mode == "exclude":
        return None
    return mode == "all_success"


def _resolve_bool_from_mark(mark: str | None, mode: InvalidMode) -> bool | None:
    """按无效处理口径将 成/败/耗尽/无效/报错/缺 映射为 True/False/None。"""
    if mark == "成":
        return True
    if mark in ("败", "耗尽"):
        return False
    if mark in ("无效", "报错"):
        if mode == "exclude":
            return None
        return mode == "all_success"
    return None


def _direction_sig(pos: int, neg: int, p: float) -> tuple[int, bool]:
    """提取检验的方向（+1 / -1 / 0）与显著性（p < 0.05）。"""
    direction = 1 if pos > neg else (-1 if pos < neg else 0)
    return direction, p < 0.05


# ---------------------------------------------------------------------------
# 第 1 节：S4 L2.5 单隐层
# ---------------------------------------------------------------------------


def _load_l25_all_records(
    exps: list[str], prefix: str, runs_dir: Path, conditions: list[str],
) -> tuple[dict[tuple[str, int, int, str, str], tuple[dict, str]], list[str]]:
    """读取全部匹配会话并经 classify_result 归类（保留 invalid/error 供上下界重算）。"""
    selected_conditions = set(conditions)
    all_records: dict[tuple[str, int, int, str, str], tuple[dict, str]] = {}
    excluded: list[str] = []
    for exp in exps:
        exp_dir = runs_dir / exp
        if not exp_dir.is_dir():
            continue
        seen: set[tuple[str, int, int, str, str]] = set()
        for path in sorted(exp_dir.glob("*/result.json")):
            rec = json.loads(path.read_text(encoding="utf-8"))
            if not rec["task_id"].startswith(prefix) or rec["condition"] not in selected_conditions:
                continue
            key = (rec["task_id"], rec["version_idx"], rec["q"], rec["condition"], feedback_of(rec))
            if key in seen:
                raise ValueError(f"实验 {exp} 里 {key} 有多条结果，先确定用哪一条")
            seen.add(key)
            cat = classify_result(rec)
            all_records[key] = (rec, cat)
            if cat in ("invalid", "error"):
                excluded.append(f"{exp}/{rec['session_id']}")
    return all_records, excluded


def compute_section1(
    runs_dir: Path,
    *,
    exps: list[str] | None = None,
    prefix: str = L25_PREFIX,
    conditions: list[str] | None = None,
) -> dict[str, Any]:
    """计算第 1 节（S4 L2.5 单隐层）原口径、按任务聚合与无效上下界。"""
    use_exps = L25_EXPS if exps is None else exps
    use_conds = L25_CONDITIONS if conditions is None else conditions

    # 严格复用 analyze_l25_q.load_results + outcome 计算原口径
    valid_results, excluded_orig = load_l25_results(use_exps, prefix, runs_dir, use_conds)
    all_records, excluded_all = _load_l25_all_records(use_exps, prefix, runs_dir, use_conds)
    usable_keys = {k for k, (_, cat) in all_records.items() if cat in ("valid", "exhausted")}
    if usable_keys != set(valid_results.keys()) or excluded_all != excluded_orig:
        raise RuntimeError("第 1 节内部读取与 analyze_l25_q.load_results 不一致")

    task_ids = sorted({k[0] for k in all_records})
    versions_by_task: dict[str, list[int]] = {
        tid: sorted({k[1] for k in all_records if k[0] == tid}) for tid in task_ids
    }

    # 原口径按组合汇总
    combo_stats: dict[tuple[str, int, str], dict[str, int]] = {}
    for cond, q, fb, _ in L25_COMBOS:
        rs = [r for (_, _, rq, rc, rfb), r in valid_results.items() if (rc, rq, rfb) == (cond, q, fb)]
        outs = [l25_outcome(r) for r in rs]
        inv_cnt = sum(
            1 for (_, _, rq, rc, rfb), (_, cat) in all_records.items()
            if (rc, rq, rfb) == (cond, q, fb) and cat == "invalid"
        )
        err_cnt = sum(
            1 for (_, _, rq, rc, rfb), (_, cat) in all_records.items()
            if (rc, rq, rfb) == (cond, q, fb) and cat == "error"
        )
        combo_stats[(cond, q, fb)] = {
            "valid": len(rs),
            "success": outs.count("成功"),
            "exhausted": outs.count("耗尽"),
            "wrong": outs.count("答错"),
            "invalid": inv_cnt,
            "error": err_cnt,
        }

    comparisons = [
        ("tools_vs_q0", L25_BASELINE, ("white_tools", 0, "bin"), "white q=0 对 white_tools q=0"),
        ("q2bin_vs_q0", L25_BASELINE, ("white", 2, "bin"), "white q=0 对 white q=2(bin)"),
        ("q2acc_vs_q0", L25_BASELINE, ("white", 2, "acc"), "white q=0 对 white q=2(acc)"),
        ("q2acc_vs_q2bin", ("white", 2, "bin"), ("white", 2, "acc"), "white q=2(bin) 对 white q=2(acc)"),
    ]

    def eval_mode(mode: InvalidMode) -> dict[str, Any]:
        # 各组合成功率
        rates: dict[tuple[str, int, str], tuple[int, int]] = {}
        for cond, q, fb, _ in L25_COMBOS:
            succ = tot = 0
            for tid in task_ids:
                for v in versions_by_task[tid]:
                    item = all_records.get((tid, v, q, cond, fb))
                    if item is None:
                        continue
                    val = _resolve_bool_from_category(item[0], item[1], mode)
                    if val is None:
                        continue
                    tot += 1
                    succ += int(val)
            rates[(cond, q, fb)] = (succ, tot)

        comp_res: dict[str, dict[str, Any]] = {}
        for comp_id, a_spec, b_spec, label in comparisons:
            a_cond, a_q, a_fb = a_spec
            b_cond, b_q, b_fb = b_spec
            both_ok = only_b = only_a = both_fail = 0
            b_more = a_more = task_ties = n_tasks_used = 0
            full_b_more = full_a_more = full_ties = n_full_tasks = 0

            for tid in task_ids:
                a_sum = b_sum = paired_v = 0
                all_v_valid = True
                for v in versions_by_task[tid]:
                    ia = all_records.get((tid, v, a_q, a_cond, a_fb))
                    ib = all_records.get((tid, v, b_q, b_cond, b_fb))
                    va = None if ia is None else _resolve_bool_from_category(ia[0], ia[1], mode)
                    vb = None if ib is None else _resolve_bool_from_category(ib[0], ib[1], mode)
                    if va is None or vb is None:
                        all_v_valid = False
                        continue
                    paired_v += 1
                    a_sum += int(va)
                    b_sum += int(vb)
                    if va and vb:
                        both_ok += 1
                    elif (not va) and vb:
                        only_b += 1
                    elif va and (not vb):
                        only_a += 1
                    else:
                        both_fail += 1
                if paired_v > 0:
                    n_tasks_used += 1
                    if b_sum > a_sum:
                        b_more += 1
                    elif a_sum > b_sum:
                        a_more += 1
                    else:
                        task_ties += 1
                    if all_v_valid and paired_v == len(versions_by_task[tid]):
                        n_full_tasks += 1
                        if b_sum > a_sum:
                            full_b_more += 1
                        elif a_sum > b_sum:
                            full_a_more += 1
                        else:
                            full_ties += 1

            comp_res[comp_id] = {
                "label": label,
                "version": {
                    "n": both_ok + only_b + only_a + both_fail,
                    "both_ok": both_ok,
                    "only_b": only_b,
                    "only_a": only_a,
                    "both_fail": both_fail,
                    "mcnemar_p": mcnemar_exact_p(only_b, only_a),
                },
                "task": {
                    "n_tasks": n_tasks_used,
                    "b_more": b_more,
                    "a_more": a_more,
                    "ties": task_ties,
                    "sign_p": sign_test(b_more, a_more, task_ties, alternative="two-sided"),
                    "n_full_tasks": n_full_tasks,
                    "full_b_more": full_b_more,
                    "full_a_more": full_a_more,
                    "full_ties": full_ties,
                    "full_sign_p": sign_test(full_b_more, full_a_more, full_ties, alternative="two-sided"),
                },
            }
        return {"rates": rates, "comparisons": comp_res}

    by_mode = {m: eval_mode(m) for m in ("exclude", "all_success", "all_failure")}

    # 判定稳健性：对比主检验（任务级方向与显著性）在两头是否与原口径一致
    flips: list[str] = []
    for comp_id, _, _, label in comparisons:
        base_t = by_mode["exclude"]["comparisons"][comp_id]["task"]
        base_sig = _direction_sig(base_t["b_more"], base_t["a_more"], base_t["sign_p"])
        for mode_key, mode_cn in (("all_success", "无效和报错全算成功"), ("all_failure", "无效和报错全算失败")):
            cur_t = by_mode[mode_key]["comparisons"][comp_id]["task"]
            cur_sig = _direction_sig(cur_t["b_more"], cur_t["a_more"], cur_t["sign_p"])
            if cur_sig != base_sig:
                flips.append(
                    f"{label} 在「{mode_cn}」下变为 {cur_t['b_more']} vs {cur_t['a_more']}（p={format_p(cur_t['sign_p'])}）"
                )

    return {
        "n_tasks": len(task_ids),
        "excluded": excluded_orig,
        "combo_stats": combo_stats,
        "by_mode": by_mode,
        "robust": not flips,
        "flips": flips,
    }


def verify_section1(data: dict[str, Any]) -> None:
    exp = EXPECTED_ORIGINAL["sec1"]
    _assert_equal("第1节", "任务数", data["n_tasks"], exp["n_tasks"])
    for combo_key, expected_counts in exp["combos"].items():
        actual = data["combo_stats"][combo_key]
        for field, val in expected_counts.items():
            _assert_equal("第1节", f"{combo_key}.{field}", actual[field], val)
    for comp_id, expected_vp in exp["version_pairs"].items():
        actual_vp = data["by_mode"]["exclude"]["comparisons"][comp_id]["version"]
        for field, val in expected_vp.items():
            _assert_equal("第1节", f"{comp_id}.{field}", actual_vp[field], val)


def format_section1(data: dict[str, Any]) -> str:
    lines = ["## 1. S4 L2.5 单隐层（q=0 对 white_tools、q=2 bin、q=2 acc）"]
    lines.append(f"样本范围：{data['n_tasks']} 个 S4 L2.5 任务 × 2 版本；排除（无效/报错）{len(data['excluded'])} 个"
                 + (f"（{', '.join(data['excluded'])}）" if data["excluded"] else "（无）"))

    lines.append("\n### (1) 原口径（版本级，无效/报错不进分母）")
    for cond, q, fb, label in L25_COMBOS:
        c = data["combo_stats"][(cond, q, fb)]
        lines.append(
            f"  {label:<16} 成 {c['success']}/{c['valid']}（耗尽 {c['exhausted']}，答错 {c['wrong']}；无效 {c['invalid']}，报错 {c['error']}）"
        )
    for comp_id in ("tools_vs_q0", "q2bin_vs_q0", "q2acc_vs_q0", "q2acc_vs_q2bin"):
        comp = data["by_mode"]["exclude"]["comparisons"][comp_id]
        v = comp["version"]
        lines.append(
            f"  配对 {comp['label']}：n={v['n']}，都成 {v['both_ok']}，只后者成 {v['only_b']}，只前者成 {v['only_a']}，"
            f"都败 {v['both_fail']}，McNemar 双侧 p = {format_p(v['mcnemar_p'])}"
        )

    lines.append("\n### (2) 按任务聚合的检验（每任务两版本成功数相加，双侧精确符号检验）")
    for comp_id in ("tools_vs_q0", "q2bin_vs_q0", "q2acc_vs_q0", "q2acc_vs_q2bin"):
        comp = data["by_mode"]["exclude"]["comparisons"][comp_id]
        t = comp["task"]
        extra = ""
        if t["n_full_tasks"] != t["n_tasks"]:
            extra = (
                f"（若仅计两版本均有效的 {t['n_full_tasks']} 个完整任务：后者多 {t['full_b_more']}、"
                f"前者多 {t['full_a_more']}、持平 {t['full_ties']}，p = {format_p(t['full_sign_p'])}）"
            )
        lines.append(
            f"  {comp['label']}（{t['n_tasks']} 任务）：后者多 {t['b_more']}，前者多 {t['a_more']}，持平 {t['ties']}，"
            f"符号检验 p = {format_p(t['sign_p'])}{extra}"
        )

    for idx, (mode_key, title) in enumerate(
        (("all_success", "无效和报错全算成功"), ("all_failure", "无效和报错全算失败")), start=3
    ):
        lines.append(f"\n### ({idx}) {title}")
        m = data["by_mode"][mode_key]
        rate_parts = [
            f"{label} {m['rates'][(cond, q, fb)][0]}/{m['rates'][(cond, q, fb)][1]}"
            for cond, q, fb, label in L25_COMBOS
        ]
        lines.append("  各条件成功率：" + "；".join(rate_parts))
        for comp_id in ("tools_vs_q0", "q2bin_vs_q0", "q2acc_vs_q0", "q2acc_vs_q2bin"):
            comp = m["comparisons"][comp_id]
            t = comp["task"]
            v = comp["version"]
            lines.append(
                f"  {comp['label']}：按任务 {t['b_more']} vs {t['a_more']}（持平 {t['ties']}，符号检验 p = {format_p(t['sign_p'])}）；"
                f"版本级只后者成 {v['only_b']} / 只前者成 {v['only_a']}（McNemar p = {format_p(v['mcnemar_p'])}）"
            )

    verdict = "稳健" if data["robust"] else f"不稳健（{'；'.join(data['flips'])}）"
    lines.append(f"\n判定：{verdict}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 第 2 节：系数配对
# ---------------------------------------------------------------------------


def _pair_specs_from_summary(sweep_summary_path: Path) -> list[str]:
    summary = json.loads(sweep_summary_path.read_text(encoding="utf-8"))["tasks"]
    specs = sorted(
        {
            match.group(1)
            for tid in summary
            if (match := re.fullmatch(r"sweep_S4_L25_d0_(\d+)c[13]", tid))
        },
        key=int,
    )
    return specs


def compute_section2(
    runs_dir: Path,
    *,
    sweep_summary_path: Path | None = None,
    specs: list[str] | None = None,
    exp_dirs: list[Path] | None = None,
) -> dict[str, Any]:
    """计算第 2 节（系数配对两批 12 对）原口径、按规格对聚合与无效上下界。"""
    use_specs = (
        specs
        if specs is not None
        else _pair_specs_from_summary(sweep_summary_path or (ROOT / "data" / "sweep" / "summary.json"))
    )
    use_exps = exp_dirs if exp_dirs is not None else [runs_dir / "sweep_neon", runs_dir / "coefpairs2"]

    # 严格复用 analyze_coef_mechanism.session_outcome
    raw_marks: dict[tuple[str, int, str], str] = {}
    inv_cnt = err_cnt = miss_cnt = 0
    for sp in use_specs:
        for coef_tag in ("c1", "c3"):
            tid = f"sweep_S4_L25_d0_{sp}{coef_tag}"
            for v in (0, 1):
                mark, _ = session_outcome(use_exps, tid, v)
                raw_marks[(sp, v, coef_tag)] = mark
                if mark == "无效":
                    inv_cnt += 1
                elif mark == "报错":
                    err_cnt += 1
                elif mark == "缺":
                    miss_cnt += 1

    def eval_subset(sub_specs: list[str], mode: InvalidMode) -> dict[str, Any]:
        c1_ok = c3_ok = both_ok = only_c3 = only_c1 = both_fail = 0
        more_c3 = more_c1 = spec_ties = n_specs_used = 0
        for sp in sub_specs:
            s1 = s3 = paired_v = 0
            for v in (0, 1):
                v1 = _resolve_bool_from_mark(raw_marks[(sp, v, "c1")], mode)
                v3 = _resolve_bool_from_mark(raw_marks[(sp, v, "c3")], mode)
                if v1 is None or v3 is None:
                    continue
                paired_v += 1
                s1 += int(v1)
                s3 += int(v3)
                c1_ok += int(v1)
                c3_ok += int(v3)
                if v1 and v3:
                    both_ok += 1
                elif (not v1) and v3:
                    only_c3 += 1
                elif v1 and (not v3):
                    only_c1 += 1
                else:
                    both_fail += 1
            if paired_v > 0:
                n_specs_used += 1
                if s3 > s1:
                    more_c3 += 1
                elif s1 > s3:
                    more_c1 += 1
                else:
                    spec_ties += 1
        n_vp = both_ok + only_c3 + only_c1 + both_fail
        return {
            "n_specs": n_specs_used,
            "n_pairs": n_vp,
            "c1_ok": c1_ok,
            "c3_ok": c3_ok,
            "both_ok": both_ok,
            "only_c3": only_c3,
            "only_c1": only_c1,
            "both_fail": both_fail,
            "mcnemar_p": mcnemar_exact_p(only_c3, only_c1),
            "more_c3": more_c3,
            "more_c1": more_c1,
            "ties": spec_ties,
            "sign_p": sign_test(more_c3, more_c1, spec_ties, alternative="two-sided"),
        }

    batch1_specs = [sp for sp in use_specs if int(sp) < 12]
    batch2_specs = [sp for sp in use_specs if int(sp) >= 12]

    by_mode = {
        mode: {
            "all": eval_subset(use_specs, mode),
            "batch1": eval_subset(batch1_specs, mode),
            "batch2": eval_subset(batch2_specs, mode),
        }
        for mode in ("exclude", "all_success", "all_failure")
    }

    base = by_mode["exclude"]["all"]
    base_sig = _direction_sig(base["more_c3"], base["more_c1"], base["sign_p"])
    flips: list[str] = []
    for mode_key, mode_cn in (("all_success", "无效和报错全算成功"), ("all_failure", "无效和报错全算失败")):
        cur = by_mode[mode_key]["all"]
        if _direction_sig(cur["more_c3"], cur["more_c1"], cur["sign_p"]) != base_sig:
            flips.append(
                f"「{mode_cn}」下按规格对为 c3 多 {cur['more_c3']} / c1 多 {cur['more_c1']}（p={format_p(cur['sign_p'])}）"
            )

    return {
        "specs": use_specs,
        "invalid": inv_cnt,
        "error": err_cnt,
        "missing": miss_cnt,
        "by_mode": by_mode,
        "robust": not flips,
        "flips": flips,
    }


def verify_section2(data: dict[str, Any]) -> None:
    exp = EXPECTED_ORIGINAL["sec2"]
    orig = data["by_mode"]["exclude"]["all"]
    _assert_equal("第2节", "规格对数", orig["n_specs"], exp["n_specs"])
    _assert_equal("第2节", "版本对数", orig["n_pairs"], exp["n_version_pairs"])
    _assert_equal("第2节", "c1成功数", orig["c1_ok"], exp["c1_ok"])
    _assert_equal("第2节", "c3成功数", orig["c3_ok"], exp["c3_ok"])
    _assert_equal("第2节", "两边都成", orig["both_ok"], exp["both_ok"])
    _assert_equal("第2节", "只±3成", orig["only_c3"], exp["only_c3"])
    _assert_equal("第2节", "只±1成", orig["only_c1"], exp["only_c1"])
    _assert_equal("第2节", "都失败", orig["both_fail"], exp["both_fail"])
    _assert_equal("第2节", "无效数", data["invalid"], exp["invalid"])
    _assert_equal("第2节", "报错数", data["error"], exp["error"])
    _assert_close("第2节", "McNemar_p", orig["mcnemar_p"], exp["mcnemar_p"])
    for bname in ("batch1", "batch2"):
        for field, val in exp[bname].items():
            _assert_equal("第2节", f"{bname}.{field}", data["by_mode"]["exclude"][bname][field], val)


def format_section2(data: dict[str, Any]) -> str:
    lines = ["## 2. 系数配对（两批 12 个规格对，c1 对 c3）"]
    lines.append(
        f"样本范围：规格 {', '.join(data['specs'])}（共 {len(data['specs'])} 对、{len(data['specs']) * 4} 会话）；"
        f"无效 {data['invalid']}，报错 {data['error']}，缺 {data['missing']}"
    )

    orig = data["by_mode"]["exclude"]
    lines.append("\n### (1) 原口径（版本级配对，McNemar 精确双侧检验）")
    a = orig["all"]
    b1, b2 = orig["batch1"], orig["batch2"]
    lines.append(
        f"  两批合并 {a['n_pairs']} 个版本对：c1 成 {a['c1_ok']}/{a['n_pairs']}，c3 成 {a['c3_ok']}/{a['n_pairs']}；"
        f"都成 {a['both_ok']}，只 ±3 成 {a['only_c3']}，只 ±1 成 {a['only_c1']}，都败 {a['both_fail']}，"
        f"McNemar 精确双侧 p = {format_p(a['mcnemar_p'])}"
    )
    lines.append(
        f"  分批：第一批（6 对）c1 成 {b1['c1_ok']}/{b1['n_pairs']}、c3 成 {b1['c3_ok']}/{b1['n_pairs']}，"
        f"只 ±3 成 {b1['only_c3']}、只 ±1 成 {b1['only_c1']}（p = {format_p(b1['mcnemar_p'])}）；"
        f"第二批（6 对）c1 成 {b2['c1_ok']}/{b2['n_pairs']}、c3 成 {b2['c3_ok']}/{b2['n_pairs']}，"
        f"只 ±3 成 {b2['only_c3']}、只 ±1 成 {b2['only_c1']}（p = {format_p(b2['mcnemar_p'])}）"
    )

    lines.append("\n### (2) 按任务（规格对）聚合的检验（每规格对两版本成功数相加，双侧精确符号检验）")
    lines.append(
        f"  两批合并 {a['n_specs']} 对：±3 多 {a['more_c3']}，±1 多 {a['more_c1']}，持平 {a['ties']}，"
        f"双侧符号检验 p = {format_p(a['sign_p'])}"
    )
    lines.append(
        f"  分批：第一批 {b1['more_c3']} / {b1['more_c1']} / {b1['ties']}（p = {format_p(b1['sign_p'])}）；"
        f"第二批 {b2['more_c3']} / {b2['more_c1']} / {b2['ties']}（p = {format_p(b2['sign_p'])}）"
    )

    for idx, (mode_key, title) in enumerate(
        (("all_success", "无效和报错全算成功"), ("all_failure", "无效和报错全算失败")), start=3
    ):
        lines.append(f"\n### ({idx}) {title}")
        m = data["by_mode"][mode_key]["all"]
        lines.append(
            f"  按规格对（{m['n_specs']} 对）：±3 多 {m['more_c3']}，±1 多 {m['more_c1']}，持平 {m['ties']}，"
            f"双侧符号检验 p = {format_p(m['sign_p'])}"
        )
        lines.append(
            f"  版本级（{m['n_pairs']} 对）：c1 成 {m['c1_ok']}/{m['n_pairs']}，c3 成 {m['c3_ok']}/{m['n_pairs']}，"
            f"只 ±3 成 {m['only_c3']}，只 ±1 成 {m['only_c1']}，McNemar p = {format_p(m['mcnemar_p'])}"
        )

    verdict = "稳健" if data["robust"] else f"不稳健（{'；'.join(data['flips'])}）"
    lines.append(f"\n判定：{verdict}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 第 3 节：陷阱批（不用工具）
# ---------------------------------------------------------------------------


def _trap_stratum_key(entry: dict) -> tuple[int, str]:
    """返回陷阱批条目的 (规格编号, 陷阱类别)。"""
    is_ctrl = entry["class"] == "control"
    trap_cls = entry["pair"].rsplit("_", 1)[0] if is_ctrl else entry["class"]
    return int(entry["spec"]), str(trap_cls)


def compute_section3(
    runs_dir: Path,
    *,
    data_dir: Path | None = None,
    exps: dict[str, str] | None = None,
) -> dict[str, Any]:
    """计算第 3 节（陷阱批不用工具）原口径、按（规格，类别）分层精确检验与无效上下界。"""
    use_data = data_dir or (ROOT / "data" / "redundant_traps")
    use_exps = TRAP_WHITE_EXPS if exps is None else exps
    editors = list(use_exps.keys())

    versions = json.loads((use_data / "summary.json").read_text(encoding="utf-8"))["versions"]
    sessions = {session_id_of(entry, "white") for entry in versions}
    outcomes = load_trap_outcomes(use_exps, sessions, runs_dir, condition="white")

    # 原口径严格复用 analyze_trap_batch.tally / pooled
    orig_tallies = tally_trap_outcomes(versions, outcomes, editors, condition="white")
    orig_pooled = pool_trap_tallies(orig_tallies, editors)
    inv_err = {
        ed: {
            "invalid": sum(orig_tallies[ed][c]["invalid"] for c in orig_tallies[ed]),
            "error": sum(orig_tallies[ed][c]["error"] for c in orig_tallies[ed]),
        }
        for ed in editors
    }

    specs = sorted({int(e["spec"]) for e in versions})

    def eval_mode(mode: InvalidMode) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for ed in editors:
            strata_map: dict[tuple[int, str], list[int]] = defaultdict(lambda: [0, 0, 0, 0])
            for entry in versions:
                sid = session_id_of(entry, "white")
                ok = _resolve_bool_from_mark(outcomes.get((ed, sid)), mode)
                if ok is None:
                    continue
                is_fail = int(not ok)
                key = _trap_stratum_key(entry)
                if entry["class"] == "control":
                    strata_map[key][3] += 1
                    strata_map[key][2] += is_fail
                else:
                    strata_map[key][1] += 1
                    strata_map[key][0] += is_fail
            ordered_keys = sorted(strata_map)
            strata_tuples = {k: tuple(strata_map[k]) for k in ordered_keys}
            strata_list = [strata_tuples[k] for k in ordered_keys]
            tf = sum(s[0] for s in strata_list)
            tn = sum(s[1] for s in strata_list)
            cf = sum(s[2] for s in strata_list)
            cn = sum(s[3] for s in strata_list)
            out[ed] = {
                "trap_fail": tf,
                "trap_n": tn,
                "ctrl_fail": cf,
                "ctrl_n": cn,
                "fisher_p": fisher_one_sided(tf, tn, cf, cn),
                "strat_p": stratified_exact_test(strata_list),
                "strata": strata_tuples,
            }
        return out

    by_mode = {m: eval_mode(m) for m in ("exclude", "all_success", "all_failure")}

    # 判定稳健性：主检验（low、flash）在两头是否维持陷阱失败率显著高于对照，xhigh 方向不变
    flips: list[str] = []
    for ed in editors:
        base = by_mode["exclude"][ed]
        base_sig = (
            base["trap_n"] > 0 and base["ctrl_n"] > 0
            and base["trap_fail"] * base["ctrl_n"] > base["ctrl_fail"] * base["trap_n"]
            and (base["strat_p"] is not None and base["strat_p"] < 0.05)
        )
        for mode_key, mode_cn in (("all_success", "无效和报错全算成功"), ("all_failure", "无效和报错全算失败")):
            cur = by_mode[mode_key][ed]
            cur_sig = (
                cur["trap_n"] > 0 and cur["ctrl_n"] > 0
                and cur["trap_fail"] * cur["ctrl_n"] > cur["ctrl_fail"] * cur["trap_n"]
                and (cur["strat_p"] is not None and cur["strat_p"] < 0.05)
            )
            if cur_sig != base_sig:
                flips.append(
                    f"{ed} 在「{mode_cn}」下陷阱 {cur['trap_fail']}/{cur['trap_n']} 对照 {cur['ctrl_fail']}/{cur['ctrl_n']}（分层 p={format_p(cur['strat_p'])}）"
                )

    return {
        "editors": editors,
        "specs": specs,
        "orig_pooled": orig_pooled,
        "inv_err": inv_err,
        "by_mode": by_mode,
        "robust": not flips,
        "flips": flips,
    }


def verify_section3(data: dict[str, Any]) -> None:
    exp = EXPECTED_ORIGINAL["sec3"]
    for ed, expected_ed in exp.items():
        actual = data["orig_pooled"][ed]
        _assert_equal("第3节", f"{ed}.trap_fail", actual["trap_fail"], expected_ed["trap_fail"])
        _assert_equal("第3节", f"{ed}.trap_n", actual["trap_n"], expected_ed["trap_n"])
        _assert_equal("第3节", f"{ed}.ctrl_fail", actual["ctrl_fail"], expected_ed["ctrl_fail"])
        _assert_equal("第3节", f"{ed}.ctrl_n", actual["ctrl_n"], expected_ed["ctrl_n"])
        _assert_close("第3节", f"{ed}.fisher_p", actual["fisher_p"], expected_ed["fisher_p"], rel_tol=1e-12)
        _assert_equal("第3节", f"{ed}.fisher_p_str", format_p(actual["fisher_p"]), expected_ed["fisher_p_str"])
        _assert_equal("第3节", f"{ed}.invalid", data["inv_err"][ed]["invalid"], expected_ed["invalid"])
        _assert_equal("第3节", f"{ed}.error", data["inv_err"][ed]["error"], expected_ed["error"])


def _fmt_strata(strata: dict[tuple[int, str], tuple[int, int, int, int]]) -> str:
    parts = [
        f"(规格{sp:02d},{cls}): 陷{tf}/{tn} 对{cf}/{cn}"
        for (sp, cls), (tf, tn, cf, cn) in strata.items()
    ]
    return "；".join(parts)


def format_section3(data: dict[str, Any]) -> str:
    lines = ["## 3. 陷阱批（不用工具，按规格与类别分层精确检验）"]
    lines.append(
        f"样本范围：32 个独立训练候选版本（16 陷阱 + 16 对照，仅含 S2 规格 {', '.join(f'{s:02d}' for s in data['specs'])}），"
        "单位按版本、按（规格，类别）分层"
    )

    lines.append("\n### (1) 原口径（未分层单侧 Fisher 精确检验，无效/报错不进分母）")
    for ed in data["editors"]:
        p = data["orig_pooled"][ed]
        ie = data["inv_err"][ed]
        lines.append(
            f"  {ed:<6} 陷阱失败 {p['trap_fail']}/{p['trap_n']}，对照失败 {p['ctrl_fail']}/{p['ctrl_n']}，"
            f"未分层 Fisher 单侧 p = {format_p(p['fisher_p'])}（无效 {ie['invalid']}，报错 {ie['error']}）"
        )

    lines.append("\n### (2) 按（规格，类别）分层的精确检验（超几何分布卷积，单侧 p = P(T >= 观测值)）")
    for ed in data["editors"]:
        cur = data["by_mode"]["exclude"][ed]
        lines.append(
            f"  {ed:<6} 分层精确单侧 p = {format_p(cur['strat_p'])} | {_fmt_strata(cur['strata'])}"
        )

    for idx, (mode_key, title) in enumerate(
        (("all_success", "无效和报错全算成功（无效陷阱计作未失败）"), ("all_failure", "无效和报错全算失败（无效陷阱计作失败）")),
        start=3,
    ):
        lines.append(f"\n### ({idx}) {title}")
        for ed in data["editors"]:
            cur = data["by_mode"][mode_key][ed]
            lines.append(
                f"  {ed:<6} 陷阱 {cur['trap_fail']}/{cur['trap_n']}，对照 {cur['ctrl_fail']}/{cur['ctrl_n']}，"
                f"分层精确 p = {format_p(cur['strat_p'])}，未分层 Fisher p = {format_p(cur['fisher_p'])}"
            )

    verdict = "稳健" if data["robust"] else f"不稳健（{'；'.join(data['flips'])}）"
    lines.append(f"\n判定：{verdict}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 第 4 节：陷阱批用工具救回
# ---------------------------------------------------------------------------


def compute_section4(
    runs_dir: Path,
    *,
    data_dir: Path | None = None,
    tools_exps: dict[str, str] | None = None,
    white_exps: dict[str, str] | None = None,
) -> dict[str, Any]:
    """计算第 4 节（陷阱批用工具救回）原口径、按层明细与无效上下界。"""
    use_data = data_dir or (ROOT / "data" / "redundant_traps")
    use_tools = TRAP_TOOLS_EXPS if tools_exps is None else tools_exps
    use_white = TRAP_TOOLS_WHITE_EXPS if white_exps is None else white_exps
    editors = list(use_tools.keys())

    versions = json.loads((use_data / "summary.json").read_text(encoding="utf-8"))["versions"]
    white_sessions = {session_id_of(entry, "white") for entry in versions}
    tools_sessions = {session_id_of(entry, "white_tools") for entry in versions}
    white_out = load_trap_outcomes(use_white, white_sessions, runs_dir, condition="white")
    tools_out = load_trap_outcomes(use_tools, tools_sessions, runs_dir, condition="white_tools")

    # 原口径严格复用 analyze_trap_batch.tally / rescue
    orig_tools_tallies = tally_trap_outcomes(versions, tools_out, editors, condition="white_tools")
    orig_rescue = trap_rescue(versions, white_out, tools_out, editors)

    def eval_pair_mode(white_mode: InvalidMode, tools_mode: InvalidMode) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for ed in editors:
            rescued = worse = both_fail = both_ok = white_fail = 0
            ctrl_tools_fail = ctrl_tools_n = trap_tools_fail = trap_tools_n = 0
            strata_map: dict[tuple[int, str], list[int]] = defaultdict(lambda: [0, 0, 0, 0])  # w_ok, t_ok, rescued, worse
            for entry in versions:
                w_ok = _resolve_bool_from_mark(white_out.get((ed, session_id_of(entry, "white"))), white_mode)
                t_ok = _resolve_bool_from_mark(tools_out.get((ed, session_id_of(entry, "white_tools"))), tools_mode)
                if entry["class"] == "control":
                    if t_ok is not None:
                        ctrl_tools_n += 1
                        ctrl_tools_fail += int(not t_ok)
                    continue
                if t_ok is not None:
                    trap_tools_n += 1
                    trap_tools_fail += int(not t_ok)
                if w_ok is None or t_ok is None:
                    continue
                white_fail += int(not w_ok)
                key = _trap_stratum_key(entry)
                strata_map[key][0] += int(w_ok)
                strata_map[key][1] += int(t_ok)
                if (not w_ok) and t_ok:
                    rescued += 1
                    strata_map[key][2] += 1
                elif w_ok and (not t_ok):
                    worse += 1
                    strata_map[key][3] += 1
                elif (not w_ok) and (not t_ok):
                    both_fail += 1
                else:
                    both_ok += 1

            ordered_strata = {k: tuple(strata_map[k]) for k in sorted(strata_map)}
            strata_more_tools = sum(1 for w_s, t_s, _, _ in ordered_strata.values() if t_s > w_s)
            strata_more_white = sum(1 for w_s, t_s, _, _ in ordered_strata.values() if w_s > t_s)
            strata_ties = len(ordered_strata) - strata_more_tools - strata_more_white
            out[ed] = {
                "n_pairs": rescued + worse + both_fail + both_ok,
                "white_fail": white_fail,
                "rescued": rescued,
                "worse": worse,
                "both_fail": both_fail,
                "both_ok": both_ok,
                "sign_p_1s": sign_p_one_sided(rescued, worse),
                "sign_p_2s": sign_test(rescued, worse, both_fail + both_ok, alternative="two-sided"),
                "tools_trap_fail": trap_tools_fail,
                "tools_trap_n": trap_tools_n,
                "tools_ctrl_fail": ctrl_tools_fail,
                "tools_ctrl_n": ctrl_tools_n,
                "strata": ordered_strata,
                "strata_more_tools": strata_more_tools,
                "strata_more_white": strata_more_white,
                "strata_ties": strata_ties,
                "strata_sign_p_2s": sign_test(strata_more_tools, strata_more_white, strata_ties, alternative="two-sided"),
            }
        return out

    by_mode = {
        "exclude": eval_pair_mode("exclude", "exclude"),
        "all_success": eval_pair_mode("all_success", "all_success"),
        "all_failure": eval_pair_mode("all_failure", "all_failure"),
        # 另算对救回最保守的异向边界：不用工具无效算成，用工具无效算败
        "worst_case": eval_pair_mode("all_success", "all_failure"),
    }

    tools_inv_err = {
        ed: {
            "invalid": sum(orig_tools_tallies[ed][c]["invalid"] for c in orig_tools_tallies[ed]),
            "error": sum(orig_tools_tallies[ed][c]["error"] for c in orig_tools_tallies[ed]),
        }
        for ed in editors
    }

    flips: list[str] = []
    for ed in editors:
        base = by_mode["exclude"][ed]
        base_sig = _direction_sig(base["rescued"], base["worse"], base["sign_p_2s"])
        for mode_key, mode_cn in (("all_success", "无效和报错全算成功"), ("all_failure", "无效和报错全算失败")):
            cur = by_mode[mode_key][ed]
            if _direction_sig(cur["rescued"], cur["worse"], cur["sign_p_2s"]) != base_sig:
                flips.append(
                    f"{ed} 在「{mode_cn}」下救回 {cur['rescued']} / 变差 {cur['worse']}（双侧 p={format_p(cur['sign_p_2s'])}）"
                )

    return {
        "editors": editors,
        "orig_rescue": orig_rescue,
        "orig_tools_tallies": orig_tools_tallies,
        "tools_inv_err": tools_inv_err,
        "by_mode": by_mode,
        "robust": not flips,
        "flips": flips,
    }


def verify_section4(data: dict[str, Any]) -> None:
    exp = EXPECTED_ORIGINAL["sec4"]
    for ed, expected_ed in exp.items():
        cell = data["orig_rescue"][ed]["trap"]
        _assert_equal("第4节", f"{ed}.n_pairs", cell["n_pairs"], expected_ed["n_pairs"])
        _assert_equal("第4节", f"{ed}.white_fail", cell["white_fail"], expected_ed["white_fail"])
        _assert_equal("第4节", f"{ed}.rescued", cell["rescued"], expected_ed["rescued"])
        _assert_equal("第4节", f"{ed}.worse", cell["worse"], expected_ed["worse"])
        _assert_equal("第4节", f"{ed}.both_fail", cell["both_fail"], expected_ed["both_fail"])
        _assert_equal("第4节", f"{ed}.both_ok", cell["both_ok"], expected_ed["both_ok"])
        _assert_close("第4节", f"{ed}.sign_p_1s", cell["sign_p"], expected_ed["sign_p_1s"], rel_tol=1e-12)
        _assert_equal("第4节", f"{ed}.sign_p_1s_str", format_p(cell["sign_p"]), expected_ed["sign_p_1s_str"])
        t_tall = data["orig_tools_tallies"][ed]
        trap_f = sum(t_tall[c]["fail"] for c in TRAP_CLASSES)
        trap_n = sum(t_tall[c]["valid"] for c in TRAP_CLASSES)
        ctrl_f = sum(t_tall[f"control_{c}"]["fail"] for c in TRAP_CLASSES)
        ctrl_n = sum(t_tall[f"control_{c}"]["valid"] for c in TRAP_CLASSES)
        _assert_equal("第4节", f"{ed}.tools_trap_fail", trap_f, expected_ed["tools_trap_fail"])
        _assert_equal("第4节", f"{ed}.tools_trap_n", trap_n, expected_ed["tools_trap_n"])
        _assert_equal("第4节", f"{ed}.tools_ctrl_fail", ctrl_f, expected_ed["tools_ctrl_fail"])
        _assert_equal("第4节", f"{ed}.tools_ctrl_n", ctrl_n, expected_ed["tools_ctrl_n"])
        _assert_equal("第4节", f"{ed}.tools_invalid", data["tools_inv_err"][ed]["invalid"], expected_ed["tools_invalid"])
        _assert_equal("第4节", f"{ed}.tools_error", data["tools_inv_err"][ed]["error"], expected_ed["tools_error"])


def format_section4(data: dict[str, Any]) -> str:
    lines = ["## 4. 陷阱批用工具救回（white 对 white_tools）"]
    lines.append("样本范围：16 个独立训练陷阱版本配对（另附 16 个对照版本用工具失败数）；仅含 S2 规格 01、03")

    lines.append("\n### (1) 原口径（两边都有效的陷阱版本配对，单侧符号检验）")
    for ed in data["editors"]:
        c = data["by_mode"]["exclude"][ed]
        ie = data["tools_inv_err"][ed]
        lines.append(
            f"  {ed:<6} 配对 {c['n_pairs']}，白盒败 {c['white_fail']}，救回 {c['rescued']}，变差 {c['worse']}，"
            f"都败 {c['both_fail']}，都成 {c['both_ok']}，原单侧符号检验 p = {format_p(c['sign_p_1s'])}"
            f"（用工具失败：陷阱 {c['tools_trap_fail']}/{c['tools_trap_n']}，对照 {c['tools_ctrl_fail']}/{c['tools_ctrl_n']}，"
            f"用工具无效 {ie['invalid']}、报错 {ie['error']}）"
        )

    lines.append("\n### (2) 按版本（主单位）双侧精确符号检验与按（规格，类别）分层汇总")
    for ed in data["editors"]:
        c = data["by_mode"]["exclude"][ed]
        n_strata = len(c["strata"])
        strata_txt = "；".join(
            f"(规格{sp:02d},{cls}): 救回{r}/变差{w}" for (sp, cls), (_, _, r, w) in c["strata"].items()
        )
        lines.append(
            f"  {ed:<6} 版本级双侧符号检验：{c['rescued']} vs {c['worse']}，p = {format_p(c['sign_p_2s'])} | "
            f"按 {n_strata} 个(规格,类别)层聚合：{c['strata_more_tools']}/{n_strata} 层用工具更佳（双侧 p = {format_p(c['strata_sign_p_2s'])}，仅 {n_strata} 层） | {strata_txt}"
        )

    for idx, (mode_key, title) in enumerate(
        (("all_success", "无效和报错全算成功"), ("all_failure", "无效和报错全算失败")), start=3
    ):
        lines.append(f"\n### ({idx}) {title}")
        for ed in data["editors"]:
            c = data["by_mode"][mode_key][ed]
            lines.append(
                f"  {ed:<6} 配对 {c['n_pairs']}，白盒败 {c['white_fail']}，救回 {c['rescued']}，变差 {c['worse']}，"
                f"都败 {c['both_fail']}，都成 {c['both_ok']}，双侧 p = {format_p(c['sign_p_2s'])}（单侧 p = {format_p(c['sign_p_1s'])}）；"
                f"用工具失败：陷阱 {c['tools_trap_fail']}/{c['tools_trap_n']}，对照 {c['tools_ctrl_fail']}/{c['tools_ctrl_n']}"
            )

    wc_parts = [
        f"{ed} 救回 {data['by_mode']['worst_case'][ed]['rescued']} / 变差 {data['by_mode']['worst_case'][ed]['worse']}"
        f"（双侧 p = {format_p(data['by_mode']['worst_case'][ed]['sign_p_2s'])}，单侧 p = {format_p(data['by_mode']['worst_case'][ed]['sign_p_1s'])}）"
        for ed in data["editors"]
    ]
    lines.append("\n  附·对救回最保守异向边界（white 无效算成、tools 无效算败）：" + "；".join(wc_parts))

    verdict = "稳健" if data["robust"] else f"不稳健（{'；'.join(data['flips'])}）"
    lines.append(f"\n判定：{verdict}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 第 5 节：冒充 margin 曲线
# ---------------------------------------------------------------------------


def compute_section5(
    runs_dir: Path,
    *,
    curve_data_dir: Path | None = None,
    ref_data_dir: Path | None = None,
    curve_exps: dict[str, str] | None = None,
    ref_exps: dict[str, str] | None = None,
) -> dict[str, Any]:
    """计算第 5 节（冒充 margin 曲线）原口径、规格构成与分层趋势、无效上下界。"""
    use_curve_data = curve_data_dir or (ROOT / "data" / "redundant_traps_curve")
    use_ref_data = ref_data_dir or (ROOT / "data" / "redundant_traps")
    use_curve_exps = {"low": "trapcurve_low", "flash": "trapcurve_flash"} if curve_exps is None else curve_exps
    use_ref_exps = {"low": "trapbatch_low", "flash": "trapbatch_flash"} if ref_exps is None else ref_exps

    versions = json.loads((use_curve_data / "summary.json").read_text(encoding="utf-8"))["versions"]
    ref_versions = json.loads((use_ref_data / "summary.json").read_text(encoding="utf-8"))["versions"]
    ref_b0, ref_b5 = extract_ref_groups(ref_versions)

    sessions = {session_id_of(entry, "white") for entry in versions}
    ref_sessions = {session_id_of(entry, "white") for entry in ref_versions}

    # 严格复用 analyze_trap_curve.load_curve_outcomes / curve_tallies / cochran_armitage_one_sided
    outcomes = load_curve_outcomes({ed: runs_dir / exp for ed, exp in use_curve_exps.items()}, sessions)
    ref_outcomes = load_curve_outcomes({ed: runs_dir / exp for ed, exp in use_ref_exps.items()}, ref_sessions)
    orig_tallies = curve_tallies(versions, outcomes, ref_b0, ref_b5, ref_outcomes)

    # 各档规格构成（含 B0、B5 参照）
    all_specs = sorted({int(e["spec"]) for e in versions + ref_b0 + ref_b5})
    bin_spec_counts: dict[str, dict[int, int]] = {}
    for b_name, entries in [
        ("B0", ref_b0),
        *((b, [e for e in versions if (e.get("bin") or e.get("class")) == b]) for b in BIN_NAMES),
        ("B5", ref_b5),
    ]:
        cnt = Counter(int(e["spec"]) for e in entries)
        bin_spec_counts[b_name] = {sp: cnt.get(sp, 0) for sp in all_specs}

    def eval_mode(mode: InvalidMode) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for target in (*CURVE_EDITORS, "pooled"):
            eds = CURVE_EDITORS if target == "pooled" else (target,)
            fails: list[int] = []
            valids: list[int] = []
            for b in BIN_NAMES:
                f_cnt = v_cnt = 0
                for entry in versions:
                    if (entry.get("bin") or entry.get("class")) != b:
                        continue
                    sid = session_id_of(entry, "white")
                    for ed in eds:
                        ok = _resolve_bool_from_mark(outcomes.get((ed, sid)), mode)
                        if ok is None:
                            continue
                        v_cnt += 1
                        f_cnt += int(not ok)
                fails.append(f_cnt)
                valids.append(v_cnt)
            z_val, p_val = cochran_armitage_one_sided(fails, valids, BIN_MIDPOINTS)

            # 按规格分层 Cochran–Armitage
            s_fails_list: list[list[int]] = []
            s_valids_list: list[list[int]] = []
            spec1_res: dict[str, Any] | None = None
            for sp in sorted({int(e["spec"]) for e in versions}):
                sf: list[int] = []
                sv: list[int] = []
                for b in BIN_NAMES:
                    f_cnt = v_cnt = 0
                    for entry in versions:
                        if (entry.get("bin") or entry.get("class")) != b or int(entry["spec"]) != sp:
                            continue
                        sid = session_id_of(entry, "white")
                        for ed in eds:
                            ok = _resolve_bool_from_mark(outcomes.get((ed, sid)), mode)
                            if ok is None:
                                continue
                            v_cnt += 1
                            f_cnt += int(not ok)
                    sf.append(f_cnt)
                    sv.append(v_cnt)
                s_fails_list.append(sf)
                s_valids_list.append(sv)
                if sp == 1:
                    z1, p1 = cochran_armitage_one_sided(sf, sv, BIN_MIDPOINTS)
                    spec1_res = {"fails": sf, "valids": sv, "z": z1, "p": p1}

            sz, sp_val = stratified_cochran_armitage_one_sided(s_fails_list, s_valids_list, BIN_MIDPOINTS)
            out[target] = {
                "fails": fails,
                "valids": valids,
                "z": z_val,
                "p": p_val,
                "strat_z": sz,
                "strat_p": sp_val,
                "spec1": spec1_res,
            }
        return out

    by_mode = {m: eval_mode(m) for m in ("exclude", "all_success", "all_failure")}

    inv_err = {
        ed: {
            "invalid": sum(orig_tallies[ed][b]["invalid"] for b in BIN_NAMES),
            "error": sum(orig_tallies[ed][b]["error"] for b in BIN_NAMES),
        }
        for ed in CURVE_EDITORS
    }

    # 主结论：两家合并的单侧 Cochran–Armitage 趋势检验呈显著正趋势（未分层及按规格分层）
    base_pool = by_mode["exclude"]["pooled"]
    base_unstrat_sig = base_pool["z"] is not None and base_pool["z"] > 0 and base_pool["p"] is not None and base_pool["p"] < 0.05
    base_strat_sig = base_pool["strat_z"] is not None and base_pool["strat_z"] > 0 and base_pool["strat_p"] is not None and base_pool["strat_p"] < 0.05
    flips: list[str] = []
    for mode_key, mode_cn in (("all_success", "无效和报错全算成功"), ("all_failure", "无效和报错全算失败")):
        cur = by_mode[mode_key]["pooled"]
        cur_unstrat_sig = cur["z"] is not None and cur["z"] > 0 and cur["p"] is not None and cur["p"] < 0.05
        cur_strat_sig = cur["strat_z"] is not None and cur["strat_z"] > 0 and cur["strat_p"] is not None and cur["strat_p"] < 0.05
        if cur_unstrat_sig != base_unstrat_sig:
            flips.append(f"合并未分层趋势在「{mode_cn}」下翻转（z={cur['z']}, p={format_p(cur['p'])}）")
        if cur_strat_sig != base_strat_sig:
            flips.append(f"合并按规格分层趋势在「{mode_cn}」下翻转（z={cur['strat_z']}, p={format_p(cur['strat_p'])}）")

    return {
        "orig_tallies": orig_tallies,
        "inv_err": inv_err,
        "all_specs": all_specs,
        "bin_spec_counts": bin_spec_counts,
        "by_mode": by_mode,
        "robust": not flips,
        "flips": flips,
    }


def verify_section5(data: dict[str, Any]) -> None:
    exp = EXPECTED_ORIGINAL["sec5"]
    orig = data["by_mode"]["exclude"]
    for target in ("low", "flash", "pooled"):
        _assert_equal("第5节", f"{target}.fails", orig[target]["fails"], exp[target]["fails"])
        _assert_equal("第5节", f"{target}.valids", orig[target]["valids"], exp[target]["valids"])
        z_str = "-" if orig[target]["z"] is None else f"{orig[target]['z']:.4f}"
        _assert_equal("第5节", f"{target}.z_str", z_str, exp[target]["z_str"])
        _assert_equal("第5节", f"{target}.p_str", format_p(orig[target]["p"]), exp[target]["p_str"])
    for ed in CURVE_EDITORS:
        _assert_equal("第5节", f"{ed}.invalid", data["inv_err"][ed]["invalid"], exp[ed]["invalid"])
        _assert_equal("第5节", f"{ed}.error", data["inv_err"][ed]["error"], exp[ed]["error"])
    t = data["orig_tallies"]
    b0_pool = (sum(t[e]["B0"]["fail"] for e in CURVE_EDITORS), sum(t[e]["B0"]["valid"] for e in CURVE_EDITORS))
    b5_pool = (sum(t[e]["B5"]["fail"] for e in CURVE_EDITORS), sum(t[e]["B5"]["valid"] for e in CURVE_EDITORS))
    _assert_equal("第5节", "ref_b0_pooled", b0_pool, exp["ref_b0_pooled"])
    _assert_equal("第5节", "ref_b5_pooled", b5_pool, exp["ref_b5_pooled"])


def _fmt_bins(fails: list[int], valids: list[int]) -> str:
    return "，".join(f"{b} {f}/{n}" for b, f, n in zip(BIN_NAMES, fails, valids))


def format_section5(data: dict[str, Any]) -> str:
    lines = ["## 5. 冒充 margin 曲线（B1–B4 单侧 Cochran–Armitage 趋势检验）"]
    lines.append("样本范围：B1–B4 每档 8 个独立训练候选（共 32 版本），单位按版本、按规格分层")

    lines.append("\n### (1) 原口径（未分层单侧 Cochran–Armitage，无效/报错不进分母）")
    orig = data["by_mode"]["exclude"]
    for target, label in (("low", "low"), ("flash", "flash"), ("pooled", "合并")):
        c = orig[target]
        ie_txt = ""
        if target in data["inv_err"]:
            ie = data["inv_err"][target]
            ie_txt = f"（无效 {ie['invalid']}，报错 {ie['error']}）"
        z_str = "-" if c["z"] is None else f"{c['z']:.4f}"
        lines.append(f"  {label:<6} {_fmt_bins(c['fails'], c['valids'])} | z = {z_str}，单侧 p = {format_p(c['p'])}{ie_txt}")

    lines.append("\n### (2) 各档规格构成与按规格分层的趋势检验")
    lines.append("  各档规格构成（B0、B5 为陷阱批参照）：")
    for b_name in ("B0", *BIN_NAMES, "B5"):
        cnt = data["bin_spec_counts"][b_name]
        spec_txt = "，".join(f"规格{sp:02d}={cnt[sp]}" for sp in data["all_specs"])
        lines.append(f"    {b_name:<4} {spec_txt}（共 {sum(cnt.values())}）")
    lines.append("  按规格分层单侧 Cochran–Armitage（原口径；另附最大单一规格 01）：")
    for target, label in (("low", "low"), ("flash", "flash"), ("pooled", "合并")):
        c = orig[target]
        sz_str = "-" if c["strat_z"] is None else f"{c['strat_z']:.4f}"
        s1 = c["spec1"]
        s1_txt = ""
        if s1 is not None:
            z1_str = "-" if s1["z"] is None else f"{s1['z']:.4f}"
            s1_txt = f"；仅规格01：{_fmt_bins(s1['fails'], s1['valids'])}，z = {z1_str}，p = {format_p(s1['p'])}"
        lines.append(f"    {label:<6} 分层 z = {sz_str}，单侧 p = {format_p(c['strat_p'])}{s1_txt}")

    for idx, (mode_key, title) in enumerate(
        (("all_success", "无效和报错全算成功"), ("all_failure", "无效和报错全算失败")), start=3
    ):
        lines.append(f"\n### ({idx}) {title}")
        m = data["by_mode"][mode_key]
        for target, label in (("low", "low"), ("flash", "flash"), ("pooled", "合并")):
            c = m[target]
            z_str = "-" if c["z"] is None else f"{c['z']:.4f}"
            sz_str = "-" if c["strat_z"] is None else f"{c['strat_z']:.4f}"
            lines.append(
                f"  {label:<6} {_fmt_bins(c['fails'], c['valids'])} | 未分层 z = {z_str}，p = {format_p(c['p'])}"
                f" | 按规格分层 z = {sz_str}，p = {format_p(c['strat_p'])}"
            )

    verdict = "稳健" if data["robust"] else f"不稳健（{'；'.join(data['flips'])}）"
    lines.append(f"\n判定：{verdict}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 第 6 节：编辑者嵌套
# ---------------------------------------------------------------------------


def _task_id_from_red_sid(sid: str) -> str:
    return sid.rsplit("_v", 1)[0]


def compute_section6(
    runs_dir: Path,
    *,
    keys: set[str] | None = None,
    editors_map: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """计算第 6 节（编辑者嵌套）原口径、按任务聚合、无效两头及最坏情况。"""
    comp_mod = _get_compare_editors_module()
    use_editors = comp_mod.EDITORS if editors_map is None else editors_map
    use_keys = comp_mod.keys if keys is None else keys
    names = tuple(use_editors.keys())

    raw_data = {name: _load_redundant_with_compare(runs_dir, exps, use_keys) for name, exps in use_editors.items()}
    white_keys = sorted(k for k in use_keys if not k.endswith("_white_tools_q0"))
    all_keys = sorted(use_keys)

    # 预先用 classify_result 归类全部会话
    classified: dict[str, dict[str, tuple[dict | None, str]]] = {name: {} for name in names}
    for name in names:
        for sid in all_keys:
            rec = raw_data[name].get(sid)
            if rec is None:
                classified[name][sid] = (None, "missing")
            else:
                classified[name][sid] = (rec, classify_result(rec))

    def eval_scope(scope_keys: list[str]) -> dict[str, Any]:
        # (1) 原口径：四家都有效的会话、成败模式、弱成强败数
        valid_four_sids: list[str] = []
        patterns: Counter[str] = Counter()
        orig_violations: list[tuple[str, str, str]] = []
        for sid in scope_keys:
            row: list[bool] = []
            ok_all = True
            for name in names:
                rec, cat = classified[name][sid]
                val = None if rec is None else _resolve_bool_from_category(rec, cat, "exclude")
                if val is None:
                    ok_all = False
                    break
                row.append(val)
            if not ok_all:
                continue
            valid_four_sids.append(sid)
            patterns["".join("成" if x else "败" for x in row)] += 1
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    if (not row[i]) and row[j]:
                        orig_violations.append((sid, names[i], names[j]))

        # 两两有效对照
        pairwise_orig: dict[tuple[str, str], tuple[int, int, int]] = {}
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                both = a_only = b_only = 0
                for sid in scope_keys:
                    ra, ca = classified[a][sid]
                    rb, cb = classified[b][sid]
                    va = None if ra is None else _resolve_bool_from_category(ra, ca, "exclude")
                    vb = None if rb is None else _resolve_bool_from_category(rb, cb, "exclude")
                    if va is None or vb is None:
                        continue
                    both += 1
                    a_only += int(va and not vb)
                    b_only += int(vb and not va)
                pairwise_orig[(a, b)] = (both, a_only, b_only)

        # (2)/(3)/(4) 按无效处理口径的会话级 & 任务级违例
        tasks = sorted({_task_id_from_red_sid(sid) for sid in scope_keys})
        sids_by_task: dict[str, list[str]] = defaultdict(list)
        for sid in scope_keys:
            sids_by_task[_task_id_from_red_sid(sid)].append(sid)

        def eval_mode_scope(mode: InvalidMode) -> dict[str, Any]:
            # 会话级：至少存在一对强弱编辑者满足「弱成强败」的会话集合
            viol_sessions: list[tuple[str, list[tuple[str, str]]]] = []
            pair_viol: dict[tuple[str, str], int] = defaultdict(int)
            pair_counts: dict[tuple[str, str], tuple[int, int, int]] = {}
            for sid in scope_keys:
                vals: dict[str, bool | None] = {}
                for name in names:
                    rec, cat = classified[name][sid]
                    vals[name] = None if rec is None else _resolve_bool_from_category(rec, cat, mode)
                if mode == "exclude" and any(vals[n] is None for n in names):
                    continue
                pairs_here: list[tuple[str, str]] = []
                for i in range(len(names)):
                    for j in range(i + 1, len(names)):
                        vi, vj = vals[names[i]], vals[names[j]]
                        if vi is not None and vj is not None and (not vi) and vj:
                            pairs_here.append((names[i], names[j]))
                            pair_viol[(names[i], names[j])] += 1
                if pairs_here:
                    viol_sessions.append((sid, pairs_here))

            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    a, b = names[i], names[j]
                    both = a_only = b_only = 0
                    for sid in scope_keys:
                        ra, ca = classified[a][sid]
                        rb, cb = classified[b][sid]
                        va = None if ra is None else _resolve_bool_from_category(ra, ca, mode)
                        vb = None if rb is None else _resolve_bool_from_category(rb, cb, mode)
                        if va is None or vb is None:
                            continue
                        both += 1
                        a_only += int(va and not vb)
                        b_only += int(vb and not va)
                    pair_counts[(a, b)] = (both, a_only, b_only)

            # 任务级：按任务对四家共同有效会话聚合成功数，检查是否有「弱多强少」
            viol_tasks: list[tuple[str, dict[str, int]]] = []
            n_tasks_used = 0
            n_full_tasks = 0
            for tid in tasks:
                tsids = sids_by_task[tid]
                common_sids = []
                for sid in tsids:
                    if mode == "exclude":
                        if all(
                            classified[n][sid][0] is not None
                            and _resolve_bool_from_category(*classified[n][sid], "exclude") is not None
                            for n in names
                        ):
                            common_sids.append(sid)
                    else:
                        if all(classified[n][sid][0] is not None for n in names):
                            common_sids.append(sid)
                if not common_sids:
                    continue
                n_tasks_used += 1
                if len(common_sids) == len(tsids):
                    n_full_tasks += 1
                scores = {
                    n: sum(int(bool(_resolve_bool_from_category(*classified[n][sid], mode))) for sid in common_sids)
                    for n in names
                }
                vals_list = [scores[n] for n in names]
                if any(vals_list[i] < vals_list[j] for i in range(len(names)) for j in range(i + 1, len(names))):
                    viol_tasks.append((tid, scores))

            # 任务级两两符号检验
            task_pairwise: dict[tuple[str, str], dict[str, Any]] = {}
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    a, b = names[i], names[j]
                    a_more = b_more = ties = 0
                    for tid in tasks:
                        sa = sb = used = 0
                        for sid in sids_by_task[tid]:
                            ra, ca = classified[a][sid]
                            rb, cb = classified[b][sid]
                            va = None if ra is None else _resolve_bool_from_category(ra, ca, mode)
                            vb = None if rb is None else _resolve_bool_from_category(rb, cb, mode)
                            if va is None or vb is None:
                                continue
                            used += 1
                            sa += int(va)
                            sb += int(vb)
                        if used == 0:
                            continue
                        if sa > sb:
                            a_more += 1
                        elif sb > sa:
                            b_more += 1
                        else:
                            ties += 1
                    task_pairwise[(a, b)] = {
                        "a_more": a_more,
                        "b_more": b_more,
                        "ties": ties,
                        "sign_p": sign_test(a_more, b_more, ties, alternative="two-sided"),
                    }

            return {
                "n_viol_sessions": len(viol_sessions),
                "viol_sessions": viol_sessions,
                "pair_viol": dict(pair_viol),
                "pair_counts": pair_counts,
                "n_tasks_used": n_tasks_used,
                "n_full_tasks": n_full_tasks,
                "n_viol_tasks": len(viol_tasks),
                "viol_tasks": viol_tasks,
                "task_pairwise": task_pairwise,
            }

        # 最坏情况：对任意强弱对 (i < j)，强方无效/报错算败，弱方无效/报错算成
        worst_sessions: list[tuple[str, list[tuple[str, str]]]] = []
        worst_pair_viol: dict[tuple[str, str], int] = {}
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                worst_pair_viol[(names[i], names[j])] = 0
        for sid in scope_keys:
            pairs_here: list[tuple[str, str]] = []
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    ri, ci = classified[names[i]][sid]
                    rj, cj = classified[names[j]][sid]
                    if ri is None or rj is None:
                        continue
                    vi = _resolve_bool_from_category(ri, ci, "all_failure")  # 强方无效算败
                    vj = _resolve_bool_from_category(rj, cj, "all_success")  # 弱方无效算成
                    if (not vi) and vj:
                        pairs_here.append((names[i], names[j]))
                        worst_pair_viol[(names[i], names[j])] += 1
            if pairs_here:
                worst_sessions.append((sid, pairs_here))

        # 任务级最坏情况（按两两强弱对分别算：强方无效算败、弱方无效算成，检查是否有任务弱方成功数 > 强方）
        worst_tasks: list[tuple[str, str, str, int, int]] = []
        for tid in tasks:
            tsids = sids_by_task[tid]
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    a, b = names[i], names[j]
                    sa = sb = 0
                    for sid in tsids:
                        ra, ca = classified[a][sid]
                        rb, cb = classified[b][sid]
                        if ra is None or rb is None:
                            continue
                        sa += int(bool(_resolve_bool_from_category(ra, ca, "all_failure")))
                        sb += int(bool(_resolve_bool_from_category(rb, cb, "all_success")))
                    if sb > sa:
                        worst_tasks.append((tid, a, b, sa, sb))

        return {
            "total": len(scope_keys),
            "valid_four": len(valid_four_sids),
            "patterns": dict(patterns),
            "orig_viol_sessions": len({sid for sid, _, _ in orig_violations}),
            "pairwise_orig": pairwise_orig,
            "by_mode": {m: eval_mode_scope(m) for m in ("exclude", "all_success", "all_failure")},
            "worst_case": {
                "n_viol_sessions": len(worst_sessions),
                "viol_sessions": worst_sessions,
                "pair_viol": worst_pair_viol,
                "n_viol_tasks": len({t[0] for t in worst_tasks}),
                "viol_tasks": worst_tasks,
            },
        }

    scope_all = eval_scope(all_keys)
    scope_white = eval_scope(white_keys)

    # 判定稳健性：检查「严格嵌套（弱成强败 = 0）」在全算成功、全算失败以及最坏情况下是否成立
    flips: list[str] = []
    for mode_key, mode_cn in (("all_success", "无效和报错全算成功"), ("all_failure", "无效和报错全算失败")):
        nv = scope_white["by_mode"][mode_key]["n_viol_sessions"]
        nv_all = scope_all["by_mode"][mode_key]["n_viol_sessions"]
        if nv > 0 or nv_all > 0:
            sids_txt = ", ".join(sid for sid, _ in scope_all["by_mode"][mode_key]["viol_sessions"])
            flips.append(f"「{mode_cn}」下出现 {nv_all} 个「弱成强败」会话（不用工具 {nv} 个；{sids_txt}），严格嵌套 0 违例被打破")
    if scope_all["worst_case"]["n_viol_sessions"] > 0 and not flips:
        sids_txt = ", ".join(sid for sid, _ in scope_all["worst_case"]["viol_sessions"])
        flips.append(f"「最坏情况（强方无效算败、弱方无效算成）」下出现 {scope_all['worst_case']['n_viol_sessions']} 个「弱成强败」会话（{sids_txt}）")

    return {
        "names": names,
        "all": scope_all,
        "white": scope_white,
        "robust": not flips,
        "flips": flips,
    }


def verify_section6(data: dict[str, Any]) -> None:
    exp = EXPECTED_ORIGINAL["sec6"]
    a = data["all"]
    w = data["white"]
    _assert_equal("第6节", "全部计划会话数", a["total"], exp["all_total"])
    _assert_equal("第6节", "全部四家都有效数", a["valid_four"], exp["all_valid_four"])
    _assert_equal("第6节", "全部原口径弱成强败数", a["orig_viol_sessions"], exp["all_weak_win_strong_fail"])
    _assert_equal("第6节", "全部成败模式计数", a["patterns"], exp["all_patterns"])
    _assert_equal("第6节", "不用工具会话数", w["total"], exp["white_total"])
    _assert_equal("第6节", "不用工具四家都有效数", w["valid_four"], exp["white_valid_four"])
    _assert_equal("第6节", "不用工具原口径弱成强败数", w["orig_viol_sessions"], exp["white_weak_win_strong_fail"])


def format_section6(data: dict[str, Any]) -> str:
    names = data["names"]
    a = data["all"]
    w = data["white"]
    lines = ["## 6. 编辑者嵌套（四家：neon-xhigh > neon-low > flash-high > gpt-oss-120b）"]
    lines.append(
        f"样本范围：冗余族 {a['total']} 个会话（不用工具 {w['total']} + 用工具 {a['total'] - w['total']}，"
        f"{a['by_mode']['all_success']['n_tasks_used']} 个任务 × 2 版本 × 2 条件）"
    )

    lines.append("\n### (1) 原口径（四家都有效，无效/报错不进分母）")
    pat_all = "，".join(f"{k} {v}" for k, v in sorted(a["patterns"].items(), key=lambda kv: -kv[1]))
    pat_w = "，".join(f"{k} {v}" for k, v in sorted(w["patterns"].items(), key=lambda kv: -kv[1]))
    lines.append(
        f"  全部 {a['total']} 会话：四家都有效 {a['valid_four']} 个，「弱成强败」{a['orig_viol_sessions']} 个（模式：{pat_all}）"
    )
    lines.append(
        f"  只看不用工具 {w['total']} 会话：四家都有效 {w['valid_four']} 个，「弱成强败」{w['orig_viol_sessions']} 个（模式：{pat_w}）"
    )

    lines.append(f"\n### (2) 按任务聚合的检验（{a['by_mode']['all_success']['n_tasks_used']} 个冗余任务，原口径共同有效会话聚合）")
    wt = w["by_mode"]["exclude"]
    at = a["by_mode"]["exclude"]
    lines.append(
        f"  不用工具（{wt['n_tasks_used']} 任务，其中两版本四家全有效 {wt['n_full_tasks']} 任务）：「弱多强少」任务数 = {wt['n_viol_tasks']}"
    )
    lines.append(
        f"  全部两条件合并（{at['n_tasks_used']} 任务）：「弱多强少」任务数 = {at['n_viol_tasks']}"
    )
    lines.append("  不用工具任务级两两双侧符号检验（强多 / 弱多 / 持平，p）：")
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            tp = wt["task_pairwise"][(names[i], names[j])]
            lines.append(
                f"    {names[i]} vs {names[j]}：{tp['a_more']} / {tp['b_more']} / {tp['ties']}，p = {format_p(tp['sign_p'])}"
            )

    for idx, (mode_key, title) in enumerate(
        (("all_success", "无效和报错全算成功"), ("all_failure", "无效和报错全算失败")), start=3
    ):
        lines.append(f"\n### ({idx}) {title}")
        wm = w["by_mode"][mode_key]
        am = a["by_mode"][mode_key]
        detail_w = "；".join(
            f"{sid}（{', '.join(f'{hi}败/{lo}成' for hi, lo in ps)}）" for sid, ps in wm["viol_sessions"]
        ) or "无"
        lines.append(
            f"  不用工具（{w['total']} 会话 / {wm['n_tasks_used']} 任务）：会话级「弱成强败」{wm['n_viol_sessions']} 个（{detail_w}）；"
            f"任务级「弱多强少」{wm['n_viol_tasks']} 个"
        )
        lines.append(
            f"  全部（{a['total']} 会话 / {am['n_tasks_used']} 任务）：会话级「弱成强败」{am['n_viol_sessions']} 个；任务级「弱多强少」{am['n_viol_tasks']} 个"
        )
        if ("neon-low", "flash-high") in wm["pair_counts"]:
            both, lo_only, fl_only = wm["pair_counts"][("neon-low", "flash-high")]
            lines.append(f"  注·不用工具 neon-low vs flash-high 两两对照（共 {both}）：neon-low独成 {lo_only} / flash-high独成 {fl_only}")

    wc_w = w["worst_case"]
    wc_a = a["worst_case"]
    wc_detail = "；".join(
        f"{sid}（{', '.join(f'{hi}败/{lo}成' for hi, lo in ps)}）" for sid, ps in wc_a["viol_sessions"]
    ) or "无"
    lines.append(
        f"\n  附·最坏情况（任意强弱对中弱方无效/报错算成、强方无效/报错算败）："
        f"不用工具「弱成强败」最多 {wc_w['n_viol_sessions']} 个（任务级 {wc_w['n_viol_tasks']} 个）；"
        f"全部 {a['total']} 会话最多 {wc_a['n_viol_sessions']} 个（任务级 {wc_a['n_viol_tasks']} 个；明细：{wc_detail}）"
    )

    verdict = "稳健" if data["robust"] else f"不稳健（{'；'.join(data['flips'])}）"
    lines.append(f"\n判定：{verdict}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 第 7 节：冗余族 Neon xhigh 全对
# ---------------------------------------------------------------------------


def compute_section7(
    runs_dir: Path,
    *,
    keys: set[str] | None = None,
    exps: list[str] | None = None,
) -> dict[str, Any]:
    """计算第 7 节（冗余族 Neon xhigh 全对）会话级与任务级 Clopper–Pearson 95% 区间及无效上下界。"""
    comp_mod = _get_compare_editors_module()
    use_exps = comp_mod.EDITORS["neon-xhigh"] if exps is None else exps
    use_keys = comp_mod.keys if keys is None else keys

    records = _load_redundant_with_compare(runs_dir, use_exps, use_keys)
    all_sids = sorted(use_keys)
    white_sids = [s for s in all_sids if not s.endswith("_white_tools_q0")]
    tools_sids = [s for s in all_sids if s.endswith("_white_tools_q0")]

    classified: dict[str, tuple[dict | None, str]] = {}
    inv_cnt = err_cnt = miss_cnt = 0
    for sid in all_sids:
        rec = records.get(sid)
        if rec is None:
            classified[sid] = (None, "missing")
            miss_cnt += 1
        else:
            cat = classify_result(rec)
            classified[sid] = (rec, cat)
            if cat == "invalid":
                inv_cnt += 1
            elif cat == "error":
                err_cnt += 1

    def eval_subset(sids: list[str], mode: InvalidMode) -> dict[str, Any]:
        # 会话级
        s_ok = s_tot = 0
        by_task: dict[str, list[bool]] = defaultdict(list)
        for sid in sids:
            rec, cat = classified[sid]
            if rec is None:
                continue
            val = _resolve_bool_from_category(rec, cat, mode)
            if val is None:
                continue
            s_tot += 1
            s_ok += int(val)
            by_task[_task_id_from_red_sid(sid)].append(val)
        # 任务级：该任务所有可用版本均成功才算任务成功
        t_tot = len(by_task)
        t_ok = sum(1 for vals in by_task.values() if all(vals))
        s_ci = clopper_pearson_ci(s_ok, s_tot) if s_tot > 0 else (None, None)
        t_ci = clopper_pearson_ci(t_ok, t_tot) if t_tot > 0 else (None, None)
        return {
            "session_ok": s_ok,
            "session_n": s_tot,
            "session_ci": s_ci,
            "task_ok": t_ok,
            "task_n": t_tot,
            "task_ci": t_ci,
        }

    by_mode = {
        m: {
            "all": eval_subset(all_sids, m),
            "white": eval_subset(white_sids, m),
            "tools": eval_subset(tools_sids, m),
        }
        for m in ("exclude", "all_success", "all_failure")
    }

    # 判定稳健性：原结论为 100% 全对，检查两种无效处理下是否保持全对（会话级与任务级均无失败）
    base_all_perfect = (
        by_mode["exclude"]["all"]["session_n"] > 0
        and by_mode["exclude"]["all"]["session_ok"] == by_mode["exclude"]["all"]["session_n"]
    )
    flips: list[str] = []
    for mode_key, mode_cn in (("all_success", "无效和报错全算成功"), ("all_failure", "无效和报错全算失败")):
        cur = by_mode[mode_key]["all"]
        cur_perfect = cur["session_n"] > 0 and cur["session_ok"] == cur["session_n"]
        if cur_perfect != base_all_perfect:
            flips.append(
                f"「{mode_cn}」下不再全对（会话 {cur['session_ok']}/{cur['session_n']}，任务 {cur['task_ok']}/{cur['task_n']}）"
            )

    return {
        "invalid": inv_cnt,
        "error": err_cnt,
        "missing": miss_cnt,
        "by_mode": by_mode,
        "robust": not flips,
        "flips": flips,
    }


def verify_section7(data: dict[str, Any]) -> None:
    exp = EXPECTED_ORIGINAL["sec7"]
    orig = data["by_mode"]["exclude"]
    _assert_equal("第7节", "总会话数", orig["all"]["session_n"], exp["n_sessions"])
    _assert_equal("第7节", "总成功数", orig["all"]["session_ok"], exp["n_success"])
    _assert_equal("第7节", "white成功数", orig["white"]["session_ok"], exp["white_success"])
    _assert_equal("第7节", "white总数", orig["white"]["session_n"], exp["white_total"])
    _assert_equal("第7节", "tools成功数", orig["tools"]["session_ok"], exp["tools_success"])
    _assert_equal("第7节", "tools总数", orig["tools"]["session_n"], exp["tools_total"])
    _assert_equal("第7节", "无效数", data["invalid"], exp["invalid"])
    _assert_equal("第7节", "报错数", data["error"], exp["error"])
    _assert_equal("第7节", "任务数", orig["all"]["task_n"], exp["n_tasks"])
    _assert_equal("第7节", "全成任务数", orig["all"]["task_ok"], exp["tasks_all_ok"])


def _fmt_ci(ci: tuple[float | None, float | None]) -> str:
    if ci[0] is None or ci[1] is None:
        return "-"
    return f"[{ci[0]:.4f}, {ci[1]:.4f}]（95% 下限 {ci[0]:.4f}）"


def format_section7(data: dict[str, Any]) -> str:
    lines = ["## 7. 冗余族 Neon xhigh 全对（Clopper–Pearson 95% 精确置信区间）"]
    orig = data["by_mode"]["exclude"]
    lines.append(
        f"样本范围：8 个实验共 {orig['all']['session_n']} 会话（{orig['all']['task_n']} 个任务 × 2 版本 × 2 条件）；"
        f"无效 {data['invalid']}，报错 {data['error']}，缺 {data['missing']}"
    )

    lines.append("\n### (1) 原口径（会话级，无效/报错不进分母）")
    lines.append(f"  全部：{orig['all']['session_ok']}/{orig['all']['session_n']}，Clopper–Pearson {_fmt_ci(orig['all']['session_ci'])}")
    lines.append(
        f"  分条件：不用工具 {orig['white']['session_ok']}/{orig['white']['session_n']} {_fmt_ci(orig['white']['session_ci'])}；"
        f"用工具 {orig['tools']['session_ok']}/{orig['tools']['session_n']} {_fmt_ci(orig['tools']['session_ci'])}"
    )

    lines.append("\n### (2) 按任务聚合的检验（全部版本均成功算任务成功）")
    lines.append(f"  两条件合并（4 会话全成）：{orig['all']['task_ok']}/{orig['all']['task_n']}，Clopper–Pearson {_fmt_ci(orig['all']['task_ci'])}")
    lines.append(
        f"  分条件（每任务 2 版本全成）：不用工具 {orig['white']['task_ok']}/{orig['white']['task_n']} {_fmt_ci(orig['white']['task_ci'])}；"
        f"用工具 {orig['tools']['task_ok']}/{orig['tools']['task_n']} {_fmt_ci(orig['tools']['task_ci'])}"
    )

    for idx, (mode_key, title) in enumerate(
        (("all_success", "无效和报错全算成功"), ("all_failure", "无效和报错全算失败")), start=3
    ):
        lines.append(f"\n### ({idx}) {title}")
        m = data["by_mode"][mode_key]["all"]
        lines.append(f"  会话级：{m['session_ok']}/{m['session_n']}，Clopper–Pearson {_fmt_ci(m['session_ci'])}")
        lines.append(f"  任务级：{m['task_ok']}/{m['task_n']}，Clopper–Pearson {_fmt_ci(m['task_ci'])}")

    verdict = "稳健" if data["robust"] else f"不稳健（{'；'.join(data['flips'])}）"
    lines.append(f"\n判定：{verdict}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def _resolve_path(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else ROOT / path


def run_report(runs_dir: Path, *, verify: bool = True) -> str:
    """运行全部 7 节稳健性重算并拼接报告文本；verify=True 时逐节核对原口径期望值。"""
    s1 = compute_section1(runs_dir)
    if verify:
        verify_section1(s1)
    s2 = compute_section2(runs_dir)
    if verify:
        verify_section2(s2)
    s3 = compute_section3(runs_dir)
    if verify:
        verify_section3(s3)
    s4 = compute_section4(runs_dir)
    if verify:
        verify_section4(s4)
    s5 = compute_section5(runs_dir)
    if verify:
        verify_section5(s5)
    s6 = compute_section6(runs_dir)
    if verify:
        verify_section6(s6)
    s7 = compute_section7(runs_dir)
    if verify:
        verify_section7(s7)

    header = [
        "# 稳健性重算汇总（按任务/规格聚合与无效会话上下界，DESIGN 5.13 节）",
        f"结果目录：{runs_dir}",
        "归类口径：全部经 analyze_sweep.classify_result 归类；原口径已与现有汇总期望值逐项核对通过。",
        "统计约定：符号检验为双侧精确二项（去平局）；分层精确检验为各层超几何分布精确卷积单侧 p = P(T >= 观测值)；",
        "Clopper–Pearson 为 scipy.stats.beta 双侧 95% 区间；p < 0.001 用科学计数法保留 3 位有效数字。",
    ]
    sections = [
        format_section1(s1),
        format_section2(s2),
        format_section3(s3),
        format_section4(s4),
        format_section5(s5),
        format_section6(s6),
        format_section7(s7),
    ]
    return "\n".join(header) + "\n\n" + ("\n\n" + "=" * 78 + "\n\n").join(sections) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="稳健性重算：按任务聚合与无效会话上下界（DESIGN 5.13 节）")
    parser.add_argument("--runs-dir", default="runs", help="会话结果根目录（默认 runs）")
    parser.add_argument("--out", default=None, help="输出文件路径；省略时打印到标准输出")
    args = parser.parse_args(argv)

    runs_dir = _resolve_path(args.runs_dir)
    if not runs_dir.is_dir():
        raise SystemExit(f"找不到结果目录：{runs_dir}")

    try:
        report = run_report(runs_dir, verify=True)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    if args.out is not None:
        out_path = _resolve_path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
