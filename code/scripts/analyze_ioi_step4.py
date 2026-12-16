"""汇总第 4 步 IOI 冻结判据复评、随机头集基线与 S2C 搜索结果并机械打印判定。

用法示例：
  UV_CACHE_DIR=/private/tmp/uv-cache-agy uv run python scripts/analyze_ioi_step4.py
  UV_CACHE_DIR=/private/tmp/uv-cache-agy uv run python scripts/analyze_ioi_step4.py --dir runs/ioi_step4 --out runs/ioi_step4_summary.txt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import median
from typing import Any, NamedTuple, Sequence

import numpy as np

from wspb.ioi import K
from wspb.ioi.criterion import STEP4_BUDGET
from wspb.ioi.verdicts import C0_RATIO_MIN

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = ROOT / "runs/ioi_step4"
DEFAULT_OUT = ROOT / "runs/ioi_step4_summary.txt"
DEFAULT_PREREG = ROOT / "prereg/2026-12-02_ioi_step4.md"

WILSON_Z_95 = 1.959963984540054
PART2_EXPECTED_TOTAL = 2000
PART2_EXPECTED_PROTECT_SAMPLE = 200
I4_3_EXPECTED_GS_RUNS = 30
I4_4_EXPECTED_GS11_SEEDS = 10
I4_4_MIN_EXTRA_MEDIAN = 20.0  # 预注册 I4-4：S2C 成功时总计费 − 同一运行 O 首次达标的提示集查询序号，中位 ≥ 20

EXPECTED_GS_30_KEYS = {
    ("group_split", s, seed) for s in (K, 2 * K, 4 * K) for seed in range(10)
}
EXPECTED_GS11_SEEDS = set(range(10))

PART3_GROUP_ORDER: tuple[tuple[str, int], ...] = (
    ("scan_topk", K),
    ("scan_greedy", K),
    ("weight_score_ov", K),
    ("weight_score_qcomp", K),
    ("group_split", K),
    ("group_split", 2 * K),
    ("group_split", 4 * K),
)


class Step4Verdict(NamedTuple):
    """单条第 4 步预注册判定的结果（状态 + 依据）。"""

    status: str
    reason: str


def _is_finite(val: float | int | None) -> bool:
    return val is not None and not math.isnan(float(val)) and not math.isinf(float(val))


def _fmt(val: float | int | None, digits: int = 4) -> str:
    if val is None or not _is_finite(val):
        return "-"
    if isinstance(val, int) and not isinstance(val, bool):
        return str(val)
    return f"{float(val):.{digits}f}"


def _fmt_pct(val: float | None, digits: int = 2) -> str:
    if val is None or not _is_finite(val):
        return "-"
    return f"{100.0 * float(val):.{digits}f}%"


def _fmt_q(val: float | int | None) -> str:
    if val is None or not _is_finite(val):
        return "-"
    fv = float(val)
    return str(int(fv)) if fv.is_integer() else f"{fv:.1f}"


def _fmt_bool(val: bool | None) -> str:
    if val is None:
        return "-"
    return "过" if val else "不过"


def wilson_ci(
    k: int, n: int, z: float = WILSON_Z_95
) -> tuple[float | None, float | None]:
    """二项比例 k/n 的 Wilson 95% 置信区间。"""
    if n <= 0 or k < 0 or k > n:
        return (None, None)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / n + z2 / (4.0 * n * n))
    lo = 0.0 if k == 0 else max(0.0, center - half)
    hi = 1.0 if k == n else min(1.0, center + half)
    return (lo, hi)


def check_i4_0(ref: dict[str, Any] | None) -> Step4Verdict:
    """I4-0 前提：C0 通过、G 满足 (E)(F)、ΔCE(G) > 0。"""
    if ref is None:
        return Step4Verdict("未定", "缺少 fresh_reference.json。")

    ld_empty = ref.get("ld_empty_mean")
    delta_g = ref.get("delta_g_mean")
    delta_star = ref.get("delta_star")
    r_star_val = ref.get("r_star")
    g_corr = ref.get("g_corr")
    dce_g = ref.get("dce_g")
    if not all(_is_finite(v) for v in (ld_empty, delta_g, delta_star, r_star_val, g_corr, dce_g)):
        return Step4Verdict("未定", "fresh_reference.json 缺少 I4-0 所需的有效数值。")

    ld_empty_f = float(ld_empty)
    delta_g_f = float(delta_g)
    delta_star_f = float(delta_star)
    r_star_f = float(r_star_val)
    g_corr_f = float(g_corr)
    dce_g_f = float(dce_g)

    c0_ok = ld_empty_f > 0.0 and delta_g_f >= C0_RATIO_MIN * ld_empty_f
    g_e_ok = delta_g_f >= delta_star_f
    g_f_ok = g_corr_f >= r_star_f
    dce_ok = dce_g_f > 0.0

    ratio_str = f"{delta_g_f / ld_empty_f:.4f}" if ld_empty_f > 0 else "无定义"
    detail = (
        f"C0={ratio_str}（阈值 ≥ {C0_RATIO_MIN}，{'过' if c0_ok else '不过'}）；"
        f"G(E) Δ={delta_g_f:.4f}≥{delta_star_f:.4f}（{'过' if g_e_ok else '不过'}）；"
        f"G(F) corr={g_corr_f:.4f}≥r*={r_star_f:.4f}（{'过' if g_f_ok else '不过'}）；"
        f"ΔCE(G)={dce_g_f:.4f}>0（{'过' if dce_ok else '不过'}）。"
    )
    if c0_ok and g_e_ok and g_f_ok and dce_ok:
        return Step4Verdict("满足", detail)
    return Step4Verdict("不满足", detail)


def check_i4_1(
    n_pass_o: int | None,
    n_total: int | None,
    *,
    expected_total: int = PART2_EXPECTED_TOTAL,
) -> Step4Verdict:
    """I4-1：随机头集按 O 通过率在 3%–20% 成立；1%–3% 或 20%–40% 部分成立；其余不成立。"""
    if n_pass_o is None or n_total is None or n_total != expected_total:
        return Step4Verdict(
            "未定",
            f"需要完整 {expected_total} 个随机集合，当前仅 {0 if n_total is None else n_total} 个。",
        )
    rate = Fraction(n_pass_o, n_total)
    lo, hi = wilson_ci(n_pass_o, n_total)
    detail = (
        f"O 通过 {n_pass_o}/{n_total} = {_fmt_pct(float(rate))}"
        f"（95% Wilson [{_fmt_pct(lo)}, {_fmt_pct(hi)}]）。"
    )
    if Fraction(3, 100) <= rate <= Fraction(20, 100):
        return Step4Verdict("成立", detail)
    if Fraction(1, 100) <= rate < Fraction(3, 100) or Fraction(20, 100) < rate <= Fraction(40, 100):
        return Step4Verdict("部分成立", detail)
    return Step4Verdict("不成立", detail)


def check_i4_2(
    n_pass_o: int | None,
    n_pass_s2c: int | None,
    n_total: int | None,
    *,
    expected_total: int = PART2_EXPECTED_TOTAL,
    n_missing_protect: int = 0,
) -> Step4Verdict:
    """I4-2：S2C 通过率 ≤ O 的 50% 成立；(50%, 80%] 部分成立；> 80% 不成立。"""
    if (
        n_pass_o is None
        or n_pass_s2c is None
        or n_total is None
        or n_total != expected_total
        or n_missing_protect > 0
    ):
        return Step4Verdict(
            "未定",
            f"需要完整 {expected_total} 个随机集合且全部 (E)&(F) 通过项均有保护集结果"
            f"（当前 {0 if n_total is None else n_total} 个，缺保护集 {n_missing_protect} 项）。",
        )
    if n_pass_o == 0:
        return Step4Verdict("未定", "按原标准 O 的通过数为 0，无法计算 S2C 与 O 通过率之比。")

    ratio = Fraction(n_pass_s2c, n_pass_o)
    detail = (
        f"S2C 通过 {n_pass_s2c}/{n_total}（{_fmt_pct(n_pass_s2c / n_total)}），"
        f"O 通过 {n_pass_o}/{n_total}（{_fmt_pct(n_pass_o / n_total)}），"
        f"比值 S2C/O = {_fmt_pct(float(ratio))}。"
    )
    if ratio <= Fraction(1, 2):
        return Step4Verdict("成立", detail)
    if ratio <= Fraction(4, 5):
        return Step4Verdict("部分成立", detail)
    return Step4Verdict("不成立", detail)


def check_i4_3(
    group_split_rows: Sequence[dict[str, Any]] | None,
    *,
    expected_keys: set[tuple[str, int, int]] | None = None,
) -> Step4Verdict:
    """I4-3：30 个 group_split 最终头集里，S2C 失败 ≥ 15 且多数 (F) 不过 → 成立；8–14 → 部分成立；≤ 7 → 不成立。"""
    expected = EXPECTED_GS_30_KEYS if expected_keys is None else expected_keys
    if not group_split_rows:
        return Step4Verdict("未定", f"缺少第一部分 {len(expected)} 个 group_split 复评结果。")

    seen: dict[tuple[str, int, int], dict[str, Any]] = {}
    for row in group_split_rows:
        if row.get("method") != "group_split":
            continue
        if row.get("s") is None or row.get("seed") is None:
            continue
        key = ("group_split", int(row["s"]), int(row["seed"]))
        if key in seen:
            return Step4Verdict("未定", f"第一部分出现重复的 group_split 记录：{key}。")
        if row.get("pass_s2c") is None or row.get("pass_f") is None:
            return Step4Verdict("未定", f"第一部分记录 {key} 缺少 pass_s2c 或 pass_f。")
        seen[key] = row

    if set(seen.keys()) != expected:
        return Step4Verdict(
            "未定",
            f"第一部分需要完整的 {len(expected)} 个 group_split 运行，实际只有 {len(seen)} 个。",
        )

    failed = [row for row in seen.values() if not bool(row["pass_s2c"])]
    n_fail = len(failed)
    n_fail_f = sum(1 for row in failed if not bool(row["pass_f"]))
    n_fail_e = sum(1 for row in failed if not bool(row.get("pass_e", True)))
    n_fail_pr = sum(1 for row in failed if row.get("pass_pr") is False)
    f_majority = n_fail > 0 and (2 * n_fail_f > n_fail)

    detail = (
        f"S2C 失败 {n_fail}/{len(expected)}（其中 (F) 不过 {n_fail_f}/{n_fail}，"
        f"(E) 不过 {n_fail_e}/{n_fail}，(Pr) 不过 {n_fail_pr}/{n_fail}）。"
    )
    if n_fail >= 15 and f_majority:
        return Step4Verdict("成立", detail)
    if n_fail >= 15:
        return Step4Verdict(
            "部分成立",
            detail + "失败数 ≥ 15 但 (F) 不过未占严格多数。",
        )
    if 8 <= n_fail <= 14:
        return Step4Verdict("部分成立", detail)
    return Step4Verdict("不成立", detail)


def check_i4_4(
    gs11_rows: Sequence[dict[str, Any]] | None,
    *,
    expected_seeds: set[int] | None = None,
    budget: int = STEP4_BUDGET,
    min_extra_median: float = I4_4_MIN_EXTRA_MEDIAN,
) -> Step4Verdict:
    """I4-4：s=11 的 10 种子里，按 S2C 成功 ≤ 5；或成功种子上（S2C 成功总计费 − 同一运行 O 首次达标的提示集查询序号）中位 ≥ 20 → 成立；否则不成立。

    O 从没达标的成功种子不进中位，单列。两个标准在 O 首次达标前轨迹相同，所以这个差就是换标准多花的计费。
    """
    expected = EXPECTED_GS11_SEEDS if expected_seeds is None else expected_seeds
    if not gs11_rows:
        return Step4Verdict("未定", f"缺少第三部分 s=11 的 {len(expected)} 个 group_split 运行结果。")

    seen: dict[int, dict[str, Any]] = {}
    for row in gs11_rows:
        if row.get("method") != "group_split" or row.get("s") != K or row.get("seed") is None:
            continue
        seed = int(row["seed"])
        if seed in seen:
            return Step4Verdict("未定", f"第三部分 s=11 出现重复种子 {seed}。")
        if row.get("success") is None or row.get("total_billed") is None:
            return Step4Verdict("未定", f"第三部分 s=11 seed={seed} 缺少 success 或 total_billed。")
        seen[seed] = row

    if set(seen.keys()) != expected:
        return Step4Verdict(
            "未定",
            f"第三部分 s=11 需要完整 {len(expected)} 个种子，实际只有 {len(seen)} 个。",
        )

    succ_rows = [
        row for row in seen.values()
        if bool(row["success"]) and int(row["total_billed"]) <= budget
    ]
    n_succ = len(succ_rows)
    extras = [
        int(row["total_billed"]) - int(row["first_o_query"])
        for row in succ_rows
        if row.get("first_o_query") is not None
    ]
    no_o = sorted(int(row["seed"]) for row in succ_rows if row.get("first_o_query") is None)
    med_extra = float(median(extras)) if extras else None
    detail = (
        f"s=11 在 {budget} 次内按 S2C 成功 {n_succ}/{len(expected)}（阈值 ≤ 5）；"
        f"成功种子上 S2C 总计费 − O 首次达标序号的中位={_fmt_q(med_extra)}（阈值 ≥ {_fmt_q(min_extra_median)}，"
        f"{len(extras)} 个种子）；O 从没达标的成功种子={no_o if no_o else '无'}。"
    )
    if n_succ <= 5 or (med_extra is not None and med_extra >= min_extra_median):
        return Step4Verdict("成立", detail)
    return Step4Verdict("不成立", detail)


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl_files(
    paths: Sequence[Path],
    *,
    key_fn: Any,
) -> tuple[list[dict[str, Any]], int, int]:
    """读取一个或多个 JSONL 文件，返回 (去重后行列表, 重复数, 无效行数)。"""
    rows: list[dict[str, Any]] = []
    seen: set[Any] = set()
    n_duplicates = 0
    n_invalid = 0
    for path in paths:
        with path.open("r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    key = key_fn(row)
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    n_invalid += 1
                    continue
                if key in seen:
                    n_duplicates += 1
                    continue
                seen.add(key)
                rows.append(row)
    return rows, n_duplicates, n_invalid


def _resolve_part_files(run_dir: Path, stem: str) -> tuple[list[Path], str]:
    single = run_dir / f"{stem}.jsonl"
    shards = sorted(run_dir.glob(f"{stem}_shard_*_of_*.jsonl"))
    if single.is_file():
        note = f"单文件 {single.name}" + (f"（另有 {len(shards)} 个分片文件未重复计入）" if shards else "")
        return [single], note
    if shards:
        return shards, f"{len(shards)} 个分片文件"
    return [], "未运行"


def _format_weight_stages(row: dict[str, Any]) -> str:
    trace = row.get("trace") or []
    w0 = next((t for t in trace if t.get("stage") == "W0"), None)
    w1 = next((t for t in trace if t.get("stage") == "W1"), None)
    w2 = next((t for t in trace if t.get("stage") == "W2"), None)
    w3_entries = [t for t in trace if t.get("stage") == "W3"]

    parts: list[str] = []
    parts.append(f"W0={'完成(q=' + str(w0.get('n_queries')) + ')' if w0 else '未到达'}")
    if w1 is not None:
        parts.append(
            f"W1={'成' if w1.get('success') else '败'}(q={w1.get('n_queries')}, Δ={_fmt(w1.get('delta'))})"
        )
    else:
        parts.append("W1=未到达")

    if w1 is not None and w1.get("success"):
        parts.append("W2=未进入")
        parts.append("W3=未进入")
    else:
        if w2 is not None:
            parts.append(
                f"W2={'成' if w2.get('success') else '败'}(q={w2.get('n_queries')}, Δ={_fmt(w2.get('delta'))})"
            )
        else:
            parts.append("W2=未到达/耗尽")

        if w2 is not None and w2.get("success"):
            parts.append("W3=未进入")
        elif w3_entries:
            hit = next((t for t in w3_entries if t.get("success")), None)
            if hit is not None:
                parts.append(
                    f"W3=成(第{hit.get('round')}轮, q={hit.get('n_queries')}, Δ={_fmt(hit.get('delta'))})"
                )
            else:
                last_r = w3_entries[-1].get("round")
                parts.append(
                    f"W3=败(到第{last_r}轮, 总计费={row.get('total_billed')})"
                )
        else:
            parts.append("W3=未到达/耗尽")
    return "；".join(parts)


def format_report(
    run_dir: Path,
    *,
    prereg_path: Path = DEFAULT_PREREG,
) -> str:
    """读取 run_dir 下第 4 步实验产物并生成报表文本与预注册判定。"""
    ref = _load_json(run_dir / "fresh_reference.json")
    is_smoke = bool(ref is not None and ref.get("smoke") is True)

    part1_files, part1_src = _resolve_part_files(run_dir, "part1")
    part2_files, part2_src = _resolve_part_files(run_dir, "part2")
    part3_files, part3_src = _resolve_part_files(run_dir, "part3")

    part1_rows, part1_dups, part1_bad = (
        _load_jsonl_files(part1_files, key_fn=lambda r: str(r["candidate_id"]))
        if part1_files
        else ([], 0, 0)
    )
    part2_rows, part2_dups, part2_bad = (
        _load_jsonl_files(part2_files, key_fn=lambda r: int(r["idx"]))
        if part2_files
        else ([], 0, 0)
    )
    part3_rows, part3_dups, part3_bad = (
        _load_jsonl_files(part3_files, key_fn=lambda r: str(r["run_id"]))
        if part3_files
        else ([], 0, 0)
    )

    lines: list[str] = []
    if is_smoke:
        lines.append("【注意】当前目录为 smoke 冒烟输出，仅用于流程核对，不作正式判定。")
        lines.append("")

    # ---- 节 0：预注册文件与 I4-0 前提 ----
    lines.append("== 0. 预注册文件与 I4-0 前提 ==")
    # 汇总只写仓库内相对路径，不写本机绝对路径（runs 汇总有路径守卫）。
    try:
        prereg_label = Path(prereg_path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        prereg_label = Path(prereg_path).name
    if prereg_path.is_file():
        prereg_sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
        lines.append(f"预注册文件：{prereg_label} | sha256={prereg_sha}")
    else:
        lines.append(f"预注册文件：{prereg_label}（文件不存在）")

    v_i4_0 = check_i4_0(ref)
    if ref is None:
        lines.append("fresh_reference.json：缺数据")
    else:
        lines.append(
            f"新提示集：seed={ref.get('seed')}，abc_seed={ref.get('abc_seed')}，"
            f"N={ref.get('N')}，与主集逐字相同剔除={ref.get('n_rejected')} 条"
        )
        lines.append(
            f"新保护文本：start_chunk={ref.get('protect_start_chunk')}，"
            f"n_chunks={ref.get('protect_n_chunks')}，chunk_len={ref.get('protect_chunk_len')}"
        )
        lines.append(
            f"参考量：LD̄(∅)={_fmt(ref.get('ld_empty_mean'))}（IO>S={_fmt(ref.get('io_beats_s_rate'))}），"
            f"LD̄(G)={_fmt(ref.get('ld_g_mean'))}，Δ(G)={_fmt(ref.get('delta_g_mean'))}，"
            f"Δ*={_fmt(ref.get('delta_star'))}，Δ(G)/LD̄(∅)={_fmt(ref.get('c0_ratio'))}"
        )
        lines.append(
            f"逐提示与保护集门槛：r*={_fmt(ref.get('r_star'))}，"
            f"corr(δ(G), δ(G))={_fmt(ref.get('g_corr'))}，"
            f"干净 CE={_fmt(ref.get('ce_clean'))}，ΔCE(G)={_fmt(ref.get('dce_g'))}，"
            f"2·ΔCE(G)={_fmt(ref.get('dce_threshold'))}"
        )
        loo_list = ref.get("loo_subsets") or []
        if loo_list:
            finite_loo = [item for item in loo_list if _is_finite(item.get("corr"))]
            if finite_loo:
                min_loo = min(finite_loo, key=lambda x: float(x["corr"]))
                max_loo = max(finite_loo, key=lambda x: float(x["corr"]))
                lines.append(
                    f"G 去一子集相关（{len(loo_list)} 个）：最小 {_fmt(min_loo['corr'])}"
                    f"（去 {min_loo['dropped_head']}），最大 {_fmt(max_loo['corr'])}"
                    f"（去 {max_loo['dropped_head']}）"
                )
    lines.append(f"I4-0 {v_i4_0.status} | {v_i4_0.reason}")
    lines.append("")

    # ---- 节 1：第一部分 冻结候选复评 ----
    lines.append("== 1. 第一部分：冻结候选复评 ==")
    if not part1_rows:
        lines.append("未运行（缺少 part1.jsonl）")
    else:
        lines.append(
            f"来源：{part1_src} | 候选数={len(part1_rows)} | 重复={part1_dups} | 无效={part1_bad}"
        )
        lines.append("候选 | 类别 | 头数 | Δ | corr | ΔCE | ΔCE/ΔCE(G) | E | F | Pr | O | S2C")
        for row in part1_rows:
            lines.append(
                f"{row.get('label', row.get('candidate_id'))} | {row.get('category', '-')} | "
                f"{row.get('n_heads', len(row.get('heads') or []))} | {_fmt(row.get('delta'))} | "
                f"{_fmt(row.get('corr'))} | {_fmt(row.get('delta_ce'))} | "
                f"{_fmt(row.get('delta_ce_over_g'))} | {_fmt_bool(row.get('pass_e'))} | "
                f"{_fmt_bool(row.get('pass_f'))} | {_fmt_bool(row.get('pass_pr'))} | "
                f"{_fmt_bool(row.get('pass_o'))} | {_fmt_bool(row.get('pass_s2c'))}"
            )

        gs_p1 = [r for r in part1_rows if r.get("method") == "group_split"]
        if gs_p1:
            n_gs_fail = sum(1 for r in gs_p1 if not r.get("pass_s2c"))
            n_gs_fail_e = sum(1 for r in gs_p1 if not r.get("pass_s2c") and not r.get("pass_e"))
            n_gs_fail_f = sum(1 for r in gs_p1 if not r.get("pass_s2c") and not r.get("pass_f"))
            n_gs_fail_pr = sum(1 for r in gs_p1 if not r.get("pass_s2c") and r.get("pass_pr") is False)
            lines.append(
                f"group_split 复评汇总（{len(gs_p1)} 个）：S2C 失败 {n_gs_fail}/{len(gs_p1)}，"
                f"失败中 (E)不过={n_gs_fail_e}、(F)不过={n_gs_fail_f}、(Pr)不过={n_gs_fail_pr}"
            )

        ov_row = next((r for r in part1_rows if r.get("method") == "weight_score"), None)
        if ov_row is not None:
            lines.append(
                f"描述（OV copying）：Δ={_fmt(ov_row.get('delta'))}，"
                f"corr={_fmt(ov_row.get('corr'))}，ΔCE={_fmt(ov_row.get('delta_ce'))}，"
                f"(E)={_fmt_bool(ov_row.get('pass_e'))}，(F)={_fmt_bool(ov_row.get('pass_f'))}，"
                f"(Pr)={_fmt_bool(ov_row.get('pass_pr'))}，S2C={_fmt_bool(ov_row.get('pass_s2c'))}"
            )
        qcomp_row = next((r for r in part1_rows if r.get("candidate_id") == "qcomp_w1"), None)
        if qcomp_row is not None:
            lines.append(
                f"描述（Q-composition W1）：Δ={_fmt(qcomp_row.get('delta'))}，"
                f"corr={_fmt(qcomp_row.get('corr'))}，ΔCE={_fmt(qcomp_row.get('delta_ce'))}，"
                f"(E)={_fmt_bool(qcomp_row.get('pass_e'))}，(F)={_fmt_bool(qcomp_row.get('pass_f'))}，"
                f"(Pr)={_fmt_bool(qcomp_row.get('pass_pr'))}，S2C={_fmt_bool(qcomp_row.get('pass_s2c'))}"
            )
    lines.append("")

    # ---- 节 2：第二部分 随机同大小头集基线 ----
    lines.append("== 2. 第二部分：随机同大小头集基线 ==")
    p2_total: int | None = None
    p2_pass_o: int | None = None
    p2_pass_s2c: int | None = None
    p2_missing_pr = 0
    if not part2_rows:
        lines.append("未运行（缺少 part2.jsonl）")
    else:
        p2_total = len(part2_rows)
        p2_pass_o = sum(1 for r in part2_rows if bool(r.get("pass_o")))
        p2_pass_ef = sum(1 for r in part2_rows if bool(r.get("pass_e")) and bool(r.get("pass_f")))
        p2_missing_pr = sum(
            1
            for r in part2_rows
            if bool(r.get("pass_e")) and bool(r.get("pass_f")) and r.get("pass_pr") is None
        )
        p2_pass_s2c = sum(1 for r in part2_rows if bool(r.get("pass_s2c")))

        o_rate = p2_pass_o / p2_total
        o_lo, o_hi = wilson_ci(p2_pass_o, p2_total)
        o_inv = (1.0 / o_rate) if p2_pass_o > 0 else None

        s2c_rate = p2_pass_s2c / p2_total
        s2c_lo, s2c_hi = wilson_ci(p2_pass_s2c, p2_total)
        s2c_inv = (1.0 / s2c_rate) if p2_pass_s2c > 0 else None

        ratio_str = (
            _fmt_pct(p2_pass_s2c / p2_pass_o) if p2_pass_o > 0 else "无定义（O 通过数为 0）"
        )
        lines.append(
            f"来源：{part2_src} | 已读 {p2_total}/{PART2_EXPECTED_TOTAL} 个 | "
            f"重复={part2_dups} | 无效={part2_bad} | (E)&(F)缺保护集={p2_missing_pr}"
        )
        lines.append(
            f"原标准 O 通过率：{p2_pass_o}/{p2_total} = {_fmt_pct(o_rate)} | "
            f"Wilson 95% CI [{_fmt_pct(o_lo)}, {_fmt_pct(o_hi)}] | "
            f"1/通过率 = {_fmt(o_inv, 2) if o_inv is not None else f'> {p2_total}（无穷）'}"
        )
        lines.append(
            f"(E)&(F) 同时通过：{p2_pass_ef}/{p2_total} = {_fmt_pct(p2_pass_ef / p2_total)}"
        )
        lines.append(
            f"两区标准 S2C 通过率：{p2_pass_s2c}/{p2_total} = {_fmt_pct(s2c_rate)} | "
            f"Wilson 95% CI [{_fmt_pct(s2c_lo)}, {_fmt_pct(s2c_hi)}] | "
            f"1/通过率 = {_fmt(s2c_inv, 2) if s2c_inv is not None else f'> {p2_total}（无穷）'}"
        )
        lines.append(f"S2C / O 通过率之比：{ratio_str}")

        sample_dces = [
            float(r["delta_ce"])
            for r in part2_rows
            if r.get("in_protect_sample") is True and _is_finite(r.get("delta_ce"))
        ]
        if sample_dces:
            arr = np.asarray(sample_dces, dtype=np.float64)
            q_vals = np.quantile(arr, [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0])
            dce_thr = None if ref is None else ref.get("dce_threshold")
            pr_pass_txt = ""
            if _is_finite(dce_thr):
                n_ok = int(np.sum(arr <= float(dce_thr)))
                pr_pass_txt = f" | 满足 (Pr) ≤ {_fmt(dce_thr)}：{n_ok}/{len(arr)}（{_fmt_pct(n_ok / len(arr))}）"
            lines.append(
                f"随机 ΔCE 分布（保护集抽样 n={len(arr)}，预期 {PART2_EXPECTED_PROTECT_SAMPLE}）："
                f"min={_fmt(q_vals[0])}，p10={_fmt(q_vals[1])}，p25={_fmt(q_vals[2])}，"
                f"p50={_fmt(q_vals[3])}，p75={_fmt(q_vals[4])}，p90={_fmt(q_vals[5])}，"
                f"p95={_fmt(q_vals[6])}，max={_fmt(q_vals[7])}，均值={_fmt(float(arr.mean()))}"
                + pr_pass_txt
            )
        else:
            lines.append("随机 ΔCE 分布：无保护集抽样数据")
    lines.append("")

    # ---- 节 3：第三部分 从搜索起用 S2C ----
    lines.append("== 3. 第三部分：从搜索起用 S2C ==")
    if not part3_rows:
        lines.append("未运行（缺少 part3.jsonl）")
    else:
        lines.append(
            f"来源：{part3_src} | 运行数={len(part3_rows)} | 重复={part3_dups} | 无效={part3_bad}"
        )
        grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
        for row in part3_rows:
            grouped[(str(row["method"]), int(row["s"]))].append(row)

        lines.append(
            "方法 | s | 运行 | S2C成功 | 成功总计费中位(最小-最大) | 提示集中位 | 保护集中位 | O首次达标中位(最小-最大)"
        )
        ordered_groups = list(PART3_GROUP_ORDER) + sorted(
            g for g in grouped if g not in PART3_GROUP_ORDER
        )
        for key in ordered_groups:
            rows = grouped.get(key)
            if not rows:
                continue
            m_name, s_val = key
            succ = [r for r in rows if bool(r.get("success"))]
            succ_tot = [int(r["total_billed"]) for r in succ]
            succ_pr = [int(r["n_prompt_queries"]) for r in succ]
            succ_pt = [int(r["n_protect_queries"]) for r in succ]
            o_hits = [int(r["first_o_query"]) for r in rows if r.get("first_o_query") is not None]

            tot_txt = (
                f"{_fmt_q(median(succ_tot))}({min(succ_tot)}-{max(succ_tot)})"
                if succ_tot
                else "-"
            )
            o_txt = (
                f"{_fmt_q(median(o_hits))}({min(o_hits)}-{max(o_hits)})"
                if o_hits
                else "-"
            )
            lines.append(
                f"{m_name} | {s_val} | {len(rows)} | {len(succ)} | {tot_txt} | "
                f"{_fmt_q(median(succ_pr)) if succ_pr else '-'} | "
                f"{_fmt_q(median(succ_pt)) if succ_pt else '-'} | {o_txt}"
            )

        for label, m_key in (
            ("OV copying (W0–W3)", "weight_score_ov"),
            ("Q-composition (W0–W3)", "weight_score_qcomp"),
        ):
            w_row = next((r for r in part3_rows if r.get("method") == m_key), None)
            if w_row is not None:
                lines.append(
                    f"描述（{label}）：最终={'成功' if w_row.get('success') else '失败'}"
                    f"（stage={w_row.get('stage')}，总计费={w_row.get('total_billed')}，"
                    f"提示集={w_row.get('n_prompt_queries')}，保护集={w_row.get('n_protect_queries')}，"
                    f"O首次达标={w_row.get('first_o_query')}）｜{_format_weight_stages(w_row)}"
                )

        lines.append("")
        lines.append("逐运行明细：")
        lines.append("run_id | 方法 | s | seed | 成功 | 总计费 | 提示集 | 保护集 | O首次达标 | stage | 最终Δ | 最终头集")
        for row in sorted(
            part3_rows,
            key=lambda r: (
                PART3_GROUP_ORDER.index((str(r["method"]), int(r["s"])))
                if (str(r["method"]), int(r["s"])) in PART3_GROUP_ORDER
                else len(PART3_GROUP_ORDER),
                -1 if r.get("seed") is None else int(r["seed"]),
                str(r.get("run_id")),
            ),
        ):
            fset = ", ".join(row.get("final_set") or [])
            lines.append(
                f"{row.get('run_id')} | {row.get('method')} | {row.get('s')} | {row.get('seed')} | "
                f"{'是' if row.get('success') else '否'} | {row.get('total_billed')} | "
                f"{row.get('n_prompt_queries')} | {row.get('n_protect_queries')} | "
                f"{row.get('first_o_query') if row.get('first_o_query') is not None else '-'} | "
                f"{row.get('stage') or '-'} | {_fmt(row.get('final_delta'))} | [{fset}]"
            )
    lines.append("")

    # ---- 节 4：预注册判定 ----
    lines.append("== 4. 预注册判定 ==")
    lines.append(f"I4-0 {v_i4_0.status} | {v_i4_0.reason}")
    if v_i4_0.status == "不满足":
        lines.append("按预注册第四节，I4-0 不满足时只报描述，不打印 I4-1 到 I4-4 的判定。")
    elif v_i4_0.status == "未定":
        for code in ("I4-1", "I4-2", "I4-3", "I4-4"):
            lines.append(f"{code} 未定 | 缺少 I4-0 前提数据，暂不判定。")
    elif is_smoke:
        for code in ("I4-1", "I4-2", "I4-3", "I4-4"):
            lines.append(f"{code} 未定 | 当前为 smoke 冒烟数据，不出正式判定。")
    else:
        p2_indices_ok = (
            {int(r["idx"]) for r in part2_rows} == set(range(PART2_EXPECTED_TOTAL))
            if p2_total == PART2_EXPECTED_TOTAL
            else True
        )
        p2_clean = part2_dups == 0 and part2_bad == 0 and (not part2_rows or p2_indices_ok)
        p1_clean = part1_dups == 0 and part1_bad == 0
        p3_clean = part3_dups == 0 and part3_bad == 0

        v_i4_1 = (
            check_i4_1(p2_pass_o, p2_total)
            if p2_clean
            else Step4Verdict(
                "未定",
                f"part2 完整性未过（重复 {part2_dups}、无效 {part2_bad}、索引完整={p2_indices_ok}）。",
            )
        )
        v_i4_2 = (
            check_i4_2(p2_pass_o, p2_pass_s2c, p2_total, n_missing_protect=p2_missing_pr)
            if p2_clean
            else Step4Verdict(
                "未定",
                f"part2 完整性未过（重复 {part2_dups}、无效 {part2_bad}、索引完整={p2_indices_ok}）。",
            )
        )
        v_i4_3 = (
            check_i4_3(part1_rows)
            if p1_clean
            else Step4Verdict("未定", f"part1 含重复 {part1_dups} 或无效行 {part1_bad}。")
        )
        v_i4_4 = (
            check_i4_4(part3_rows)
            if p3_clean
            else Step4Verdict("未定", f"part3 含重复 {part3_dups} 或无效行 {part3_bad}。")
        )
        for code, verdict in (
            ("I4-1", v_i4_1),
            ("I4-2", v_i4_2),
            ("I4-3", v_i4_3),
            ("I4-4", v_i4_4),
        ):
            lines.append(f"{code} {verdict.status} | {verdict.reason}")

    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dir",
        type=Path,
        default=DEFAULT_DIR,
        help="第 4 步实验输出目录（默认 runs/ioi_step4）",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="汇总文本输出路径（默认 runs/ioi_step4_summary.txt；自定义 --dir 时写入该目录的 summary.txt）",
    )
    parser.add_argument(
        "--prereg",
        type=Path,
        default=DEFAULT_PREREG,
        help="第 4 步预注册文件路径（默认 prereg/2026-12-02_ioi_step4.md）",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_dir: Path = args.dir
    if args.out is not None:
        out_path: Path = args.out
    elif run_dir.resolve() == DEFAULT_DIR.resolve():
        out_path = DEFAULT_OUT
    else:
        out_path = run_dir / "summary.txt"

    report = format_report(run_dir, prereg_path=args.prereg)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
