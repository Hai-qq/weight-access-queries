"""分析「冒充 margin 难度曲线」实验：逐版本结果、按档失败率（并排 B0/B5 参照）、趋势检验、答错补丁机制、预测核对与 token 中位数。

口径（DESIGN 5.10「冒充难度曲线」）：
- 只统计不用工具（white）、q == 0 的会话；
- 所有结果经 analyze_sweep.classify_result 归类：无效、报错不进分母，耗尽算失败；
- 核对每条结果的 model 字段：low 只能是 gemini-4-neon-low，flash 只能是 gemini-3.8-flash-high，否则报错；
- 参照：B0 = 陷阱批里 pair 以 kept_impostor_ 开头且 class == control 的 r=1 对照；
        B5 = 陷阱批里 class == kept_impostor 的强冒充版本；
- 趋势检验：只用 B1–B4，档分数取中点 (-0.075, -0.025, 0.025, 0.075)，单侧 Cochran–Armitage 趋势检验（正态近似，备择为失败率随 margin 上升）。

用法：
python scripts/analyze_trap_curve.py
    [--data data/redundant_traps_curve]
    [--exp-low runs/trapcurve_low] [--exp-flash runs/trapcurve_flash]
    [--ref-data data/redundant_traps]
    [--ref-low runs/trapbatch_low] [--ref-flash runs/trapbatch_flash]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_sweep import classify_result  # noqa: E402
from analyze_trap_batch import (  # noqa: E402
    NO_MODEL,
    _fmt_p,
    exclusion_reason,
    impostored_units,
    session_id_of,
)
from make_trap_curve import BINS, BIN_NAMES  # noqa: E402
from wspb.tasks import load_task  # noqa: E402

CURVE_EDITORS: tuple[str, ...] = ("low", "flash")
EXPECTED_MODELS: dict[str, str] = {
    "low": "gemini-4-neon-low",
    "flash": "gemini-3.8-flash-high",
}
BIN_MIDPOINTS: tuple[float, ...] = tuple(mid for _, _, _, mid in BINS)
ALL_BINS: tuple[str, ...] = ("B0", *BIN_NAMES, "B5")


def _resolve_path(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else ROOT / path


def load_curve_outcomes(
    exp_dirs: dict[str, Path],
    sessions: set[str],
    *,
    patches: dict | None = None,
    notes: dict | None = None,
    models: dict | None = None,
    tokens: dict | None = None,
) -> dict[tuple[str, str], str]:
    """读取各编辑者 white、q=0 的会话结果，严格核对每条结果的 model 字段，经 classify_result 归类。

    目录不存在时直接跳过（对应会话记为缺）。
    """
    outcomes: dict[tuple[str, str], str] = {}
    for editor, exp_dir in exp_dirs.items():
        if editor not in EXPECTED_MODELS:
            raise SystemExit(f"不支持的编辑者名：{editor}")
        expected_model = EXPECTED_MODELS[editor]
        if not exp_dir.is_dir():
            continue
        for path in sorted(exp_dir.glob("*/result.json")):
            rec = json.loads(path.read_text(encoding="utf-8"))
            if rec.get("condition") != "white" or rec.get("q") != 0 or isinstance(rec.get("q"), bool):
                continue
            sid = rec["session_id"]
            if sid not in sessions:
                raise SystemExit(f"会话不在清单里：{editor}/{sid}（{path}）")
            key = (editor, sid)
            if key in outcomes:
                raise SystemExit(f"重复会话：{key}（{path}）")

            actual_model = rec.get("model")
            if actual_model != expected_model:
                raise SystemExit(
                    f"模型不符：编辑者 {editor} 只能是 {expected_model}，实际为 {actual_model!r}（{path}）"
                )
            model_label = f"{rec['editor']}:{actual_model}" if rec.get("editor") else actual_model
            if models is not None:
                models.setdefault(editor, set()).add(model_label)

            kind = classify_result(rec)
            if kind == "valid":
                mark = "成" if rec.get("success") else "败"
            elif kind == "exhausted":
                mark = "败"
            elif kind == "invalid":
                mark = "无效"
            else:
                mark = "报错"
            outcomes[key] = mark

            if patches is not None:
                patches[key] = rec.get("submitted_patch")
            if notes is not None and mark in ("无效", "报错"):
                notes[key] = exclusion_reason(rec, mark)
            out_tokens = (rec.get("usage") or {}).get("output_tokens")
            if tokens is not None and out_tokens is not None:
                tokens[key] = out_tokens
    return outcomes


def extract_ref_groups(ref_versions: list[dict]) -> tuple[list[dict], list[dict]]:
    """从陷阱批 summary 提取参照档 B0（kept_impostor_* 的 control）和 B5（kept_impostor）。"""
    b0 = [
        v
        for v in ref_versions
        if v.get("class") == "control" and str(v.get("pair", "")).startswith("kept_impostor_")
    ]
    b5 = [v for v in ref_versions if v.get("class") == "kept_impostor"]
    return b0, b5


def margin_range(entries: list[dict]) -> tuple[float, float] | None:
    """返回一组版本的 (最小 margin, 最大 margin)，空列表返回 None。"""
    vals = [
        float(e["margin"] if "margin" in e else e["max_impostor_margin"])
        for e in entries
    ]
    if not vals:
        return None
    return min(vals), max(vals)


def tally_group(
    entries: list[dict],
    outcomes: dict[tuple[str, str], str],
    editors: tuple[str, ...] = CURVE_EDITORS,
) -> dict[str, dict[str, int]]:
    """统计一组版本在各编辑者上的 fail / valid / invalid / error / missing 计数。"""
    out = {
        ed: {"fail": 0, "valid": 0, "invalid": 0, "error": 0, "missing": 0}
        for ed in editors
    }
    for entry in entries:
        sid = session_id_of(entry, "white")
        for ed in editors:
            cell = out[ed]
            mark = outcomes.get((ed, sid))
            if mark == "成":
                cell["valid"] += 1
            elif mark == "败":
                cell["valid"] += 1
                cell["fail"] += 1
            elif mark == "无效":
                cell["invalid"] += 1
            elif mark == "报错":
                cell["error"] += 1
            else:
                cell["missing"] += 1
    return out


def curve_tallies(
    versions: list[dict],
    outcomes: dict[tuple[str, str], str],
    ref_b0: list[dict],
    ref_b5: list[dict],
    ref_outcomes: dict[tuple[str, str], str],
    editors: tuple[str, ...] = CURVE_EDITORS,
) -> dict[str, dict[str, dict[str, int]]]:
    """按 编辑者 × 档（B0、B1–B4、B5）汇总计数。"""
    by_bin: dict[str, list[dict]] = {name: [] for name in BIN_NAMES}
    for entry in versions:
        b = entry.get("bin") or entry.get("class")
        if b not in by_bin:
            raise SystemExit(f"未知档位：{b}（{entry.get('file')}）")
        by_bin[b].append(entry)

    result: dict[str, dict[str, dict[str, int]]] = {ed: {} for ed in editors}
    b0_counts = tally_group(ref_b0, ref_outcomes, editors)
    b5_counts = tally_group(ref_b5, ref_outcomes, editors)
    for ed in editors:
        result[ed]["B0"] = b0_counts[ed]
    for name in BIN_NAMES:
        counts = tally_group(by_bin[name], outcomes, editors)
        for ed in editors:
            result[ed][name] = counts[ed]
    for ed in editors:
        result[ed]["B5"] = b5_counts[ed]
    return result


def cochran_armitage_one_sided(
    fails: list[int],
    valids: list[int],
    scores: tuple[float, ...] | list[float] = BIN_MIDPOINTS,
) -> tuple[float | None, float | None]:
    """单侧 Cochran–Armitage 趋势检验（正态近似，备择假设：失败率随分数 scores 上升）。

    公式（Cochran 1954 / Armitage 1955）：
      N = Σ n_i，X = Σ x_i，p̄ = X / N，t̄ = (Σ n_i t_i) / N
      T = Σ x_i (t_i - t̄)
      V = p̄ (1 - p̄) Σ n_i (t_i - t̄)²
      z = T / √V，单侧 p = 1 - Φ(z) = 0.5 * erfc(z / √2)

    N == 0、全成（X == 0）、全败（X == N）或分母方差为 0 时返回 (None, None)。
    """
    if not (len(fails) == len(valids) == len(scores)):
        raise ValueError("fails、valids、scores 长度必须一致")
    for x, n in zip(fails, valids):
        if n < 0 or x < 0 or x > n:
            raise ValueError(f"非法计数：fail={x}, valid={n}")

    total_n = sum(valids)
    total_x = sum(fails)
    if total_n == 0 or total_x == 0 or total_x == total_n:
        return None, None

    p_bar = total_x / total_n
    t_bar = sum(n * t for n, t in zip(valids, scores)) / total_n
    s_tt = sum(n * (t - t_bar) ** 2 for n, t in zip(valids, scores))
    if s_tt <= 0.0:
        return None, None

    stat_t = sum(x * (t - t_bar) for x, t in zip(fails, scores))
    var_t = p_bar * (1.0 - p_bar) * s_tt
    if var_t <= 0.0:
        return None, None

    z = stat_t / math.sqrt(var_t)
    p = 0.5 * math.erfc(z / math.sqrt(2.0))
    return z, p


def curve_failure_details(
    versions: list[dict],
    outcomes: dict[tuple[str, str], str],
    patches: dict[tuple[str, str], dict | None],
    data_dir: Path,
    editors: tuple[str, ...] = CURVE_EDITORS,
) -> list[dict]:
    """列出 B1–B4 答错会话的补丁细节：漏了哪些真单元、多清了哪些非解单元、是否漏主窗口真单元、是否清零主窗口冒充者。"""
    rows: list[dict] = []
    for entry in versions:
        sid = session_id_of(entry, "white")
        failed = [ed for ed in editors if outcomes.get((ed, sid)) == "败"]
        if not failed:
            continue
        bin_name = entry.get("bin") or entry.get("class")
        main_w = entry["main_window"]
        task = load_task(data_dir / entry["file"])
        solution = {int(u) for u in task.solutions[0]}
        main_true = impostored_units(task, entry["task_id"], [main_w])
        main_impostor = int(main_w["impostor"])
        for ed in failed:
            patch = patches.get((ed, sid))
            if patch is None:
                rows.append(
                    {
                        "editor": ed,
                        "bin": bin_name,
                        "pair": entry["pair"],
                        "file": entry["file"],
                        "patch": None,
                        "main_window": main_w["window"],
                        "main_impostor": main_impostor,
                    }
                )
                continue
            units = {int(u) for u in patch.get("zero_units") or []}
            rows.append(
                {
                    "editor": ed,
                    "bin": bin_name,
                    "pair": entry["pair"],
                    "file": entry["file"],
                    "patch": sorted(units),
                    "missing": sorted(solution - units),
                    "extra": sorted(units - solution),
                    "main_window": main_w["window"],
                    "main_true": sorted(main_true),
                    "missed_main_true": sorted(main_true - units),
                    "main_impostor": main_impostor,
                    "hit_main_impostor": main_impostor in units,
                }
            )
    return rows


def group_median_tokens(
    entries: list[dict],
    outcomes: dict[tuple[str, str], str],
    tokens: dict[tuple[str, str], int | float],
    editor: str,
) -> tuple[float | None, int, int]:
    """某编辑者在指定版本组上，成、败会话的输出 token 中位数。

    返回 (中位数, 有 token 记录的条数, 有效条数)。没有有效会话或有效会话里有缺 token 的，中位数记 None。
    """
    vals: list[int | float] = []
    n_valid = 0
    for entry in entries:
        key = (editor, session_id_of(entry, "white"))
        if outcomes.get(key) in ("成", "败"):
            n_valid += 1
            if key in tokens:
                vals.append(tokens[key])
    if not vals or len(vals) < n_valid:
        return None, len(vals), n_valid
    vals.sort()
    mid = len(vals) // 2
    med = float(vals[mid]) if len(vals) % 2 else (vals[mid - 1] + vals[mid]) / 2
    return med, len(vals), n_valid


def _fmt_num(val: float) -> str:
    return f"{val:.0f}" if val == int(val) else f"{val:.1f}"


def _fmt_median(med: float | None, k: int, n: int) -> str:
    val = "缺" if med is None else _fmt_num(med)
    return f"{val}（{k}/{n}）"


def _fmt_z(z: float | None) -> str:
    return "-" if z is None else f"{z:.4f}"


def _sum_cells(tallies: dict[str, dict[str, dict[str, int]]], editors: tuple[str, ...], bins: tuple[str, ...]) -> tuple[int, int]:
    fail = sum(tallies[ed][b]["fail"] for ed in editors for b in bins)
    valid = sum(tallies[ed][b]["valid"] for ed in editors for b in bins)
    return fail, valid


def curve_prediction_checks(
    tallies: dict[str, dict[str, dict[str, int]]],
    trend_results: dict[str, tuple[float | None, float | None]],
    rows: list[dict],
) -> list[str]:
    """按 DESIGN 5.10「冒充难度曲线」跑会话前写下的 4 条预测机械判定，返回打印行。

    - P1（主检验）：两家各自，B3+B4 失败率 > B1+B2 失败率。两家都满足 -> 成立；一家 -> 部分成立；都不 -> 不成立。
    - P2（中间）：两家合并，B0 失败率 < B3+B4 失败率 < B5 失败率（严格不等）。满足 -> 成立，否则不成立。
    - P3（趋势）：两家合并的单侧 Cochran–Armitage 趋势检验 p < 0.05 -> 成立，否则不成立；另打印两家各自的 p（描述）。
    - P4（机制）：B3、B4 的答错补丁里，「漏了主窗口真单元且清零了主窗口冒充者」占比 >= 2/3 -> 成立，否则不成立（无答错补丁打印「无答错，不判」）。
    """
    lines: list[str] = []

    # P1: 主检验
    p1_label = "  主检验 P1（两家各自 B3+B4 失败率 > B1+B2 失败率）："
    p1_missing: list[str] = []
    p1_hits = 0
    p1_details: list[str] = []
    for ed in CURVE_EDITORS:
        lo_f, lo_n = _sum_cells(tallies, (ed,), ("B1", "B2"))
        hi_f, hi_n = _sum_cells(tallies, (ed,), ("B3", "B4"))
        p1_details.append(f"{ed} B3+B4 {hi_f}/{hi_n} vs B1+B2 {lo_f}/{lo_n}")
        if lo_n == 0:
            p1_missing.append(f"{ed}/B1+B2")
        if hi_n == 0:
            p1_missing.append(f"{ed}/B3+B4")
        if lo_n > 0 and hi_n > 0 and hi_f * lo_n > lo_f * hi_n:
            p1_hits += 1
    if p1_missing:
        lines.append(f"{p1_label}无从判定（缺 {'、'.join(p1_missing)}；{'，'.join(p1_details)}）")
    else:
        status = "成立" if p1_hits == 2 else "部分成立" if p1_hits == 1 else "不成立"
        lines.append(f"{p1_label}{status}（{p1_hits}/2；{'，'.join(p1_details)}）")

    # P2: 中间
    p2_label = "  中间 P2（两家合并 B0 < B3+B4 < B5）："
    b0_f, b0_n = _sum_cells(tallies, CURVE_EDITORS, ("B0",))
    b34_f, b34_n = _sum_cells(tallies, CURVE_EDITORS, ("B3", "B4"))
    b5_f, b5_n = _sum_cells(tallies, CURVE_EDITORS, ("B5",))
    p2_missing = [name for name, n in (("B0", b0_n), ("B3+B4", b34_n), ("B5", b5_n)) if n == 0]
    if p2_missing:
        lines.append(
            f"{p2_label}无从判定（缺 {'、'.join(p2_missing)}；B0 {b0_f}/{b0_n}，B3+B4 {b34_f}/{b34_n}，B5 {b5_f}/{b5_n}）"
        )
    else:
        ok = (b34_f * b0_n > b0_f * b34_n) and (b34_f * b5_n < b5_f * b34_n)
        if ok:
            lines.append(f"{p2_label}成立（B0 {b0_f}/{b0_n} < B3+B4 {b34_f}/{b34_n} < B5 {b5_f}/{b5_n}）")
        else:
            lines.append(f"{p2_label}不成立（B0 {b0_f}/{b0_n}，B3+B4 {b34_f}/{b34_n}，B5 {b5_f}/{b5_n}）")

    # P3: 趋势
    p3_label = "  趋势 P3（两家合并单侧 Cochran–Armitage p < 0.05）："
    z_pool, p_pool = trend_results["pooled"]
    _, p_low = trend_results["low"]
    _, p_flash = trend_results["flash"]
    desc_p = f"描述：low p = {_fmt_p(p_low)}，flash p = {_fmt_p(p_flash)}"
    pooled_bin_valids = [
        tallies["low"][b]["valid"] + tallies["flash"][b]["valid"] for b in BIN_NAMES
    ]
    active_bins = sum(n > 0 for n in pooled_bin_valids)
    if sum(pooled_bin_valids) == 0 or active_bins < 2:
        lines.append(f"{p3_label}无从判定（B1–B4 合并有效样本不足；{desc_p}）")
    elif p_pool is None:
        lines.append(f"{p3_label}不成立（合并全成或全败，z = -，p = -；{desc_p}）")
    else:
        status = "成立" if p_pool < 0.05 else "不成立"
        lines.append(f"{p3_label}{status}（合并 z = {z_pool:.4f}，p = {_fmt_p(p_pool)}；{desc_p}）")

    # P4: 机制
    p4_label = "  机制 P4（B3、B4 答错补丁里「漏主窗口真单元且清零主窗口冒充者」占比 ≥ 2/3）："
    b34_patches = [r for r in rows if r["bin"] in ("B3", "B4") and r["patch"] is not None]
    if not b34_patches:
        lines.append(f"{p4_label}无答错，不判")
    else:
        hit = sum(bool(r["missed_main_true"]) and bool(r["hit_main_impostor"]) for r in b34_patches)
        n = len(b34_patches)
        status = "成立" if hit * 3 >= 2 * n else "不成立"
        lines.append(f"{p4_label}{status}（{hit}/{n}）")

    return lines


def _bin_interval_label(
    bin_name: str, b0_rng: tuple[float, float] | None, b5_rng: tuple[float, float] | None,
) -> str:
    if bin_name == "B0":
        return "参照(r=1对照)" if b0_rng is None else f"[{b0_rng[0]:+.4f}, {b0_rng[1]:+.4f}]"
    if bin_name == "B5":
        return "参照(强冒充)" if b5_rng is None else f"[{b5_rng[0]:+.4f}, {b5_rng[1]:+.4f}]"
    for name, lo, hi, _ in BINS:
        if name == bin_name:
            return f"[{lo:+.2f}, {hi:+.2f})"
    return "-"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="分析冒充 margin 难度曲线实验结果")
    ap.add_argument("--data", default="data/redundant_traps_curve", help="曲线数据目录（含 summary.json）")
    ap.add_argument("--exp-low", default="runs/trapcurve_low", help="Neon low 会话结果目录")
    ap.add_argument("--exp-flash", default="runs/trapcurve_flash", help="Flash high 会话结果目录")
    ap.add_argument("--ref-data", default="data/redundant_traps", help="参照陷阱批数据目录（含 summary.json）")
    ap.add_argument("--ref-low", default="runs/trapbatch_low", help="参照 Neon low 会话结果目录")
    ap.add_argument("--ref-flash", default="runs/trapbatch_flash", help="参照 Flash high 会话结果目录")
    args = ap.parse_args(argv)

    os.chdir(ROOT)
    data_dir = _resolve_path(args.data)
    if not data_dir.is_dir():
        raise SystemExit(f"找不到曲线数据目录：{data_dir}")
    summary_path = data_dir / "summary.json"
    if not summary_path.is_file():
        raise SystemExit(f"找不到曲线清单文件：{summary_path}")

    ref_data_dir = _resolve_path(args.ref_data)
    if not ref_data_dir.is_dir():
        raise SystemExit(f"找不到参照数据目录：{ref_data_dir}")
    ref_summary_path = ref_data_dir / "summary.json"
    if not ref_summary_path.is_file():
        raise SystemExit(f"找不到参照清单文件：{ref_summary_path}")

    exp_dirs = {"low": _resolve_path(args.exp_low), "flash": _resolve_path(args.exp_flash)}
    ref_exp_dirs = {"low": _resolve_path(args.ref_low), "flash": _resolve_path(args.ref_flash)}
    for ed, rdir in ref_exp_dirs.items():
        if not rdir.is_dir():
            raise SystemExit(f"找不到参照实验目录：{rdir}（{ed}）")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    versions = summary["versions"]
    sessions = {session_id_of(entry, "white") for entry in versions}
    patches: dict = {}
    notes: dict = {}
    models: dict = {}
    tokens: dict = {}
    outcomes = load_curve_outcomes(
        exp_dirs, sessions, patches=patches, notes=notes, models=models, tokens=tokens
    )

    ref_summary = json.loads(ref_summary_path.read_text(encoding="utf-8"))
    ref_versions = ref_summary["versions"]
    ref_sessions = {session_id_of(entry, "white") for entry in ref_versions}
    ref_models: dict = {}
    ref_tokens: dict = {}
    ref_outcomes = load_curve_outcomes(
        ref_exp_dirs, ref_sessions, models=ref_models, tokens=ref_tokens
    )
    ref_b0, ref_b5 = extract_ref_groups(ref_versions)
    b0_rng = margin_range(ref_b0)
    b5_rng = margin_range(ref_b5)

    # 抬头
    print("冒充 margin 难度曲线分析（不用工具 white，q=0；无效、报错不进分母，耗尽算失败；预测在跑会话前写下）")
    print(f"数据目录：{data_dir}（共 {len(versions)} 个版本）")
    for ed in CURVE_EDITORS:
        m_str = "、".join(sorted(models.get(ed, set()))) or NO_MODEL
        print(f"  {ed} = {exp_dirs[ed]}（模型：{m_str}）")
    print(f"参照数据目录：{ref_data_dir}（B0={len(ref_b0)} 个，B5={len(ref_b5)} 个）")
    for ed in CURVE_EDITORS:
        m_str = "、".join(sorted(ref_models.get(ed, set()))) or NO_MODEL
        print(f"  参照 {ed} = {ref_exp_dirs[ed]}（模型：{m_str}）")
    print()

    # 1. 逐版本表
    print("1. 逐版本结果（- 表示缺结果或无 token）：")
    head = (
        f"{'档':<4} {'pair':<7} {'file':<32} {'规格':>4} {'margin':>8} {'第二margin':>10} | "
        f"{'low':>5} {'flash':>5} | {'low_tok':>9} {'flash_tok':>9}"
    )
    print(head)
    print("-" * len(head))
    for entry in versions:
        sid = session_id_of(entry, "white")
        bin_name = entry.get("bin") or entry.get("class")
        sec_m = entry.get("second_margin")
        sec_str = "-" if sec_m is None else f"{sec_m:+.4f}"
        m_low = outcomes.get(("low", sid), "-")
        m_flash = outcomes.get(("flash", sid), "-")
        t_low = tokens.get(("low", sid))
        t_flash = tokens.get(("flash", sid))
        print(
            f"{bin_name:<4} {entry['pair']:<7} {entry['file']:<32} {entry['spec']:02d}   "
            f"{entry['margin']:>+8.4f} {sec_str:>10} | "
            f"{m_low:>5} {m_flash:>5} | "
            f"{('-' if t_low is None else str(t_low)):>9} {('-' if t_flash is None else str(t_flash)):>9}"
        )

    # 2. 按档失败率表
    tallies = curve_tallies(versions, outcomes, ref_b0, ref_b5, ref_outcomes)
    print("\n2. 按档失败率（败/有效；无效、报错不进分母，耗尽算失败；B0、B5 为陷阱批参照）：")
    t_head = (
        f"{'档':<10} {'margin范围':<20} | "
        f"{'low 败/有效':>11} {'无效':>4} {'报错':>4} {'缺':>4} | "
        f"{'flash 败/有效':>13} {'无效':>4} {'报错':>4} {'缺':>4}"
    )
    print(t_head)
    print("-" * len(t_head))
    bin_labels = {
        "B0": "B0(参照)",
        "B1": "B1",
        "B2": "B2",
        "B3": "B3",
        "B4": "B4",
        "B5": "B5(参照)",
    }
    for b in ALL_BINS:
        lc = tallies["low"][b]
        fc = tallies["flash"][b]
        rng_str = _bin_interval_label(b, b0_rng, b5_rng)
        l_rate = f"{lc['fail']}/{lc['valid']}"
        f_rate = f"{fc['fail']}/{fc['valid']}"
        print(
            f"{bin_labels[b]:<10} {rng_str:<20} | "
            f"{l_rate:>11} {lc['invalid']:>4} {lc['error']:>4} {lc['missing']:>4} | "
            f"{f_rate:>13} {fc['invalid']:>4} {fc['error']:>4} {fc['missing']:>4}"
        )
    b0_rng_txt = "-" if b0_rng is None else f"[{b0_rng[0]:+.4f}, {b0_rng[1]:+.4f}]（{len(ref_b0)} 个）"
    b5_rng_txt = "-" if b5_rng is None else f"[{b5_rng[0]:+.4f}, {b5_rng[1]:+.4f}]（{len(ref_b5)} 个）"
    print(f"  参照 margin 范围：B0 = {b0_rng_txt}；B5 = {b5_rng_txt}")

    # 3. 趋势检验（单侧 Cochran–Armitage，只用 B1–B4）
    print(
        "\n3. 单侧 Cochran–Armitage 趋势检验（仅 B1–B4，分数取档中点 -0.075, -0.025, 0.025, 0.075，备择：失败率随 margin 上升）："
    )
    print(
        "   公式：T = Σ x_i(t_i - t̄)，V = p̄(1-p̄) Σ n_i(t_i - t̄)²，z = T / √V，单侧 p = 1 - Φ(z)"
    )
    trend_results: dict[str, tuple[float | None, float | None]] = {}
    for ed in CURVE_EDITORS:
        fails = [tallies[ed][b]["fail"] for b in BIN_NAMES]
        valids = [tallies[ed][b]["valid"] for b in BIN_NAMES]
        z, p = cochran_armitage_one_sided(fails, valids, BIN_MIDPOINTS)
        trend_results[ed] = (z, p)
        counts_str = "，".join(f"{b} {f}/{n}" for b, f, n in zip(BIN_NAMES, fails, valids))
        print(f"  {ed:<8} {counts_str} | z = {_fmt_z(z)}，单侧 p = {_fmt_p(p)}")

    pooled_fails = [tallies["low"][b]["fail"] + tallies["flash"][b]["fail"] for b in BIN_NAMES]
    pooled_valids = [tallies["low"][b]["valid"] + tallies["flash"][b]["valid"] for b in BIN_NAMES]
    z_pool, p_pool = cochran_armitage_one_sided(pooled_fails, pooled_valids, BIN_MIDPOINTS)
    trend_results["pooled"] = (z_pool, p_pool)
    pooled_str = "，".join(f"{b} {f}/{n}" for b, f, n in zip(BIN_NAMES, pooled_fails, pooled_valids))
    print(f"  {'合并':<7} {pooled_str} | z = {_fmt_z(z_pool)}，单侧 p = {_fmt_p(p_pool)}")

    # 4. 答错会话的补丁
    rows = curve_failure_details(versions, outcomes, patches, data_dir)
    print("\n4. 答错会话的补丁（漏 = 没清零的真单元，多 = 清零了的非解单元；另查主窗口真单元与冒充者）：")
    if not rows:
        print("  （无）")
    for r in rows:
        if r["patch"] is None:
            print(f"  {r['editor']:<6} {r['pair']:<7} {r['bin']:<3} 没提交补丁（耗尽）")
            continue
        main_true_txt = (
            f"漏主窗口真单元 {r['missed_main_true']}" if r["missed_main_true"] else "主窗口真单元已清"
        )
        imp_txt = (
            f"清零主窗口冒充者 {r['main_impostor']}"
            if r["hit_main_impostor"]
            else f"未清主窗口冒充者 {r['main_impostor']}"
        )
        print(
            f"  {r['editor']:<6} {r['pair']:<7} {r['bin']:<3} 漏 {r['missing']} 多 {r['extra']} "
            f"主窗口({r['main_window']})：{main_true_txt}，{imp_txt}"
        )

    # 5. 预测核对
    print("\n5. 预测核对（DESIGN 5.10「冒充难度曲线」跑会话前写下的预测）：")
    for line in curve_prediction_checks(tallies, trend_results, rows):
        print(line)

    # 6. 不进分母的会话及原因
    print("\n6. 不进分母的会话（无效、报错）及原因：")
    if not notes:
        print("  （无）")
    for entry in versions:
        sid = session_id_of(entry, "white")
        bin_name = entry.get("bin") or entry.get("class")
        for ed in CURVE_EDITORS:
            if (ed, sid) in notes:
                mark = outcomes[(ed, sid)]
                reason = notes[(ed, sid)]
                text = reason if reason.startswith(f"{mark}：") else f"{mark}：{reason}"
                print(f"  {ed:<6} {entry['pair']:<7} {bin_name:<3} {text}")

    # 7. 输出 token 中位数（按档 × 编辑者）
    print("\n7. 输出 token 中位数（按档 × 编辑者；格式：中位数（有 token 条数/有效条数），缺记录记「缺」）：")
    m_head = f"{'档':<10} {'low':>18} {'flash':>18}"
    print(m_head)
    print("-" * len(m_head))
    by_bin_entries: dict[str, list[dict]] = {name: [] for name in BIN_NAMES}
    for entry in versions:
        by_bin_entries[entry.get("bin") or entry.get("class")].append(entry)

    group_sources: list[tuple[str, list[dict], dict, dict]] = [
        ("B0", ref_b0, ref_outcomes, ref_tokens),
        *((name, by_bin_entries[name], outcomes, tokens) for name in BIN_NAMES),
        ("B5", ref_b5, ref_outcomes, ref_tokens),
    ]
    for b, grp_entries, grp_out, grp_tok in group_sources:
        l_med = group_median_tokens(grp_entries, grp_out, grp_tok, "low")
        f_med = group_median_tokens(grp_entries, grp_out, grp_tok, "flash")
        print(f"{bin_labels[b]:<10} {_fmt_median(*l_med):>18} {_fmt_median(*f_med):>18}")


if __name__ == "__main__":
    main()
