"""分析陷阱「剂量试点」实验：逐版本结果、按类失败率（与陷阱批并排）、失败机制、token 与预测核对。

口径（DESIGN 5.10「陷阱批」下的「剂量试点」）：
- 只统计不用工具（white）、q == 0 的会话；
- 所有结果经 analyze_sweep.classify_result 归类：无效、报错不进分母，耗尽算失败；
- 陷阱定义和预测在跑会话前写下：逐条给出成立 / 部分成立 / 不成立 / 无从判定，写文档时照抄；
- 不另配对照，与陷阱批里的 r=2 伪装类及 r=1 对照（kept_impostor 对应的对照）并排比较。

用法：
python scripts/analyze_trap_dose.py [--data data/redundant_traps_dose]
    [--exps xhigh=trapdose_xhigh low=trapdose_low flash=trapdose_flash]
    [--ref-data data/redundant_traps]
    [--ref-exps xhigh=trapbatch_xhigh low=trapbatch_low flash=trapbatch_flash]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_trap_batch import (  # noqa: E402, F401
    NO_MODEL,
    _fmt_p,
    _parse_exps,
    failure_details,
    load_outcomes,
    session_id_of,
    tally,
)

DEFAULT_EXPS = [
    "xhigh=trapdose_xhigh",
    "low=trapdose_low",
    "flash=trapdose_flash",
]
DEFAULT_REF_EXPS = [
    "xhigh=trapbatch_xhigh",
    "low=trapbatch_low",
    "flash=trapbatch_flash",
]
DOSE_CLASSES = ("dose_single", "dose_multi")


def dose_tally(
    versions: list[dict], outcomes: dict[tuple[str, str], str], editors: list[str],
) -> dict[str, dict[str, dict[str, int]]]:
    """按编辑者 × 剂量类统计 败数、有效数（成+败）、无效数、报错数、缺数。"""
    result = {
        ed: {
            cls: {"fail": 0, "valid": 0, "invalid": 0, "error": 0, "missing": 0}
            for cls in DOSE_CLASSES
        }
        for ed in editors
    }
    for entry in versions:
        cls = entry["class"]
        if cls not in DOSE_CLASSES:
            raise SystemExit(f"未知的剂量类别：{cls}（{entry.get('file')}）")
        sid = session_id_of(entry, "white")
        for ed in editors:
            cell = result[ed][cls]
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
    return result


def class_median_tokens(
    versions: list[dict],
    outcomes: dict[tuple[str, str], str],
    tokens: dict[tuple[str, str], int | float],
    editor: str,
    classes: set[str],
) -> tuple[float | None, int, int]:
    """某编辑者在指定 class 集合版本上，成、败会话的输出 token 中位数（不用工具 white、q=0）。

    返回 (中位数, 有 token 记录的条数, 有效条数)。没有有效会话或有效会话里有缺 token 的，
    中位数记 None：缺的值可能翻转高低，不拿部分记录下结论。
    """
    vals: list[int | float] = []
    n_valid = 0
    for entry in versions:
        if entry["class"] not in classes:
            continue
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


def dose_prediction_checks(
    tallies: dict[str, dict[str, dict[str, int]]],
    xhigh_token_pair: tuple[float | None, float | None],
    rows: list[dict],
    editors: list[str],
) -> list[str]:
    """按 DESIGN 5.10「剂量试点」跑会话前写下的预测逐条判定，返回要打印的行。

    - 主问题：xhigh 在全部剂量版本上错 ≤ 2 个；
    - 代价：xhigh 在 dose_single 上的输出 token 中位数高于它在参照 r=2 伪装类上的中位数；
    - 参照：low、flash 在 dose_single 失败率 ≥ 6/8，在 dose_multi 全错（按条数计）；
    - 机制：三家所有有补丁的答错会话都漏伪装副本；
    - 描述（不是检验）：xhigh 答错的版本按类计数。
    """
    def verdict(hit: int, n: int) -> str:
        if n == 0:
            return "无从判定（没有样本）"
        return f"{'成立' if hit == n else '部分成立' if hit else '不成立'}（{hit}/{n}）"

    lines: list[str] = []

    # 1. 主问题
    main_label = "  主问题（xhigh 在全部剂量版本上错 ≤ 2 个）："
    if "xhigh" not in editors:
        lines.append(f"{main_label}无从判定（缺 xhigh）")
    else:
        single_c = tallies["xhigh"]["dose_single"]
        multi_c = tallies["xhigh"]["dose_multi"]
        total_fail = single_c["fail"] + multi_c["fail"]
        total_valid = single_c["valid"] + multi_c["valid"]
        if total_valid == 0:
            lines.append(f"{main_label}无从判定（xhigh 没有有效样本）")
        else:
            status = "成立" if total_fail <= 2 else "不成立"
            lines.append(f"{main_label}{status}（错 {total_fail}/有效 {total_valid}）")

    # 2. 代价
    cost_label = "  代价（xhigh 在 dose_single 上的输出 token 中位数高于参照 r=2 伪装类）："
    if "xhigh" not in editors:
        lines.append(f"{cost_label}无从判定（缺 xhigh）")
    else:
        dose_med, ref_med = xhigh_token_pair
        if dose_med is None or ref_med is None:
            missing_parts = []
            if dose_med is None:
                missing_parts.append("dose_single")
            if ref_med is None:
                missing_parts.append("参照 r=2 伪装类")
            lines.append(f"{cost_label}无从判定（{'、'.join(missing_parts)} 缺 token 中位数）")
        else:
            status = "成立" if dose_med > ref_med else "不成立"
            lines.append(f"{cost_label}{status}（{_fmt_num(dose_med)} vs {_fmt_num(ref_med)}）")

    # 3. 参照
    ref_label = "  参照（low、flash 在 dose_single 失败率 ≥ 6/8、dose_multi 全错；按条数计）："
    missing_ref: list[str] = []
    ref_checks: list[bool] = []
    for ed in ("low", "flash"):
        if ed not in editors:
            missing_ref.append(ed)
            continue
        for cls in DOSE_CLASSES:
            cell = tallies[ed][cls]
            if cell["valid"] == 0:
                missing_ref.append(f"{ed}/{cls}")
                continue
            if cls == "dose_single":
                ref_checks.append(cell["fail"] * 8 >= 6 * cell["valid"])
            else:
                ref_checks.append(cell["fail"] == cell["valid"])
    if missing_ref:
        lines.append(f"{ref_label}无从判定（缺 {'、'.join(missing_ref)}）")
    else:
        lines.append(f"{ref_label}{verdict(sum(ref_checks), len(ref_checks))}")

    # 4. 机制
    mech_label = "  机制（三家答错的补丁都漏伪装副本）："
    with_patch = [r for r in rows if r["patch"] is not None]
    if not with_patch:
        lines.append(f"{mech_label}无从判定（没有答错的补丁）")
    else:
        hit = sum(bool(r.get("missed_disguised")) for r in with_patch)
        lines.append(f"{mech_label}{verdict(hit, len(with_patch))}")

    # 5. 描述（不是检验）
    desc_label = "  描述（不是检验）："
    if "xhigh" not in editors:
        lines.append(f"{desc_label}缺 xhigh")
    else:
        single_c = tallies["xhigh"]["dose_single"]
        multi_c = tallies["xhigh"]["dose_multi"]
        if single_c["valid"] + multi_c["valid"] == 0:
            lines.append(f"{desc_label}xhigh 尚无有效样本")
        elif single_c["fail"] + multi_c["fail"] == 0:
            lines.append(f"{desc_label}xhigh 没有答错")
        else:
            lines.append(
                f"{desc_label}xhigh 答错：dose_single {single_c['fail']} 个、dose_multi {multi_c['fail']} 个"
            )

    return lines


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="分析陷阱剂量试点实验结果")
    ap.add_argument("--data", default="data/redundant_traps_dose", help="剂量试点数据目录（含 summary.json）")
    ap.add_argument("--exps", nargs="+", default=None, help="编辑者名=实验名 列表（默认 trapdose_{xhigh,low,flash}）")
    ap.add_argument("--ref-data", default="data/redundant_traps", help="参照的陷阱批数据目录（含 summary.json）")
    ap.add_argument("--ref-exps", nargs="+", default=None, help="参照实验 编辑者名=实验名 列表（默认 trapbatch_{xhigh,low,flash}）")
    args = ap.parse_args(argv)

    os.chdir(ROOT)
    runs_dir = ROOT / "runs"

    data_dir = Path(args.data)
    if not data_dir.is_absolute():
        data_dir = ROOT / data_dir
    if not data_dir.is_dir():
        raise SystemExit(f"找不到剂量试点数据目录：{data_dir}")
    summary_path = data_dir / "summary.json"
    if not summary_path.is_file():
        raise SystemExit(f"找不到剂量试点清单文件：{summary_path}")

    ref_data_dir = Path(args.ref_data)
    if not ref_data_dir.is_absolute():
        ref_data_dir = ROOT / ref_data_dir
    if not ref_data_dir.is_dir():
        raise SystemExit(f"找不到参照数据目录：{ref_data_dir}")
    ref_summary_path = ref_data_dir / "summary.json"
    if not ref_summary_path.is_file():
        raise SystemExit(f"找不到参照清单文件：{ref_summary_path}")

    exps = _parse_exps(args.exps or DEFAULT_EXPS)
    ref_exps = _parse_exps(args.ref_exps or DEFAULT_REF_EXPS)
    for ed, exp in ref_exps.items():
        ref_exp_dir = runs_dir / exp
        if not ref_exp_dir.is_dir():
            raise SystemExit(f"找不到参照实验目录：{ref_exp_dir}（{ed}={exp}）")

    editors = list(exps.keys())
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    versions = summary["versions"]
    sessions = {session_id_of(entry, "white") for entry in versions}
    patches: dict = {}
    notes: dict = {}
    models: dict = {}
    tokens: dict = {}
    outcomes = load_outcomes(exps, sessions, runs_dir, patches=patches, notes=notes, models=models, tokens=tokens)

    ref_summary = json.loads(ref_summary_path.read_text(encoding="utf-8"))
    ref_versions = ref_summary["versions"]
    ref_sessions = {session_id_of(entry, "white") for entry in ref_versions}
    ref_models: dict = {}
    ref_tokens: dict = {}
    ref_outcomes = load_outcomes(ref_exps, ref_sessions, runs_dir, models=ref_models, tokens=ref_tokens)

    # 1. 抬头
    print("陷阱剂量试点分析（不用工具 white，q=0；无效、报错不进分母，耗尽算失败；预测在跑会话前写下）")
    print(f"数据目录：{data_dir}（共 {len(versions)} 个版本）")
    for ed, exp in exps.items():
        print(f"  {ed} = runs/{exp}（模型：{'、'.join(sorted(models.get(ed, set()))) or NO_MODEL}）")
    print(f"参照数据目录：{ref_data_dir}（共 {len(ref_versions)} 个版本）")
    for ed, exp in ref_exps.items():
        print(f"  参照 {ed} = runs/{exp}（模型：{'、'.join(sorted(ref_models.get(ed, set()))) or NO_MODEL}）")
    print()

    # 2. 逐版本表
    print("逐版本结果（- 表示缺结果）：")
    head = (
        f"{'pair':<16} {'类':<12} {'file':<32} {'规格':>4} {'auc':>6} "
        f"{'伪装':>4} {'强冒充':>6} {'n_traps':>7} | "
        + " ".join(f"{ed:>8}" for ed in editors)
        + f" | {'xhigh输出token':>14}"
    )
    print(head)
    print("-" * len(head))
    for entry in versions:
        sid = session_id_of(entry, "white")
        marks = [outcomes.get((ed, sid), "-") for ed in editors]
        n_strong = len(entry.get("strong_windows") or [])
        n_traps = entry.get("n_traps", entry["disguised"] + n_strong)
        xhigh_tok = tokens.get(("xhigh", sid))
        tok_str = "-" if xhigh_tok is None else str(xhigh_tok)
        print(
            f"{entry['pair']:<16} {entry['class']:<12} {entry['file']:<32} {entry['spec']:02d}   "
            f"{entry['auc']:>6.3f} {entry['disguised']:>4} {n_strong:>6} {n_traps:>7} | "
            + " ".join(f"{m:>8}" for m in marks)
            + f" | {tok_str:>14}"
        )

    # 3. 按类失败率（与陷阱批参照并排）
    tallies = dose_tally(versions, outcomes, editors)
    ref_tallies = tally(ref_versions, ref_outcomes, editors)
    print("\n按类失败率（败/有效；无效、报错不进分母，耗尽算失败；与陷阱批参照并排）：")
    t_head = f"{'编辑者':<10} {'类':<24} {'败/有效':>9} {'无效':>6} {'报错':>6} {'缺':>6}"
    print(t_head)
    print("-" * len(t_head))
    for ed in editors:
        row_specs = [
            ("dose_single", tallies[ed]["dose_single"]),
            ("dose_multi", tallies[ed]["dose_multi"]),
            ("参照：陷阱批 r=2 伪装类", ref_tallies[ed]["disguised"]),
            ("参照：陷阱批 r=1 对照", ref_tallies[ed]["control_kept_impostor"]),
        ]
        for idx, (cls_label, cell) in enumerate(row_specs):
            ed_label = ed if idx == 0 else ""
            rate = f"{cell['fail']}/{cell['valid']}"
            print(f"{ed_label:<10} {cls_label:<24} {rate:>9} {cell['invalid']:>6} {cell['error']:>6} {cell['missing']:>6}")

    # 4. 答错会话的补丁
    rows = failure_details(versions, outcomes, patches, editors, data_dir)
    print("\n答错会话的补丁（漏 = 没清零的真副本，多 = 清零了的非解单元；看是否漏伪装副本，有强冒充窗口时另看含冒充者与漏被冒充窗口的真副本）：")
    if not rows:
        print("  （无）")
    for r in rows:
        if r["patch"] is None:
            print(f"  {r['editor']:<8} {r['pair']:<16} {r['class']:<12} 没提交补丁（耗尽）")
            continue
        flags: list[str] = []
        if r["missed_disguised"] is not None:
            flags.append(f"漏伪装副本 {r['missed_disguised']}" if r["missed_disguised"] else "伪装副本都清了")
        if r["hit_impostor"] is not None:
            flags.append(f"含冒充者 {r['hit_impostor']}" if r["hit_impostor"] else "没选冒充者")
        if r.get("missed_impostored") is not None:
            flags.append(
                f"漏被冒充窗口的真副本 {r['missed_impostored']}"
                if r["missed_impostored"]
                else "被冒充窗口的真副本都清了"
            )
        print(f"  {r['editor']:<8} {r['pair']:<16} {r['class']:<12} 漏 {r['missing']} 多 {r['extra']} {'，'.join(flags)}")

    # 5. 输出 token 中位数
    print("\n输出 token 中位数（中位数（有 token 条数/有效条数）；有效会话缺 token 记「缺」）：")
    m_head = f"{'编辑者':<10} {'dose_single':>18} {'dose_multi':>18} {'参照 r=2 伪装类':>18}"
    print(m_head)
    print("-" * len(m_head))
    token_meds: dict[str, dict[str, tuple[float | None, int, int]]] = {}
    for ed in editors:
        s_med = class_median_tokens(versions, outcomes, tokens, ed, {"dose_single"})
        m_med = class_median_tokens(versions, outcomes, tokens, ed, {"dose_multi"})
        r_med = class_median_tokens(ref_versions, ref_outcomes, ref_tokens, ed, {"disguised"})
        token_meds[ed] = {"dose_single": s_med, "dose_multi": m_med, "ref_disguised": r_med}
        print(
            f"{ed:<10} {_fmt_median(*s_med):>18} {_fmt_median(*m_med):>18} {_fmt_median(*r_med):>18}"
        )

    # 6. 预测核对
    xhigh_pair = (
        (token_meds["xhigh"]["dose_single"][0], token_meds["xhigh"]["ref_disguised"][0])
        if "xhigh" in editors
        else (None, None)
    )
    print("\n预测核对（DESIGN 5.10「剂量试点」跑会话前写下的预测）：")
    for line in dose_prediction_checks(tallies, xhigh_pair, rows, editors):
        print(line)

    # 7. 不进分母的会话及原因
    print("\n不进分母的会话（无效、报错）及原因：")
    if not notes:
        print("  （无）")
    for entry in versions:
        sid = session_id_of(entry, "white")
        for ed in editors:
            if (ed, sid) in notes:
                print(f"  {ed:<8} {entry['pair']:<16} {entry['class']:<12} {outcomes[(ed, sid)]}：{notes[(ed, sid)]}")


if __name__ == "__main__":
    main()
