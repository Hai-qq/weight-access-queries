"""L2.5 对照：在同一任务、同一版本上比较白盒 q=0 与其他条件和试改预算。

用法：
    uv run python scripts/analyze_l25_q.py                      # 默认 sweep_neon（q=0）对 l25_q2（q=2）
    uv run python scripts/analyze_l25_q.py --exps sweep_neon l25_q2 --prefix sweep_S4_L25_d0_
    uv run python scripts/analyze_l25_q.py --exps sweep_neon l25_q2 l25_tools --conditions white white_tools

口径与 analyze_sweep.py 相同（都用它的 classify_result）：无效和报错的会话
不进分母、也不参与配对，单独列出；推理预算耗尽或超时且没交补丁的算失败。
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_sweep import classify_result, median_output_tokens  # noqa: E402

Key = tuple[str, int, int, str, str]  # (task_id, version_idx, q, condition, feedback)
BASELINE = ("white", 0, "bin")


def feedback_of(result: dict) -> str:
    """读取试改反馈模式，缺少该字段的旧结果一律按 bin 处理。"""
    fb = result.get("feedback")
    if fb is None:
        return "bin"
    if fb not in ("bin", "acc"):
        raise ValueError(f"未知 feedback 取值 {fb!r}（会话 {result.get('session_id')}）")
    return fb


def _feedback_sort_rank(feedback: str) -> int:
    """排序辅助：同条件下 bin 排在 acc 前面。"""
    return 0 if feedback == "bin" else 1


def format_q_label(q: int, feedback: str) -> str:
    """汇总与明细表中的 q 列标签：q>0 且 acc 标成 q=2(acc)，bin 保持原数字。"""
    return f"q={q}(acc)" if q > 0 and feedback == "acc" else str(q)


def format_combo_label(condition: str, q: int, feedback: str) -> str:
    """配对表中的组合标签：bin 保持原样，q>0 且 acc 加 (acc)。"""
    base = f"{condition} q={q}"
    return f"{base}(acc)" if q > 0 and feedback == "acc" else base


def mcnemar_exact_p(only_a: int, only_b: int) -> float:
    """McNemar 精确双侧检验 p 值（对称二项分布 Bin(only_a + only_b, 0.5)）。"""
    m = only_a + only_b
    if m == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(m, i) for i in range(k + 1))
    return min(1.0, math.ldexp(2.0 * tail, -m))


def load_results(
    exps: list[str], prefix: str, runs_root: Path, conditions: list[str] | None = None,
) -> tuple[dict[Key, dict], list[str]]:
    """读多个实验的指定条件，返回（可计入的结果，被排除的无效/报错会话 id）。

    同一实验里同一 (task_id, version, q, condition, feedback) 出现两次时报错，避免静默覆盖；
    不同实验里重复时取后给的实验。
    """
    results: dict[Key, dict] = {}
    excluded: list[str] = []
    selected_conditions = {"white"} if conditions is None else set(conditions)
    for exp in exps:
        seen: set[Key] = set()
        for f in sorted((runs_root / exp).glob("*/result.json")):
            r = json.loads(f.read_text(encoding="utf-8"))
            if not r["task_id"].startswith(prefix) or r["condition"] not in selected_conditions:
                continue
            key = (r["task_id"], r["version_idx"], r["q"], r["condition"], feedback_of(r))
            if key in seen:
                raise ValueError(f"实验 {exp} 里 {key} 有多条结果，先确定用哪一条")
            seen.add(key)
            if classify_result(r) in ("invalid", "error"):
                excluded.append(f"{exp}/{r['session_id']}")
                results.pop(key, None)  # 后给的实验里这一条不可用时，也不回退到前一个实验
                continue
            results[key] = r
    return results, excluded


def outcome(result: dict) -> str:
    """可计入会话的结局：成功 / 耗尽 / 答错。"""
    if classify_result(result) == "exhausted":
        return "耗尽"
    return "成功" if result.get("success") else "答错"


def trial_marks(result: dict) -> str:
    """试改记录的简写：S/F 加目标区正确率（编辑者只看到 S/F）。"""
    return " ".join(
        f"{'S' if t['success'] else 'F'}({t['target_acc']:.2f})" for t in result.get("trials") or []
    ) or "-"


def tool_call_count(result: dict) -> int:
    """读取调用次数，旧结果按工具步骤计数。"""
    count = (result.get("tool_audit") or {}).get("n_tool_calls")
    if count is not None:
        return count
    return sum(call.get("step_type") != "error_message" for call in result.get("tool_calls") or [])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--exps", nargs="+", default=["sweep_neon", "l25_q2"])
    parser.add_argument("--prefix", default="sweep_S4_L25_d0_")
    parser.add_argument("--conditions", nargs="+", default=["white"])
    args = parser.parse_args()

    summary = json.loads((ROOT / "data" / "sweep" / "summary.json").read_text(encoding="utf-8"))["tasks"]
    results, excluded = load_results(args.exps, args.prefix, ROOT / "runs", args.conditions)

    def coef(task_id: str) -> int:
        return abs(int(summary[task_id]["removed_term"][1]))

    combinations = sorted(
        {(condition, q, fb) for _, _, q, condition, fb in results},
        key=lambda item: (item[0], item[1], _feedback_sort_rank(item[2])),
    )
    combo_set = set(combinations)
    qs = sorted({q for _, q, _ in combinations})
    has_acc = any(q > 0 and fb == "acc" for _, q, fb in combinations)
    q_width = max(2, max((len(format_q_label(q, fb)) for _, q, fb in combinations), default=2))
    print(f"前缀 {args.prefix}，实验 {args.exps}，计入会话 {len(results)}，排除（无效/报错）{len(excluded)}，q 取值 {qs}")
    for sid in excluded:
        print(f"  排除：{sid}")
    print()

    # 一、按 (条件, q, feedback, |系数|) 汇总
    groups: dict[tuple[str, int, str, int], list[dict]] = defaultdict(list)
    for (task_id, _, q, condition, fb), r in results.items():
        groups[(condition, q, fb, coef(task_id))].append(r)
        groups[(condition, q, fb, 0)].append(r)  # 0 表示全部
    print("按条件、q 和被删项系数（|系数| 0 = 全部）")
    print(
        f"{'条件':<11} {'q':>{q_width}} {'|系数|':>5} {'n':>4} {'成功':>4} {'耗尽':>4} {'答错':>4} "
        f"{'用了试改':>8} {'试中次数':>8} {'输出tok中位':>12} {'轮数中位':>8} {'工具调用中位':>8}"
    )
    for (condition, q, fb, c), rs in sorted(
        groups.items(), key=lambda kv: (kv[0][0], kv[0][1], _feedback_sort_rank(kv[0][2]), kv[0][3])
    ):
        outs = [outcome(r) for r in rs]
        med = median_output_tokens(rs)
        used = sum(1 for r in rs if r.get("trials"))
        hits = sum(1 for r in rs for t in r.get("trials") or [] if t["success"])
        q_str = format_q_label(q, fb)
        print(
            f"{condition:<11} {q_str:>{q_width}} {c:>5} {len(rs):>4} {outs.count('成功'):>4} {outs.count('耗尽'):>4} {outs.count('答错'):>4} "
            f"{used:>8} {hits:>8} {(med if med is not None else float('nan')):>12.0f} "
            f"{st.median(r['n_turns'] for r in rs):>8.1f} {st.median(map(tool_call_count, rs)):>8g}"
        )

    # 二、同一 (任务, 版本) 在基准与其他 (条件, q, feedback) 组合之间配对
    baseline_condition, baseline_q, baseline_fb = BASELINE
    baseline_label = format_combo_label(baseline_condition, baseline_q, baseline_fb)
    for condition, q, fb in combinations:
        if (condition, q, fb) == BASELINE:
            continue
        comparison_label = format_combo_label(condition, q, fb)
        print(f"\n配对：{baseline_label} 对 {comparison_label}（同一任务同一版本，两边都可计入才算）")
        for label, keep in [("全部", lambda c: True), ("|系数|=1", lambda c: c == 1), ("|系数|≥2", lambda c: c >= 2)]:
            table: dict[tuple[bool, bool], int] = defaultdict(int)
            for (task_id, v, base_q, base_condition, base_fb), r0 in results.items():
                if (base_condition, base_q, base_fb) != BASELINE or not keep(coef(task_id)):
                    continue
                comparison = results.get((task_id, v, q, condition, fb))
                if comparison is None:
                    continue
                a = outcome(r0) == "成功"
                b = outcome(comparison) == "成功"
                table[(a, b)] += 1
            n = sum(table.values())
            print(
                f"  {label:<8} n={n:>3}  两边都成 {table[(True, True)]:>2}  只有 {comparison_label} 成 {table[(False, True)]:>2}  "
                f"只有 {baseline_label} 成 {table[(True, False)]:>2}  都失败 {table[(False, False)]:>2}"
            )

    # 二之二、同 q 下 bin 对 acc 配对（含 McNemar 精确双侧 p）
    for condition, q in sorted({(c, q_val) for c, q_val, _ in combinations}):
        if q <= 0:
            continue
        if (condition, q, "bin") not in combo_set or (condition, q, "acc") not in combo_set:
            continue
        print(
            f"\n配对（同 q 下 bin 对 acc）：{condition} q={q} bin 对 q={q}(acc)"
            "（同一任务同一版本，两边都可计入才算）"
        )
        for label, keep in [("全部", lambda c: True), ("|系数|=1", lambda c: c == 1), ("|系数|≥2", lambda c: c >= 2)]:
            table = defaultdict(int)
            for (task_id, v, r_q, r_cond, r_fb), r_bin in results.items():
                if (r_cond, r_q, r_fb) != (condition, q, "bin") or not keep(coef(task_id)):
                    continue
                r_acc = results.get((task_id, v, q, condition, "acc"))
                if r_acc is None:
                    continue
                a = outcome(r_bin) == "成功"
                b = outcome(r_acc) == "成功"
                table[(a, b)] += 1
            n = sum(table.values())
            only_acc = table[(False, True)]
            only_bin = table[(True, False)]
            p_str = f"{mcnemar_exact_p(only_acc, only_bin):.4g}" if n > 0 else "-"
            print(
                f"  {label:<8} n={n:>3}  两边都成 {table[(True, True)]:>2}  只 acc 成 {only_acc:>2}  "
                f"只 bin 成 {only_bin:>2}  都失败 {table[(False, False)]:>2}  McNemar p={p_str}"
            )

    # 三、q>0 逐会话明细
    if has_acc:
        print("\nq>0 逐会话（试改列是 S/F 加目标区正确率；bin 编辑者只看到 S/F，acc 看到目标区与保护区答对个数）")
    else:
        print("\nq>0 逐会话（试改列是 S/F 加目标区正确率；编辑者只看到 S/F）")
    print(f"{'任务':<14} {'v':>1} {'条件':<11} {'q':>{q_width}} {'|c|':>3} {'基准':>4} {'结局':>4} {'试改':<28} {'轮':>2} {'输出tok':>8} {'秒':>5}")
    for (task_id, v, q, condition, fb), r in sorted(
        results.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][3], _feedback_sort_rank(kv[0][4]))
    ):
        if q == 0:
            continue
        r0 = results.get((task_id, v, baseline_q, baseline_condition, baseline_fb))
        toks = (r.get("usage") or {}).get("output_tokens")
        q_str = format_q_label(q, fb)
        print(
            f"{task_id.removeprefix(args.prefix):<14} {v:>1} {condition:<11} {q_str:>{q_width}} {coef(task_id):>3} "
            f"{(outcome(r0) if r0 else '-'):>4} {outcome(r):>4} "
            f"{trial_marks(r):<28} {r['n_turns']:>2} {(toks if toks is not None else '-'):>8} {round(r['duration_s']):>5}"
        )


if __name__ == "__main__":
    main()
