"""把精确 DP 的 JSONL 结果汇总成中文数值表和定理 L 检验报告。"""

from __future__ import annotations

from fractions import Fraction

from wspb.exact_dp import genie_terms

from run_exact_dp import FEEDBACKS, INSTANCES, N_MAX, RESULTS, instance_name, load_records


def _number(value: float | None) -> str:
    return "—" if value is None else f"{value:.6g}"


def _case(row: dict) -> list[str]:
    sim = row["simulation"]
    simulated = "—" if sim is None else (
        f"{sim['mean']:.5f} [{sim['ci95'][0]:.5f}, {sim['ci95'][1]:.5f}]（{sim['n_runs']:,} 次）"
    )
    median = row["optimal_median_n"]
    if median is None:
        median = f">{len(row['p_star'])}"
    exact = row["v_star_exact"] or "—"
    state = f"{row['state_count']:,} 状态，{row['elapsed_seconds']:.2f}s"
    if row["effective_s"] != row["s"]:
        state += f"，与 s={row['effective_s']} 的 DP 查询空间相同"
    status = "完成" if row["status"] == "complete" else f"超时，停在 {row['phase']}"
    gaps = ""
    if row["v_star"] is not None:
        gaps += f"，V*−下界={row['v_star'] - row['l_expected']:.5f}"
        if row["u_expected"] is not None:
            gaps += f"，UB−V*={row['u_expected'] - row['v_star']:.5f}"
    counts = ", ".join(map(str, row["p_numerators"]))
    return [
        f"  s={row['s']:>2} {row['feedback']:>6}  V*={exact} ({_number(row['v_star'])})  "
        f"∑(1−BL)={row['l_expected']:.6g}  UB={_number(row['u_expected'])}  "
        f"模拟均值及 95% 区间={simulated}  中位查询数 {median} / L 至少 {row['l_median_n']}" + gaps,
        f"     P* 整数分子 [ {counts} ] / {row['denominator']:,}，{status}，{state}",
    ]


def _ratios(rows: list[dict]) -> tuple[tuple | None, tuple | None]:
    tightest = None
    active = None
    for row in rows:
        for n, count in enumerate(row["p_numerators"], 1):
            probability = Fraction(count, row["denominator"])
            terms = genie_terms(row["U"], row["r"], row["d"], row["s"], n - 1)
            bound = min(1, *terms)
            if bound == 0:
                continue
            candidate = probability / bound, row, n, probability, bound
            if tightest is None or candidate[0] > tightest[0]:
                tightest = candidate
            if bound < 1 and (active is None or candidate[0] > active[0]):
                active = candidate
    return tightest, active


def _ratio_text(candidate: tuple | None) -> str:
    if candidate is None:
        return "无精确点"
    ratio, row, n, probability, bound = candidate
    return (f"{float(ratio):.12g}（{ratio}），{row['instance']} s={row['s']} {row['feedback']} "
            f"n={n}，P*={probability}，BL={bound}")


def make_summary(records: dict[tuple[str, int, str], dict]) -> str:
    lines = ["隐藏分组查询的精确动态规划", ""]
    rows = []
    missing = []
    for instance in INSTANCES:
        U, r, d = instance
        name = instance_name(instance)
        lines.append(f"(U, r, d) = {instance}")
        for s in range(r * d, r * U + 1):
            for feedback in FEEDBACKS:
                key = name, s, feedback
                row = records.get(key)
                if row is None:
                    missing.append(key)
                    lines.append(f"  s={s:>2} {feedback:>6}  尚无记录")
                else:
                    rows.append(row)
                    lines.extend(_case(row))
        lines.append("")

    complete = sum(row["status"] == "complete" for row in rows)
    lines[1:1] = [f"已记录 {len(rows)}/{len(rows) + len(missing)} 行，精确求完 {complete} 行，"
                  f"其余 {len(rows) - complete} 行保留超时前的结果。"]
    simulations = [row for row in rows if row["simulation"] is not None]
    within = sum(row["simulation"]["mean_le_ub"] for row in simulations)
    intervals_within = sum(row["simulation"]["ci95_upper_le_ub"] for row in simulations)
    lines.append(f"定理 U。{within}/{len(simulations)} 个模拟均值 ≤ UB，"
                 f"{intervals_within}/{len(simulations)} 个 95% 区间的上端 ≤ UB。")
    for row in simulations:
        if not row["simulation"]["ci95_upper_le_ub"]:
            lines.append(f"  {row['instance']} s={row['s']}  区间={row['simulation']['ci95']}  UB={row['u_expected']}")
        if row["v_star_exact"] is not None and Fraction(row["v_star_exact"]) > Fraction(row["u_expected_exact"]):
            lines.append(f"  {row['instance']} s={row['s']}  V*={row['v_star_exact']} 超过 UB={row['u_expected_exact']}")

    lines.extend(["", "定理 L 的违反情况"])
    probability_violations = [(row, detail) for row in rows for detail in row["l_p_violations"]]
    expectation_violations = [row for row in rows if row["l_v_check"] == "violation"]
    lines.append(f"{len(probability_violations) + len(expectation_violations)} 处违反"
                 f"（概率 {len(probability_violations)} 处，期望 {len(expectation_violations)} 处）。")
    for row, detail in probability_violations:
        lines.append(f"  {row['instance']} s={row['s']} {row['feedback']} n={detail['n']} T={detail['T']} "
                     f"P*={detail['p_star']} BL={detail['bound']} 违反的 m 及 B_m={detail['violated_m']}")
    for row in expectation_violations:
        lines.append(f"  {row['instance']} s={row['s']} {row['feedback']} V*={row['v_star_exact']} "
                     f"期望下界={row['l_expected_exact']}")

    exact = sum(row["l_p_exact_checks"] for row in rows)
    saturated = sum(row["l_p_saturated_checks"] for row in rows)
    relaxed = sum(row.get("l_p_relaxation_checks", 0) for row in rows)
    unknown = sum(len(row["l_p_unchecked_n"]) for row in rows) + N_MAX * len(missing)
    lines.append(f"概率 n=1…{N_MAX} 共 {exact + saturated + relaxed + unknown:,} 格，"
                 f"用精确 P* 比较 {exact:,} 格（含达到 1 后），BL 已到 1 直接成立 {saturated:,} 格，"
                 f"独立放宽上界验证 {relaxed:,} 格，待验证 {unknown:,} 格。")
    for row in rows:
        if row["l_p_unchecked_n"]:
            lines.append(f"  待验证 {row['instance']} s={row['s']} {row['feedback']} n={row['l_p_unchecked_n']}")
    lower_check = {status: sum(row["l_v_check"] == status for row in rows)
                   for status in ("exact", "tail_prefix", "relaxed_tail", "unchecked", "violation")}
    lines.append(f"期望检验用精确 V* 比较 {lower_check['exact']} 行通过，"
                 f"用精确概率前缀验证 {lower_check['tail_prefix']} 行，"
                 f"用独立放宽上界验证 {lower_check['relaxed_tail']} 行，"
                 f"待验证 {lower_check['unchecked'] + len(missing)} 行。")
    tightest, active = _ratios(rows)
    lines.append(f"精确点最紧 P*/BL = {_ratio_text(tightest)}。")
    lines.append(f"BL<1 的精确点最紧 P*/BL = {_ratio_text(active)}。")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    path = RESULTS.with_name("summary.txt")
    path.write_text(make_summary(load_records(RESULTS)), encoding="utf-8")
    print(path)
