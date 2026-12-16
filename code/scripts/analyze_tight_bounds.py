"""构造冗余族 R0、R1（s = k）上的双侧界：新下界（genie 加发现轨迹计数）和采样加定位算法的期望上界，逐任务计算再取格子中位。

定理和证明见 论文/紧界证明.md。记号：U 组、每组 r 个副本，H' = rU，d 个被删窗口，k = rd，s = 查询大小上限（这里取 k）。
- 首信号界（论文 Prop. 1 的推论）：Pr[T 次查询内成功] <= (T+1) U C(s,r) / C(H',r)。
- 定理 L：对每个 m = 1..U，Pr[T 次查询内成功] <= C(m-1,d)/C(U,d) + (T+1)^m/m! * prod_{j<m} (U-j) C(s,r) / C(H'-jr, r)。
  BL(T) 取各 m 的最小值（并截到 1）。LB_tau = 满足 BL(T) >= tau 的最小 T，它是成功率达到 tau 所需查询数的下界，
  不是实际需要的查询数（实际可能更多）；
  LB_E = sum_{T>=0} max(0, 1 - BL(T)) 是成功前查询数（不含最后提交的补丁）的期望下界。
- 定理 U（raw 反馈，前提见下）：采样加定位算法成功前的期望查询数（不含最后提交）
  <= sum_{g=1}^{U} pi_g / p_g + r * ceil(log2 s) * d(U+1)/(d+1)，
  pi_g = 1 - C(U-g,d)/C(U,d)，p_g = 从 rg 个池单元均匀抽 q_g = min(s, rg) 个时至少整组包含一组的概率（容斥）。
定理 U 的前提（逐任务检查）：分组窗口（规则项在某个位置上的窗口，不含 count-of-ones 行）的效应向量 e_w 由公开规则算出，
要求 (i) 零和自由：任何非空窗口子集的 e_w 之和都不为零向量（整数 MILP 判不可行），这样「有没有整组覆盖」可以从输出差判断；
(ii) 各 e_w 两两不同且非零，这样定位出的组能认出标签。E 是否满行秩只作参考（S4 不满秩，但不影响定理 U）。
前提不成立的任务不输出上界（ub_* 记 None），也不进格子中位。

用法：.venv/bin/python scripts/analyze_tight_bounds.py [--out runs/tight_bounds]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_blackbox import load_summary_tasks  # noqa: E402
from analyze_lower_bound import METHODS, _baseline_file, _load_results, _stats, _task_metrics  # noqa: E402

FAMILIES = ("R0", "R1")
DATASETS = (("redundant", (2, 3)), ("redundant_r45", (4, 5)), ("redundant_r5new", (5,)))
TAUS = (0.5, 0.9)


def log_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return -math.inf
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def bound_first_signal(U: int, r: int, Hp: int, s: int, T: int) -> float:
    """论文 Prop. 1 的推论：(T+1) U C(s,r)/C(H',r)，截到 1。"""
    return min(1.0, math.exp(math.log(T + 1) + math.log(U) + log_comb(s, r) - log_comb(Hp, r)))


def bound_genie_m(U: int, r: int, d: int, Hp: int, s: int, T: int, m: int) -> float:
    """定理 L 在给定 m 下的值（不截断）。"""
    first = math.exp(log_comb(m - 1, d) - log_comb(U, d)) if m - 1 >= d else 0.0
    log_prod = sum(math.log(U - j) + log_comb(s, r) - log_comb(Hp - j * r, r) for j in range(m))
    log_count = m * math.log(T + 1) - math.lgamma(m + 1)
    return first + math.exp(min(log_count + log_prod, 700.0))


def bound_genie(U: int, r: int, d: int, Hp: int, s: int, T: int) -> tuple[float, int]:
    """定理 L：对 m = 1..U 取最小，返回 (截到 1 的值, 取到最小的 m)。"""
    best, arg = math.inf, 1
    for m in range(1, U + 1):
        value = bound_genie_m(U, r, d, Hp, s, T, m)
        if value < best:
            best, arg = value, m
    return min(1.0, best), arg


def lower_bound_tau(U: int, r: int, d: int, Hp: int, s: int, tau: float) -> int:
    """满足 BL(T) >= tau 的最小 T（BL 对 T 单调不减，二分）。"""
    def reaches(T: int) -> bool:
        return bound_genie(U, r, d, Hp, s, T)[0] >= tau

    lo, hi = 0, 1
    while not reaches(hi):
        hi *= 2
    while lo < hi:
        mid = (lo + hi) // 2
        if reaches(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def lower_bound_expected(U: int, r: int, d: int, Hp: int, s: int) -> float:
    """sum_{T>=0} max(0, 1 - BL(T))：成功前查询数（不含最后提交）的期望下界。"""
    total, T = 0.0, 0
    while True:
        value = bound_genie(U, r, d, Hp, s, T)[0]
        if value >= 1.0:
            return total
        total += 1.0 - value
        T += 1


def hit_probability(g: int, r: int, s: int) -> Fraction:
    """池里剩 g 组（rg 个单元）时，均匀抽 q = min(s, rg) 个单元至少整组包含一组的概率（容斥，精确分数）。"""
    n, q = r * g, min(s, r * g)
    total = Fraction(0)
    for j in range(1, g + 1):
        if r * j > q:
            break
        total += (-1) ** (j + 1) * math.comb(g, j) * Fraction(math.comb(n - r * j, q - r * j), math.comb(n, q))
    return total


def upper_bound_parts(U: int, r: int, d: int, s: int) -> tuple[float, float]:
    """定理 U 的两部分：采样部分 sum pi_g/p_g，定位部分 r ceil(log2 s) d(U+1)/(d+1)。"""
    sampling = Fraction(0)
    for g in range(1, U + 1):
        pi_g = 1 - Fraction(math.comb(U - g, d), math.comb(U, d))
        if pi_g:
            sampling += pi_g / hit_probability(g, r, s)
    localization = r * math.ceil(math.log2(s)) * Fraction(d * (U + 1), d + 1)
    return float(sampling), float(localization)


def zero_sum_free(rows) -> bool:
    """整数矩阵的行：不存在非空 0/1 组合使行之和为零向量时返回 True（整数 MILP 判不可行）。"""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp

    mat = np.asarray(rows, dtype=np.int64)
    n = mat.shape[0]
    res = milp(
        c=np.zeros(n), integrality=np.ones(n), bounds=Bounds(0, 1),
        constraints=[LinearConstraint(mat.T.astype(float), 0, 0), LinearConstraint(np.ones((1, n)), 1, n)],
    )
    if res.status not in (0, 2):
        raise RuntimeError(f"零和 MILP 未判定（status={res.status}）")
    return res.status == 2


def distinct_nonzero_rows(rows) -> bool:
    """各行两两不同且都不是零向量。"""
    import numpy as np

    mat = np.asarray(rows, dtype=np.int64)
    return len({row.tobytes() for row in mat}) == len(mat) and not bool(np.any(np.all(mat == 0, axis=1)))


def decodable(task_path: Path, entry: dict) -> dict:
    """定理 U 的前提：分组窗口效应零和自由、两两不同且非零；另报 E 的秩作参考。"""
    import numpy as np

    from run_blackbox import PatternTaskSpec, PatternTerm
    from wspb.families.redundant import window_effect_matrix
    from wspb.tasks import load_task

    spec = PatternTaskSpec(
        index=int(task_path.stem.rsplit("_", 1)[-1]),
        n_inputs=int(entry["n"]),
        terms=tuple(PatternTerm(kind, int(coeff)) for kind, coeff in entry["terms"]),
        remove_idx=int(entry["remove_idx"]),
    )
    effects, _, labels = window_effect_matrix(spec, load_task(task_path).inputs)
    grouped = [i for i, (_, pos) in enumerate(labels) if pos is not None]
    eg = np.rint(effects[grouped]).astype(np.int64)
    if not np.array_equal(eg, effects[grouped]):
        raise ValueError(f"{task_path.stem}: 窗口效应不是整数，零和检查需要改写")
    n = len(grouped)
    return {
        "zero_sum_free": zero_sum_free(eg),
        "distinct": distinct_nonzero_rows(eg),
        "E_rank": int(np.linalg.matrix_rank(effects)),
        "E_rows": int(effects.shape[0]),
        "grouped_rank": int(np.linalg.matrix_rank(eg.astype(float))),
        "n_grouped": n,
    }


def collect(root: Path) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    task_ids: dict[tuple[str, str, int, str], list[str]] = defaultdict(list)
    for directory, redundancies in DATASETS:
        summary = root / "data" / directory / "summary.json"
        if not summary.is_file():
            continue
        for task_id, entry in load_summary_tasks(summary).items():
            r = int(entry["r"])
            if entry["R"] not in FAMILIES or r not in redundancies:
                continue
            h, k, U, d, c1, Hp, b1, mf = _task_metrics(entry)
            s = k
            check = decodable(root / "data" / directory / f"{task_id}.pkl", entry)
            if check["n_grouped"] != U:
                raise ValueError(f"{task_id}: 分组窗口数 {check['n_grouped']} 与 U={U} 不符")
            theorem_u_ok = check["zero_sum_free"] and check["distinct"]
            samp, loc = upper_bound_parts(U, r, d, s) if theorem_u_ok else (None, None)
            row = {
                "dataset": directory, "task_id": task_id, "S": entry["S"], "R": entry["R"], "r": r,
                "H": h, "k": k, "U": U, "d": d, "c1": c1, "Hp": Hp, "s": s,
                "prop1_tau_half": b1,
                "lb_half": lower_bound_tau(U, r, d, Hp, s, 0.5),
                "lb_0.9": lower_bound_tau(U, r, d, Hp, s, 0.9),
                "m_at_half": bound_genie(U, r, d, Hp, s, lower_bound_tau(U, r, d, Hp, s, 0.5))[1],
                "lb_expected": lower_bound_expected(U, r, d, Hp, s),
                "mean_field": mf,
                "ub_sampling": samp, "ub_localization": loc,
                "ub_total": samp + loc if theorem_u_ok else None,
                "theorem_u_ok": theorem_u_ok, **check,
            }
            rows.append(row)
            task_ids[(entry["S"], entry["R"], r, directory)].append(task_id)
    return rows, task_ids


def measured(root: Path, task_ids: dict) -> dict:
    """现有 group testing、improved group testing 在版本 0、1 上的查询数中位（只读现有结果，不重跑）。"""
    out = {}
    shrink = _load_results(root / "runs/blackbox/redundant_shrink.jsonl", METHODS[1])
    for (scale, family, r, directory), ids in task_ids.items():
        if directory == "redundant_r5new":
            base = _load_results(root / "runs/blackbox/redundant_r5new.jsonl", METHODS[0])
        else:
            base = _load_results(root / "runs/blackbox" / _baseline_file((scale, r)), METHODS[0])
        out[(scale, family, r, directory)] = {
            "group_test": _stats(ids, base),
            "improved": _stats(ids, shrink),
        }
    return out


def _fmt_stats(stats) -> str:
    if not stats.runs:
        return "—"
    return f"{stats.successes}/{stats.runs} 中位 {stats.q50:g}"


def render(rows: list[dict], meas: dict) -> str:
    lines = [
        "构造冗余族 R0、R1、s = k 的双侧界（scripts/analyze_tight_bounds.py；逐任务计算后取格子中位，方括号是格内最小、最大）",
        "下界：LB(τ) = 定理 L 给出的、成功率达到 τ 所需查询数的下界（满足 BL(T) ≥ τ 的最小 T，实际所需可能更多）；LB_E = 成功前期望查询数的下界。",
        "上界：采样加定位算法的期望查询数（raw 反馈；前提是分组窗口效应零和自由、两两不同且非零，不成立的任务不算上界）。采样、定位、合计各自取中位，三者不一定相加。",
        "这些都不含最后提交补丁那一次；实测 group testing 的计数口径以 run_blackbox 为准，可能差 1。",
        "",
        "格子（数据集）| 任务 | U d H' s | Prop.1 τ=½ | LB τ=½ [范围] | LB τ=0.9 | LB_E | 上界：采样 / 定位 / 合计 [合计范围] | 平均场 | 实测 GT | 实测 improved GT | 定理 U 前提 | E 满行秩",
    ]
    cells: dict[tuple[str, str, int, str], list[dict]] = defaultdict(list)
    for row in rows:
        cells[(row["S"], row["R"], row["r"], row["dataset"])].append(row)

    def med(key, sub):
        return median(x[key] for x in sub)

    def upper(sub) -> str:
        ok = [x for x in sub if x["theorem_u_ok"]]
        if not ok:
            return "—（前提不成立）"
        return (
            f"{med('ub_sampling', ok):.0f} / {med('ub_localization', ok):.0f} / {med('ub_total', ok):.0f} "
            f"[{min(x['ub_total'] for x in ok):.0f}, {max(x['ub_total'] for x in ok):.0f}]"
            + (f"（{len(ok)}/{len(sub)} 个任务）" if len(ok) < len(sub) else "")
        )

    for key in sorted(cells, key=lambda k: (k[3] == "redundant_r5new", k[1], k[0], k[2])):
        sub = cells[key]
        scale, family, r, directory = key
        m = meas.get(key, {})
        lines.append(
            f"{scale} {family} r={r}（{directory}）| {len(sub)} | {med('U', sub):g} {med('d', sub):g} {med('Hp', sub):g} {med('s', sub):g} | "
            f"{med('prop1_tau_half', sub):.1f} | {med('lb_half', sub):g} [{min(x['lb_half'] for x in sub)}, {max(x['lb_half'] for x in sub)}] | "
            f"{med('lb_0.9', sub):g} | {med('lb_expected', sub):.1f} | "
            f"{upper(sub)} | {med('mean_field', sub):.0f} | "
            f"{_fmt_stats(m['group_test']) if m else '—'} | {_fmt_stats(m['improved']) if m else '—'} | "
            f"{sum(x['theorem_u_ok'] for x in sub)}/{len(sub)} | {sum(x['E_rank'] == x['E_rows'] for x in sub)}/{len(sub)}"
        )
    n_ok = sum(r["theorem_u_ok"] for r in rows)
    short = [r for r in rows if r["grouped_rank"] < r["n_grouped"]]
    rank_note = (
        f"分组行不满秩的 {len(short)} 个任务，秩 {min(r['grouped_rank'] for r in short)}–{max(r['grouped_rank'] for r in short)}，"
        f"小于 U = {min(r['n_grouped'] for r in short)}–{max(r['n_grouped'] for r in short)}"
        if short else "分组行全部满秩"
    )
    lines += [
        "",
        f"定理 U 的前提：{n_ok}/{len(rows)} 个任务的分组窗口效应零和自由、两两不同且非零（整数 MILP 判定）。",
        f"E 满行秩：{sum(r['E_rank'] == r['E_rows'] for r in rows)}/{len(rows)}（{rank_note}；定理 U 只需零和自由，不需要满秩）。",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "tight_bounds")
    args = ap.parse_args(argv)
    rows, task_ids = collect(ROOT)
    meas = measured(ROOT, task_ids)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "per_task.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    text = render(rows, meas)
    (args.out / "summary.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
