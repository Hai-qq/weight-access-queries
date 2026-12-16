"""汇总 GPT-2 真实电路两臂实验并按预注册打印 H1–H5。"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from math import inf, isfinite
from operator import ge, le
from pathlib import Path
from statistics import median

from analyze_black_tools import ELIGIBLE, read_jsonl, table_row
from analyze_r45_pair import sign_p
from make_gpt2_heads_plan import EXP, ROOT, main_rows
from make_r45pair_plan import RETRY_SUFFIX, SessionResult, effective_result, read_result
from wspb.greater_than import REFERENCE_SET as GT_REFERENCE
from wspb.ioi import REFERENCE_SET as IOI_REFERENCE
from wspb.ioi import head_str

PREREG = "2026-12-05_gpt2_heads_llm.md"
CIRCUITS = ("gt", "ioi")
REFERENCE_HEADS = {
    "gt": frozenset(map(head_str, GT_REFERENCE)),
    "ioi": frozenset(map(head_str, IOI_REFERENCE)),
}
THRESHOLDS = ("delta_star", "r_star", "dce_threshold")
THRESHOLD_ATOL = 1e-6
REFERENCE_PATHS = {
    "gt": Path("gt_formal/search/reference.json"),
    "ioi": Path("ioi_step4/fresh_reference.json"),
}


@dataclass(frozen=True)
class Session:
    plan: dict
    result: SessionResult | None
    queries: list[dict] | None
    leak: str | None = None
    needs_retry: bool = False

    @property
    def sid(self) -> str:
        return self.plan["session_id"]

    @property
    def data(self) -> dict:
        return self.result.result if self.result is not None else {}

    @property
    def evaluation(self) -> dict:
        return self.data.get("evaluation") or {}

    @property
    def eligible(self) -> bool:
        return self.leak is None and self.result is not None and self.result.category in ELIGIBLE

    @property
    def success(self) -> bool:
        return self.eligible and self.result.category == "valid" and self.evaluation.get("success") is True

    @property
    def n(self) -> int | float | None:
        if not self.eligible:
            return None
        if not self.success:
            return inf
        if self.plan["arm"] == "white":
            return 0
        return self.data.get("n_queries")

    @property
    def outcome(self) -> str:
        if self.leak is not None:
            return "泄漏"
        if self.result is None:
            return "报错（待重跑）" if self.needs_retry else "缺结果"
        if self.result.category == "valid":
            return "成功" if self.success else "失败"
        return {"invalid": "无效", "error": "报错", "exhausted": "耗尽（失败）"}[self.result.category]


def load_leaks(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    leaks = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        sid, separator, reason = line.partition("\t")
        if not separator or not sid.strip() or not reason.strip():
            raise ValueError(f"{path}:{line_number} 应为会话名、制表符和理由")
        leaks[sid.strip()] = reason.strip()
    return leaks


def load_sessions(exp_dir: Path) -> list[Session]:
    plan = exp_dir / "plan.jsonl"
    rows = read_jsonl(plan) if plan.is_file() else main_rows()
    if len({row["session_id"] for row in rows}) != len(rows):
        raise ValueError(f"{plan} 中有重复的会话名")
    leaks = load_leaks(exp_dir / "leaks.txt")
    sessions = []
    for row in rows:
        sid = row["session_id"]
        result = effective_result(exp_dir, sid)
        original = read_result(exp_dir, sid) if result is None else None
        queries = None
        if result is not None:
            path = result.path.with_name(result.result.get("query_log") or "queries.jsonl")
            if path.is_file():
                queries = [item for item in read_jsonl(path) if item["accepted"]]
        leak = leaks.get(sid)
        if result is not None and result.path.parent.name != sid:
            retry_leak = leaks.get(result.path.parent.name)
            if retry_leak is not None:
                leak = f"{leak}；{retry_leak}" if leak is not None else retry_leak
        sessions.append(Session(row, result, queries, leak, original is not None))
    return sessions


def number(value: object) -> str:
    if value is None:
        return "—"
    if value == inf:
        return "+∞"
    if isinstance(value, bool):
        return "过" if value else "未过"
    return f"{value:.12g}" if isinstance(value, float) else str(value)


def query_description(session: Session) -> tuple[int | None, int | None, int | None, int | None, str]:
    if session.result is None:
        return None, None, None, None, "—"
    if session.plan["arm"] == "white":
        return 0, 0, None, None, "—"
    if session.queries is None:
        return None, None, None, None, "—"
    kinds = Counter(query["kind"] for query in session.queries)
    first = session.queries[0] if session.queries else None
    first_size = len(first["heads"]) if first is not None else None
    first_overlap = None
    if first is not None and session.plan["design_condition"] == "plain":
        first_overlap = len(REFERENCE_HEADS[session.plan["circuit"]].intersection(first["real_heads"]))
    singletons = set()
    for query in session.queries:
        if query["kind"] != "prompt":
            continue
        if len(query["heads"]) > 1:
            break
        singletons.update(query["heads"])
    scanned = f"{'是' if len(singletons) == 144 else '否'}（{len(singletons)}/144）"
    return kinds["prompt"], kinds["protect"], first_size, first_overlap, scanned


def session_line(session: Session) -> str:
    data, evaluation = session.data, session.evaluation
    prompt, protect, first_size, first_overlap, scanned = query_description(session)
    heads = evaluation.get("real_heads")
    overlap = None if heads is None else len(REFERENCE_HEADS[session.plan["circuit"]].intersection(heads))
    calls = (data.get("tool_audit") or {}).get("n_tool_calls")
    if calls is None and "tool_calls" in data:
        calls = len(data["tool_calls"] or [])
    remote = data.get("remote_compute") or {}
    status = session.outcome
    if session.result and session.result.path.parent.name != session.sid:
        status += "（重跑）"
    rejected = data.get("n_queries_rejected", 0 if session.result and session.plan["arm"] == "white" else None)
    return table_row(
        session.sid, status, number(session.n), number(prompt), number(protect), number(rejected), number(calls),
        number((data.get("usage") or {}).get("output_tokens")), number(data.get("duration_s")),
        number(remote.get("n_runs")), number(remote.get("cpu_s_total")),
        "—" if heads is None else ", ".join(heads) or "∅", number(overlap),
        number(evaluation.get("target_acc")), number(evaluation.get("corr")), number(evaluation.get("delta_ce")),
        *(number(evaluation.get(key)) for key in ("pass_e", "pass_f", "pass_pr")),
        number(first_size), number(first_overlap), scanned,
    )


def passes(evaluation: dict, thresholds: dict) -> bool:
    # 用同一次评测的原始指标，只替换 E、F、Pr 的门槛。
    comparisons = (("delta", "delta_star", ge), ("corr", "r_star", ge), ("delta_ce", "dce_threshold", le))
    if not evaluation["size_ok"]:
        return False
    for metric, key, compare in comparisons:
        value, threshold = evaluation[metric], thresholds[key]
        if value is None or not (isfinite(value) and isfinite(threshold) and compare(value, threshold)):
            return False
    return True


def threshold_lines(runs_dir: Path, sessions: list[Session]) -> list[str]:
    lines = ["门槛核对（最大绝对差，翻转只复判 S2C）"]
    for circuit, relative in REFERENCE_PATHS.items():
        path = runs_dir / relative
        if not path.is_file():
            lines.append(f"{circuit} 缺算法参考量 {relative.as_posix()}")
            continue
        reference = json.loads(path.read_text(encoding="utf-8"))
        evaluated = [s for s in sessions if s.plan["circuit"] == circuit and s.evaluation]
        complete = [s for s in evaluated if all(s.evaluation.get(key) is not None for key in THRESHOLDS)]
        diffs = {
            key: max((abs(s.evaluation[key] - reference[key]) for s in complete), default=None)
            for key in THRESHOLDS
        }
        lines.append(
            f"{circuit} 核对 {len(complete)}/{len(evaluated)} 个已评测会话，"
            + "，".join(f"{key}={number(difference)}" for key, difference in diffs.items())
        )
        if any(difference is not None and difference > THRESHOLD_ATOL for difference in diffs.values()):
            flips = []
            for session in complete:
                actual = passes(session.evaluation, session.evaluation)
                baseline = passes(session.evaluation, reference)
                if actual != baseline:
                    name = session.result.path.parent.name
                    flips.append(f"{name}（{'通过→未通过' if actual else '未通过→通过'}）")
            lines.append(f"{circuit} 翻转会话：" + ("、".join(flips) if flips else "无"))
    return lines


def algorithm_medians(runs_dir: Path) -> dict[str, dict[str, tuple[float | None, int, int]]]:
    references = {
        "gt": (Path("gt_formal/search"), "results", (("group_split", 14), ("group_split", 28), ("layer_prior", 7))),
        "ioi": (Path("ioi_step4"), "part3", (("group_split", 11),)),
    }
    medians = {}
    for circuit, (relative, stem, methods) in references.items():
        directory = runs_dir / relative
        single = directory / f"{stem}.jsonl"
        paths = [single] if single.is_file() else sorted(directory.glob(f"{stem}_shard_*_of_*.jsonl"))
        records = [row for path in paths for row in read_jsonl(path)]
        medians[circuit] = {}
        for method, size in methods:
            values = {}
            for row in records:
                if row["method"] != method or row.get("s") != size or row.get("seed") is None:
                    continue
                seed = row["seed"]
                if seed in values:
                    raise ValueError(f"{directory} 出现重复的 {method} s={size} seed={seed}")
                values[seed] = row["total_billed"] if row["success"] else None
            billed = [value for value in values.values() if value is not None]
            medians[circuit][f"{method} s={size}"] = (
                median(billed) if billed else None, len(billed), len(values),
            )
    return medians


def count_success(sessions: list[Session]) -> str:
    return f"{sum(s.success for s in sessions)}/{sum(s.eligible for s in sessions)}"


def success_median(sessions: list[Session]) -> float | None:
    values = [session.n for session in sessions if session.success]
    return median(values) if values and None not in values else None


def h5_status(control: float | None, main: float | None) -> tuple[str, float | None]:
    # 两边中位都是失败值时，∞/∞ 没有可比较的查询比值。
    if control is None or main is None or control == main == inf:
        return "未定", None
    ratio = control / main if main else (inf if control else None)
    # N 中位数为整数或半整数，直接比较保留 0.5 和 1.0 的边界。
    status = "成立" if control <= 0.5 * main else "部分成立" if control <= main else "不成立"
    return status, ratio


def verdicts(sessions: list[Session], runs_dir: Path) -> list[str]:
    main = [s for s in sessions if s.plan["design_condition"] == "main"]
    black = [s for s in main if s.plan["arm"] == "black"]
    white = [s for s in main if s.plan["arm"] == "white"]
    plain = [s for s in sessions if s.plan["design_condition"] == "plain" and s.plan["arm"] == "black"]
    black_success, white_success = (sum(s.success for s in arm) for arm in (black, white))

    h1 = "成立" if black_success >= 10 else "部分成立" if black_success >= 7 else "不成立"
    h3 = "成立" if white_success >= 9 else "部分成立" if white_success >= 6 else "不成立"
    lines = [f"预注册判定（{PREREG}）", f"H1 {h1}（主条件不读权重成功 {count_success(black)}）"]
    for circuit in CIRCUITS:
        group = [session for session in black if session.plan["circuit"] == circuit]
        details = [
            f"{label} {count_success([s for s in group if s.plan['editor_key'] == editor])}"
            for editor, label in (("eg", "E-G"), ("ec", "E-C"))
        ]
        lines.append(f"  H1 {circuit} {count_success(group)}，" + "，".join(details))
    lines.append("  H1 按编辑者合计 " + "，".join(
        f"{label} {count_success([s for s in black if s.plan['editor_key'] == editor])}"
        for editor, label in (("eg", "E-G"), ("ec", "E-C"))
    ))

    n2 = success_median(black)
    if not black_success:
        h2 = "不成立"
    elif n2 is None or n2 > 1000:
        h2 = "未定"
    else:
        h2 = "成立" if n2 <= 300 else "部分成立"
    lines.append(f"H2 {h2}（主条件不读权重成功会话 N 中位 {number(n2)}，成功 {black_success}）")
    for circuit, methods in algorithm_medians(runs_dir).items():
        llm_median = success_median([s for s in black if s.plan["circuit"] == circuit])
        parts = []
        for method, (baseline, n_success, n_runs) in methods.items():
            ratio = llm_median / baseline if llm_median is not None and baseline else None
            parts.append(f"{method} 算法中位 {number(baseline)}（{n_success}/{n_runs}），比值 {number(ratio)}")
        lines.append(f"  H2 {circuit} LLM 成功 N 中位 {number(llm_median)}，" + "；".join(parts))
    lines.append(f"H3 {h3}（主条件读权重成功 {count_success(white)}）")

    pairs: dict[tuple, dict[str, Session]] = {}
    for session in main:
        key = tuple(session.plan[field] for field in ("circuit", "editor_key", "rep"))
        pair = pairs.setdefault(key, {})
        arm = session.plan["arm"]
        if arm in pair:
            raise ValueError(f"重复配对成员：{key} {arm}")
        pair[arm] = session
    eligible_pairs = [
        (pair["white"], pair["black"]) for pair in pairs.values()
        if all(arm in pair and pair[arm].eligible for arm in ("white", "black"))
    ]
    only_white = sum(w.success and not b.success for w, b in eligible_pairs)
    only_black = sum(b.success and not w.success for w, b in eligible_pairs)
    both_success = [b for w, b in eligible_pairs if w.success and b.success]
    lines.append(
        f"H4 只读权重成 {only_white}，只不读权重成 {only_black}，有效 {len(eligible_pairs)}/12 对，"
        f"双侧精确符号检验 p={sign_p(only_white, only_black):.12g}，"
        f"两臂都成 {len(both_success)} 对的黑臂 N 中位 {number(success_median(both_success))}"
    )

    medians = []
    for group in (plain, black):
        values = [session.n for session in group if session.eligible]
        medians.append(median(values) if values and None not in values else None)
    control_median, main_median = medians
    h5, ratio = h5_status(control_median, main_median)
    lines.append(
        f"H5 {h5}（对照 N 中位 {number(control_median)}，主条件黑臂 {number(main_median)}，"
        f"比值 {number(ratio)}，有效 {sum(s.eligible for s in plain)}/{sum(s.eligible for s in black)}）"
    )
    if h1 == h3 == "成立":
        lines.append(f"总结论（按现有结果）：两种真实电路均纳入正文，双成配对中权重节省 N 中位 "
                     f"{number(success_median(both_success))}（H2 {h2}）")
    elif h1 == "不成立":
        lines.append("总结论（按现有结果）：H1 不成立，正文按预注册与同数据算法策略比较。")
    return lines


def count_lines(exp_dir: Path, sessions: list[Session]) -> list[str]:
    group_keys = ("circuit", "design_condition", "arm", "editor_key")
    expected = Counter(tuple(row[key] for key in group_keys) for row in main_rows())
    actual = Counter(tuple(s.plan[key] for key in group_keys) for s in sessions if s.result or s.needs_retry)
    eligible = Counter(tuple(s.plan[key] for key in group_keys) for s in sessions if s.eligible)
    planned = {s.sid for s in sessions}
    known = planned | {sid + RETRY_SUFFIX for sid in planned}
    unexpected = sorted(path.parent.name for path in exp_dir.glob("*/result.json") if path.parent.name not in known)
    lines = [f"运行数：已有结果或待重跑 {actual.total()}/30，有效（含耗尽）{eligible.total()}/30"]
    if actual != expected or eligible != expected or unexpected:
        lines.append("运行数与预注册不符")
        for key in sorted(expected.keys() | actual.keys()):
            if actual[key] != expected[key] or eligible[key] != expected[key]:
                lines.append(f"  {'/'.join(key)} 已运行 {actual[key]}，有效 {eligible[key]}，预注册 {expected[key]}")
        if unexpected:
            lines.append("  计划外结果：" + "、".join(unexpected))
    for label in ("无效", "报错", "报错（待重跑）", "泄漏", "缺结果"):
        entries = [
            f"{s.sid}（{s.leak}）" if s.leak is not None else s.sid
            for s in sessions if s.outcome == label
        ]
        lines.append(f"{label} {len(entries)}：" + ("、".join(entries) if entries else "无"))
    missing_n = [s.sid for s in sessions if s.success and s.n is None]
    if missing_n:
        lines.append("成功会话缺计费 N：" + "、".join(missing_n))
    unknown_leaks = load_leaks(exp_dir / "leaks.txt").keys() - known
    if unknown_leaks:
        lines.append("计划外泄漏标注：" + "、".join(sorted(unknown_leaks)))
    return lines


def heldout_lines(path: Path, sessions: list[Session]) -> list[str]:
    if not path.is_file():
        return []
    rows = {row["session_id"]: row for row in read_jsonl(path)}
    lines = ["greater-than 留出复评（query 份，保护段 [768, 1024)）"]
    for arm in ("black", "white"):
        selected = [s for s in sessions if s.success and s.plan["circuit"] == "gt" and s.plan["arm"] == arm]
        matched = [rows[s.sid] for s in selected if s.sid in rows
                   and rows[s.sid]["source_session_id"] == s.result.path.parent.name
                   and rows[s.sid]["real_heads"] == s.evaluation["real_heads"]]
        lines.append(f"  {arm} S2C 通过 {sum(row['pass_s2c'] is True for row in matched)}/{len(matched)}"
                     f"（eval 成功 {len(selected)}，缺复评或结果已变更 {len(selected) - len(matched)}）")
    return lines


def build_report(runs_dir: Path) -> str:
    exp_dir = runs_dir / EXP
    sessions = load_sessions(exp_dir)
    columns = (
        "会话", "成败", "N", "提示计费", "保护计费", "拒绝", "工具调用", "输出 token", "用时秒",
        "PC 脚本", "PC CPU 秒", "最终真实头集", "重合 G", "Δ/δ_G", "corr", "ΔCE", "E", "F", "Pr",
        "首个计费查询头数", "对照首查重合 G", "先扫全量单头",
    )
    lines = [f"# GPT-2 真实电路两臂 {EXP}", "", table_row(*columns), table_row(*(["---"] * len(columns)))]
    lines.extend(session_line(session) for session in sessions)
    lines.extend(("", *count_lines(exp_dir, sessions), "", *threshold_lines(runs_dir, sessions),
                  "", *verdicts(sessions, runs_dir)))
    if heldout := heldout_lines(exp_dir / "heldout_gt.jsonl", sessions):
        lines.extend(("", *heldout))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"), help="结果根目录")
    args = parser.parse_args(argv)
    runs_dir = ROOT / args.runs_dir
    report = build_report(runs_dir)
    summary = runs_dir / EXP / "summary.txt"
    summary.parent.mkdir(parents=True, exist_ok=True)
    summary.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
