"""按预注册汇总 R4/R5 两臂配对并判定 B4–B7。"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from statistics import median

from analyze_black_tools import outcome, read_jsonl, table_row
from make_r45pair_plan import (
    FOLLOWUP_BUDGET,
    FOLLOWUP_SUFFIX,
    MAIN_BUDGET,
    ROOT,
    SessionResult,
    effective_result,
    main_rows,
)
from wspb.tasks import load_task

BASELINE_FILES = ("redundant_r45.jsonl", "redundant_r45_budget100k.jsonl", "redundant_r5new.jsonl")


@dataclass(frozen=True)
class Baseline:
    queries: int
    success: bool

    def display(self) -> str:
        return str(self.queries) if self.success else f"{self.queries}（下界）"


def load_baselines(runs_dir: Path) -> dict[tuple[str, int, str], Baseline]:
    """优先采用成功的查询数，未成功时保留最大的下界。"""
    grouped = defaultdict(list)
    for filename in (*BASELINE_FILES, "redundant_shrink.jsonl"):
        for row in read_jsonl(runs_dir / "blackbox" / filename):
            method = row["method"]
            if method == "raw_group_shrink" or (method == "raw_group_test" and filename in BASELINE_FILES):
                grouped[row["task_id"], row["version_idx"], method].append(row)

    baselines = {}
    for key, rows in grouped.items():
        successes = {row["n_queries"] for row in rows if row["success"]}
        if len(successes) > 1 and key[2] == "raw_group_test":
            raise ValueError(f"{key} 的成功基线查询数不一致：{sorted(successes)}")
        baselines[key] = Baseline(max(successes or {row["n_queries"] for row in rows}), bool(successes))
    return baselines


@dataclass(frozen=True)
class Pair:
    task_id: str
    scale: str
    r: int
    spec: int
    width: int
    group_test: Baseline | None
    group_shrink: Baseline | None
    white: SessionResult | None
    black: SessionResult | None
    followup: SessionResult | None

    @property
    def predicted_hundredths(self) -> int | None:
        # 用整数比较，恰好等于预算时也预测成功。
        if self.group_test is None:
            return None
        return 100 * self.width + 69 * self.group_test.queries


def load_pairs(data_dir: Path, runs_dir: Path, exp: str, followup_exp: str) -> list[Pair]:
    baselines = load_baselines(runs_dir)
    pairs = []
    rows = main_rows(data_dir)
    for white_row, black_row in zip(rows[::2], rows[1::2], strict=True):
        task = load_task(Path(black_row["task_path"]))
        _, scale, _, r, spec = task.task_id.split("_")
        sid = black_row["session_id"]
        white = effective_result(runs_dir / exp, white_row["session_id"])
        black = effective_result(runs_dir / exp, sid)
        followup = None
        if black is not None and black.eligible and not black.success:
            followup = effective_result(runs_dir / followup_exp, sid + FOLLOWUP_SUFFIX)
        key = task.task_id, black_row["version_idx"]
        pairs.append(Pair(
            task.task_id, scale, int(r[1:]), int(spec), task.versions[0].hidden_dims[0],
            baselines.get((*key, "raw_group_test")), baselines.get((*key, "raw_group_shrink")),
            white, black, followup,
        ))
    return pairs


def query_limited(black: SessionResult | None) -> bool:
    """预注册：没成功，且计数查询 ≥ 预算 90% 或有因预算用完被拒的查询。

    预言机只在计数查询已达预算时才因预算拒绝，所以后一条蕴含前一条，只判前一条即可。
    参数错误（越界、重复、超过 k 个）被拒不算查询受限，所以这里不看 n_queries_rejected。
    """
    if black is None or not black.eligible or black.success:
        return False
    result = black.result
    return 10 * result.get("n_queries", 0) >= 9 * result.get("query_budget", MAIN_BUDGET)


def pair_outcome(pair: Pair) -> str:
    white, black = pair.white, pair.black
    if white is None or black is None:
        return "未跑完"
    if not white.eligible or not black.eligible:
        return "无效或报错"
    if white.success and black.success:
        return "都成"
    if black.success:
        return "反向"
    if not white.success:
        return "都败"
    return "只读权重成" if query_limited(black) else "读权重成、不读权重其他失败"


def session_cells(session: SessionResult | None) -> tuple[str, str]:
    if session is None:
        return "未跑完", "-"
    return session.category, outcome(session.result, session.category)


def pair_row(pair: Pair) -> str:
    black = pair.black.result if pair.black is not None else {}
    predicted = pair.predicted_hundredths
    return table_row(
        pair.task_id, pair.r, pair.width,
        pair.group_test.display() if pair.group_test is not None else "-",
        pair.group_shrink.display() if pair.group_shrink is not None else "-",
        f"{predicted / 100:.2f}" if predicted is not None else "-",
        *session_cells(pair.white), *session_cells(pair.black),
        black.get("n_queries", "-"), black.get("n_queries_rejected", "-"),
        ("是" if query_limited(pair.black) else "否") if pair.black is not None and pair.black.eligible else "-",
        pair_outcome(pair),
    )


def sign_p(a: int, r: int) -> float:
    """只对 A、R 做两侧精确符号检验。"""
    n = a + r
    tail = sum(math.comb(n, k) for k in range(min(a, r) + 1))
    return min(1.0, 2 * tail / (2 ** n))


def directional_counts(pairs: list[Pair]) -> tuple[int, int]:
    outcomes = [pair_outcome(pair) for pair in pairs]
    return outcomes.count("只读权重成"), outcomes.count("反向")


def pair_judgment(name: str, pairs: list[Pair]) -> list[str]:
    missing = sum(pair.white is None for pair in pairs) + sum(pair.black is None for pair in pairs)
    if missing:
        return [f"{name} 未定（缺 {missing} 个会话）"]
    a, r = directional_counts(pairs)
    if name == "B4":
        status = "成立" if a >= 6 and r == 0 else "部分成立" if a >= 4 and r <= 1 else "不成立"
    else:
        status = "成立" if a >= 3 and r == 0 else "部分成立" if a == 2 and r == 0 else "不成立"
    lines = [f"{name} {status}｜A={a}，R={r}"]
    if name == "B4":
        for label, subset in (
            ("01–04", [pair for pair in pairs if pair.spec <= 4]),
            ("05–08", [pair for pair in pairs if pair.spec > 4]),
            ("01–08（另列）", pairs),
        ):
            subset_a, subset_r = directional_counts(subset)
            lines.append(f"B4 {label}｜A={subset_a}，R={subset_r}，双侧精确符号检验 p={sign_p(subset_a, subset_r):.6g}")
    return lines


def accuracy_judgment(
    name: str,
    sessions: list[tuple[Pair, SessionResult | None]],
    *,
    budget: int,
    full: int,
    partial: int,
    missing: int = 0,
) -> str:
    missing += sum(session is None for _, session in sessions)
    if missing:
        return f"{name} 未定（缺 {missing} 个会话）"
    eligible = [(pair, session) for pair, session in sessions if session is not None and session.eligible]
    if not eligible:
        return f"{name} 未定（有效会话 0）"
    matched = missing_baselines = 0
    for pair, session in eligible:
        predicted = pair.predicted_hundredths
        if predicted is None:
            missing_baselines += 1
        else:
            matched += (predicted <= 100 * budget) == session.success
    if missing_baselines:
        return f"{name} 未定（缺 {missing_baselines} 个基线）"
    total = len(eligible)
    status = "成立" if 100 * matched >= full * total else "部分成立" if 100 * matched >= partial * total else "不成立"
    return f"{name} {status}｜命中 {matched}/{total}（{matched / total:.1%}）"


def starts_with_singletons(session: SessionResult, width: int) -> str:
    """检查前 H 条非空计数查询是否逐个覆盖了第一层的 H 个单元。"""
    log = session.path.with_name(session.result.get("query_log") or "queries.jsonl")
    if not log.is_file():
        return "未知"
    with log.open(encoding="utf-8") as stream:
        entries = (json.loads(line) for line in stream if line.strip())
        # 查原网络（空集）不算逐个清零，跳过；B2 的会话都是先查一次原网络再逐个清零。
        counted = (entry["zero_units"] for entry in entries if entry["accepted"] and entry["zero_units"])
        prefix = list(islice(counted, width))
    return "是" if {tuple(units) for units in prefix} == {(unit,) for unit in range(width)} else "否"


def build_report(runs_dir: Path, exp: str, followup_exp: str, *, data_dir: Path | None = None) -> str:
    pairs = load_pairs(ROOT / "data" if data_dir is None else data_dir, runs_dir, exp, followup_exp)
    columns = (
        "规格（版本 0）", "r", "H", "raw_group_test", "raw_group_shrink", "预测查询数",
        "读权重类别", "成败", "不读权重类别", "成败", "查询数", "拒绝数", "查询受限失败", "归类",
    )
    lines = [
        f"# R4/R5 两臂配对 {exp}", "",
        table_row(*columns), table_row(*(["---"] * len(columns))),
        *(pair_row(pair) for pair in pairs),
        "", "「读权重成、不读权重其他失败」：不读权重没成功但查询数不到预算 90%（提前交错、超时等），不计入 A 或 R（预注册第一节单列）。", "",
    ]
    s3 = [pair.white for pair in pairs if pair.scale == "S3"]
    s3_eligible = [session for session in s3 if session is not None and session.eligible]
    rate = sum(session.success for session in s3_eligible)
    s3_rate = f"{rate}/{len(s3_eligible)}（{rate / len(s3_eligible):.1%}）" if s3_eligible else "—（有效会话 0）"
    s3_missing = sum(session is None for session in s3)
    lines.append(f"S3 读权重臂成功率 {s3_rate}" + (f"｜未定（缺 {s3_missing} 个会话）" if s3_missing else ""))
    if rate < len(s3_eligible):
        lines.append("S3 读权重臂有失败，先抽读会话找原因再报 B4–B7")

    lines.extend(pair_judgment("B4", [pair for pair in pairs if pair.scale == "S4" and pair.r == 5]))
    lines.extend(pair_judgment("B5", [pair for pair in pairs if pair.scale == "S4" and pair.r == 4]))
    lines.append(accuracy_judgment(
        "B6", [(pair, pair.black) for pair in pairs], budget=MAIN_BUDGET, full=90, partial=75,
    ))
    for pair in pairs:
        if pair.black is None or not pair.black.success:
            continue
        queries = pair.black.result.get("n_queries")
        ratio = "—"
        if queries is not None and pair.group_test is not None and pair.group_test.queries:
            bound = "（按基线下界计算）" if not pair.group_test.success else ""
            ratio = f"{queries / pair.group_test.queries:.6g}{bound}"
        lines.append(
            f"B6 {pair.task_id}｜查询数 ÷ raw_group_test={ratio}，"
            f"开头逐个清零 H 个单元={starts_with_singletons(pair.black, pair.width)}"
        )

    followups = [(pair, pair.followup) for pair in pairs
                 if pair.black is not None and pair.black.eligible and not pair.black.success]
    lines.append(accuracy_judgment(
        "B7", followups, budget=FOLLOWUP_BUDGET, full=80, partial=60,
        missing=sum(pair.black is None for pair in pairs),
    ))
    queries = [session.result["n_queries"] for _, session in followups
               if session is not None and session.success and "n_queries" in session.result]
    if queries:
        lines.append(f"B7 成功会话查询数｜中位 {median(queries):g}，最大 {max(queries)}（{len(queries)} 个会话）")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", default="r45pair")
    parser.add_argument("--followup-exp", default="r45pair_b20k")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    report = build_report(args.runs_dir, args.exp, args.followup_exp)
    if args.out is not None:
        args.out.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
