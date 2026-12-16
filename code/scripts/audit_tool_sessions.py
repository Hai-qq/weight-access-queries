"""按 DESIGN 5.15 审计正式 white_tools 会话。"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from analyze_sweep import classify_result  # noqa: E402
from wspb.harness.runner import _resolve_task_path, load_plan  # noqa: E402
from wspb.harness.session import _atomic_write_json  # noqa: E402
from wspb.tasks import load_task  # noqa: E402
from wspb.tool_audit.classification import CATEGORIES, classify_method  # noqa: E402
from wspb.tool_audit.replay import DEFAULT_TIMEOUT, FIDELITIES, replay_session  # noqa: E402
from wspb.tool_audit.rules import audit_call  # noqa: E402
from wspb.tool_audit.sources import ToolCall, extract_calls  # noqa: E402

DEFAULT_EXPERIMENTS = (
    "red_tools", "redt_tools", "redd1_tools", "reddt_tools", "l25_tools", "neonlow_tools",
    "trapbatch_low_tools", "flash_tools", "trapbatch_flash_tools", "oss_tools",
    "tools8_claude_sonnetlow", "tools8_claude_opusmax",
)
RESULT_CATEGORIES = ("成", "败", "耗尽", "无效", "报错")
# 读权重带工具的两种提示：权重内联（white_tools）或只放在 net.json（white_tools_file，12-01 r=4,5 配对的 S4）。
TOOL_CONDITIONS = frozenset({"white_tools", "white_tools_file"})


@dataclass(frozen=True)
class Session:
    experiment: str
    result_file: Path
    task_path: Path
    original: dict


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _extended_audit(original: dict | None, new_flags: list[str]) -> dict:
    audit = original or {}
    return {**audit, "flags": list(dict.fromkeys([*audit.get("flags", []), *new_flags]))}


def write_flags(result_file: Path, new_flags: list[str]) -> bool:
    """给已有结果合并经审核的 flag；原审计只在第一次写回时存进 tool_audit_before_full。

    规则改了再跑时，新命中照样合并进去（11-27 审查：旧写法见到备份字段就跳过，后来的命中写不回）。
    """
    if not new_flags:
        return False
    result = _read_json(result_file)
    current = result.get("tool_audit")
    updated = _extended_audit(current, new_flags)
    if updated["flags"] == (current or {}).get("flags", []):
        return False
    result.setdefault("tool_audit_before_full", current)
    result["tool_audit"] = updated
    _atomic_write_json(result_file, result)
    return True


def _outcome(result: dict) -> str:
    category = classify_result(result)
    if category == "valid":
        return "成" if result.get("success") else "败"
    return {"exhausted": "耗尽", "invalid": "无效", "error": "报错"}[category]


def _audit_fields(original: dict, calls: list[ToolCall], forward_equivalents: float | None) -> dict:
    """越界规则、改判和做法分类；不依赖重放过程，规则改了可以只重算这一部分（--reaudit）。"""
    workdir = Path(original["workdir"])
    baseline = original.get("tool_audit_before_full", original.get("tool_audit")) or {}
    old_flags = baseline.get("flags", [])
    hits, notices = [], []
    for call in calls:
        if call.prefix_match is False:
            continue
        call_hits, call_notices = audit_call(call, workdir)
        hits.extend(asdict(hit) for hit in call_hits)
        notices.extend(asdict(notice) for notice in call_notices)
    new_flags = list(dict.fromkeys(hit["flag"] for hit in hits if hit["flag"] not in old_flags))
    audited = {**original, "tool_audit": _extended_audit(baseline, new_flags)}
    method, features = classify_method(calls, forward_equivalents)
    return {
        "result_before_full": _outcome({**original, "tool_audit": baseline}),
        "result_after_full": _outcome(audited),
        "method": method,
        "solvers": sorted(features.solvers),
        "enumerations": sorted(features.enumerations),
        "lstsq": features.lstsq,
        "count_caveats": sorted(features.caveats),
        "old_flags": old_flags,
        "new_flags": new_flags,
        "hits": hits,
        "notices": notices,
    }


def _session_result(session: Session, *, timeout: float, sandbox: bool) -> dict:
    original = session.original
    workdir = Path(original["workdir"])
    extraction = extract_calls(session.result_file.parent, original["editor"])

    replay_error = None
    try:
        task = load_task(session.task_path)
        if task.task_id != original["task_id"]:
            raise ValueError(f"计划任务 {task.task_id} 与结果任务 {original['task_id']} 不一致")
        net = task.net_json(original["version_idx"])
        replay = asdict(replay_session(
            extraction.calls, net, len(task.inputs), str(workdir), timeout=timeout, sandbox=sandbox,
        ))
    except (OSError, TypeError, ValueError, IndexError) as exc:
        replay_error = f"{type(exc).__name__}: {exc}"
        replay = {"status": "报错", "calls": [], "forward_equivalents": None, "lower_bound": False}

    return {
        "experiment": session.experiment,
        "session_id": session.result_file.parent.name,
        "editor": original["editor"],
        "model": original.get("model"),
        "task_id": original["task_id"],
        "version_idx": original["version_idx"],
        **_audit_fields(original, extraction.calls, replay["forward_equivalents"]),
        "n_tool_calls": len(extraction.calls),
        "extraction_issues": extraction.issues,
        "tool_calls": [asdict(call) for call in extraction.calls],
        "replay": replay,
        "replay_error": replay_error,
        "path_replacements": sum(call["path_replacements"] for call in replay["calls"]),
    }


def _reaudit(session: Session, row: dict) -> dict:
    """用已存的完整参数和重放结果重算规则和分类，不重放。"""
    calls = [ToolCall(**call) for call in row["tool_calls"]]
    return {**row, **_audit_fields(session.original, calls, row["replay"]["forward_equivalents"])}


def _selected_sessions(experiment: str, selected: set[str], limit: int | None) -> list[Session]:
    results = []
    for path in sorted((ROOT / "runs" / experiment).glob("*/result.json")):
        if selected and path.parent.name not in selected:
            continue
        original = _read_json(path)
        if original.get("condition") in TOOL_CONDITIONS:
            results.append((path, original))
    results = results[:limit]
    if not results:
        return []
    plan_path = ROOT / "data" / "plans" / f"{experiment}.jsonl"
    plan = {item.session_id: item for item in load_plan(plan_path)}
    sessions = []
    for path, original in results:
        item = plan[path.parent.name]
        if item.condition != original["condition"] or item.version_idx != original["version_idx"]:
            raise ValueError(f"{experiment}/{path.parent.name} 的计划条件或版本和结果不一致")
        sessions.append(Session(experiment, path, _resolve_task_path(item.task_path, plan_path), original))
    return sessions


def _detail(row: dict, hit: dict) -> str:
    snippet = hit["snippet"].replace("\r", r"\r").replace("\n", r"\n")
    return (
        f"  {row['experiment']}/{row['session_id']} 轮 {hit['turn']} 步 {hit['step_index']} "
        f"{hit['rule']} [{hit['parameter'] or '-'}] {snippet}".rstrip()
    )


def _editor(row: dict) -> str:
    return f"{row['editor']}:{row.get('model') or '?'}"


def summarize(rows: list[dict], experiments: list[str]) -> str:
    by_experiment = defaultdict(list)
    for row in rows:
        by_experiment[row["experiment"]].append(row)
    lines = ["1. 覆盖"]
    for experiment in experiments:
        group = by_experiment[experiment]
        calls = [call for row in group for call in row["tool_calls"]]
        replays = Counter(row["replay"]["status"] for row in group)
        fidelity = Counter(call["fidelity"] for row in group for call in row["replay"]["calls"])
        comparisons = "/".join(str(fidelity[name]) for name in FIDELITIES)
        lines.append(
            f"  {experiment} 会话 {len(group)}，完整参数 "
            f"{sum(call['complete_parameters'] for call in calls)}/{len(calls)}，"
            f"前缀不符 {sum(call['prefix_match'] is False for call in calls)}，"
            f"重放完成/超时/报错 {replays['完成']}/{replays['超时']}/{replays['报错']}，"
            f"完全一致/部分一致/不一致 {comparisons}"
        )

    lines.extend([
        "", "2. 越界",
        f"  新增 {sum(len(row['new_flags']) for row in rows)}，原有 {sum(len(row['old_flags']) for row in rows)}",
    ])
    for row in rows:
        new_flags = set(row["new_flags"])
        for hit in row["hits"]:
            if hit["flag"] in new_flags:
                lines.append(_detail(row, hit))
                new_flags.remove(hit["flag"])
    lines.append(f"  注意 {sum(len(row['notices']) for row in rows)}")
    for row in rows:
        lines.extend(_detail(row, notice) for notice in row["notices"])

    # 编辑者按模型分（agy 底下有 Neon xhigh、Neon low、Flash、gpt-oss 几家），和其他汇总的「编辑者」一致。
    lines.extend(["", "3. 做法分类", f"  编辑者 实验 结果 {' '.join(CATEGORIES)}"])
    methods = defaultdict(Counter)
    for row in rows:
        methods[_editor(row), row["experiment"], row["result_after_full"]][row["method"]] += 1
        methods[_editor(row), "合计", row["result_after_full"]][row["method"]] += 1
    groups = sorted({(_editor(row), row["experiment"]) for row in rows})
    groups += sorted({(_editor(row), "合计") for row in rows})
    for editor, experiment in groups:
        for outcome in RESULT_CATEGORIES:
            counts = methods[editor, experiment, outcome]
            if any(counts.values()):
                lines.append(f"  {editor} {experiment} {outcome} " + " ".join(str(counts[m]) for m in CATEGORIES))

    lines.extend(["", "4. 前向等价次数（不含超时下界）", "  编辑者 类别 样本数 中位数 Q1 Q3 最大值"])
    forwards = defaultdict(list)
    lower_bounds = []
    for row in rows:
        value = row["replay"]["forward_equivalents"]
        if value is None:
            continue
        if row["replay"]["lower_bound"]:
            lower_bounds.append(row)
        else:
            forwards[_editor(row), row["method"]].append(value)
    for (editor, method), values in sorted(forwards.items()):
        q1, median, q3 = statistics.quantiles(values, n=4, method="inclusive") if len(values) > 1 else values * 3
        lines.append(f"  {editor} {method} {len(values)} {median:.6g} {q1:.6g} {q3:.6g} {max(values):.6g}")
    lines.append(f"  超时下界 {len(lower_bounds)}")
    for row in lower_bounds:
        lines.append(
            f"  {_editor(row)} {row['method']} {row['experiment']}/{row['session_id']} "
            f"≥ {row['replay']['forward_equivalents']:.6g}"
        )

    solvers = Counter(solver for row in rows for solver in row["solvers"])
    enumerations = Counter(enumeration for row in rows for enumeration in row["enumerations"])
    lines.extend(["", "5. 特征计数（会话数）"])
    for title, counts in (("求解器", solvers), ("枚举语句", enumerations)):
        lines.append(f"  {title} " + ("，".join(f"{name} {n}" for name, n in sorted(counts.items())) or "0"))
    lines.append(f"  np.linalg.lstsq {sum(row['lstsq'] for row in rows)}")

    # 计数器只改写 @、.dot 和 numpy 的几个函数；下面这些写法可能绕过它，次数按下限读。
    caveats = [row for row in rows if row.get("count_caveats")]
    uncounted = [row for row in rows if any(call.get("uncounted_python") for call in row["replay"]["calls"])]
    lines.extend(["", f"6. 计数可能不全的会话 {len(caveats)}（另有 python -m 透传 {len(uncounted)}）"])
    for row in caveats:
        lines.append(
            f"  {_editor(row)} {row['experiment']}/{row['session_id']} {row['method']} "
            f"{row['replay']['forward_equivalents'] or 0:.6g}：{'，'.join(row['count_caveats'])}"
        )
    for row in uncounted:
        lines.append(f"  {_editor(row)} {row['experiment']}/{row['session_id']} python -m 未计数")
    return "\n".join(lines) + "\n"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exps", nargs="+", default=list(DEFAULT_EXPERIMENTS))
    parser.add_argument("--sessions", nargs="+", default=[])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument("--no-sandbox", action="store_true", help="关闭 macOS 子沙箱，仅重放已检查的代码")
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--write-flags", action="store_true", help="追加已审核的命中到原 result.json")
    parser.add_argument("--force", action="store_true", help="覆盖已有逐会话审计结果")
    parser.add_argument("--reaudit", action="store_true",
                        help="不重放，只按已有逐会话结果里的完整参数和重放计数重算规则、改判和分类")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "tool_audit")
    parser.add_argument("--summary", type=Path, default=ROOT / "runs" / "tool_audit_summary.txt")
    args = parser.parse_args()
    if args.reaudit and (args.force or args.summary_only):
        parser.error("--reaudit 不能和 --force、--summary-only 一起用")
    if args.jobs <= 0 or not 0 < args.timeout < float("inf") or (args.limit is not None and args.limit < 0):
        parser.error("--jobs 和 --timeout 必须大于 0，--limit 必须非负")
    for name in args.exps + args.sessions:
        if name in (".", "..") or Path(name).name != name:
            parser.error("实验和会话需要单个目录名")
    args.exps = list(dict.fromkeys(args.exps))
    return args


def main() -> int:
    args = _parse_args()
    selected = set(args.sessions)
    if args.summary_only:
        files = [
            path for exp in args.exps
            for path in sorted(p for p in (args.out_dir / exp).glob("*.json") if not selected or p.stem in selected)[:args.limit]
        ]
        rows = [_read_json(path) for path in files]
    else:
        sessions = [session for exp in args.exps for session in _selected_sessions(exp, selected, args.limit)]

        def run(session: Session) -> dict:
            name = session.result_file.parent.name
            destination = args.out_dir / session.experiment / f"{name}.json"
            if args.reaudit:
                if not destination.exists():
                    raise FileNotFoundError(f"--reaudit 需要已有逐会话结果：{destination}")
                row = _reaudit(session, _read_json(destination))
                _atomic_write_json(destination, row)
                return row
            if destination.exists() and not args.force:
                return _read_json(destination)
            row = _session_result(session, timeout=args.timeout, sandbox=not args.no_sandbox)
            _atomic_write_json(destination, row)
            print(f"{session.experiment}/{name} {row['replay']['status']}", file=sys.stderr, flush=True)
            return row

        with ThreadPoolExecutor(max_workers=args.jobs) as executor:
            rows = list(executor.map(run, sessions))

    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(summarize(rows, args.exps), encoding="utf-8")
    print(args.summary)
    if args.write_flags:
        writes = sum(
            write_flags(ROOT / "runs" / row["experiment"] / row["session_id"] / "result.json", row["new_flags"])
            for row in rows
        )
        print(f"写回 {writes} 个会话")
    for row in rows:
        if row["replay_error"]:
            print(f"{row['experiment']}/{row['session_id']} {row['replay_error']}", file=sys.stderr)
    return int(any(row["replay_error"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
