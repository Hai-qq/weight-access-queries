"""汇总第二家编辑者（Claude 命令行）两档的结果：陷阱批、S4 L2.5、用工具 8 个、用量和命令行事件。

口径同其他分析脚本：经 `analyze_sweep.classify_result` 归类，无效、报错不进分母，耗尽算失败。
输出默认存 `runs/claude_editor_summary.txt`。协议表 C3 缺 1、DESIGN 5.14 的数照这里抄。
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
for path in (ROOT / "src", SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from analyze_l25_q import mcnemar_exact_p  # noqa: E402
from analyze_robustness import compute_section3, format_p  # noqa: E402
from analyze_sweep import classify_result  # noqa: E402
from analyze_trap_batch import fisher_one_sided, session_id_of  # noqa: E402
from analyze_trap_batch import load_outcomes as load_trap_outcomes  # noqa: E402

# 每档的实验名（计划文件在 data/plans/ 下，同名）
TIERS: dict[str, dict[str, str]] = {
    "sonnetlow": {
        "spec": "claude:claude-sonnet-5-5:low",
        "trap": "trapbatch_claude_sonnetlow",
        "sweep": "sweep_l25_claude_sonnetlow",
        "tools": "tools8_claude_sonnetlow",
    },
    "opusmax": {
        "spec": "claude:claude-opus-5-5:max",
        "trap": "trapbatch_claude_opusmax",
        "sweep": "sweep_l25_claude_opusmax",
        "tools": "tools8_claude_opusmax",
    },
}
# 陷阱批的 Gemini 参照（同一批 32 个版本）；S4 L2.5 的参照是 Neon xhigh 主扫描
REF_TRAP = {"xhigh": "trapbatch_xhigh", "low": "trapbatch_low", "flash": "trapbatch_flash"}
REF_SWEEP = "sweep_neon"
MARKS = ("成", "败", "耗尽", "无效", "报错", "缺")


def plan_session_ids(plan: str) -> list[str]:
    path = ROOT / "data" / "plans" / f"{plan}.jsonl"
    return [json.loads(line)["session_id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_result(exp: str, session_id: str) -> dict | None:
    path = ROOT / "runs" / exp / session_id / "result.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def mark_of(rec: dict | None) -> str:
    if rec is None:
        return "缺"
    kind = classify_result(rec)
    if kind == "valid":
        return "成" if rec.get("success") else "败"
    return {"exhausted": "耗尽", "invalid": "无效", "error": "报错"}[kind]


def stream_events(exp: str, session_id: str) -> Counter:
    """数一个会话原始流里命令行插入的事件：撞上限后的续写、安全分类器拦截、拒答、换模型、出现过的模型名。"""
    counts: Counter = Counter()
    for raw_path in sorted((ROOT / "runs" / exp / session_id / "turns").glob("turn_*_raw.jsonl")):
        for line in raw_path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(ev, dict):
                continue
            if ev.get("type") == "user" and ev.get("isSynthetic"):
                content = (ev.get("message") or {}).get("content")
                text = " ".join(b.get("text", "") for b in content if isinstance(b, dict)) if isinstance(content, list) else str(content)
                if text.startswith("Output token limit hit"):
                    counts["cap_continue"] += 1
                elif "stopped by a safety classifier" in text:
                    counts["safety_stop"] += 1
            elif ev.get("type") == "system" and ev.get("subtype") in (
                "model_refusal_no_fallback", "model_refusal_fallback", "model_fallback",
            ):
                counts[ev["subtype"]] += 1
            elif ev.get("type") == "assistant":
                model = (ev.get("message") or {}).get("model")
                if isinstance(model, str) and model != "<synthetic>":
                    counts[f"model={model}"] += 1
    return counts


def section_trap(lines: list[str]) -> None:
    versions = json.loads((ROOT / "data" / "redundant_traps" / "summary.json").read_text(encoding="utf-8"))["versions"]
    sessions = {session_id_of(entry, "white") for entry in versions}
    exps = {**REF_TRAP, **{tier: cfg["trap"] for tier, cfg in TIERS.items()}}
    outcomes = load_trap_outcomes(exps, sessions, ROOT / "runs")
    # 按（规格，类别）分层的精确检验和无效上下界，沿用稳健性重算第 3 节的实现
    with contextlib.redirect_stdout(io.StringIO()):
        strat = compute_section3(ROOT / "runs", exps={tier: cfg["trap"] for tier, cfg in TIERS.items()})

    lines.append("一、陷阱批（不用工具，q=0；32 个版本 = 16 个陷阱 + 16 个对照；预注册主检验只有 Neon low、Flash，Claude 两档是次要结果）")
    lines.append(f"{'编辑者':<10}{'陷阱败/有效':>12}{'对照败/有效':>12}{'Fisher 单侧 p':>15}{'分层 p':>10}{'无效全成 p':>12}{'无效全败 p':>12}{'无效':>6}{'报错':>6}")
    for ed in exps:
        tf = tn = cf = cn = inv = err = 0
        for entry in versions:
            mark = outcomes.get((ed, session_id_of(entry, "white")))
            if mark == "无效":
                inv += 1
            elif mark == "报错":
                err += 1
            if mark not in ("成", "败"):
                continue
            if entry["class"] == "control":
                cn += 1
                cf += mark == "败"
            else:
                tn += 1
                tf += mark == "败"
        p = fisher_one_sided(tf, tn, cf, cn)
        if ed in TIERS:
            modes = strat["by_mode"]
            sp, sp_ok, sp_fail = (format_p(modes[m][ed]["strat_p"]) for m in ("exclude", "all_success", "all_failure"))
        else:
            sp = sp_ok = sp_fail = "见稳健性"
        lines.append(f"{ed:<10}{f'{tf}/{tn}':>12}{f'{cf}/{cn}':>12}{format_p(p):>15}{sp:>10}{sp_ok:>12}{sp_fail:>12}{inv:>6}{err:>6}")

    lines.append("")
    lines.append("嵌套（两两都有效的版本里，行编辑者成、列编辑者败的个数）：")
    eds = list(exps)
    lines.append(f"{'':<10}" + "".join(f"{ed:>11}" for ed in eds))
    for a in eds:
        row = []
        for b in eds:
            n = sum(
                outcomes.get((a, session_id_of(e, "white"))) == "成" and outcomes.get((b, session_id_of(e, "white"))) == "败"
                for e in versions
            )
            row.append("-" if a == b else str(n))
        lines.append(f"{a:<10}" + "".join(f"{x:>11}" for x in row))
    lines.append("")
    lines.append("Claude 两档答错的陷阱批版本（配对、类别、文件、最大冒充 margin）：")
    for tier in TIERS:
        for entry in versions:
            if outcomes.get((tier, session_id_of(entry, "white"))) == "败":
                lines.append(f"  {tier:<10}{entry['pair']:<18}{entry['class']:<15}{entry['file']:<34}max_impostor_margin={entry.get('max_impostor_margin')}")


def section_sweep(lines: list[str]) -> None:
    lines.append("二、S4 L2.5（不用工具，q=0），和 Neon xhigh（runs/sweep_neon）同版本配对")
    for tier, cfg in TIERS.items():
        ids = plan_session_ids(cfg["sweep"])
        marks = {sid: mark_of(load_result(cfg["sweep"], sid)) for sid in ids}
        neon = {sid: mark_of(load_result(REF_SWEEP, sid)) for sid in ids}
        counts = Counter(marks.values())
        neon_counts = Counter(neon.values())
        lines.append(
            f"  {tier}（{len(ids)} 个）：" + "，".join(f"{m} {counts[m]}" for m in MARKS if counts[m])
            + f"；同批 Neon xhigh：" + "，".join(f"{m} {neon_counts[m]}" for m in MARKS if neon_counts[m])
        )
        pairs = [(marks[s] == "成", neon[s] == "成") for s in ids if marks[s] in ("成", "败", "耗尽") and neon[s] in ("成", "败", "耗尽")]
        both = sum(a and b for a, b in pairs)
        only_c = sum(a and not b for a, b in pairs)
        only_n = sum(b and not a for a, b in pairs)
        neither = sum(not a and not b for a, b in pairs)
        lines.append(
            f"    配对 {len(pairs)} 个：都成 {both}，只 {tier} 成 {only_c}，只 Neon 成 {only_n}，都不成 {neither}；"
            f"McNemar 精确双侧 p = {format_p(mcnemar_exact_p(only_c, only_n))}"
        )
        for sid in ids:
            rec = load_result(cfg["sweep"], sid)
            if marks[sid] in ("耗尽", "报错", "缺", "无效"):
                lines.append(f"    {sid:<36}{marks[sid]}（Neon {neon[sid]}）：{str((rec or {}).get('error'))[:100]}")


def section_tools(lines: list[str]) -> None:
    lines.append("三、用工具 8 个（white_tools，q=0），和同版本不用工具的结果配对")
    for tier, cfg in TIERS.items():
        ids = plan_session_ids(cfg["tools"])
        lines.append(f"  {tier}：")
        tally: Counter = Counter()
        for sid in ids:
            rec = load_result(cfg["tools"], sid)
            tools_mark = mark_of(rec)
            white_sid = sid.replace("_white_tools_q0", "_white_q0")
            white_exp = cfg["trap"] if sid.startswith("red_") else cfg["sweep"]
            white_mark = mark_of(load_result(white_exp, white_sid))
            if white_mark in ("成", "败", "耗尽") and tools_mark in ("成", "败", "耗尽"):
                w_ok, t_ok = white_mark == "成", tools_mark == "成"
                tally[{(False, True): "救回", (True, False): "变差", (True, True): "都成", (False, False): "都不成"}[(w_ok, t_ok)]] += 1
            else:
                tally["不成对"] += 1
            calls = len((rec or {}).get("tool_calls") or [])
            flags = ((rec or {}).get("tool_audit") or {}).get("flags")
            note = f"，审计标记 {flags}" if flags else ""
            err = f"，{str(rec.get('error'))[:60]}" if rec and rec.get("error") else ""
            lines.append(f"    {sid:<44}不用工具 {white_mark}  用工具 {tools_mark}（工具调用 {calls}{note}{err}）")
        lines.append("    " + "，".join(f"{k} {tally[k]}" for k in ("救回", "变差", "都成", "都不成", "不成对") if tally[k]))


def section_usage(lines: list[str]) -> None:
    lines.append("四、用量和命令行事件（输出 token 含思考；超时会话的 token 是命令行思考 token 估计值之和，见 DESIGN 第 6 节）")
    lines.append(f"{'实验':<30}{'会话':>5}{'输出中位':>10}{'输出最大':>10}{'用时中位s':>10}{'用时最大s':>10}{'撞上限会话':>11}{'被拦会话':>9}{'拒答/换模型':>11}  模型")
    for cfg in TIERS.values():
        for key in ("trap", "sweep", "tools"):
            exp = cfg[key]
            ids = plan_session_ids(exp)
            recs = [(sid, load_result(exp, sid)) for sid in ids]
            done = [(sid, r) for sid, r in recs if r is not None]
            outs = [(r.get("usage") or {}).get("output_tokens") for _, r in done]
            outs = [o for o in outs if o is not None]
            durs = [r.get("duration_s") or 0 for _, r in done]
            events = [stream_events(exp, sid) for sid, _ in done]
            capped = sum(e["cap_continue"] > 0 for e in events)
            stopped = sum(e["safety_stop"] > 0 for e in events)
            refused = sum(
                sum(e[k] for k in ("model_refusal_no_fallback", "model_refusal_fallback", "model_fallback")) > 0 for e in events
            )
            models = sorted({k.removeprefix("model=") for e in events for k in e if k.startswith("model=")})
            med = f"{st.median(outs):,.0f}" if outs else "-"
            mx = f"{max(outs):,}" if outs else "-"
            dmed = f"{st.median(durs):.0f}" if durs else "-"
            dmx = f"{max(durs):.0f}" if durs else "-"
            lines.append(
                f"{exp:<30}{f'{len(done)}/{len(ids)}':>5}{med:>10}{mx:>10}{dmed:>10}{dmx:>10}{capped:>11}{stopped:>9}{refused:>11}  {','.join(models)}"
            )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "claude_editor_summary.txt")
    args = ap.parse_args(argv)
    lines = ["第二家编辑者（Claude 命令行）结果汇总", "  " + "；".join(f"{t} = {c['spec']}" for t, c in TIERS.items()), ""]
    for section in (section_trap, section_sweep, section_tools, section_usage):
        section(lines)
        lines.append("")
    report = "\n".join(lines).rstrip() + "\n"
    args.out.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
