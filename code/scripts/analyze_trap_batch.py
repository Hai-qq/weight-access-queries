"""分析「陷阱批」检验实验：逐版本对照、按类失败率、配对四格、单侧符号检验与 Fisher 精确检验。

口径：
- 只统计 q == 0、条件为 --condition 的会话：默认不用工具（white）；white_tools 是用工具条件，
  另和不用工具的结果逐版本配对，看能不能救回（DESIGN 5.10「陷阱批」的「用工具条件」）；
- 所有结果经 analyze_sweep.classify_result 归类：无效、报错不进分母，耗尽算失败；
- 陷阱定义和预测在跑会话之前写下（DESIGN 5.10 节「陷阱批」）：主检验是每个编辑者两类陷阱合起来 vs 对照的单侧 Fisher，
  按类分开、配对符号检验只作次要结果；另查答错的补丁是否漏掉伪装副本、是否含有强冒充者、是否漏掉被冒充窗口的真副本；
- 无效、报错会话的原因和每个编辑者名实际用的模型都从结果里读出、打印出来，写文档时照抄，不靠人推断。

用法：
python scripts/analyze_trap_batch.py [--data data/redundant_traps]
    [--exps xhigh=trapbatch_xhigh low=trapbatch_low flash=trapbatch_flash]
python scripts/analyze_trap_batch.py --condition white_tools
    [--exps low=trapbatch_low_tools flash=trapbatch_flash_tools] [--white-exps low=trapbatch_low flash=trapbatch_flash]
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

from analyze_sweep import PLAN_ONLY_TOOLS, classify_result  # noqa: E402
from make_trap_batch import EDITORS  # noqa: E402
from wspb.tasks import load_task  # noqa: E402

DEFAULT_EXPS = [
    "xhigh=trapbatch_xhigh",
    "low=trapbatch_low",
    "flash=trapbatch_flash",
]
DEFAULT_TOOLS_EXPS = ["low=trapbatch_low_tools", "flash=trapbatch_flash_tools"]
DEFAULT_WHITE_EXPS = ["low=trapbatch_low", "flash=trapbatch_flash"]
CONDITIONS = ("white", "white_tools")
NO_MODEL = "结果里没记"
TRAP_CLASSES = ("disguised", "kept_impostor")
TALLY_CLASSES = ("disguised", "kept_impostor", "control_disguised", "control_kept_impostor")


def session_id_of(entry: dict, condition: str = "white") -> str:
    """从清单条目推导对应条件、q=0 的 session_id。"""
    return f"{entry['file'].removesuffix('.pkl')}_{condition}_q0"


def _entry_group(entry: dict) -> str:
    """将条目归入统计分组：disguised / kept_impostor / control_disguised / control_kept_impostor。"""
    cls = entry["class"]
    if cls == "control":
        trap_cls = entry["pair"].rsplit("_", 1)[0]
        return f"control_{trap_cls}"
    return cls


def exclusion_reason(rec: dict, mark: str) -> str:
    """不进分母的会话（无效、报错）为什么不进：写进分析输出，文档照这里抄，不靠人推断。"""
    if mark == "无效" and rec.get("condition") == "white_tools":
        return f"工具审计标记：{(rec.get('tool_audit') or {}).get('flags')}"
    if mark == "无效":
        calls = [
            c.get("tool_name") for c in rec.get("tool_calls") or []
            if c.get("step_type") != "error_message" and c.get("tool_name") not in PLAN_ONLY_TOOLS
        ]
        if calls:
            names = "、".join(sorted({str(n) for n in calls}))
            return f"不用工具条件下调用了 {len(calls)} 次工具（{names}）"
        return f"工具审计标记：{(rec.get('tool_audit') or {}).get('flags')}"
    return f"报错：{str(rec.get('error'))[:120]}"


def load_outcomes(
    exps: dict[str, str], sessions: set[str], runs: Path, patches: dict | None = None,
    notes: dict | None = None, models: dict | None = None, condition: str = "white",
    tokens: dict | None = None,
) -> dict[tuple[str, str], str]:
    """读取各编辑者指定条件、q=0 的结果，返回 (编辑者名, session_id) -> 成/败/无效/报错。

    给了 patches 时，顺带记下每个会话提交的补丁（没提交记 None），供查失败机制用；
    给了 notes 时，记下无效、报错会话不进分母的原因；给了 models 时，记下每个编辑者名实际用的模型；
    给了 tokens 时，记下每个会话的输出 token（没记录的不写）。
    编辑者名是 make_trap_batch.EDITORS 里的已知别名时，结果里的模型必须和别名对得上，防止实验名挂错。
    """
    runs = Path(runs)
    outcomes: dict[tuple[str, str], str] = {}
    for editor, exp in exps.items():
        exp_dir = runs / exp
        if not exp_dir.is_dir():
            continue
        for path in sorted(exp_dir.glob("*/result.json")):
            rec = json.loads(path.read_text(encoding="utf-8"))
            if rec.get("condition") != condition or rec.get("q") != 0 or isinstance(rec.get("q"), bool):
                continue
            sid = rec["session_id"]
            if sid not in sessions:
                raise SystemExit(f"会话不在清单里：{editor}/{exp}/{sid}（{path}）")
            key = (editor, sid)
            if key in outcomes:
                raise SystemExit(f"重复会话：{key}（{path}）")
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
            if rec.get("editor") and rec.get("model"):
                model = f"{rec['editor']}:{rec['model']}"
                if editor in EDITORS and model != EDITORS[editor]:
                    raise SystemExit(f"编辑者名 {editor} 应对应 {EDITORS[editor]}，实验 {exp} 里却是 {model}（{path}）")
            else:
                model = NO_MODEL  # 逐条记下没记模型的结果，配对时据此拒绝
            if models is not None:
                models.setdefault(editor, set()).add(model)
    return outcomes


def tally(versions: list[dict], outcomes: dict[tuple[str, str], str], editors: list[str], condition: str = "white") -> dict:
    """按编辑者 × 类统计 败数、有效数（成+败）、无效数、报错数、缺数。"""
    result = {
        ed: {
            cls: {"fail": 0, "valid": 0, "invalid": 0, "error": 0, "missing": 0}
            for cls in TALLY_CLASSES
        }
        for ed in editors
    }
    for entry in versions:
        grp = _entry_group(entry)
        sid = session_id_of(entry, condition)
        for ed in editors:
            cell = result[ed][grp]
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


def paired(versions: list[dict], outcomes: dict[tuple[str, str], str], editors: list[str], condition: str = "white") -> dict:
    """按编辑者 × 陷阱类统计有效配对四格及单侧符号检验 p 值。"""
    pairs_map: dict[str, dict[str, dict]] = {}
    for entry in versions:
        slot = "control" if entry["class"] == "control" else "trap"
        pairs_map.setdefault(entry["pair"], {})[slot] = entry

    result = {
        ed: {
            cls: {
                "trap_fail_ctrl_ok": 0,
                "trap_ok_ctrl_fail": 0,
                "both_fail": 0,
                "both_ok": 0,
                "n_pairs": 0,
                "sign_p": None,
            }
            for cls in TRAP_CLASSES
        }
        for ed in editors
    }

    for pair_entries in pairs_map.values():
        trap = pair_entries.get("trap")
        ctrl = pair_entries.get("control")
        if trap is None or ctrl is None:
            continue
        trap_cls = trap["class"]
        if trap_cls not in TRAP_CLASSES:
            continue
        trap_sid = session_id_of(trap, condition)
        ctrl_sid = session_id_of(ctrl, condition)
        for ed in editors:
            tm = outcomes.get((ed, trap_sid))
            cm = outcomes.get((ed, ctrl_sid))
            if tm not in ("成", "败") or cm not in ("成", "败"):
                continue
            cell = result[ed][trap_cls]
            cell["n_pairs"] += 1
            if tm == "败" and cm == "成":
                cell["trap_fail_ctrl_ok"] += 1
            elif tm == "成" and cm == "败":
                cell["trap_ok_ctrl_fail"] += 1
            elif tm == "败" and cm == "败":
                cell["both_fail"] += 1
            else:
                cell["both_ok"] += 1

    for ed in editors:
        for cls in TRAP_CLASSES:
            cell = result[ed][cls]
            b = cell["trap_fail_ctrl_ok"]
            n = b + cell["trap_ok_ctrl_fail"]
            if n > 0:
                cell["sign_p"] = sum(math.comb(n, k) for k in range(b, n + 1)) / (2**n)
    return result


def fisher_one_sided(trap_fail: int, trap_n: int, ctrl_fail: int, ctrl_n: int) -> float | None:
    """单侧 Fisher 精确检验（陷阱失败率高于对照）：P(X >= trap_fail)，任一组 n=0 返回 None。"""
    if trap_n <= 0 or ctrl_n <= 0:
        return None
    if not (0 <= trap_fail <= trap_n and 0 <= ctrl_fail <= ctrl_n):
        raise ValueError(
            f"Invalid counts: trap_fail={trap_fail}/{trap_n}, ctrl_fail={ctrl_fail}/{ctrl_n}"
        )
    total = trap_n + ctrl_n
    total_fail = trap_fail + ctrl_fail
    total_ok = total - total_fail
    hi = min(total_fail, trap_n)
    num = sum(
        math.comb(total_fail, k) * math.comb(total_ok, trap_n - k)
        for k in range(trap_fail, hi + 1)
    )
    return num / math.comb(total, trap_n)


def pooled(tallies: dict, editors: list[str]) -> dict:
    """主检验：每个编辑者两类陷阱合起来 vs 两类对照合起来的 败数、有效数和单侧 Fisher p。"""
    out = {}
    for ed in editors:
        t = [tallies[ed][cls] for cls in TRAP_CLASSES]
        c = [tallies[ed][f"control_{cls}"] for cls in TRAP_CLASSES]
        trap_fail, trap_n = sum(x["fail"] for x in t), sum(x["valid"] for x in t)
        ctrl_fail, ctrl_n = sum(x["fail"] for x in c), sum(x["valid"] for x in c)
        out[ed] = {"trap_fail": trap_fail, "trap_n": trap_n, "ctrl_fail": ctrl_fail, "ctrl_n": ctrl_n,
                   "fisher_p": fisher_one_sided(trap_fail, trap_n, ctrl_fail, ctrl_n)}
    return out


def disguised_units(task, task_id: str) -> set[int]:
    """被删窗口里得分 < 0.5 的真副本（伪装副本）。"""
    import numpy as np

    from analyze_redundant_traps import DISGUISE_MAX, abs_corr, indicator, window_labels

    bits = np.rint(task.inputs).astype(np.int64)
    net = task.versions[0]
    activation = np.maximum(task.inputs @ net.weights[0].T + net.biases[0], 0)
    solution = set(task.solutions[0])
    out = set()
    for (kind, pos), group in zip(window_labels(task_id), task.window_groups[0]):
        if pos is None or not set(group) <= solution:
            continue
        scores = abs_corr(activation, indicator(kind, pos, bits))
        out |= {int(u) for u in group if scores[u] < DISGUISE_MAX}
    return out


def impostored_units(task, task_id: str, strong_windows: list[dict]) -> set[int]:
    """强冒充窗口（清单里 strong_windows 的 window，形如 pat_011@3）的真副本。"""
    from analyze_redundant_traps import window_labels

    groups = {f"{kind}@{pos}": group for (kind, pos), group in zip(window_labels(task_id), task.window_groups[0])}
    out = set()
    for w in strong_windows:
        if w["window"] not in groups:
            raise SystemExit(f"{task_id}：清单里的强冒充窗口 {w['window']} 在任务里找不到")
        out |= {int(u) for u in groups[w["window"]]}
    return out


def failure_details(
    versions: list[dict], outcomes: dict, patches: dict, editors: list[str], data_dir: Path, condition: str = "white",
) -> list[dict]:
    """答错（有提交补丁的「败」）的会话逐个列：漏了哪些真单元、多了哪些单元、是否漏伪装副本、
    是否含强冒充者、是否漏了被冒充窗口的真副本。"""
    rows = []
    for entry in versions:
        sid = session_id_of(entry, condition)
        failed = [ed for ed in editors if outcomes.get((ed, sid)) == "败"]
        if not failed:
            continue
        task = load_task(data_dir / entry["file"])
        solution = {int(u) for u in task.solutions[0]}
        n_disguised = entry.get("disguised") or 0
        hidden = disguised_units(task, entry["task_id"]) if n_disguised > 0 else set()
        if n_disguised > 0 and len(hidden) != n_disguised:
            raise SystemExit(f"{entry['file']}：重算的伪装副本 {sorted(hidden)} 和清单里的个数 {n_disguised} 对不上")
        strong = entry.get("strong_windows") or []
        impostors = {int(w["impostor"]) for w in strong}
        victims = impostored_units(task, entry["task_id"], strong) if strong else set()
        for ed in failed:
            patch = patches.get((ed, sid))
            if patch is None:
                rows.append({"editor": ed, "pair": entry["pair"], "class": entry["class"], "patch": None})
                continue
            units = {int(u) for u in patch.get("zero_units") or []}
            rows.append({
                "editor": ed, "pair": entry["pair"], "class": entry["class"], "patch": sorted(units),
                "missing": sorted(solution - units), "extra": sorted(units - solution),
                "missed_disguised": sorted(hidden - units) if hidden else None,
                "hit_impostor": sorted(impostors & units) if impostors else None,
                "missed_impostored": sorted(victims - units) if victims else None,
            })
    return rows


def prediction_checks(tallies: dict, pooled_res: dict, rows: list[dict], editors: list[str]) -> list[str]:
    """按 DESIGN 5.10「陷阱批」跑会话前写下的预测逐条判定，返回要打印的行（写文档时照抄判定，不自己归纳）。

    - 主检验：low、flash 各自两类陷阱合并 vs 对照，单侧 Fisher p < 0.05；
    - 量级：low、flash 每类陷阱失败率 ≥ 3/8，每类对照失败率 ≤ 1/8；xhigh 陷阱、对照各最多错 1 个；
    - 机制：伪装类答错的补丁都漏伪装副本，强冒充类答错的补丁都含冒充者（只看有补丁的答错会话）。
    缺编辑者或某格没有有效样本时，那条预测报「无从判定」，不按已有的部分算成立。
    """
    def verdict(hit: int, n: int) -> str:
        if n == 0:
            return "无从判定（没有样本）"
        return f"{'成立' if hit == n else '部分成立' if hit else '不成立'}（{hit}/{n}）"

    lines = []
    missing = [ed for ed in ("low", "flash") if ed not in editors]
    if missing:
        lines.append(f"  主检验（low、flash 各自 p < 0.05）：无从判定（缺 {'、'.join(missing)}）")
    else:
        ok = [ed for ed in ("low", "flash") if (pooled_res[ed]["fisher_p"] or 1) < 0.05]
        lines.append(f"  主检验（low、flash 各自 p < 0.05）：{verdict(len(ok), 2)}")
    checks: list[bool] = []
    empty: list[str] = [] + missing + [ed for ed in ("xhigh",) if ed not in editors]
    for ed in ("low", "flash"):
        if ed not in editors:
            continue
        for cls in TRAP_CLASSES:
            t, c = tallies[ed][cls], tallies[ed][f"control_{cls}"]
            if t["valid"] == 0 or c["valid"] == 0:
                empty.append(f"{ed}/{cls}")
                continue
            checks.append(t["fail"] * 8 >= 3 * t["valid"])
            checks.append(c["fail"] * 8 <= c["valid"])
    if "xhigh" in editors:
        p = pooled_res["xhigh"]
        if p["trap_n"] == 0 or p["ctrl_n"] == 0:
            empty.append("xhigh")
        else:
            checks += [p["trap_fail"] <= 1, p["ctrl_fail"] <= 1]
    label = "  量级（每类陷阱失败率 ≥ 3/8、每类对照失败率 ≤ 1/8、xhigh 各最多错 1 个；按条数计）："
    lines.append(label + (f"无从判定（缺 {'、'.join(empty)}）" if empty else verdict(sum(checks), len(checks))))
    with_patch = [r for r in rows if r["patch"] is not None]
    dis = [r for r in with_patch if r["missed_disguised"] is not None]
    imp = [r for r in with_patch if r["hit_impostor"] is not None]
    lines.append(f"  机制·伪装类答错的补丁漏伪装副本：{verdict(sum(bool(r['missed_disguised']) for r in dis), len(dis))}")
    lines.append(f"  机制·强冒充类答错的补丁含冒充者：{verdict(sum(bool(r['hit_impostor']) for r in imp), len(imp))}")
    return lines


def sign_p_one_sided(b: int, c: int) -> float | None:
    """单侧精确符号检验：b 次「向预测方向变」、c 次「反向变」，P(X >= b | n = b + c, 0.5)；n = 0 返回 None。"""
    n = b + c
    if n == 0:
        return None
    return sum(math.comb(n, k) for k in range(b, n + 1)) / (2**n)


def rescue(
    versions: list[dict], white_out: dict, tools_out: dict, editors: list[str],
) -> dict:
    """用工具条件和不用工具逐版本配对（两边都是成或败才算一对）：按陷阱、对照分开数四格和单侧符号检验 p。

    救回 = 不用工具败、用工具成；变差 = 不用工具成、用工具败。
    """
    res = {
        ed: {grp: {"rescued": 0, "worse": 0, "both_fail": 0, "both_ok": 0, "n_pairs": 0, "white_fail": 0}
             for grp in ("trap", "control")}
        for ed in editors
    }
    for entry in versions:
        grp = "control" if entry["class"] == "control" else "trap"
        for ed in editors:
            w = white_out.get((ed, session_id_of(entry, "white")))
            t = tools_out.get((ed, session_id_of(entry, "white_tools")))
            if w not in ("成", "败") or t not in ("成", "败"):
                continue
            cell = res[ed][grp]
            cell["n_pairs"] += 1
            cell["white_fail"] += w == "败"
            key = {("败", "成"): "rescued", ("成", "败"): "worse", ("败", "败"): "both_fail", ("成", "成"): "both_ok"}[(w, t)]
            cell[key] += 1
    for ed in editors:
        for cell in res[ed].values():
            cell["sign_p"] = sign_p_one_sided(cell["rescued"], cell["worse"])
    return res


def median_tokens(
    versions: list[dict], outcomes: dict, tokens: dict, editor: str, condition: str, group: str,
) -> tuple[float | None, int, int]:
    """某编辑者某条件下，陷阱（group="trap"）或对照版本上成、败会话的输出 token 中位数。

    返回 (中位数, 有 token 记录的条数, 有效条数)。有效会话里有缺 token 的，中位数记 None：
    缺的值可能翻转高低，不拿部分记录下结论。
    """
    vals, n_valid = [], 0
    for entry in versions:
        if (entry["class"] == "control") != (group == "control"):
            continue
        key = (editor, session_id_of(entry, condition))
        if outcomes.get(key) in ("成", "败"):
            n_valid += 1
            if key in tokens:
                vals.append(tokens[key])
    if not vals or len(vals) < n_valid:
        return None, len(vals), n_valid
    vals.sort()
    mid = len(vals) // 2
    return (float(vals[mid]) if len(vals) % 2 else (vals[mid - 1] + vals[mid]) / 2), len(vals), n_valid


def tools_prediction_checks(tallies: dict, rescue_res: dict, token_medians: dict, editors: list[str]) -> list[str]:
    """按 DESIGN 5.10「陷阱批」用工具条件跑会话前写下的预测逐条判定（写文档时照抄判定）。

    - 主检验（救回）：low、flash 各自陷阱版本上「不用工具错、用工具对」多于反向，单侧精确符号检验 p < 0.05；
    - 量级：low、flash 用工具时陷阱失败率 ≤ 1/16、对照失败率 ≤ 1/16；
    - 代价：low、flash 陷阱版本上用工具的输出 token 中位数低于不用工具。
    缺编辑者或没有样本时报「无从判定」。
    """
    def verdict(hit: int, n: int) -> str:
        if n == 0:
            return "无从判定（没有样本）"
        return f"{'成立' if hit == n else '部分成立' if hit else '不成立'}（{hit}/{n}）"

    mids = ("low", "flash")
    missing = [ed for ed in mids if ed not in editors]
    if missing:
        why = f"无从判定（缺 {'、'.join(missing)}）"
        return [f"  主检验（救回，low、flash 各自符号检验 p < 0.05）：{why}",
                f"  量级（用工具时陷阱、对照失败率都 ≤ 1/16）：{why}",
                f"  代价（陷阱版本上用工具的输出 token 中位数更低）：{why}"]
    lines = []
    no_pairs = [ed for ed in mids if rescue_res[ed]["trap"]["n_pairs"] == 0]
    if no_pairs:
        lines.append(f"  主检验（救回，low、flash 各自符号检验 p < 0.05）：无从判定（{'、'.join(no_pairs)} 没有两边都有效的配对）")
    else:
        # 有配对但救回、变差都为 0 时 sign_p 是 None：「救回多于变差」不成立
        ok = sum((rescue_res[ed]["trap"]["sign_p"] or 1.0) < 0.05 for ed in mids)
        lines.append(f"  主检验（救回，low、flash 各自符号检验 p < 0.05）：{verdict(ok, 2)}")
    checks, empty = [], []
    for ed in mids:
        t = {k: sum(tallies[ed][c][k] for c in TRAP_CLASSES) for k in ("fail", "valid")}
        c = {k: sum(tallies[ed][f"control_{c}"][k] for c in TRAP_CLASSES) for k in ("fail", "valid")}
        if t["valid"] == 0 or c["valid"] == 0:
            empty.append(ed)
            continue
        checks += [t["fail"] * 16 <= t["valid"], c["fail"] * 16 <= c["valid"]]
    label = "  量级（用工具时陷阱、对照失败率都 ≤ 1/16；按条数计）："
    lines.append(label + (f"无从判定（缺 {'、'.join(empty)}）" if empty else verdict(sum(checks), len(checks))))
    pairs = [token_medians.get(ed) for ed in mids]
    if any(p is None or None in p for p in pairs):
        lines.append("  代价（陷阱版本上用工具的输出 token 中位数更低）：无从判定（有效会话缺 token 记录）")
    else:
        lines.append(f"  代价（陷阱版本上用工具的输出 token 中位数更低）：{verdict(sum(t < w for w, t in pairs), 2)}")
    return lines


def _fmt_p(p: float | None) -> str:
    if p is None:
        return "-"
    if 0 < p < 0.001:  # 小 p 用科学计数，免得 1.2e-4 被四舍五入成 0.0001 抄进文档
        return f"{p:.2e}"
    return f"{p:.4f}"


def _parse_exps(items: list[str]) -> dict[str, str]:
    exps: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--exps 项格式应为 编辑者名=实验名：{item}")
        editor, exp = item.split("=", 1)
        editor, exp = editor.strip(), exp.strip()
        if not editor or not exp:
            raise SystemExit(f"--exps 项不能为空：{item}")
        if editor in exps:
            raise SystemExit(f"重复的编辑者名：{editor}")
        exps[editor] = exp
    return exps


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="分析陷阱批检验实验结果")
    ap.add_argument("--data", default="data/redundant_traps", help="陷阱批数据目录（含 summary.json）")
    ap.add_argument("--condition", choices=CONDITIONS, default="white",
                    help="white：不用工具（默认）；white_tools：用工具，另和不用工具的结果配对看救回")
    ap.add_argument("--exps", nargs="+", default=None,
                    help="编辑者名=实验名 列表；默认 white 是 xhigh/low/flash，white_tools 是 low/flash 的 *_tools")
    ap.add_argument("--white-exps", nargs="+", default=None,
                    help="仅 white_tools：配对用的不用工具实验，默认 low=trapbatch_low flash=trapbatch_flash")
    args = ap.parse_args(argv)
    cond = args.condition
    if args.white_exps is not None and cond != "white_tools":
        raise SystemExit("--white-exps 只在 --condition white_tools 时用")

    os.chdir(ROOT)
    data_dir = Path(args.data)
    if not data_dir.is_absolute():
        data_dir = ROOT / data_dir
    summary_path = data_dir / "summary.json"
    if not summary_path.is_file():
        raise SystemExit(f"找不到清单文件：{summary_path}")

    exps = _parse_exps(args.exps or (DEFAULT_EXPS if cond == "white" else DEFAULT_TOOLS_EXPS))
    editors = list(exps.keys())
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    versions = summary["versions"]
    sessions = {session_id_of(entry, cond) for entry in versions}
    patches: dict = {}
    notes: dict = {}
    models: dict = {}
    tokens: dict = {}
    outcomes = load_outcomes(exps, sessions, ROOT / "runs", patches, notes, models, cond, tokens)
    white_exps: dict = {}
    white_out: dict = {}
    white_tokens: dict = {}
    white_models: dict = {}
    if cond == "white_tools":
        white_exps = _parse_exps(args.white_exps or DEFAULT_WHITE_EXPS)
        if set(white_exps) != set(exps):
            raise SystemExit(f"--white-exps 的编辑者名 {sorted(white_exps)} 要和 --exps {sorted(exps)} 一致")
        white_sessions = {session_id_of(entry, "white") for entry in versions}
        white_out = load_outcomes(white_exps, white_sessions, ROOT / "runs", models=white_models, tokens=white_tokens)
        # 逐条核验：参与统计的每条结果都要记了模型，且每个编辑者两边都只对应同一个模型
        for ed in editors:
            t_m, w_m = models.get(ed, set()), white_models.get(ed, set())
            if not t_m or not w_m or NO_MODEL in t_m | w_m:
                raise SystemExit(f"编辑者 {ed}：用工具或不用工具有结果没记模型，没法确认两边是同一个编辑者")
            if len(t_m) != 1 or t_m != w_m:
                raise SystemExit(f"编辑者 {ed}：用工具是 {sorted(t_m)}，不用工具却是 {sorted(w_m)}，不能配对（每边须只有同一个模型）")

    cond_label = "不用工具 white" if cond == "white" else "用工具 white_tools"
    print(f"陷阱批检验分析（{cond_label}，q=0；无效、报错不进分母，耗尽算失败；陷阱定义和预测在跑会话之前写下）")
    print(f"数据目录：{data_dir}（共 {len(versions)} 个版本）")
    for ed, exp in exps.items():
        print(f"  {ed} = runs/{exp}（模型：{'、'.join(sorted(models.get(ed, set()))) or NO_MODEL}）")
    for ed, exp in white_exps.items():
        print(f"  配对用的不用工具：{ed} = runs/{exp}（模型：{'、'.join(sorted(white_models.get(ed, set()))) or NO_MODEL}）")
    print()

    # 1. 逐版本表
    print("逐版本结果（- 表示缺结果）：")
    head = (
        f"{'pair':<17} {'类':<14} {'file':<32} {'规格':>4} {'auc':>6} "
        f"{'伪装':>4} {'强冒充':>6} {'max_margin':>10} | "
        + " ".join(f"{ed:>8}" for ed in editors)
    )
    print(head)
    print("-" * len(head))
    for entry in versions:
        sid = session_id_of(entry, cond)
        marks = [outcomes.get((ed, sid), "-") for ed in editors]
        spec_str = f"{entry['spec']:02d}"
        if entry["class"] == "control" and entry.get("matched_spec") is False:
            spec_str += "*"
        n_strong = len(entry.get("strong_windows") or [])
        print(
            f"{entry['pair']:<17} {entry['class']:<14} {entry['file']:<32} {spec_str:>4} "
            f"{entry['auc']:>6.3f} {entry['disguised']:>4} {n_strong:>6} "
            f"{entry['max_impostor_margin']:>10.4f} | "
            + " ".join(f"{m:>8}" for m in marks)
        )

    # 2. 按类失败率
    tallies = tally(versions, outcomes, editors, cond)
    print("\n按类失败率（败/有效；无效、报错不进分母，耗尽算失败）：")
    t_head = f"{'编辑者':<10} {'类':<22} {'败/有效':>9} {'无效':>6} {'报错':>6} {'缺':>6}"
    print(t_head)
    print("-" * len(t_head))
    for ed in editors:
        for idx, cls in enumerate(TALLY_CLASSES):
            c = tallies[ed][cls]
            label = ed if idx == 0 else ""
            rate = f"{c['fail']}/{c['valid']}"
            print(f"{label:<10} {cls:<22} {rate:>9} {c['invalid']:>6} {c['error']:>6} {c['missing']:>6}")

    # 3. 主检验：两类陷阱合起来 vs 对照
    if cond == "white":
        print("\n主检验（跑会话前定的，只看 low、flash；其余编辑者只作次要结果）：两类陷阱合起来 vs 两类对照合起来，单侧 Fisher（陷阱失败率更高）：")
    else:
        print("\n两类陷阱合起来 vs 两类对照合起来，单侧 Fisher（用工具条件下只作描述，主检验是下面的救回）：")
    for ed, c in pooled(tallies, editors).items():
        note = "" if ed in ("low", "flash") and cond == "white" else "（次要）"
        print(f"  {ed:<10} 陷阱 {c['trap_fail']}/{c['trap_n']}，对照 {c['ctrl_fail']}/{c['ctrl_n']}，p = {_fmt_p(c['fisher_p'])}{note}")

    # 4. 配对四格与精确检验（次要）
    paired_res = paired(versions, outcomes, editors, cond)
    print("\n配对对照与精确检验（单侧：陷阱失败率高于对照；Fisher 用该类全部有效陷阱 vs 对应对照，未配对）：")
    p_head = (
        f"{'编辑者':<10} {'陷阱类':<14} {'有效对':>6} {'陷败对成':>8} {'陷成对败':>8} "
        f"{'都败':>5} {'都成':>5} {'符号p':>10} {'Fisher_p':>10}"
    )
    print(p_head)
    print("-" * len(p_head))
    for ed in editors:
        for idx, cls in enumerate(TRAP_CLASSES):
            p_cell = paired_res[ed][cls]
            t_cell = tallies[ed][cls]
            c_cell = tallies[ed][f"control_{cls}"]
            fp = fisher_one_sided(t_cell["fail"], t_cell["valid"], c_cell["fail"], c_cell["valid"])
            label = ed if idx == 0 else ""
            print(
                f"{label:<10} {cls:<14} {p_cell['n_pairs']:>6} {p_cell['trap_fail_ctrl_ok']:>8} "
                f"{p_cell['trap_ok_ctrl_fail']:>8} {p_cell['both_fail']:>5} {p_cell['both_ok']:>5} "
                f"{_fmt_p(p_cell['sign_p']):>10} {_fmt_p(fp):>10}"
            )


    # 5. 失败机制：答错的补丁漏了伪装副本、还是选了强冒充者
    rows = failure_details(versions, outcomes, patches, editors, data_dir, cond)
    print("\n答错会话的补丁（漏 = 没清零的真副本，多 = 清零了的非解单元；伪装类看是否漏伪装副本，强冒充类看是否含冒充者）：")
    if not rows:
        print("  （无）")
    for r in rows:
        if r["patch"] is None:
            print(f"  {r['editor']:<8} {r['pair']:<17} {r['class']:<14} 没提交补丁（耗尽）")
            continue
        flag = ""
        if r["missed_disguised"] is not None:
            flag = f"漏伪装副本 {r['missed_disguised']}" if r["missed_disguised"] else "伪装副本都清了"
        elif r["hit_impostor"] is not None:
            flag = f"含冒充者 {r['hit_impostor']}" if r["hit_impostor"] else "没选冒充者"
            if r.get("missed_impostored") is not None:
                flag += (f"，漏被冒充窗口的真副本 {r['missed_impostored']}" if r["missed_impostored"]
                         else "，被冒充窗口的真副本都清了")
        print(f"  {r['editor']:<8} {r['pair']:<17} {r['class']:<14} 漏 {r['missing']} 多 {r['extra']} {flag}")

    # 6. 预注册预测逐条判定（文档照这里写，不自己归纳）
    if cond == "white":
        print("\n预测核对（DESIGN 5.10「陷阱批」跑会话前写下的预测）：")
        for line in prediction_checks(tallies, pooled(tallies, editors), rows, editors):
            print(line)
    else:
        rescue_res = rescue(versions, white_out, outcomes, editors)
        print("\n和不用工具逐版本配对（两边都是成或败才算一对；救回 = 不用工具败、用工具成，变差 = 反过来）：")
        r_head = (f"{'编辑者':<10} {'组':<8} {'配对':>5} {'白盒败':>6} {'救回':>5} {'变差':>5} {'都败':>5} {'都成':>5} "
                  f"{'符号p':>10} | {'输出token中位（各条件全部成败会话，不限配对）  不用工具':>14} {'用工具':>14}")
        print(r_head)
        print("-" * len(r_head))
        token_medians = {}
        for ed in editors:
            for idx, grp in enumerate(("trap", "control")):
                cell = rescue_res[ed][grp]
                w_med, w_k, w_n = median_tokens(versions, white_out, white_tokens, ed, "white", grp)
                t_med, t_k, t_n = median_tokens(versions, outcomes, tokens, ed, cond, grp)
                if grp == "trap":
                    token_medians[ed] = (w_med, t_med)

                def fmt(x, k, n):
                    val = "缺" if x is None else (f"{x:.0f}" if x == int(x) else f"{x:.1f}")
                    return f"{val}（{k}/{n} 条）"
                print(f"{ed if idx == 0 else '':<10} {'陷阱' if grp == 'trap' else '对照':<8} {cell['n_pairs']:>5} "
                      f"{cell['white_fail']:>6} {cell['rescued']:>5} {cell['worse']:>5} {cell['both_fail']:>5} "
                      f"{cell['both_ok']:>5} {_fmt_p(cell['sign_p']):>10} | {fmt(w_med, w_k, w_n):>16} {fmt(t_med, t_k, t_n):>16}")
        print("\n预测核对（DESIGN 5.10「陷阱批」用工具条件跑会话前写下的预测）：")
        for line in tools_prediction_checks(tallies, rescue_res, token_medians, editors):
            print(line)

    # 7. 不进分母的会话：原因从结果里直接读出（文档照这里写）
    print("\n不进分母的会话（无效、报错）及原因：")
    if not notes:
        print("  （无）")
    for entry in versions:
        sid = session_id_of(entry, cond)
        for ed in editors:
            if (ed, sid) in notes:
                print(f"  {ed:<8} {entry['pair']:<17} {entry['class']:<14} {outcomes[(ed, sid)]}：{notes[(ed, sid)]}")


if __name__ == "__main__":
    main()
