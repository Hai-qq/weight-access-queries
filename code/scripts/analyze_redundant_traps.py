"""冗余族训练版（RT、DT）的「难版本陷阱」：逐版本数陷阱，并对照各编辑者不用工具的成败（DESIGN 5.10 节）。

陷阱按被删项的每个窗口 w 判定，单元得分 = |corr(第一层单元激活, [x 匹配 w])|（和 legibility_auc_act 同一种得分）：
- 伪装副本：w 的真副本里得分 < 0.5 的单元（算的是别的局部特征，看起来不像 w 的检测器）。
- 冒充：w 的副本组以外得分最高的单元，得分 ≥ 0.5 且不低于 w 最弱的真副本。冒充者是诱饵记「诱饵冒充」，否则记「保留项冒充」
  （r=1 时保留项单元训练中从不清零，角色不受约束，可能长成和被删窗口一样的检测器）。
编辑者成败读 runs/ 下的会话，经 analyze_sweep.classify_result 归类：无效、报错记缩写，耗尽算败。

用法：`python3 scripts/analyze_redundant_traps.py`（在哪个目录跑都行）。
"""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_sweep import classify_result  # noqa: E402
from wspb.families.patterns import PATTERN_BITS  # noqa: E402
from wspb.families.redundant import _windows  # noqa: E402
from wspb.families.sweep import generate_sweep_specs  # noqa: E402
from wspb.tasks import load_task  # noqa: E402

# 不用工具（white）的实验，按编辑者归并
EDITOR_EXPS = {
    "neon-xhigh": ["redt_white", "reddt_white"],
    "neon-low": ["neonlow_white", "trap_probe_low"],
    "flash-high": ["flash_white", "trap_probe_flash"],
    "gpt-oss": ["oss_white"],
}
DISGUISE_MAX = 0.5


def window_labels(task_id: str) -> list[tuple[str, int | None]]:
    """与 task.window_groups 顺序一致的窗口标签：规格各项 × 位置，DT 末尾接诱饵窗口（any_P，位置同被删窗口）。"""
    scale, level, _, idx = task_id.split("_")[1], task_id.split("_")[2], task_id.split("_")[3], task_id.split("_")[4]
    spec = next(s for s in generate_sweep_specs(scale) if s.index == int(idx))
    labels = [(spec.terms[t].kind, pos) for t, pos in _windows(spec)]
    if level == "DT":
        removed = spec.terms[spec.remove_idx].kind
        labels += [(f"any_{PATTERN_BITS[removed]}", pos) for t, pos in _windows(spec) if t == spec.remove_idx]
    return labels


def indicator(kind: str, pos: int, bits: np.ndarray) -> np.ndarray:
    pattern = [int(b) for b in (kind.split("_", 1)[1] if kind.startswith("any_") else PATTERN_BITS[kind])]
    return np.all(bits[:, pos : pos + len(pattern)] == pattern, axis=1).astype(np.float64)


def abs_corr(activation: np.ndarray, target: np.ndarray) -> np.ndarray:
    """每个单元激活与指示向量的绝对相关系数，常数列记 0。"""
    a = activation - activation.mean(axis=0)
    t = target - target.mean()
    norms = np.linalg.norm(a, axis=0) * np.linalg.norm(t)
    out = np.zeros(activation.shape[1])
    np.divide(np.abs(t @ a), norms, out=out, where=norms > 0)
    return out


def version_traps(task, task_id: str, v: int) -> dict[str, int]:
    bits = np.rint(task.inputs).astype(np.int64)
    net = task.versions[v]
    activation = np.maximum(task.inputs @ net.weights[0].T + net.biases[0], 0)
    groups = task.window_groups[v]
    solution = set(task.solutions[v])
    decoys = {u for g in task.decoy_groups[v] for u in g} if hasattr(task, "decoy_groups") else set()
    counts = Counter(windows=0, disguised=0, kept_impostor=0, decoy_impostor=0)
    for (kind, pos), group in zip(window_labels(task_id), groups):
        if pos is None or not set(group) <= solution:
            continue
        counts["windows"] += 1
        scores = abs_corr(activation, indicator(kind, pos, bits))
        counts["disguised"] += int(sum(scores[u] < DISGUISE_MAX for u in group))
        others = [u for u in range(len(scores)) if u not in group]
        best = max(others, key=lambda u: scores[u])
        if scores[best] >= DISGUISE_MAX and scores[best] >= min(scores[u] for u in group) - 1e-9:
            counts["decoy_impostor" if best in decoys else "kept_impostor"] += 1
    return counts


def load_outcomes() -> tuple[dict[tuple[str, str, int], str], set[tuple[str, str, int]]]:
    """返回 (编辑者, 任务, 版本) → 成败标记，以及其中来自预先写下预测的检验实验（trap_probe_*）的键。"""
    outcomes, probe_keys = {}, set()
    for editor, exps in EDITOR_EXPS.items():
        for exp in exps:
            for path in glob.glob(str(ROOT / "runs" / exp / "*" / "result.json")):
                r = json.loads(Path(path).read_text(encoding="utf-8"))
                if r.get("condition") != "white" or r.get("q") != 0:
                    continue  # 只认不用工具、q=0 的会话，别的条件混进来会覆盖同版本结果
                key = (editor, r["task_id"], int(r["version_idx"]))
                if key in outcomes:
                    raise SystemExit(f"重复会话：{key}（{path}）")
                kind = classify_result(r)
                mark = ("成" if r["success"] else "败") if kind in ("valid", "exhausted") else {"invalid": "无效", "error": "报错"}[kind]
                outcomes[key] = mark
                if exp.startswith("trap_probe_"):
                    probe_keys.add(key)
    return outcomes, probe_keys


def main() -> None:
    os.chdir(ROOT)
    outcomes, probe_keys = load_outcomes()
    summary = json.loads((ROOT / "data/redundant/summary.json").read_text(encoding="utf-8"))["tasks"]
    print("冗余族训练版的陷阱（被删窗口数；伪装 = 得分 < 0.5 的真副本数；冒充 = 被冒充的窗口数）")
    print("编辑者列是不用工具（white，q=0）的成败，- 表示没跑过\n")
    head = f"{'task':<18} v  wf  | 窗口 伪装 保留项冒充 诱饵冒充 | " + " ".join(f"{e:>10}" for e in EDITOR_EXPS)
    print(head)
    print("-" * len(head))
    tally = {e: Counter() for e in EDITOR_EXPS}
    probe_tally = {e: Counter() for e in EDITOR_EXPS}
    totals = Counter()
    for path in sorted(glob.glob(str(ROOT / "data/redundant/red_S*_[RD]T_*.pkl"))):
        task_id = Path(path).stem
        task = load_task(path)
        for v in range(len(task.versions)):
            c = version_traps(task, task_id, v)
            trap = c["disguised"] + c["kept_impostor"] + c["decoy_impostor"] > 0
            totals.update(c)
            totals["versions"] += 1
            totals["trap_versions"] += trap
            marks = [outcomes.get((e, task_id, v), "-") for e in EDITOR_EXPS]
            for e, m in zip(EDITOR_EXPS, marks):
                if m in ("成", "败"):
                    tally[e][("有陷阱" if trap else "无陷阱", m)] += 1
                    if (e, task_id, v) in probe_keys:
                        probe_tally[e][("有陷阱" if trap else "无陷阱", m)] += 1
            print(f"{task_id:<18} {v}  {summary[task_id].get('width_factor')} | {c['windows']:>4} {c['disguised']:>4} "
                  f"{c['kept_impostor']:>10} {c['decoy_impostor']:>8} | " + " ".join(f"{m:>10}" for m in marks))
    print(f"\n合计：{totals['versions']} 个版本、{totals['windows']} 个被删窗口；伪装副本 {totals['disguised']} 个，"
          f"保留项冒充 {totals['kept_impostor']} 个窗口，诱饵冒充 {totals['decoy_impostor']} 个窗口；有陷阱的版本 {totals['trap_versions']} 个")
    def show(title: str, table: dict[str, Counter]) -> None:
        print(title)
        for e, c in table.items():
            if not c:
                continue
            parts = [f"{k} {c[(k, '败')]}/{c[(k, '败')] + c[(k, '成')]}" for k in ("有陷阱", "无陷阱")]
            print(f"  {e:<11} " + "，".join(parts))

    # 陷阱的定义是从前面那批会话的失败里归纳出来的，合计只作描述；检验实验是先写预测再跑的，单独列
    show("\n各编辑者（不用工具）失败数 / 有效会话数，全部会话（含归纳陷阱定义用的那批，只作描述）：", tally)
    show("\n其中预先写下预测的检验实验（trap_probe_*）：", probe_tally)


if __name__ == "__main__":
    main()
