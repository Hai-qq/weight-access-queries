"""陷阱的自然发生率：在训练出来的冗余族版本上，按稿件和陷阱批用的同一套定义，数陷阱出现的比例。

数据有两份：
- 候选池：803 个 S2 RT 候选（规格 01–04，r=1 宽度 1.0、r=2 宽度 2.0，SHA-256 种子），其中 661 个通过验证。
  记录来自训练机上 make_trap_candidates.py 的 candidates.jsonl（本地副本 data/redundant_trap_candidates/candidates_pc.jsonl），
  每条只对应版本 0，陷阱计数和逐窗口得分在训练机上已经算好，这里不重新加载网络。
- 标准集：data/redundant 下 20 个 RT/DT 任务 × 4 个版本 = 80 个版本（附录「21/80」那批），这里加载网络现算。

定义（和 analyze_redundant_traps.version_traps、make_trap_batch 一致）：
- 伪装（camouflage）：被删项某个窗口的真副本里有单元得分 < 0.5（disguised > 0）。
- 平冒充（tied impostor，21/80 用的宽定义）：某窗口组外得分最高的单元得分 >= 0.5 且不低于最弱真副本；
  按冒充者是不是诱饵分成保留项冒充和诱饵冒充。RT 没有诱饵，诱饵冒充只在 DT 上出现，而 DT 的诱饵是按构造放进去的，不算自然发生。
- 强冒充（陷阱批用的定义）：某窗口 weakest_true >= 0.5、impostor_score >= 0.5 且 margin >= 0.1（margin 可调）。
- 有陷阱（宽）：伪装或平冒充，和附录 21/80 的口径相同。
- 陷阱批分类：make_trap_batch.classify（disguised / kept_impostor / clean / 其他）。

候选池里 r=1 的规格 01、03 为找冒充多训了一批（通过验证的分别有 320、197 个，其他规格 11–40 个），
合并时同时报「直接合并」和「规格等权」两种比例。单格和直接合并给 Wilson 95% 区间；各规格比例不同而样本量固定时，
直接合并的 Wilson 区间按同一个二项分布算，方差偏大，对按样本量加权的平均比例偏保守。规格等权给分层正态近似的 95% 区间，
每个规格的方差用 Agresti–Coull 修正（(k+2)/(n+4)），避免比例为 0 的规格方差为 0。

窗口的 margin 在训练机上四舍五入到 4 位。真实差值是很小的负数时会存成 -0.0，它满足 `margin >= 0`，
会被误判成冒充者不低于最弱真副本；读入时把 -0.0 换成 -5e-5（四舍五入前的真实值在 (-5e-5, 0) 之间）。

用法：.venv/bin/python scripts/analyze_trap_incidence.py [--cand PATH] [--out DIR] [--margin 0.1] [--no-standard]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from make_trap_batch import _parse_task_id, classify, strong_windows  # noqa: E402

DEFAULT_CAND = ROOT / "data" / "redundant_trap_candidates" / "candidates_pc.jsonl"
DEFAULT_OUT = ROOT / "runs" / "trap_incidence"
MARGIN_GRID = (0.0, 0.05, 0.1, 0.2, 0.3)
CAND_TASK_RE = re.compile(r"^red_S2_RT_r\d+_\d{2}$")
NEG_ZERO_MARGIN = -5e-5
Z95 = 1.959963984540054
FLAG_NAMES = ("camouflage", "tied_impostor", "strong_impostor", "any_trap")
FLAG_ZH = {
    "camouflage": "伪装",
    "tied_impostor": "平冒充",
    "strong_impostor": "强冒充",
    "any_trap": "有陷阱(宽)",
}


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """二项比例 k/n 的 Wilson 95% 区间；n = 0 时返回 (nan, nan)。"""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def equal_weight_interval(counts: list[tuple[int, int]], z: float = Z95) -> tuple[float, float, float]:
    """规格等权比例 (1/J)·Σ k_j/n_j 和分层正态近似区间；每格方差用 Agresti–Coull 的 (k+2)/(n+4)。"""
    cells = [(k, n) for k, n in counts if n > 0]
    if not cells:
        return (float("nan"), float("nan"), float("nan"))
    j = len(cells)
    p = sum(k / n for k, n in cells) / j
    var = sum(((k + 2) / (n + 4)) * (1 - (k + 2) / (n + 4)) / (n + 4) for k, n in cells) / (j * j)
    half = z * math.sqrt(var)
    return (p, max(0.0, p - half), min(1.0, p + half))


def fix_negative_zero(windows_detail: list[dict] | None) -> list[dict] | None:
    """把存成 -0.0 的 margin 换成 NEG_ZERO_MARGIN，免得 `margin >= 0` 把略低于最弱真副本的冒充者算进去。"""
    if not windows_detail:
        return windows_detail
    return [
        {**w, "margin": NEG_ZERO_MARGIN} if w["margin"] == 0 and math.copysign(1.0, w["margin"]) < 0 else w
        for w in windows_detail
    ]


def candidate_flags(rec: dict, margin: float) -> dict[str, bool]:
    """单个候选（版本 0）的陷阱标记。"""
    camo = rec["disguised"] > 0
    tied = rec["kept_impostor"] + rec["decoy_impostor"] > 0
    strong = bool(strong_windows(rec, margin))
    return {
        "camouflage": camo,
        "tied_impostor": tied,
        "strong_impostor": strong,
        "any_trap": camo or tied,
    }


def load_candidates(path: Path) -> tuple[list[dict], list[dict]]:
    """读候选清单，返回 (全部记录, 通过验证的记录)；键 (task_id, width, i) 重复就报错。"""
    rows: list[dict] = []
    seen: set[tuple[str, float, int]] = set()
    for line_no, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        rec = json.loads(raw)
        if not CAND_TASK_RE.match(str(rec.get("task_id", ""))):
            raise SystemExit(f"候选清单只收 S2 RT 的任务，遇到 {rec.get('task_id')!r}（{path}:{line_no}）")
        if "windows_detail" in rec:
            rec["windows_detail"] = fix_negative_zero(rec["windows_detail"])
        key = (rec["task_id"], rec["width"], rec["i"])
        if key in seen:
            raise SystemExit(f"重复候选键 {key}（{path}:{line_no}）")
        seen.add(key)
        rows.append(rec)
    return rows, [r for r in rows if r.get("ok")]


def _rate(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "p": (k / n if n else float("nan")), "lo": lo, "hi": hi}


def summarize_candidates(rows: list[dict], ok: list[dict], margin: float) -> dict:
    """候选池：按 (r, 规格) 分格，再按 r 合并（直接合并和规格等权两种）。"""
    trained = defaultdict(int)
    for rec in rows:
        trained[_parse_task_id(rec["task_id"])] += 1

    cells: dict[tuple[int, int], dict] = {}
    by_cell: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for rec in ok:
        by_cell[_parse_task_id(rec["task_id"])].append(rec)

    for key in sorted(trained):
        recs = by_cell.get(key, [])
        flags = [candidate_flags(r, margin) for r in recs]
        n = len(recs)
        widths = sorted({r["width"] for r in recs})
        n_windows = sum(r["windows"] for r in recs)
        n_camo_copies = sum(r["disguised"] for r in recs)
        n_tied_windows = sum(r["kept_impostor"] + r["decoy_impostor"] for r in recs)
        n_strong_windows = sum(len(strong_windows(r, margin)) for r in recs)
        classes = defaultdict(int)
        for r in recs:
            classes[str(classify(r, margin))] += 1
        margin_curve = {
            f"{m:g}": _rate(sum(bool(strong_windows(r, m)) for r in recs), n) for m in MARGIN_GRID
        }
        cells[key] = {
            "r": key[0],
            "spec": key[1],
            "width": widths,
            "n_trained": trained[key],
            "n_ok": n,
            "rates": {name: _rate(sum(f[name] for f in flags), n) for name in FLAG_NAMES},
            "windows": n_windows,
            "camouflaged_copies": n_camo_copies,
            "tied_impostor_windows": n_tied_windows,
            "strong_impostor_windows": n_strong_windows,
            "batch_classes": dict(sorted(classes.items())),
            "strong_by_margin": margin_curve,
        }

    pooled: dict[int, dict] = {}
    for r_val in sorted({k[0] for k in cells}):
        sub = [c for k, c in cells.items() if k[0] == r_val]
        n = sum(c["n_ok"] for c in sub)
        entry = {"n_trained": sum(c["n_trained"] for c in sub), "n_ok": n, "pooled": {}, "spec_equal": {}}
        for name in FLAG_NAMES:
            k = sum(c["rates"][name]["k"] for c in sub)
            entry["pooled"][name] = _rate(k, n)
            ps = [c["rates"][name]["p"] for c in sub if c["n_ok"] > 0]
            p_eq, lo_eq, hi_eq = equal_weight_interval([(c["rates"][name]["k"], c["n_ok"]) for c in sub])
            entry["spec_equal"][name] = {
                "p": p_eq,
                "lo": lo_eq,
                "hi": hi_eq,
                "min": min(ps) if ps else float("nan"),
                "max": max(ps) if ps else float("nan"),
                "n_specs": len(ps),
            }
        pooled[r_val] = entry
    return {"cells": cells, "by_r": pooled}


def standard_set_flags(margin: float) -> list[dict]:
    """标准集 80 个版本逐个现算陷阱计数（和 analyze_redundant_traps 的 21/80 同一函数）。"""
    import glob

    from analyze_redundant_traps import version_traps
    from make_trap_candidates import impostor_margins
    from wspb.tasks import load_task

    summary = json.loads((ROOT / "data/redundant/summary.json").read_text(encoding="utf-8"))["tasks"]
    out: list[dict] = []
    for path in sorted(glob.glob(str(ROOT / "data/redundant/red_S*_[RD]T_*.pkl"))):
        task_id = Path(path).stem
        task = load_task(path)
        _, scale, family, r_tag, spec = task_id.split("_")
        for v in range(len(task.versions)):
            c = version_traps(task, task_id, v)
            windows_detail = fix_negative_zero(impostor_margins(task, task_id, v))
            rec = {
                "task_id": task_id,
                "v": v,
                "scale": scale,
                "family": family,
                "r": int(r_tag[1:]),
                "spec": int(spec),
                "width": summary[task_id].get("width_factor"),
                "windows": c["windows"],
                "disguised": c["disguised"],
                "kept_impostor": c["kept_impostor"],
                "decoy_impostor": c["decoy_impostor"],
                "windows_detail": windows_detail,
            }
            rec["flags"] = candidate_flags(rec, margin)
            rec["natural_tied"] = c["kept_impostor"] > 0
            rec["natural_any"] = c["disguised"] > 0 or c["kept_impostor"] > 0
            out.append(rec)
    return out


def summarize_standard(recs: list[dict]) -> dict:
    """标准集：总计（核 21/80），再按 (族, 规模, r) 分组；另给只算自然陷阱（不计 DT 诱饵冒充）的口径。"""
    groups: dict[str, list[dict]] = defaultdict(list)
    for rec in recs:
        groups["all"].append(rec)
        groups[f"{rec['family']}_{rec['scale']}_r{rec['r']}"].append(rec)
        groups[f"{rec['family']}"].append(rec)
    out = {}
    for name, sub in sorted(groups.items()):
        n = len(sub)
        out[name] = {
            "n_versions": n,
            "any_trap": _rate(sum(r["flags"]["any_trap"] for r in sub), n),
            "camouflage": _rate(sum(r["flags"]["camouflage"] for r in sub), n),
            "tied_impostor": _rate(sum(r["flags"]["tied_impostor"] for r in sub), n),
            "strong_impostor": _rate(sum(r["flags"]["strong_impostor"] for r in sub), n),
            "natural_any": _rate(sum(r["natural_any"] for r in sub), n),
            "natural_tied": _rate(sum(r["natural_tied"] for r in sub), n),
            "decoy_impostor_versions": sum(r["decoy_impostor"] > 0 for r in sub),
            "windows": sum(r["windows"] for r in sub),
            "camouflaged_copies": sum(r["disguised"] for r in sub),
            "kept_impostor_windows": sum(r["kept_impostor"] for r in sub),
            "decoy_impostor_windows": sum(r["decoy_impostor"] for r in sub),
        }
    return out


def _fmt(rate: dict) -> str:
    if not rate["n"]:
        return "—"
    return f"{rate['k']}/{rate['n']} = {100 * rate['p']:.1f}% [{100 * rate['lo']:.1f}, {100 * rate['hi']:.1f}]"


def render(cand: dict, std: dict | None, margin: float, cand_path: Path) -> str:
    lines = [
        "陷阱自然发生率（scripts/analyze_trap_incidence.py 生成；比例后方括号是 Wilson 95% 区间）",
        f"候选池：{cand_path.name}；强冒充阈值 margin >= {margin:g}",
        "",
        "一、S2 RT 候选池（每个候选只看版本 0；分母是通过验证的候选）",
        "",
    ]
    for key, c in cand["cells"].items():
        lines.append(
            f"r={c['r']} 规格 {c['spec']:02d}（宽度 {','.join(f'{w:g}' for w in c['width'])}）："
            f"训练 {c['n_trained']}，通过 {c['n_ok']}；窗口 {c['windows']}，伪装副本 {c['camouflaged_copies']}，"
            f"平冒充窗口 {c['tied_impostor_windows']}，强冒充窗口 {c['strong_impostor_windows']}"
        )
        for name in FLAG_NAMES:
            lines.append(f"    {FLAG_ZH[name]:<8} {_fmt(c['rates'][name])}")
        lines.append(f"    陷阱批分类 {c['batch_classes']}")
        curve = "，".join(f"{m}: {v['k']}/{v['n']}" for m, v in c["strong_by_margin"].items())
        lines.append(f"    强冒充随 margin 阈值：{curve}")
    lines += [
        "",
        "按 r 合并。直接合并：Wilson 区间，规格比例不同时偏保守；"
        "规格等权：分层正态近似 95% 区间（各规格方差按 Agresti–Coull 修正），另给各规格的最小、最大：",
        "",
    ]
    for r_val, e in cand["by_r"].items():
        lines.append(f"r={r_val}：训练 {e['n_trained']}，通过 {e['n_ok']}")
        for name in FLAG_NAMES:
            se = e["spec_equal"][name]
            lines.append(
                f"    {FLAG_ZH[name]:<8} 直接合并 {_fmt(e['pooled'][name])}；"
                f"规格等权 {100 * se['p']:.1f}% [{100 * se['lo']:.1f}, {100 * se['hi']:.1f}]"
                f"（{se['n_specs']} 个规格，各规格 {100 * se['min']:.1f}–{100 * se['max']:.1f}%）"
            )
    if std is not None:
        lines += [
            "",
            "二、标准集（data/redundant 的 RT/DT，附录 21/80 那批；逐版本现算）",
            "「自然」口径不计 DT 的诱饵冒充（诱饵是按构造放进去的）。",
            "",
        ]
        for name, g in std.items():
            lines.append(
                f"{name}：{g['n_versions']} 个版本，{g['windows']} 个被删窗口；伪装副本 {g['camouflaged_copies']}，"
                f"保留项冒充窗口 {g['kept_impostor_windows']}，诱饵冒充窗口 {g['decoy_impostor_windows']}"
                f"（{g['decoy_impostor_versions']} 个版本）"
            )
            lines.append(f"    有陷阱(宽) {_fmt(g['any_trap'])}")
            lines.append(f"    自然陷阱   {_fmt(g['natural_any'])}")
            lines.append(f"    伪装       {_fmt(g['camouflage'])}")
            lines.append(f"    强冒充     {_fmt(g['strong_impostor'])}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cand", type=Path, default=DEFAULT_CAND)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--margin", type=float, default=0.1)
    ap.add_argument("--no-standard", action="store_true", help="不加载标准集网络，只算候选池")
    args = ap.parse_args(argv)

    rows, ok = load_candidates(args.cand)
    cand = summarize_candidates(rows, ok, args.margin)
    std = None
    std_recs: list[dict] = []
    if not args.no_standard:
        std_recs = standard_set_flags(args.margin)
        std = summarize_standard(std_recs)

    args.out.mkdir(parents=True, exist_ok=True)
    payload = {
        "cand_file": args.cand.name,
        "margin": args.margin,
        "n_rows": len(rows),
        "n_ok": len(ok),
        "candidates": {
            "cells": {f"r{k[0]}_spec{k[1]:02d}": v for k, v in cand["cells"].items()},
            "by_r": {f"r{k}": v for k, v in cand["by_r"].items()},
        },
        "standard": std,
        "standard_versions": [
            {k: v for k, v in r.items() if k != "windows_detail"} for r in std_recs
        ],
    }
    (args.out / "incidence.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    text = render(cand, std, args.margin, args.cand)
    (args.out / "summary.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
