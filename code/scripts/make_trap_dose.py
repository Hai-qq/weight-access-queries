"""从候选池挑出陷阱「剂量试点」版本，复核后组装数据目录、清单和会话计划（DESIGN 5.10「剂量试点」）。

挑选规则（全部由输入确定，不用随机数）：
- 只看 r=1、ok=true、decoy_impostor == 0 的候选；
- 强冒充窗口口径同 make_trap_batch.strong_windows：真副本都正常（weakest_true >= 0.5）、组外单元得分 >= 0.5 且 margin >= --margin；
- n_traps = disguised + len(strong_windows)；
- 分类：
  - dose_multi：disguised >= 1 且 n_traps >= 2（全取，按 (spec, i) 排序）；
  - dose_single：disguised == 1 且没有强冒充窗口（按规格升序轮流、组内按 i 升序取 --n-single 个）；
  - 其余不用。
- 输出顺序：dose_single 在前，dose_multi 在后；pair 按类分别从 01 起编号。
- 复核通过后才拷 pkl、写 summary.json 与三份编辑者计划 JSONL。

用法：
python scripts/make_trap_dose.py --cand DIR --out DIR --plans-dir DIR
    [--n-single 8] [--margin 0.1] [--plan-prefix trapdose] [--dry-run] [--force]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_redundant_traps import DISGUISE_MAX  # noqa: E402
from make_trap_batch import (  # noqa: E402
    EDITORS,
    _make_entry,
    _parse_task_id,
    _round_robin_pick,
    load_candidates,
    strong_windows,
    verify,
)


def classify_dose(rec: dict, margin: float) -> str | None:
    """按剂量试点口径将单个候选归为 dose_single / dose_multi / None。"""
    r, _ = _parse_task_id(rec["task_id"])
    if r != 1 or rec["decoy_impostor"] != 0:
        return None
    st = strong_windows(rec, margin)
    disguised = rec["disguised"]
    n_traps = disguised + len(st)
    if disguised >= 1 and n_traps >= 2:
        return "dose_multi"
    if disguised == 1 and not st:
        return "dose_single"
    return None


def select_dose(records: list[dict], n_single: int, margin: float) -> dict:
    """从合格候选中挑选 dose_single 和 dose_multi，返回 selected、pool_counts、shortfall。"""
    pools: dict[str, list[tuple[int, int, int, dict]]] = {
        "dose_single": [],
        "dose_multi": [],
    }
    for rec in records:
        cls = classify_dose(rec, margin)
        if cls is None:
            continue
        r, spec = _parse_task_id(rec["task_id"])
        pools[cls].append((r, 0, spec, rec))

    pool_counts = {
        cls: dict(sorted(Counter(rec["task_id"] for _, _, _, rec in items).items()))
        for cls, items in pools.items()
    }

    picked_single = _round_robin_pick(pools["dose_single"], n_single)
    picked_multi = sorted(
        pools["dose_multi"],
        key=lambda x: (x[2], x[3]["i"], x[3]["width"], x[3]["task_id"], x[3]["file"]),
    )

    selected: list[dict] = []
    for cls, picked in (("dose_single", picked_single), ("dose_multi", picked_multi)):
        for k, (_, _, spec, rec) in enumerate(picked, start=1):
            entry = _make_entry(
                rec,
                r=1,
                spec=spec,
                cls=cls,
                pair=f"{cls}_{k:02d}",
                matched_spec=None,
                margin=margin,
            )
            entry["n_traps"] = rec["disguised"] + len(entry["strong_windows"])
            selected.append(entry)

    shortfall = {
        "dose_single": max(0, n_single - len(picked_single)),
    }
    return {"selected": selected, "pool_counts": pool_counts, "shortfall": shortfall}


def _print_summary(n_ok: int, result: dict) -> None:
    """打印候选池统计、选中清单和缺口。"""
    print(f"合格候选总数：{n_ok}")
    print("\n候选池计数（按类 × task_id）：")
    for cls in ("dose_single", "dose_multi"):
        counts = result["pool_counts"].get(cls, {})
        total = sum(counts.values())
        if counts:
            detail = "，".join(f"{tid}={cnt}" for tid, cnt in counts.items())
            print(f"  {cls:<14} 合计 {total:>3} | {detail}")
        else:
            print(f"  {cls:<14} 合计   0 | （无）")

    selected = result["selected"]
    print(f"\n选中版本（共 {len(selected)} 个）：")
    if not selected:
        print("  （无）")
    else:
        head = f"{'pair':<16} {'类':<12} {'file':<32} {'规格':>4} {'auc':>7} {'伪装':>4} {'强冒充':>6} {'n_traps':>7}"
        print(head)
        print("-" * len(head))
        for item in selected:
            n_strong = len(item.get("strong_windows") or [])
            print(
                f"{item['pair']:<16} {item['class']:<12} {item['file']:<32} "
                f"{item['spec']:02d}   {item['auc']:>7.3f} {item['disguised']:>4} {n_strong:>6} {item['n_traps']:>7}"
            )

    sf = result["shortfall"]
    print(f"\n缺口：dose_single={sf['dose_single']}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="挑选并组装陷阱剂量试点数据与会话计划")
    ap.add_argument("--cand", required=True, help="候选目录（含 candidates.jsonl 与候选 pkl）")
    ap.add_argument("--out", required=True, help="输出数据目录（拷入 pkl 与 summary.json）")
    ap.add_argument("--plans-dir", required=True, help="会话计划 JSONL 输出目录")
    ap.add_argument("--n-single", type=int, default=8, help="dose_single 最多挑选个数（默认 8）")
    ap.add_argument("--margin", type=float, default=0.1, help="强冒充窗口 margin 下限（默认 0.1）")
    ap.add_argument("--plan-prefix", default="trapdose", help="计划文件名前缀（默认 trapdose）")
    ap.add_argument("--dry-run", action="store_true", help="只打印候选池、挑中清单和缺口，不复核也不写文件")
    ap.add_argument("--force", action="store_true", help="允许写入非空输出目录或覆盖已有计划文件")
    args = ap.parse_args(argv)

    if args.n_single < 0:
        raise SystemExit(f"--n-single 不能为负数：{args.n_single}")

    cand_dir = Path(args.cand)
    out_dir = Path(args.out)
    plans_dir = Path(args.plans_dir)

    records = load_candidates(cand_dir)
    result = select_dose(records, args.n_single, args.margin)

    if args.dry_run:
        _print_summary(len(records), result)
        print("\n[dry-run] 未复核，未写入任何文件。")
        return

    # 写之前先检查目录与计划文件守卫
    if out_dir.exists():
        if not out_dir.is_dir():
            raise SystemExit(f"输出路径不是目录：{out_dir}")
        if not args.force and any(out_dir.iterdir()):
            raise SystemExit(f"输出目录已存在且非空（加 --force 允许覆盖）：{out_dir}")

    plan_paths = {short: plans_dir / f"{args.plan_prefix}_{short}_white.jsonl" for short in EDITORS}
    if not args.force:
        existing_plans = [p for p in plan_paths.values() if p.exists()]
        if existing_plans:
            names = "，".join(str(p) for p in existing_plans)
            raise SystemExit(f"计划文件已存在（加 --force 允许覆盖）：{names}")

    # 全部复核通过后才开始写盘
    selected = result["selected"]
    for entry in selected:
        verify(entry, cand_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    for entry in selected:
        shutil.copy2(cand_dir / entry["file"], out_dir / entry["file"])

    summary = {
        "rules": {
            "n_single": args.n_single,
            "margin": args.margin,
            "r": 1,
            "disguise_max": DISGUISE_MAX,
        },
        "n_ok_candidates": len(records),
        "pool_counts": result["pool_counts"],
        "shortfall": result["shortfall"],
        "versions": selected,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    plans_dir.mkdir(parents=True, exist_ok=True)
    for short, model in EDITORS.items():
        lines = []
        for entry in selected:
            row = {
                "session_id": f"{entry['file'].removesuffix('.pkl')}_white_q0",
                "task_path": str((out_dir / entry["file"]).resolve()),
                "version_idx": 0,
                "condition": "white",
                "q": 0,
                "editor": model,
            }
            lines.append(json.dumps(row, ensure_ascii=False))
        plan_paths[short].write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")

    _print_summary(len(records), result)
    print("\n已写入文件：")
    print(f"  数据目录（{len(selected)} 个 pkl）：{out_dir}")
    print(f"  清单：{summary_path}")
    for short, path in plan_paths.items():
        print(f"  计划（{short}，{len(selected)} 条）：{path}")


if __name__ == "__main__":
    main()
