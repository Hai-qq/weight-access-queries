"""从 r=1 训练版候选池按「冒充 margin」分 4 档挑版本，复核后组装数据目录、清单和会话计划（DESIGN 5.10「冒充难度曲线」）。

挑选规则（全部由输入确定，不用随机数）：
- 合格候选：r=1、ok=true、decoy_impostor == 0、disguised == 0；
- 版本的 margin m = 全部被删窗口 margin 的最大值；取到最大值的窗口叫「主窗口」（并列取窗口序号小的），另记第二大的 margin；
- 分档（左闭右开）：
  - B1：[-0.10, -0.05)
  - B2：[-0.05, 0.00)
  - B3：[ 0.00,  0.05)
  - B4：[ 0.05,  0.10)
  不在这 4 档的不用；
- 每档按规格升序轮流、组内按 i 升序取 --per-bin 个（默认 8），不够就全取并记缺口；
- 每个选中版本复核解的有效性、陷阱计数与主窗口 margin（和 candidates.jsonl 差 <= 1e-3，否则报错退出）；
- 全部复核通过后才拷 pkl、写 summary.json 与两份会话计划（low、flash）。

用法：
python scripts/make_trap_curve.py --cand DIR --out DIR --plans-dir DIR
    [--per-bin 8] [--plan-prefix trapcurve] [--dry-run] [--force]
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

from analyze_redundant_traps import DISGUISE_MAX, version_traps  # noqa: E402
from make_trap_batch import (  # noqa: E402
    EDITORS,
    _make_entry,
    _parse_task_id,
    _round_robin_pick,
    load_candidates,
    strong_windows,  # noqa: F401
)
from make_trap_candidates import impostor_margins  # noqa: E402
from wspb.patches import Patch  # noqa: E402
from wspb.tasks import load_task  # noqa: E402

# 4 档定义：(档名, 左闭下界, 右开上界, 档中点)
BINS: tuple[tuple[str, float, float, float], ...] = (
    ("B1", -0.10, -0.05, -0.075),
    ("B2", -0.05, 0.00, -0.025),
    ("B3", 0.00, 0.05, 0.025),
    ("B4", 0.05, 0.10, 0.075),
)
BIN_NAMES: tuple[str, ...] = tuple(name for name, _, _, _ in BINS)
BIN_SPECS: dict[str, tuple[float, float, float]] = {
    name: (lo, hi, mid) for name, lo, hi, mid in BINS
}
CURVE_EDITORS: dict[str, str] = {short: EDITORS[short] for short in ("low", "flash")}
STRONG_MARGIN = 0.1
MARGIN_VERIFY_TOL = 1e-3


def _window_order(win_name: str, fallback_idx: int) -> tuple[int, int]:
    """解析窗口序号（形如 pat_011@3 -> 3），无法解析时退回列表下标。"""
    if "@" in win_name:
        suffix = win_name.rsplit("@", 1)[1]
        if suffix.isdigit():
            return int(suffix), fallback_idx
    return fallback_idx, fallback_idx


def extract_margin_info(rec: dict) -> tuple[float, dict, float | None]:
    """从候选记录的 windows_detail 计算最大 margin、主窗口（并列取窗口序号小的）与第二大 margin。"""
    wd = rec.get("windows_detail") or []
    if not wd:
        raise SystemExit(f"候选缺 windows_detail：{rec.get('task_id')} i={rec.get('i')}（{rec.get('file')}）")

    _, best_w = max(
        enumerate(wd),
        key=lambda pair: (
            float(pair[1]["margin"]),
            -_window_order(str(pair[1].get("window", "")), pair[0])[0],
            -pair[0],
        ),
    )
    sorted_margins = sorted((float(w["margin"]) for w in wd), reverse=True)
    margin = sorted_margins[0]
    second_margin = sorted_margins[1] if len(sorted_margins) >= 2 else None
    return margin, dict(best_w), second_margin


def assign_bin(margin: float) -> str | None:
    """按左闭右开区间把 margin 归到 B1–B4；不在 4 档内返回 None。"""
    for name, lo, hi, _ in BINS:
        if lo <= margin < hi:
            return name
    return None


def classify_curve(rec: dict) -> tuple[str, float, dict, float | None] | None:
    """判断单个候选是否合格并归档，返回 (档名, margin, main_window, second_margin) 或 None。"""
    if not rec.get("ok"):
        return None
    r, _ = _parse_task_id(rec["task_id"])
    if r != 1 or rec["decoy_impostor"] != 0 or rec["disguised"] != 0:
        return None
    margin, main_w, second_margin = extract_margin_info(rec)
    bin_name = assign_bin(margin)
    if bin_name is None:
        return None
    return bin_name, margin, main_w, second_margin


def select_curve(records: list[dict], per_bin: int) -> dict:
    """按 B1–B4 分档，每档按规格轮流、组内按 i 升序取 per_bin 个，返回 selected、pool_counts、shortfall。"""
    pools: dict[str, list[tuple[int, int, int, dict]]] = {name: [] for name in BIN_NAMES}
    meta_by_id: dict[int, tuple[float, dict, float | None]] = {}

    for rec in records:
        classified = classify_curve(rec)
        if classified is None:
            continue
        bin_name, margin, main_w, second_margin = classified
        r, spec = _parse_task_id(rec["task_id"])
        pools[bin_name].append((r, 0, spec, rec))
        meta_by_id[id(rec)] = (margin, main_w, second_margin)

    pool_counts = {
        name: dict(sorted(Counter(rec["task_id"] for _, _, _, rec in pools[name]).items()))
        for name in BIN_NAMES
    }

    selected: list[dict] = []
    shortfall: dict[str, int] = {}
    for name in BIN_NAMES:
        picked = _round_robin_pick(pools[name], per_bin)
        shortfall[name] = max(0, per_bin - len(picked))
        for k, (_, _, spec, rec) in enumerate(picked, start=1):
            margin, main_w, second_margin = meta_by_id[id(rec)]
            entry = _make_entry(
                rec,
                r=1,
                spec=spec,
                cls=name,
                pair=f"{name}_{k:02d}",
                matched_spec=None,
                margin=STRONG_MARGIN,
            )
            entry["bin"] = name
            entry["margin"] = margin
            entry["main_window"] = main_w
            entry["second_margin"] = second_margin
            selected.append(entry)

    return {"selected": selected, "pool_counts": pool_counts, "shortfall": shortfall}


def verify_curve(entry: dict, cand_dir: Path, *, tol: float = MARGIN_VERIFY_TOL) -> None:
    """加载候选 pkl，重算解的有效性、陷阱计数与主窗口 margin（容差 <= tol）；任意一项不符即报错退出。"""
    fname = entry["file"]
    pkl_path = Path(cand_dir) / fname
    if not pkl_path.is_file():
        raise SystemExit(f"复核失败（{fname}）：文件不存在 {pkl_path}")
    task = load_task(pkl_path)

    if task.task_id != entry["task_id"]:
        raise SystemExit(f"复核失败（{fname}）：task_id 不一致，记录 {entry['task_id']}，实际 {task.task_id}")
    if len(task.versions) != 1:
        raise SystemExit(f"复核失败（{fname}）：版本数不是 1，实际 {len(task.versions)}")

    k_max = int(task.allowed["zero_units_max"])
    if not task.solutions or len(task.solutions[0]) != k_max:
        actual = None if not task.solutions else len(task.solutions[0])
        raise SystemExit(f"复核失败（{fname}）：solutions[0] 长度 {actual} != zero_units_max {k_max}")

    try:
        ev = task.evaluate(0, Patch(zero_units=tuple(task.solutions[0])))
    except Exception as exc:
        raise SystemExit(f"复核失败（{fname}）：solutions[0] 评估报错：{exc}") from exc
    if not ev.get("success"):
        raise SystemExit(f"复核失败（{fname}）：solutions[0] 评估未通过（{ev}）")

    recomputed = version_traps(task, entry["task_id"], 0)
    for field in ("windows", "disguised", "kept_impostor", "decoy_impostor"):
        if int(recomputed[field]) != int(entry[field]):
            raise SystemExit(
                f"复核失败（{fname}）：{field} 不一致，记录 {entry[field]}，重算 {int(recomputed[field])}"
            )

    margins = impostor_margins(task, entry["task_id"], 0)
    if not margins:
        raise SystemExit(f"复核失败（{fname}）：重算 impostor_margins 为空")

    main_w = entry["main_window"]
    by_window = {m["window"]: m for m in margins}
    if main_w["window"] not in by_window:
        raise SystemExit(f"复核失败（{fname}）：主窗口 {main_w['window']} 在重算结果里找不到")

    recomputed_main = by_window[main_w["window"]]
    if abs(float(recomputed_main["margin"]) - float(main_w["margin"])) > tol:
        raise SystemExit(
            f"复核失败（{fname}）：主窗口 {main_w['window']} 的 margin 不一致，"
            f"记录 {main_w['margin']}，重算 {recomputed_main['margin']}（容差 {tol}）"
        )
    recomputed_max = max(float(m["margin"]) for m in margins)
    if abs(recomputed_max - float(entry["margin"])) > tol:
        raise SystemExit(
            f"复核失败（{fname}）：最大 margin 不一致，"
            f"记录 {entry['margin']}，重算 {recomputed_max}（容差 {tol}）"
        )
    if int(recomputed_main["impostor"]) != int(main_w["impostor"]):
        raise SystemExit(
            f"复核失败（{fname}）：主窗口 {main_w['window']} 的冒充者单元不一致，"
            f"记录 {main_w['impostor']}，重算 {recomputed_main['impostor']}"
        )


def _print_summary(n_ok: int, result: dict) -> None:
    """打印各档候选池统计、选中清单和缺口。"""
    print(f"ok 候选总数：{n_ok}")
    print("\n候选池计数（按档 × task_id）：")
    for name, lo, hi, _ in BINS:
        counts = result["pool_counts"].get(name, {})
        total = sum(counts.values())
        interval = f"[{lo:+.2f}, {hi:+.2f})"
        if counts:
            detail = "，".join(f"{tid}={cnt}" for tid, cnt in counts.items())
            print(f"  {name} {interval} 合计 {total:>3} | {detail}")
        else:
            print(f"  {name} {interval} 合计   0 | （无）")

    selected = result["selected"]
    print(f"\n选中版本（共 {len(selected)} 个）：")
    if not selected:
        print("  （无）")
    else:
        head = (
            f"{'pair':<7} {'档':<4} {'file':<32} {'规格':>4} {'margin':>8} "
            f"{'第二margin':>10} {'主窗口':<12} {'冒充者':>6} {'auc':>7}"
        )
        print(head)
        print("-" * len(head))
        for item in selected:
            sec_str = "-" if item["second_margin"] is None else f"{item['second_margin']:+.4f}"
            mw = item["main_window"]
            print(
                f"{item['pair']:<7} {item['bin']:<4} {item['file']:<32} {item['spec']:02d}   "
                f"{item['margin']:>+8.4f} {sec_str:>10} {mw['window']:<12} "
                f"{mw['impostor']:>6} {item['auc']:>7.3f}"
            )

    sf = result["shortfall"]
    sf_str = "，".join(f"{name}={sf[name]}" for name in BIN_NAMES)
    print(f"\n缺口：{sf_str}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="挑选并组装冒充 margin 难度曲线数据与会话计划")
    ap.add_argument("--cand", required=True, help="候选目录（含 candidates.jsonl 与候选 pkl）")
    ap.add_argument("--out", required=True, help="输出数据目录（拷入 pkl 与 summary.json）")
    ap.add_argument("--plans-dir", required=True, help="会话计划 JSONL 输出目录")
    ap.add_argument("--per-bin", type=int, default=8, help="每档最多挑选个数（默认 8）")
    ap.add_argument("--plan-prefix", default="trapcurve", help="计划文件名前缀（默认 trapcurve）")
    ap.add_argument("--dry-run", action="store_true", help="只打印各档池子、选中清单和缺口，不复核也不写文件")
    ap.add_argument("--force", action="store_true", help="允许写入非空输出目录或覆盖已有计划文件")
    args = ap.parse_args(argv)

    if args.per_bin < 0:
        raise SystemExit(f"--per-bin 不能为负数：{args.per_bin}")

    cand_dir = Path(args.cand)
    out_dir = Path(args.out)
    plans_dir = Path(args.plans_dir)

    records = load_candidates(cand_dir)
    result = select_curve(records, args.per_bin)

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

    plan_paths = {short: plans_dir / f"{args.plan_prefix}_{short}_white.jsonl" for short in CURVE_EDITORS}
    if not args.force:
        existing_plans = [p for p in plan_paths.values() if p.exists()]
        if existing_plans:
            names = "，".join(str(p) for p in existing_plans)
            raise SystemExit(f"计划文件已存在（加 --force 允许覆盖）：{names}")

    # 全部复核通过后才开始写盘
    selected = result["selected"]
    for entry in selected:
        verify_curve(entry, cand_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    for entry in selected:
        shutil.copy2(cand_dir / entry["file"], out_dir / entry["file"])

    summary = {
        "rules": {
            "per_bin": args.per_bin,
            "r": 1,
            "disguised": 0,
            "decoy_impostor": 0,
            "disguise_max": DISGUISE_MAX,
            "strong_margin": STRONG_MARGIN,
            "margin_verify_tol": MARGIN_VERIFY_TOL,
            "bins": [
                {"name": name, "low": lo, "high": hi, "midpoint": mid}
                for name, lo, hi, mid in BINS
            ],
        },
        "n_ok_candidates": len(records),
        "pool_counts": result["pool_counts"],
        "shortfall": result["shortfall"],
        "versions": selected,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    plans_dir.mkdir(parents=True, exist_ok=True)
    for short, model in CURVE_EDITORS.items():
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
