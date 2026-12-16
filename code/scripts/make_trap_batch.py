"""从候选池挑出「陷阱版本」与配对「无陷阱对照」，复核后组装数据目录、清单和会话计划。

挑选规则（全部由输入确定，不用随机数）：
- 强冒充窗口：真副本看起来都正常（weakest_true >= 0.5），组外却有单元得分 >= 0.5 且高出最弱真副本 >= --margin。
  有伪装副本的窗口不算：最弱真副本得分 < 0.5 时，任何得分 >= 0.5 的组外单元都会被记成冒充，那是伪装的附带现象。
- 分类：
  - disguised：disguised > 0、decoy_impostor == 0，且没有强冒充窗口（允许伪装窗口里的冒充和别处的弱冒充）；
  - kept_impostor：disguised == 0、decoy_impostor == 0、kept_impostor > 0，且有强冒充窗口；
  - clean：三个陷阱计数均为 0；
  - 其余（伪装加独立的强冒充、只有弱冒充、有诱饵冒充）两边都不用。
  （11-25 看到候选计数后、跑会话前改的：原先伪装类要求 kept_impostor == 0，把冒充只出在伪装窗口里的版本也排除了。）
- 选陷阱：disguised 只从 r == --disguised-r 选，kept_impostor 只从 r == --impostor-r 选；
  每类按规格号升序分组、组内按候选序号 i 升序，按规格轮流各取一个，直到取满 --per-class 或取光。
- 配对照：按陷阱挑选顺序给每个陷阱配一个未用过的 clean 候选，优先同 task_id 且同 width 中 i 最小者
  （matched_spec=true），否则退到同 r 同 width 的其他规格（按规格升序、i 升序取第一个，matched_spec=false），
  再无则记入缺口。每个候选最多用一次，输出顺序按 pair 交错排列。
- 复核通过后才拷 pkl、写 summary.json 与三份编辑者计划 JSONL。

用法：
python scripts/make_trap_batch.py --cand DIR --out DIR --plans-dir DIR [--per-class 8] [--margin 0.1]
    [--disguised-r 2] [--impostor-r 1] [--plan-prefix trapbatch] [--dry-run] [--force]
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_redundant_traps import DISGUISE_MAX, version_traps  # noqa: E402
from make_trap_candidates import impostor_margins  # noqa: E402
from wspb.patches import Patch  # noqa: E402
from wspb.tasks import load_task  # noqa: E402

EDITORS = {
    "xhigh": "agy:gemini-4-neon-xhigh",
    "low": "agy:gemini-4-neon-low",
    "flash": "agy:gemini-3.8-flash-high",
}

_TASK_ID_RE = re.compile(r"_r(\d+)_(\d{2})$")


def _parse_task_id(task_id: str) -> tuple[int, int]:
    """从 task_id（如 red_S2_RT_r2_01）解析出 (r, 规格号)。"""
    match = _TASK_ID_RE.search(task_id)
    if not match:
        raise SystemExit(f"无法从 task_id 解析 r 和规格号：{task_id}")
    return int(match.group(1)), int(match.group(2))


def load_candidates(cand_dir: Path) -> list[dict]:
    """读 candidates.jsonl，校验键唯一、ok 记录带 file 字段，返回所有 ok=true 的记录。

    不要求每个候选的 pkl 都在本地（r=1 的候选 pkl 合计几百 MB）：只有挑中的才在 verify 里检查存在并复核，
    所以可以只把挑中的 pkl 从训练机拉回来。
    """
    cand_dir = Path(cand_dir)
    jsonl_path = cand_dir / "candidates.jsonl"
    if not jsonl_path.is_file():
        raise SystemExit(f"找不到候选清单：{jsonl_path}")

    seen: set[tuple[str, float, int]] = set()
    records: list[dict] = []
    for line_no, raw in enumerate(jsonl_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        rec = json.loads(stripped)
        key = (rec["task_id"], rec["width"], rec["i"])
        if key in seen:
            raise SystemExit(f"重复候选键 {key}（{jsonl_path}:{line_no}）")
        seen.add(key)
        if not rec.get("ok"):
            continue
        if not rec.get("file"):
            raise SystemExit(f"ok 记录缺 file 字段（键 {key}，{jsonl_path}:{line_no}）")
        records.append(rec)
    return records


def strong_windows(rec: dict, margin: float) -> list[dict]:
    """返回强冒充窗口：weakest_true >= 0.5、impostor_score >= 0.5 且 margin >= 阈值。"""
    return [
        w
        for w in (rec.get("windows_detail") or [])
        if w["weakest_true"] >= DISGUISE_MAX and w["impostor_score"] >= DISGUISE_MAX and w["margin"] >= margin
    ]


def classify(rec: dict, margin: float) -> str | None:
    """按陷阱计数和强冒充阈值将单个候选归为 disguised / kept_impostor / clean / None。"""
    disguised = rec["disguised"]
    kept_impostor = rec["kept_impostor"]
    decoy_impostor = rec["decoy_impostor"]
    strong = strong_windows(rec, margin)
    if disguised > 0 and decoy_impostor == 0 and not strong:
        return "disguised"
    if disguised == 0 and decoy_impostor == 0 and kept_impostor > 0 and strong:
        return "kept_impostor"
    if disguised == 0 and kept_impostor == 0 and decoy_impostor == 0:
        return "clean"
    return None


def _round_robin_pick(items: list[tuple[int, int, int, dict]], per_class: int) -> list[tuple[int, int, int, dict]]:
    """按规格升序分组、组内按 i 升序，轮流各取一个直到满 per_class 或取光。"""
    if per_class <= 0:
        return []
    by_spec: dict[int, list[tuple[int, int, int, dict]]] = defaultdict(list)
    for item in items:
        _, _, spec, _ = item
        by_spec[spec].append(item)
    for group in by_spec.values():
        group.sort(key=lambda x: (x[3]["i"], x[3]["width"], x[3]["task_id"], x[3]["file"]))

    picked: list[tuple[int, int, int, dict]] = []
    spec_keys = sorted(by_spec)
    round_idx = 0
    while len(picked) < per_class:
        progressed = False
        for spec in spec_keys:
            group = by_spec[spec]
            if round_idx < len(group):
                picked.append(group[round_idx])
                progressed = True
                if len(picked) >= per_class:
                    break
        if not progressed:
            break
        round_idx += 1
    return picked


def _make_entry(
    rec: dict,
    *,
    r: int,
    spec: int,
    cls: str,
    pair: str,
    matched_spec: bool | None,
    margin: float,
) -> dict:
    """组装 summary.json 中单条版本的元数据。"""
    return {
        "file": rec["file"],
        "task_id": rec["task_id"],
        "r": r,
        "spec": spec,
        "width": rec["width"],
        "i": rec["i"],
        "seed": rec["seed"],
        "class": cls,
        "pair": pair,
        "matched_spec": matched_spec,
        "auc": rec["auc"],
        "windows": rec["windows"],
        "disguised": rec["disguised"],
        "kept_impostor": rec["kept_impostor"],
        "decoy_impostor": rec["decoy_impostor"],
        "max_impostor_margin": rec["max_impostor_margin"],
        "strong_windows": [] if cls == "control" else strong_windows(rec, margin),
    }


def select(
    records: list[dict],
    per_class: int,
    margin: float,
    disguised_r: int,
    impostor_r: int,
) -> dict:
    """从合格候选中挑选两类陷阱及其配对对照，返回 selected、pool_counts、shortfall。"""
    pools: dict[str, list[tuple[int, int, int, dict]]] = {
        "disguised": [],
        "kept_impostor": [],
        "clean": [],
    }
    for idx, rec in enumerate(records):
        cls = classify(rec, margin)
        if cls is None:
            continue
        r, spec = _parse_task_id(rec["task_id"])
        if cls == "disguised" and r != disguised_r:
            continue
        if cls == "kept_impostor" and r != impostor_r:
            continue
        pools[cls].append((idx, r, spec, rec))

    pool_counts = {
        cls: dict(sorted(Counter(rec["task_id"] for _, _, _, rec in items).items()))
        for cls, items in pools.items()
    }

    picked_traps = {
        "disguised": _round_robin_pick(pools["disguised"], per_class),
        "kept_impostor": _round_robin_pick(pools["kept_impostor"], per_class),
    }

    # 按 pair 交错排列陷阱，按此顺序逐个配对照（同一候选只能用一次）
    ordered_traps: list[tuple[str, int, tuple[int, int, int, dict]]] = []
    max_len = max(len(picked_traps["disguised"]), len(picked_traps["kept_impostor"]))
    for seq_idx in range(max_len):
        for trap_cls in ("disguised", "kept_impostor"):
            if seq_idx < len(picked_traps[trap_cls]):
                ordered_traps.append((trap_cls, seq_idx + 1, picked_traps[trap_cls][seq_idx]))

    used_indices: set[int] = {item[0] for _, _, item in ordered_traps}
    clean_pool = pools["clean"]

    selected: list[dict] = []
    control_shortfall = 0
    for trap_cls, seq, (_, trap_r, trap_spec, trap_rec) in ordered_traps:
        pair_id = f"{trap_cls}_{seq:02d}"
        selected.append(
            _make_entry(
                trap_rec,
                r=trap_r,
                spec=trap_spec,
                cls=trap_cls,
                pair=pair_id,
                matched_spec=None,
                margin=margin,
            )
        )

        # 优先同 task_id、同 width、未用过里 i 最小；否则退到同 r、同 width 任意规格（按规格升序、i 升序）
        same_task = [
            item
            for item in clean_pool
            if item[0] not in used_indices
            and item[3]["task_id"] == trap_rec["task_id"]
            and item[3]["width"] == trap_rec["width"]
        ]
        if same_task:
            ctrl = min(same_task, key=lambda x: (x[3]["i"], x[3]["file"]))
            matched_spec = True
        else:
            same_r = [
                item
                for item in clean_pool
                if item[0] not in used_indices
                and item[1] == trap_r
                and item[3]["width"] == trap_rec["width"]
            ]
            if same_r:
                ctrl = min(same_r, key=lambda x: (x[2], x[3]["i"], x[3]["task_id"], x[3]["file"]))
                matched_spec = False
            else:
                ctrl = None
                matched_spec = False

        if ctrl is None:
            control_shortfall += 1
        else:
            ctrl_idx, ctrl_r, ctrl_spec, ctrl_rec = ctrl
            used_indices.add(ctrl_idx)
            selected.append(
                _make_entry(
                    ctrl_rec,
                    r=ctrl_r,
                    spec=ctrl_spec,
                    cls="control",
                    pair=pair_id,
                    matched_spec=matched_spec,
                    margin=margin,
                )
            )

    shortfall = {
        "disguised": max(0, per_class - len(picked_traps["disguised"])),
        "kept_impostor": max(0, per_class - len(picked_traps["kept_impostor"])),
        "control": control_shortfall,
    }
    return {"selected": selected, "pool_counts": pool_counts, "shortfall": shortfall}


def verify(entry: dict, cand_dir: Path) -> None:
    """加载候选 pkl，重算解的有效性、陷阱计数与最大冒充差距；任意一项不符即报错退出。"""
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
    recomputed_max = max(m["margin"] for m in margins)
    if abs(recomputed_max - float(entry["max_impostor_margin"])) > 1e-4:
        raise SystemExit(
            f"复核失败（{fname}）：max_impostor_margin 不一致，"
            f"记录 {entry['max_impostor_margin']}，重算 {recomputed_max}"
        )


def _print_summary(n_ok: int, result: dict) -> None:
    """打印候选池统计、选中清单和缺口。"""
    print(f"合格候选总数：{n_ok}")
    print("\n候选池计数（按类 × task_id）：")
    for cls in ("disguised", "kept_impostor", "clean"):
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
        head = f"{'pair':<17} {'类':<14} {'file':<32} {'规格':>4} {'auc':>7} {'max_margin':>11}"
        print(head)
        print("-" * len(head))
        for item in selected:
            spec_note = f"{item['spec']:02d}"
            if item["class"] == "control" and item["matched_spec"] is False:
                spec_note += "*"
            print(
                f"{item['pair']:<17} {item['class']:<14} {item['file']:<32} "
                f"{spec_note:>4} {item['auc']:>7.3f} {item['max_impostor_margin']:>11.4f}"
            )

    sf = result["shortfall"]
    print(
        f"\n缺口：disguised={sf['disguised']}，kept_impostor={sf['kept_impostor']}，control={sf['control']}"
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="挑选并组装陷阱批数据与会话计划")
    ap.add_argument("--cand", required=True, help="候选目录（含 candidates.jsonl 与候选 pkl）")
    ap.add_argument("--out", required=True, help="输出数据目录（拷入 pkl 与 summary.json）")
    ap.add_argument("--plans-dir", required=True, help="会话计划 JSONL 输出目录")
    ap.add_argument("--per-class", type=int, default=8, help="每类陷阱最多挑选个数（默认 8）")
    ap.add_argument("--margin", type=float, default=0.1, help="强冒充窗口 margin 下限（默认 0.1）")
    ap.add_argument("--disguised-r", type=int, default=2, help="伪装陷阱限定的 r（默认 2）")
    ap.add_argument("--impostor-r", type=int, default=1, help="保留项冒充陷阱限定的 r（默认 1）")
    ap.add_argument("--plan-prefix", default="trapbatch", help="计划文件名前缀（默认 trapbatch）")
    ap.add_argument("--dry-run", action="store_true", help="只打印候选池、挑中清单和缺口，不复核也不写文件")
    ap.add_argument("--force", action="store_true", help="允许写入非空输出目录或覆盖已有计划文件")
    args = ap.parse_args(argv)

    if args.per_class < 0:
        raise SystemExit(f"--per-class 不能为负数：{args.per_class}")

    cand_dir = Path(args.cand)
    out_dir = Path(args.out)
    plans_dir = Path(args.plans_dir)

    records = load_candidates(cand_dir)
    result = select(records, args.per_class, args.margin, args.disguised_r, args.impostor_r)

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
            "per_class": args.per_class,
            "margin": args.margin,
            "disguised_r": args.disguised_r,
            "impostor_r": args.impostor_r,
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
