"""汇总 GPT-2 small IOI 找头与补充核对结果并打印预注册判定。

用法示例：
  UV_CACHE_DIR=/private/tmp/uv-cache-wspb uv run python scripts/analyze_ioi.py
  UV_CACHE_DIR=/private/tmp/uv-cache-wspb uv run python scripts/analyze_ioi.py --runs runs/ioi --out runs/ioi_summary.txt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path
from statistics import median
from typing import Any

from wspb.ioi import K, REFERENCE_SET, WANG_CLASSES, head_str, head_wang_class, parse_head
from wspb.ioi.pairs import Item, pair_items
from wspb.ioi.verdicts import (
    C0_RATIO_MIN,
    I2_BACKUP_GAIN_MIN,
    I2_R_MIN,
    K1_PREDICTED_GROUPS,
    K2_N_RUNS,
    PREREG_CPU_SHA256,
    PREREG_SHA256,
    Verdict,
    check_c0,
    check_i1,
    check_i2,
    check_k1,
    check_k2,
    check_k3a,
    check_k3b,
    check_m1,
    check_m2,
    check_m3,
    check_m4,
    check_m5,
    paper_wording_branch,
    protect_category,
)

ROOT = Path(__file__).resolve().parents[1]
MISSING = "（缺数据）"

WANG_CLASS_ORDER: tuple[str, ...] = (
    "name_mover",
    "backup_name_mover",
    "negative_name_mover",
    "s_inhibition",
    "induction",
    "duplicate_token",
    "previous_token",
)

METHOD_ORDER: tuple[tuple[str, int], ...] = (
    ("scan_topk", K),
    ("scan_greedy", K),
    ("weight_score", K),
    ("group_split", K),
    ("group_split", 2 * K),
    ("group_split", 4 * K),
)
METHOD_RUN_KEYS = {
    (method, s, seed)
    for method, s in METHOD_ORDER
    for seed in (range(10) if method == "group_split" else (None,))
}


def _fmt(val: float | int | None, digits: int = 4) -> str:
    if val is None:
        return "-"
    if isinstance(val, int):
        return str(val)
    return f"{float(val):.{digits}f}"


def _fmt_signed(val: float | None, digits: int = 4) -> str:
    if val is None:
        return "-"
    return f"{float(val):+.{digits}f}"


def _fmt_q(val: float | int | None) -> str:
    if val is None:
        return "-"
    fv = float(val)
    if fv.is_integer():
        return str(int(fv))
    return f"{fv:.1f}"


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _load_methods(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no} JSON 解析失败: {exc}") from exc
    return rows


def _recall_counts(final_set: list[str]) -> dict[str, tuple[int, int]]:
    picked = {parse_head(h) for h in final_set}
    ref_set = set(REFERENCE_SET)
    out: dict[str, tuple[int, int]] = {"G": (len(picked & ref_set), len(ref_set))}
    for cls_name in WANG_CLASS_ORDER:
        cls_set = set(WANG_CLASSES[cls_name])
        out[cls_name] = (len(picked & cls_set), len(cls_set))
    return out


def _format_recall_single(final_set: list[str]) -> str:
    counts = _recall_counts(final_set)
    parts = [f"G={counts['G'][0]}/{counts['G'][1]}"]
    for cls_name in WANG_CLASS_ORDER:
        hits, total = counts[cls_name]
        parts.append(f"{cls_name}={hits}/{total}")
    return "，".join(parts)


def _format_recall_multi(rows: list[dict[str, Any]]) -> str:
    all_counts = [_recall_counts(list(r.get("final_set") or [])) for r in rows]
    parts = []
    for key in ("G", *WANG_CLASS_ORDER):
        hits = [c[key][0] for c in all_counts]
        total = all_counts[0][key][1]
        parts.append(f"{key}={_fmt_q(median(hits))}/{total}({min(hits)}-{max(hits)})")
    return "，".join(parts)


def _format_cpu_prereg(path: Path) -> list[str]:
    actual = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    status = "一致" if actual == PREREG_CPU_SHA256 else "不一致" if actual else "文件不存在"
    return [
        "== 补充核对预注册文件 sha256 校验 ==",
        f"文件：{path}",
        f"预期：{PREREG_CPU_SHA256}",
        f"实测：{actual or '-'}",
        f"结论：{status}",
        "",
    ]


def _verdict_line(code: str, verdict: Verdict) -> str:
    return f"{code} {verdict.status} | {verdict.reason}"


def _format_protect(data: dict[str, Any] | None) -> list[str]:
    lines = ["== 8. K1 保护区 =="]
    if data is None:
        return lines + ["未运行", _verdict_line("K1", check_k1({}))]

    lines.append(
        f"干净 CE={_fmt(data['ce_clean'])} nats | 整套前向={data.get('n_passes', '-')} 次"
        f" | 批前向={data.get('n_forwards', '-')} 次 | 总用时={_fmt(data.get('seconds'))}s"
    )
    lines.append("方法 | s | 分位中位 | 归类 | ΔCE(P)/ΔCE(G) 中位")
    groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in data["review_sets"]:
        if "method" in row and not row.get("describe_only"):
            groups[(row["method"], row["s"])].append(row)

    medians = {}
    for method, s in METHOD_ORDER:
        rows = groups[(method, s)]
        percentiles = [row["percentile"] for row in rows if row.get("percentile") is not None]
        ratios = [row["delta_ce_over_g"] for row in rows if row.get("delta_ce_over_g") is not None]
        group_median = median(percentiles) if percentiles and len(percentiles) == len(rows) else None
        group_keys = {(method, s, row.get("seed")) for row in rows}
        expected_keys = {key for key in METHOD_RUN_KEYS if key[:2] == (method, s)}
        if (method, s) in K1_PREDICTED_GROUPS and len(rows) == len(expected_keys) and group_keys == expected_keys:
            medians[(method, s)] = group_median
        ratio = median(ratios) if ratios and len(ratios) == len(rows) else None
        lines.append(f"{method} | {s} | {_fmt(group_median)} | {protect_category(group_median)} | {_fmt(ratio)}")

    for row in data["review_sets"]:
        if "label" in row:
            label = row["label"]
            suffix = "（只描述）" if row.get("describe_only") else ""
            percentile = row.get("percentile")
            percentile_text = _fmt(percentile) if percentile is not None else "—（无同大小随机参照）"
            lines.append(
                f"{label}{suffix} | ΔCE={_fmt_signed(row['delta_ce'])} nats | 分位={percentile_text}"
                f" | ΔCE(P)/ΔCE(G)={_fmt(row.get('delta_ce_over_g'))}"
            )
    lines.append("方法运行 | 头集 | ΔCE (nats) | 分位 | ΔCE(P)/ΔCE(G)")
    for method, s in METHOD_ORDER:
        for row in groups[(method, s)]:
            source = f"{method} s={s} seed={row.get('seed')}"
            lines.append(
                f"{source} | [{', '.join(row['heads'])}] | {_fmt_signed(row['delta_ce'])}"
                f" | {_fmt(row.get('percentile'))} | {_fmt(row.get('delta_ce_over_g'))}"
            )
    verdict = check_k1(medians)
    if data.get("smoke"):
        verdict = Verdict("无从判定", "冒烟随机样本数少于预注册要求。")
    lines.append(_verdict_line("K1", verdict))
    return lines


def _format_heldout(data: dict[str, Any] | None) -> list[str]:
    lines = ["== 9. K2 留出复核 =="]
    if data is None:
        return lines + ["未运行", _verdict_line("K2", check_k2(None, None, None))]

    ld_clean, delta_g = data["ld_clean"], data["delta_g"]
    c0_threshold = C0_RATIO_MIN * ld_clean
    c0 = "通过" if delta_g >= c0_threshold else "未通过"
    lines.append(
        f"LD̄_留出(∅)={_fmt(ld_clean)} | Δ_留出(G)={_fmt(delta_g)}"
        f" | C0 {c0}（阈值 {_fmt(c0_threshold)}） | 留出达标阈值={_fmt(data['delta_star'])}"
    )
    for key in ("names", "places", "objects", "templates"):
        if key in data:
            lines.append(f"{key}（{len(data[key])}）：{' / '.join(data[key])}")
    lines.append("来源 | 头集 | Δ_留出 | 留出仍成立")
    eligible = []
    for row in data["review_sets"]:
        if "method" in row:
            source = f"{row['method']} s={row['s']} seed={row['seed']}"
            if not row.get("describe_only"):
                eligible.append(row)
        else:
            source = row["label"]
        if row.get("describe_only"):
            source += "（只描述）"
        lines.append(
            f"{source} | [{', '.join(row['heads'])}] | {_fmt(row['delta'])}"
            f" | {'是' if row['retained'] else '否'}"
        )
    n_success = sum(row["retained"] for row in eligible)
    keys = {(row["method"], row["s"], row["seed"]) for row in eligible}
    has_all_runs = len(eligible) == K2_N_RUNS and keys == METHOD_RUN_KEYS
    retained_fraction = n_success / K2_N_RUNS if has_all_runs else None
    lines.append(f"预注册的原方法运行达标数：{n_success}/{len(eligible)}（应有 {K2_N_RUNS} 次）")
    lines.append(_verdict_line("K2", check_k2(delta_g, ld_clean, retained_fraction)))
    return lines


def _format_pairs(paths: list[Path], delta_star: float | None) -> list[str]:
    lines = ["== 10. K3 双头穷举 =="]
    if not paths:
        return lines + ["未运行", _verdict_line("K3a", check_k3a(None)), _verdict_line("K3b", check_k3b(None))]

    items = pair_items()
    item_indices = {item: index for index, item in enumerate(items)}
    ld_by_item: dict[Item, float] = {}
    n_duplicates = 0
    n_invalid = 0
    n_misplaced = 0
    n_metadata_mismatches = 0
    metadata = None
    has_smoke = False
    for path in paths:
        match = re.fullmatch(r"shard_(\d+)_of_(\d+)\.jsonl", path.name)
        index, count = map(int, match.groups()) if match else (-1, 0)
        with path.open("rb") as shard:
            for line_no, raw in enumerate(shard, start=1):
                if not raw.strip():
                    continue
                try:
                    row = json.loads(raw)
                    heads = tuple(sorted(map(parse_head, row["heads"])))
                    ld = float(row["ld"])
                    split_lds = (float(row["ld_abba"]), float(row["ld_baba"]))
                    if heads not in item_indices or not all(map(math.isfinite, (ld, *split_lds))):
                        raise ValueError("头集或 LD 无效")
                except (KeyError, TypeError, ValueError, AttributeError) as exc:
                    if n_invalid == 0:
                        lines.append(f"首个无效记录：{path.name}:{line_no}（{exc}）")
                    n_invalid += 1
                    continue
                if not 0 <= index < count or item_indices[heads] % count != index:
                    n_misplaced += 1
                row_metadata = tuple(row.get(key) for key in (
                    "repo", "revision", "device", "torch_version", "transformers_version",
                    "torch_num_threads", "smoke",
                ))
                if metadata is None:
                    metadata = row_metadata
                elif metadata != row_metadata:
                    n_metadata_mismatches += 1
                has_smoke |= row.get("smoke") is True
                if heads in ld_by_item:
                    n_duplicates += 1
                else:
                    ld_by_item[heads] = ld

    n_missing = len(items) - len(ld_by_item)
    lines.append(
        f"分片 {len(paths)} 个 | 已读 {len(ld_by_item)}/{len(items)} 个应有项"
        f" | 缺项 {n_missing} | 重复 {n_duplicates} | 无效 {n_invalid}"
    )
    if n_misplaced:
        lines.append(f"有 {n_misplaced} 个头集与文件名指定的分片不符。")
    if n_metadata_mismatches:
        lines.append(f"有 {n_metadata_mismatches} 条记录与首条记录的运行元数据不一致。")
    if has_smoke:
        lines.append("分片含冒烟记录。")
    if n_missing or n_duplicates or n_invalid or n_misplaced or n_metadata_mismatches or has_smoke:
        return lines + [_verdict_line("K3a", check_k3a(None)), _verdict_line("K3b", check_k3b(None))]

    clean = ld_by_item[()]
    deltas = {heads: clean - ld for heads, ld in ld_by_item.items()}
    pairs = sorted((heads for heads in items if len(heads) == 2), key=lambda heads: (-deltas[heads], heads))
    interactions = {
        (a, b): deltas[(a, b)] - deltas[(a,)] - deltas[(b,)] for a, b in pairs
    }
    s_inhibition_fraction = None
    lines.append(f"LD̄(∅)={_fmt(clean)} | 全部头对 {len(pairs)} 个")
    if delta_star is None or not math.isfinite(delta_star):
        lines.append("缺少主提示集 Δ*，无法筛选达标头对。")
    else:
        hits = [heads for heads in pairs if deltas[heads] >= delta_star]
        s_heads = set(WANG_CLASSES["s_inhibition"])
        n_s = sum(not s_heads.isdisjoint(heads) for heads in hits)
        if hits:
            s_inhibition_fraction = n_s / len(hits)
        lines.append(
            f"Δ ≥ Δ*={_fmt(delta_star)} 的头对 {len(hits)} 个"
            f" | 含 S 抑制头 {n_s}/{len(hits)}（比例 {_fmt(s_inhibition_fraction)}）"
        )
        lines.append("达标前 20 对（按 Δ 降序） | Δ | 交互 I")
        for rank, heads in enumerate(hits[:20], start=1):
            lines.append(
                f"{rank:>2d}. {', '.join(map(head_str, heads))} | {_fmt(deltas[heads])}"
                f" | {_fmt_signed(interactions[heads])}"
            )

    greedy_pair = ((3, 0), (8, 6))
    lines.append(f"{{8.6, 3.0}} 名次 {pairs.index(greedy_pair) + 1}/{len(pairs)} | Δ={_fmt(deltas[greedy_pair])}")
    g_interactions = [interactions[pair] for pair in combinations(sorted(REFERENCE_SET), 2)]
    g_median = median(g_interactions)
    lines.append(
        f"G 内部 {len(g_interactions)} 对的交互 | 中位={_fmt_signed(g_median)}"
        f" | 最小={_fmt_signed(min(g_interactions))} | 最大={_fmt_signed(max(g_interactions))}"
        f" | I > 0 的头对={sum(value > 0 for value in g_interactions)}"
    )
    lines.append("Wang 各类之间的交互中位")
    lines.append("类别 | " + " | ".join(WANG_CLASS_ORDER))
    for row_class in WANG_CLASS_ORDER:
        row_values = []
        for col_class in WANG_CLASS_ORDER:
            first, second = WANG_CLASSES[row_class], WANG_CLASSES[col_class]
            class_pairs = combinations(first, 2) if row_class == col_class else product(first, second)
            values = [interactions[tuple(sorted(pair))] for pair in class_pairs]
            row_values.append(_fmt_signed(median(values)))
        lines.append(f"{row_class} | " + " | ".join(row_values))
    lines.append(_verdict_line("K3a", check_k3a(s_inhibition_fraction)))
    lines.append(_verdict_line("K3b", check_k3b(g_median)))
    return lines


def _format_qcomp(data: dict[str, Any] | None) -> list[str]:
    lines = ["== 11. M5 Q 组合分 =="]
    if data is None:
        return lines + ["未运行", _verdict_line("M5", check_m5(None, None))]
    top = data["ranking"][:K]
    heads = set(map(parse_head, top))
    n_s = len(heads.intersection(WANG_CLASSES["s_inhibition"]))
    n_induction = len(heads.intersection(WANG_CLASSES["induction"]))
    lines.append(f"读者：{', '.join(data['readers'])}")
    lines.append(f"前 {K} 个头：{', '.join(top)} | S 抑制头 {n_s} 个 | 归纳头 {n_induction} 个")
    result = data.get("result")
    if result is None:
        lines.append("Q 组合分验证：未运行")
        verdict = check_m5(None, None)
    else:
        lines.append(
            f"验证阶段={result['stage']} | 查询数={result['n_queries']} | Δ={_fmt(result['final_delta'])}"
            f" | 最后集合=[{', '.join(result['final_set'])}]"
        )
        verdict = check_m5(result["success"], result["n_queries"])
    lines.append(_verdict_line("M5", verdict))
    return lines


def format_report(
    runs_dir: Path,
    prereg_path: Path = ROOT / "prereg/2026-11-27_ioi.md",
    prereg_cpu_path: Path = ROOT / "prereg/2026-11-28_cpu.md",
    *,
    pair_reference_path: Path | None = None,
) -> str:
    """读取 runs_dir 下的全部 IOI 实验输出并生成分节报表文本。"""
    cpu_prereg = _format_cpu_prereg(prereg_cpu_path)
    ref = _load_json(runs_dir / "reference.json")
    copy_data = _load_json(runs_dir / "copy_scores.json")
    methods_rows = _load_methods(runs_dir / "methods.jsonl")
    partial = _load_json(runs_dir / "partial.json")
    backup = _load_json(runs_dir / "backup.json")
    zero = _load_json(runs_dir / "zero.json")

    lines: list[str] = []

    # 预计算判定，供第 0 节（C0）和第 6 节统一使用
    ld_clean = None if ref is None else ref.get("ld_clean")
    delta_g = None if ref is None else ref.get("delta_g")
    v_c0 = check_c0(delta_g, ld_clean)

    # ---- 节 0：设置（含 C0） ----
    lines.append("== 0. 设置与 C0 检查 ==")
    if ref is None:
        lines.append(MISSING)
    else:
        ratio_c0 = (
            None
            if (delta_g is None or ld_clean is None or ld_clean == 0)
            else float(delta_g) / float(ld_clean)
        )
        lines.append(
            f"模型：{ref.get('repo')} @ {ref.get('revision')} | 设备：{ref.get('device')} | "
            f"torch={ref.get('torch_version')} | transformers={ref.get('transformers_version')}"
        )
        lines.append(
            f"规模：H={ref.get('H')}，k={ref.get('k')}，N={ref.get('N')}，"
            f"目标比例={ref.get('target_fraction')}，预算={ref.get('query_budget')}"
        )
        lines.append(
            f"词表筛后：names={ref.get('n_names')}，places={ref.get('n_places')}，objects={ref.get('n_objects')}"
        )
        lines.append(
            f"基线与参考集：LD̄(∅)={_fmt(ld_clean)}（IO>S={_fmt(ref.get('io_beats_s_rate'))}），"
            f"LD̄(G)={_fmt(ref.get('ld_g'))}，Δ(G)={_fmt(delta_g)}，Δ*={_fmt(ref.get('delta_star'))}，"
            f"Δ(G)/LD̄(∅)={_fmt(ratio_c0)}"
        )
        lines.append(
            f"开销：单次查询={_fmt(ref.get('single_query_seconds'), 3)}s，"
            f"参照集均值前向={ref.get('n_mean_forwards')} 次"
            f"（{_fmt(ref.get('mean_forward_seconds'), 3)}s）"
        )
    lines.append(f"C0 {v_c0.status} | {v_c0.reason}")
    lines.append("")

    # ---- 节 1：方法对比 ----
    lines.append("== 1. 方法对比 ==")
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in methods_rows:
        grouped[(str(row["method"]), int(row["s"]))].append(row)

    if not grouped:
        lines.append(MISSING)
    else:
        lines.append("方法 | s | 运行 | 成功 | 成功查询中位 | 最小 | 最大 | stage")
        ordered_keys = list(METHOD_ORDER) + sorted(
            k_pair for k_pair in grouped if k_pair not in METHOD_ORDER
        )
        for key in ordered_keys:
            rows = grouped.get(key)
            if not rows:
                continue
            method_name, s_val = key
            succ_rows = [r for r in rows if r.get("success")]
            succ_qs = [int(r["n_queries"]) for r in succ_rows]
            q_med = median(succ_qs) if succ_qs else None
            q_min = min(succ_qs) if succ_qs else None
            q_max = max(succ_qs) if succ_qs else None
            stages = sorted({str(r["stage"]) for r in rows if r.get("stage") is not None})
            stage_str = ",".join(stages) if stages else "-"
            lines.append(
                f"{method_name} | {s_val} | {len(rows)} | {len(succ_rows)} | "
                f"{_fmt_q(q_med)} | {_fmt_q(q_min)} | {_fmt_q(q_max)} | {stage_str}"
            )

        lines.append("")
        lines.append("各方法最后集合与 Wang et al. 召回：")
        for key in ordered_keys:
            rows = grouped.get(key)
            if not rows:
                continue
            method_name, s_val = key
            if len(rows) == 1:
                r = rows[0]
                fset = list(r.get("final_set") or [])
                lines.append(
                    f"  {method_name} (s={s_val}) | success={r.get('success')}，"
                    f"q={r.get('n_queries')}，Δ={_fmt(r.get('final_delta'))} | "
                    f"P=[{', '.join(fset)}]"
                )
                lines.append(f"    召回：{_format_recall_single(fset)}")
            else:
                lines.append(
                    f"  {method_name} (s={s_val}) | 全运行召回（中位(最小-最大)）："
                    f"{_format_recall_multi(rows)}"
                )
                succ_rows = [r for r in rows if r.get("success")]
                if succ_rows:
                    lines.append(
                        f"    成功运行召回（{len(succ_rows)}/{len(rows)}）："
                        f"{_format_recall_multi(succ_rows)}"
                    )
                for r in sorted(rows, key=lambda x: -1 if x.get("seed") is None else int(x["seed"])):
                    fset = list(r.get("final_set") or [])
                    g_hit, g_tot = _recall_counts(fset)["G"]
                    lines.append(
                        f"    seed={r.get('seed')}: success={r.get('success')}，"
                        f"q={r.get('n_queries')}，Δ={_fmt(r.get('final_delta'))}，"
                        f"G={g_hit}/{g_tot}，P=[{', '.join(fset)}]"
                    )
    lines.append("")

    # ---- 节 2：D1 部分消融曲线 ----
    lines.append("== 2. D1 部分消融曲线 ==")
    if partial is None:
        lines.append(MISSING)
    else:
        lines.append(
            f"Δ(G)={_fmt(partial.get('delta_g'))} | "
            f"单头降幅之和={_fmt(partial.get('sum_single_delta'))} | "
            f"可加性比={_fmt(partial.get('additivity_ratio'))} | "
            f"前向次数={partial.get('n_forwards')}"
        )
        lines.append("j | 子集数/总数 | ρ中位 | ρ最小 | ρ最大 | Δ中位")
        by_j = partial.get("by_j") or {}
        for j_key in sorted(by_j.keys(), key=int):
            item = by_j[j_key]
            lines.append(
                f"{item['j']} | {item['n_subsets']}/{item['n_total']} | "
                f"{_fmt(item.get('rho_median'))} | {_fmt(item.get('rho_min'))} | "
                f"{_fmt(item.get('rho_max'))} | {_fmt(item.get('delta_median'))}"
            )
        lines.append("参考集 G 单头降幅：")
        for item in partial.get("single_heads") or []:
            h_cls = head_wang_class(parse_head(item["head"])) or "-"
            lines.append(
                f"  {item['head']:>5s} ({h_cls}) | Δ={_fmt_signed(item.get('delta'))} | "
                f"ρ={_fmt_signed(item.get('rho'))}"
            )
        lines.append("名字搬运头（NM）全部 7 个非空子集：")
        for item in partial.get("nm_subsets") or []:
            heads_txt = ", ".join(item["heads"])
            lines.append(
                f"  [{heads_txt}] | Δ={_fmt_signed(item.get('delta'))} | ρ={_fmt_signed(item.get('rho'))}"
            )
    lines.append("")

    # ---- 节 3：D2 备份补位 ----
    lines.append("== 3. D2 备份补位 ==")
    d2_cells: list[tuple[float | None, float | None]] | None = None
    if backup is None:
        lines.append(MISSING)
    else:
        lines.append(
            f"总前向次数={backup.get('total_n_forwards')}，新增参照集均值前向={backup.get('total_n_mean_forwards')}"
        )
        lines.append("种子 | 顺序 | LD̄(∅) | Δ(NM) | DE(NM) | R | 备份头ΔDLA | 达标")
        by_seed = backup.get("by_seed") or {}
        d2_cells = []
        for s_seed in backup.get("seeds") or sorted(by_seed.keys(), key=int):
            seed_entry = by_seed.get(str(s_seed))
            if not seed_entry:
                continue
            splits = seed_entry.get("splits") or {}
            for order in ("ABBA", "BABA"):
                sp = splits.get(order)
                if not sp:
                    continue
                r_val = sp.get("R")
                gain = sp.get("backup_dla_gain")
                d2_cells.append((r_val, gain))
                ok = (
                    r_val is not None
                    and gain is not None
                    and float(r_val) >= I2_R_MIN
                    and float(gain) > I2_BACKUP_GAIN_MIN
                )
                lines.append(
                    f"{s_seed} | {order} | {_fmt(sp.get('ld_clean'))} | "
                    f"{_fmt(sp.get('delta_nm'))} | {_fmt(sp.get('de_nm'))} | "
                    f"{_fmt(r_val)} | {_fmt_signed(gain)} | {'是' if ok else '否'}"
                )

        # 主提示集（seed 0）逐头 DLA 表
        main_entry = by_seed.get("0")
        if main_entry and "splits" in main_entry:
            abba_heads = {
                item["head"]: item
                for item in (main_entry["splits"].get("ABBA", {}).get("per_head") or [])
            }
            baba_heads = {
                item["head"]: item
                for item in (main_entry["splits"].get("BABA", {}).get("per_head") or [])
            }
            head_order = [
                item["head"]
                for item in (main_entry["splits"].get("ABBA", {}).get("per_head") or [])
            ]
            lines.append("")
            lines.append("主提示集（seed 0）逐头 DLA（干净 / 消融 NM 后 / 增量）：")
            lines.append("角色 | 头 | ABBA干净 | ABBA消融后 | ABBA增量 | BABA干净 | BABA消融后 | BABA增量")
            for h_name in head_order:
                a = abba_heads.get(h_name, {})
                b = baba_heads.get(h_name, {})
                role = a.get("role") or b.get("role") or "-"
                lines.append(
                    f"{role} | {h_name} | {_fmt_signed(a.get('dla_clean'))} | "
                    f"{_fmt_signed(a.get('dla_after_nm'))} | {_fmt_signed(a.get('dla_diff'))} | "
                    f"{_fmt_signed(b.get('dla_clean'))} | {_fmt_signed(b.get('dla_after_nm'))} | "
                    f"{_fmt_signed(b.get('dla_diff'))}"
                )
    lines.append("")

    # ---- 节 4：D3 清零敏感性 ----
    lines.append("== 4. D3 清零敏感性 ==")
    if zero is None:
        lines.append(MISSING)
    else:
        lines.append(
            f"Δ_zero(G)={_fmt(zero.get('delta_g_zero'))}（LD̄(∅)={_fmt(zero.get('ld_clean'))}，"
            f"LD̄_zero(G)={_fmt(zero.get('ld_g_zero'))}） | 前向次数={zero.get('n_forwards')}"
        )
        p_val = zero.get("spearman_pvalue")
        p_str = "-" if p_val is None else f"{float(p_val):.3e}"
        lines.append(
            f"与均值消融单头降幅：Spearman ρ={_fmt(zero.get('spearman_rho'))}"
            f"（p={p_str}），"
            f"前 {zero.get('k', K)} 重合={zero.get('top_k_overlap')}/{zero.get('k', K)}"
            f"（重合：[{', '.join(zero.get('top_k_common') or [])}]）"
        )
        lines.append(f"  清零前 {zero.get('k', K)}：[{', '.join(zero.get('top_k_zero') or [])}]")
        lines.append(f"  均值前 {zero.get('k', K)}：[{', '.join(zero.get('top_k_mean') or [])}]")
        bz = zero.get("backup_zero")
        if bz and bz.get("splits"):
            lines.append("清零版 D2（主提示集两格）：")
            lines.append("顺序 | LD̄(∅) | Δ(NM) | DE(NM) | R | 备份头ΔDLA")
            for order in ("ABBA", "BABA"):
                sp = bz["splits"].get(order)
                if not sp:
                    continue
                lines.append(
                    f"{order} | {_fmt(sp.get('ld_clean'))} | {_fmt(sp.get('delta_nm'))} | "
                    f"{_fmt(sp.get('de_nm'))} | {_fmt(sp.get('R'))} | "
                    f"{_fmt_signed(sp.get('backup_dla_gain'))}"
                )
    lines.append("")

    # ---- 节 5：复制分前 22 个头 ----
    lines.append("== 5. 复制分前 22 个头 ==")
    if copy_data is None:
        lines.append(MISSING)
    else:
        lines.append("名次 | 头 | 复制分(top5) | margin | 负复制分 | Wang类别")
        for item in (copy_data.get("heads") or [])[:22]:
            cls_label = item.get("wang_class") or "-"
            lines.append(
                f"{item['rank']:>2d} | {item['head']:>5s} | {_fmt(item.get('score'))} | "
                f"{_fmt_signed(item.get('margin'))} | {_fmt(item.get('neg_score'))} | {cls_label}"
            )
    lines.append("")

    # ---- 节 6：预注册判定 ----
    lines.append("== 6. 预注册判定 ==")

    # I1
    max_single_rho: float | None = None
    rho6_median: float | None = None
    if partial is not None:
        s_rhos = [
            float(item["rho"])
            for item in (partial.get("single_heads") or [])
            if item.get("rho") is not None
        ]
        if s_rhos:
            max_single_rho = max(s_rhos)
        j6 = (partial.get("by_j") or {}).get("6")
        if j6 is not None and j6.get("rho_median") is not None:
            rho6_median = float(j6["rho_median"])
    v_i1 = check_i1(max_single_rho, rho6_median)

    # I2
    v_i2 = check_i2(d2_cells)

    # M1
    topk_rows = grouped.get(("scan_topk", K)) or []
    v_m1 = (
        check_m1(bool(topk_rows[0]["success"]), int(topk_rows[0]["n_queries"]))
        if topk_rows
        else check_m1(None, None)
    )

    # M2
    gs_k_rows = grouped.get(("group_split", K)) or []
    gs_k_succ = [int(r["n_queries"]) for r in gs_k_rows if r.get("success")]
    gs_k_med = float(median(gs_k_succ)) if gs_k_succ else None
    v_m2 = (
        check_m2(len(gs_k_succ), len(gs_k_rows), gs_k_med)
        if gs_k_rows
        else check_m2(None, None, None)
    )

    # M3
    ws_rows = grouped.get(("weight_score", K)) or []
    v_m3 = (
        check_m3(bool(ws_rows[0]["success"]), int(ws_rows[0]["n_queries"]))
        if ws_rows
        else check_m3(None, None)
    )

    # M4
    gs_4k_rows = grouped.get(("group_split", 4 * K)) or []
    gs_4k_succ = [int(r["n_queries"]) for r in gs_4k_rows if r.get("success")]
    gs_4k_med = float(median(gs_4k_succ)) if gs_4k_succ else None
    v_m4 = check_m4(
        len(gs_k_succ) if gs_k_rows else None,
        gs_k_med,
        len(gs_4k_succ) if gs_4k_rows else None,
        gs_4k_med,
        n_runs_k=len(gs_k_rows),
        n_runs_4k=len(gs_4k_rows),
    )

    for code, verdict in (
        ("C0", v_c0),
        ("I1", v_i1),
        ("I2", v_i2),
        ("M1", v_m1),
        ("M2", v_m2),
        ("M3", v_m3),
        ("M4", v_m4),
    ):
        lines.append(f"{code} {verdict.status} | {verdict.reason}")

    lines.append("")
    lines.append(f"写稿口径：{paper_wording_branch(v_i1)}")
    if v_c0.status == "不成立":
        lines.append("提示（C0 不成立）：写稿时 C2 的这句话改成只报部分消融曲线，不报方法对比。")
    lines.append("")

    # ---- 节 7：预注册文件 sha256 校验 ----
    lines.append("== 7. 预注册文件 sha256 校验 ==")
    lines.append(f"文件：{prereg_path}")
    lines.append(f"预期：{PREREG_SHA256}")
    if not prereg_path.is_file():
        lines.append("实测：文件不存在")
        lines.append("结论：无法校验（文件不存在）")
    else:
        actual = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
        matched = actual == PREREG_SHA256
        lines.append(f"实测：{actual}")
        lines.append(f"结论：{'一致' if matched else '不一致'}")

    pair_paths = sorted((runs_dir / "pairs").glob("shard_*_of_*.jsonl"))
    pair_delta_star = None if ref is None else ref.get("delta_star")
    if pair_paths and pair_delta_star is None and pair_reference_path is not None:
        pair_reference = _load_json(pair_reference_path)
        if pair_reference is not None:
            pair_delta_star = pair_reference.get("delta_star")
    supplemental = (
        _format_protect(_load_json(runs_dir / "protect.json")),
        _format_heldout(_load_json(runs_dir / "heldout.json")),
        _format_pairs(pair_paths, pair_delta_star),
        _format_qcomp(_load_json(runs_dir / "qcomp.json")),
    )
    legacy_report = "\n".join(lines) + "\n"
    supplemental_report = "\n\n".join("\n".join(section) for section in supplemental)
    return "\n".join(cpu_prereg) + "\n" + legacy_report + "\n" + supplemental_report + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs/ioi", help="IOI 输出目录")
    parser.add_argument(
        "--out",
        type=Path,
        help="汇总路径（默认 runs/ioi_summary.txt；自定义 --runs 时写入该目录）",
    )
    parser.add_argument(
        "--prereg",
        type=Path,
        default=ROOT / "prereg/2026-11-27_ioi.md",
        help="预注册文件路径",
    )
    parser.add_argument(
        "--prereg-cpu", type=Path, default=ROOT / "prereg/2026-11-28_cpu.md",
        help="补充核对预注册文件路径",
    )
    parser.add_argument(
        "--pair-reference", type=Path, default=ROOT / "runs/ioi/reference.json",
        help="穷举目录里没有 reference.json 时，读取此文件的主提示集 Δ*",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    report = format_report(
        args.runs, prereg_path=args.prereg, prereg_cpu_path=args.prereg_cpu,
        pair_reference_path=args.pair_reference,
    )
    default_runs = (ROOT / "runs/ioi").resolve()
    report_dir = default_runs.parent if args.runs.resolve() == default_runs else args.runs
    out = args.out or report_dir / "ioi_summary.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
