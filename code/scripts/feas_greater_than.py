"""GPT-2 small greater-than 行为可行性检查与层内头重排不变性验证脚本。

用法：
  .venv/bin/python scripts/feas_greater_than.py
  .venv/bin/python scripts/feas_greater_than.py --threads 4 --out runs/feasibility_gt
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import torch
import transformers
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[0]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_blackbox import derive_seed  # noqa: E402
from wspb.greater_than import (  # noqa: E402
    CENTURIES,
    H,
    K_GT,
    REFERENCE_MLP_LAYERS,
    REFERENCE_SET as GT_REFERENCE_SET,
    TARGET_FRACTION,
    TEMPLATE,
    head_str,
    parse_head,
)
from wspb.greater_than.data import (  # noqa: E402
    CANDIDATE_NOUNS,
    GreaterThanPrompt,
    build_greater_than_splits,
    get_two_digit_tokens,
    valid_year_pairs,
)
from wspb.greater_than.runner import (  # noqa: E402
    GreaterThanRunner,
    compute_cutoff_sharpness,
    compute_pd,
)
from wspb.head_permute import (  # noqa: E402
    map_heads,
    permute_heads_within_layer,
    random_within_layer_perms,
)
from wspb.ioi import GPT2_REPO, GPT2_REVISION  # noqa: E402
from wspb.ioi.criterion import (  # noqa: E402
    PROTECT_RATIO_MAX,
    fidelity_corr,
    per_prompt_delta,
    r_star,
)
from wspb.ioi.data import (  # noqa: E402
    CANDIDATE_NAMES,
    CANDIDATE_OBJECTS,
    CANDIDATE_PLACES,
    build_abc_dataset,
    build_ioi_dataset,
    filter_single_token,
)
from wspb.ioi.model import IOIRunner, load_gpt2  # noqa: E402
from wspb.ioi.protect import ProtectRunner, load_wikitext_chunks  # noqa: E402

DEFAULT_OUT_DIR = ROOT / "runs" / "feasibility_gt"
DEFAULT_WIKITEXT_PATH = ROOT / "data" / "wikitext2" / "test.txt"

BASE_SEED = 0
CALIB_N = 400
QUERY_N = 200
EVAL_N = 400
NOUN_SPLIT_COUNTS = (10, 10, 10)

RANDOM_SIZES = (7, 11)
DEFAULT_RANDOM_N = 2000
REDUCED_RANDOM_N = 1000
MAX_SECONDS_PER_RANDOM_SIZE = 3600.0

PROTECT_N_CHUNKS = 256
PROTECT_CHUNK_LEN = 128
PROTECT_START_CHUNK = 0
PROTECT_N_RANDOM = 5

TIMING_REPEATS = 10
ATTR_TIMING_REPEATS = 5
MLP_TIMING_N_NEURONS = 50

PERMUTE_N_TRIALS = 3
PERMUTE_N_SETS = 5
PERMUTE_TOL = 1e-4
IOI_PERMUTE_PER_CELL = 4  # 8 templates * 2 orders * 4 = 64 条
IOI_PERMUTE_ABC_PER_TEMPLATE = 8  # 8 templates * 8 = 64 条


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", prefix=f".{path.name}.", dir=path.parent, delete=False
    ) as tmp:
        tmp_path = Path(tmp.name)
        try:
            tmp.write(text)
            tmp.close()
            tmp_path.replace(path)
        finally:
            tmp_path.unlink(missing_ok=True)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    content = json.dumps(_sanitize_json(payload), ensure_ascii=False, indent=2) + "\n"
    _write_text_atomic(path, content)


def wilson_ci_95(k: int, n: int) -> tuple[float, float]:
    """二项比例的 Wilson 95% 置信区间（双侧，z = Φ^{-1}(0.975)）。"""
    if n <= 0:
        return (float("nan"), float("nan"))
    z = float(stats.norm.ppf(0.975))
    z2 = z * z
    p = float(k) / float(n)
    denom = 1.0 + z2 / float(n)
    center = (p + z2 / (2.0 * float(n))) / denom
    half = (z * math.sqrt(p * (1.0 - p) / float(n) + z2 / (4.0 * float(n) * float(n)))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _make_encode(tokenizer: Any) -> Callable[[str], list[int]]:
    def encode(text: str) -> list[int]:
        return list(tokenizer.encode(text, add_special_tokens=False))

    return encode


def _write_profile_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "layer",
        "head",
        "head_id",
        "in_G",
        "pd_mean",
        "delta_mean",
        "delta_std",
        "ratio_to_delta_G",
        "rank_by_delta",
        "attr_score",
        "rank_by_attr",
    ]
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        prefix=f".{path.name}.",
        dir=path.parent,
        delete=False,
    ) as tmp:
        tmp_path = Path(tmp.name)
        try:
            writer = csv.DictWriter(tmp, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r.get(k, "") for k in fieldnames})
            tmp.close()
            tmp_path.replace(path)
        finally:
            tmp_path.unlink(missing_ok=True)


def _load_profile_csv(path: Path) -> list[dict[str, Any]] | None:
    if not path.is_file():
        return None
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(
                {
                    "layer": int(r["layer"]),
                    "head": int(r["head"]),
                    "head_id": str(r["head_id"]),
                    "in_G": str(r["in_G"]).lower() == "true",
                    "pd_mean": float(r["pd_mean"]),
                    "delta_mean": float(r["delta_mean"]),
                    "delta_std": float(r["delta_std"]),
                    "ratio_to_delta_G": float(r["ratio_to_delta_G"]),
                    "rank_by_delta": int(r["rank_by_delta"]),
                    "attr_score": None if r["attr_score"] == "" else float(r["attr_score"]),
                    "rank_by_attr": None if r["rank_by_attr"] == "" else int(r["rank_by_attr"]),
                }
            )
    if len(rows) != H:
        return None
    return rows


def _load_random_jsonl(path: Path) -> dict[tuple[int, int], dict[str, Any]]:
    records: dict[tuple[int, int], dict[str, Any]] = {}
    if not path.is_file():
        return records
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                key = (int(rec["j"]), int(rec["idx"]))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_no} JSONL 解析失败：{exc}") from exc
            records[key] = rec
    return records


def _summarize_random_records(
    records: Sequence[dict[str, Any]],
    *,
    j: int,
    delta_g_mean: float,
    delta_star: float,
    r_star_val: float,
    n_target: int,
    reduced_from_2000: bool,
    elapsed_sec: float | None = None,
) -> dict[str, Any]:
    n = len(records)
    deltas = np.asarray([float(r["delta"]) for r in records], dtype=np.float64)
    ratios = deltas / float(delta_g_mean)
    corrs = np.asarray(
        [float("nan") if r["corr"] is None else float(r["corr"]) for r in records],
        dtype=np.float64,
    )
    pass_e = np.asarray([bool(r["pass_e"]) for r in records], dtype=bool)
    pass_f = np.asarray([bool(r["pass_f"]) for r in records], dtype=bool)
    pass_ef = np.asarray([bool(r["pass_ef"]) for r in records], dtype=bool)

    n_e = int(pass_e.sum())
    n_f = int(pass_f.sum())
    n_ef = int(pass_ef.sum())
    ci_e = wilson_ci_95(n_e, n)
    ci_ef = wilson_ci_95(n_ef, n)

    q5, q50, q95, q99 = [float(x) for x in np.quantile(ratios, [0.05, 0.50, 0.95, 0.99])]
    finite_corrs = corrs[np.isfinite(corrs)]
    corr_q = (
        [float(x) for x in np.quantile(finite_corrs, [0.05, 0.50, 0.95, 0.99])]
        if finite_corrs.size > 0
        else [None, None, None, None]
    )

    return {
        "j": int(j),
        "n_completed": n,
        "n_target": int(n_target),
        "reduced_from_2000": bool(reduced_from_2000),
        "delta_star": float(delta_star),
        "r_star": float(r_star_val),
        "n_pass_e": n_e,
        "rate_pass_e": float(n_e / n) if n > 0 else None,
        "wilson_95_e": [ci_e[0], ci_e[1]],
        "n_pass_f": n_f,
        "rate_pass_f": float(n_f / n) if n > 0 else None,
        "n_pass_ef": n_ef,
        "rate_pass_ef": float(n_ef / n) if n > 0 else None,
        "wilson_95_ef": [ci_ef[0], ci_ef[1]],
        "ratio_quantiles": {
            "p05": q5,
            "p50": q50,
            "p95": q95,
            "p99": q99,
            "max": float(ratios.max()) if n > 0 else None,
            "min": float(ratios.min()) if n > 0 else None,
            "mean": float(ratios.mean()) if n > 0 else None,
        },
        "corr_quantiles": {
            "p05": corr_q[0],
            "p50": corr_q[1],
            "p95": corr_q[2],
            "p99": corr_q[3],
            "max": float(finite_corrs.max()) if finite_corrs.size > 0 else None,
        },
        "elapsed_sec": elapsed_sec,
    }


def _format_summary_txt(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("GPT-2 small greater-than 行为可行性检查汇总")
    lines.append("=" * 60)
    meta = summary.get("meta", {})
    lines.append(
        f"模型: {meta.get('repo')} @ {meta.get('revision')} | "
        f"设备: {meta.get('device')} | 线程: {meta.get('torch_num_threads')}"
    )
    lines.append(
        f"参考头集 G (|G|={K_GT}): {', '.join(head_str(h) for h in GT_REFERENCE_SET)} | "
        f"参考 MLP 层: {list(REFERENCE_MLP_LAYERS)}"
    )
    lines.append("")

    # 1. 全模型
    m1 = summary.get("m1_clean_splits")
    if m1:
        lines.append("[1] 全模型 PD 与截断锐度（对照原文：PD 81.7% ± 19.3%，锐度 6.0%）")
        for split in ("calib", "query", "eval"):
            s = m1["splits"][split]
            lines.append(
                f"  - {split:<5} (N={s['n']:3d}, {len(s['nouns'])} 名词): "
                f"PD = {s['pd_mean']*100:.2f}% ± {s['pd_std']*100:.2f}% | "
                f"截断锐度 = {s['sharpness_mean']*100:.2f}% ± {s['sharpness_std']*100:.2f}% | "
                f"00-99总概率 = {s['mass_00_99_mean']*100:.2f}%"
            )
        lines.append("")

    # 2. 电路消融
    m2 = summary.get("m2_circuit_ablation")
    if m2:
        lines.append("[2] 电路消融效果（query 份，01 参照集均值消融）")
        lines.append(f"  - 无消融 (∅):         PD = {m2['clean_pd_mean']:.4f}")
        for key, label in (
            ("G", "消融 G (7 头)"),
            ("MLP_8_11", "消融 MLP 8–11"),
            ("G_plus_MLP_8_11", "消融 G + MLP 8–11"),
        ):
            item = m2[key]
            lines.append(
                f"  - {label:<18}: PD = {item['pd_mean']:+.4f} | "
                f"δ 均值 = {item['delta_mean']:.4f} (±{item['delta_std']:.4f}) | "
                f"δ/PD(∅) = {item['delta_over_clean']*100:.1f}%"
            )
        lines.append("")

    # 3. 单头剖面
    m3 = summary.get("m3_single_head_profile")
    if m3:
        lines.append("[3] 144 头单头消融剖面（query 份）")
        g_ranks = ", ".join(
            f"{item['head_id']}=第{item['rank_by_delta']}名(δ={item['delta_mean']:.4f}, {item['ratio_to_delta_G']*100:.1f}%)"
            for item in m3["g_head_ranks"]
        )
        lines.append(f"  - G 的 7 头排名: {g_ranks}")
        th = m3["threshold_counts"]
        lines.append(
            f"  - 单头 δ 达 δ_G 均值的 5%/10%/25%/50% 头数: "
            f"{th['ge_0.05']} / {th['ge_0.10']} / {th['ge_0.25']} / {th['ge_0.50']}"
        )
        top7 = m3["top7_profile"]
        lines.append(
            f"  - 剖面前 7 名 {top7['heads']}: δ = {top7['delta_mean']:.4f} "
            f"({top7['ratio_to_delta_G']*100:.1f}% δ_G), corr = {top7['corr']:.4f}, "
            f"与 G 重合 {top7['overlap_with_G']}/7"
        )
        lines.append("")

    # 4. 留一与 r*
    m4 = summary.get("m4_loo_and_r_star")
    if m4:
        lines.append("[4] G 的留一消融与 r*（query 份）")
        lines.append(
            f"  - r* = {m4['r_star']:.4f}（最小值由去掉 {m4['min_corr_dropped_head']} 给出）"
        )
        for item in m4["loo"]:
            lines.append(
                f"  - G\\{{{item['dropped_head']}}}: δ = {item['delta_mean']:.4f} "
                f"({item['ratio_to_delta_G']*100:.1f}% δ_G), corr = {item['corr']:.4f}"
            )
        lines.append("")

    # 5. 成对可加性
    m5 = summary.get("m5_pairwise_additivity")
    if m5:
        st = m5["ratio_stats"]
        lines.append("[5] G 内部 21 对头的成对可加性（query 份）")
        lines.append(
            f"  - δ(对)/[δ(h1)+δ(h2)]: 最小={st['min']:.4f}, 中位={st['median']:.4f}, "
            f"均值={st['mean']:.4f}, 最大={st['max']:.4f} | "
            f"超可加(>1.05): {st['n_super_1_05']}, 近似可加(0.95–1.05): {st['n_near_1']}, "
            f"亚可加(<0.95): {st['n_sub_0_95']}"
        )
        lines.append("")

    # 6. 随机头集通过率
    m6 = summary.get("m6_random_sets")
    if m6:
        lines.append("[6] 随机头集通过率（query 份；对照 IOI：效果 5.70%，效果+忠实度 0.85%）")
        for j_str in ("7", "11"):
            item = m6.get(j_str)
            if not item:
                continue
            q = item["ratio_quantiles"]
            ci_e = item["wilson_95_e"]
            ci_ef = item["wilson_95_ef"]
            lines.append(
                f"  - j={item['j']:2d} (n={item['n_completed']}/{item['n_target']}): "
                f"仅效果 = {item['n_pass_e']}/{item['n_completed']} ({item['rate_pass_e']*100:.2f}%, "
                f"95% Wilson [{ci_e[0]*100:.2f}%, {ci_e[1]*100:.2f}%]) | "
                f"效果+忠实度 = {item['n_pass_ef']}/{item['n_completed']} ({item['rate_pass_ef']*100:.2f}%, "
                f"95% Wilson [{ci_ef[0]*100:.2f}%, {ci_ef[1]*100:.2f}%])"
            )
            lines.append(
                f"    δ/δ_G 分位: 5%={q['p05']:.4f}, 50%={q['p50']:.4f}, "
                f"95%={q['p95']:.4f}, 99%={q['p99']:.4f}, max={q['max']:.4f}"
            )
        lines.append("")

    # 7. 保护集
    m7 = summary.get("m7_protect")
    if m7:
        lines.append(
            f"[7] WikiText-2 保护集交叉熵增量（clean CE = {m7['ce_clean']:.4f}，"
            f"阈值 2.0·ΔCE(G) = {m7['dce_threshold']:.4f}）"
        )
        lines.append(f"  - G (7 头):        ΔCE = {m7['dce_g']:.4f} (1.00x)")
        lines.append(
            f"  - 剖面前 7 名:     ΔCE = {m7['top7_profile']['delta_ce']:.4f} "
            f"({m7['top7_profile']['ratio_to_g']:.2f}x, "
            f"{'通过' if m7['top7_profile']['pass_pr'] else '不通过'})"
        )
        for r in m7["random_5_sets"]:
            lines.append(
                f"  - 随机7头 #{r['idx']}:     ΔCE = {r['delta_ce']:.4f} "
                f"({r['ratio_to_g']:.2f}x, {'通过' if r['pass_pr'] else '不通过'})"
            )
        lines.append("")

    # 8. Attribution patching
    m8 = summary.get("m8_attribution_patching")
    if m8:
        lines.append("[8] Attribution Patching 排序质量（query 份）")
        lines.append(
            f"  - 144 头梯度分数与实测单头 δ 的 Spearman ρ = {m8['spearman_rho']:.4f} "
            f"(p = {m8['spearman_p']:.2e})，Pearson r = {m8['pearson_r']:.4f}"
        )
        g_attr = ", ".join(
            f"{item['head_id']}=第{item['rank_by_attr']}名(分={item['attr_score']:.4f})"
            for item in m8["g_head_attr_ranks"]
        )
        lines.append(f"  - G 的 7 头梯度排名: {g_attr}")
        t7a = m8["top7_attr"]
        lines.append(
            f"  - 梯度前 7 名 {t7a['heads']}: δ = {t7a['delta_mean']:.4f} "
            f"({t7a['ratio_to_delta_G']*100:.1f}% δ_G), corr = {t7a['corr']:.4f}, "
            f"与 G 重合 {t7a['overlap_with_G']}/7"
        )
        lines.append("")

    # 9. 计时
    m9 = summary.get("m9_timing")
    if m9:
        lines.append("[9] 计时与全扫估算（query 份 200 条，CPU 4 线程）")
        lines.append(
            f"  - 无消融前向中位: {m9['clean_forward']['median_sec']:.4f}s | "
            f"7 头消融中位: {m9['ablate_7_heads']['median_sec']:.4f}s | "
            f"50 MLP 神经元消融中位: {m9['ablate_50_mlp_neurons']['median_sec']:.4f}s | "
            f"Attribution patching 中位: {m9['attribution_patching']['median_sec']:.4f}s"
        )
        est = m9["estimates"]
        lines.append(
            f"  - 估算：单头全扫(146次) = {est['single_head_full_scan_sec']:.1f}s "
            f"({est['single_head_full_scan_sec']/60:.2f} min) | "
            f"2,000 次随机查询 = {est['random_2000_queries_sec']:.1f}s "
            f"({est['random_2000_queries_sec']/60:.1f} min) | "
            f"36,864 MLP 神经元全扫 = {est['mlp_36864_full_scan_sec']:.0f}s "
            f"({est['mlp_36864_full_scan_sec']/3600:.2f} h)"
        )
        lines.append("")

    # 10. 重排不变性
    m10 = summary.get("m10_permute_invariance")
    if m10:
        lines.append(f"[10] 层内头重排不变性（3 组随机置换 × 5 随机头集，阈值 < {PERMUTE_TOL:.0e}）")
        for task_key, label in (("greater_than", "greater-than"), ("ioi", "IOI")):
            t = m10[task_key]
            lines.append(
                f"  - {label:<12} (N={t['n_prompts']}): "
                f"无消融最大误差 = {t['max_clean_abs_diff']:.3e} | "
                f"映射消融最大误差 = {t['max_ablated_abs_diff']:.3e} | "
                f"全部 < 1e-4: {'通过' if t['all_passed'] else '失败'}"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def _save_all_summaries(out_dir: Path, summary: dict[str, Any]) -> None:
    _write_json(out_dir / "summary.json", summary)
    _write_text_atomic(out_dir / "summary.txt", _format_summary_txt(summary))


def _time_callable(fn: Callable[[], Any], repeats: int) -> dict[str, Any]:
    # 先预热 1 次，消除首次执行或缓存冷启动抖动
    fn()
    samples: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "repeats": int(repeats),
        "samples_sec": [round(float(x), 6) for x in samples],
        "median_sec": float(np.median(arr)),
        "mean_sec": float(np.mean(arr)),
        "min_sec": float(np.min(arr)),
        "max_sec": float(np.max(arr)),
    }


def _run_permute_invariance(
    model: Any,
    encode: Callable[[str], list[int]],
    bos_id: int,
    gt_prompts: Sequence[GreaterThanPrompt],
    gt_refs: Sequence[GreaterThanPrompt],
    two_digit: tuple[int, ...],
    device: str,
) -> dict[str, Any]:
    """第 10 项：3 组随机置换在 greater-than 和 IOI 上的无消融与映射消融不变性。"""
    n_layers = int(model.config.n_layer)
    n_heads = int(model.config.n_head)

    perm_rng = np.random.default_rng(
        derive_seed(BASE_SEED, "gt_feas_permute", 0, "perms")
    )
    perms_list = [
        random_within_layer_perms(n_layers, n_heads, perm_rng)
        for _ in range(PERMUTE_N_TRIALS)
    ]

    # 构造 5 组随机头集（GT 用 7 头，IOI 用 11 头）
    gt_set_rng = np.random.default_rng(
        derive_seed(BASE_SEED, "gt_feas_permute", 7, "gt_sets")
    )
    gt_sets = [
        sorted(divmod(int(x), n_heads) for x in gt_set_rng.choice(H, size=K_GT, replace=False))
        for _ in range(PERMUTE_N_SETS)
    ]

    ioi_set_rng = np.random.default_rng(
        derive_seed(BASE_SEED, "gt_feas_permute", 11, "ioi_sets")
    )
    ioi_sets = [
        sorted(divmod(int(x), n_heads) for x in ioi_set_rng.choice(H, size=11, replace=False))
        for _ in range(PERMUTE_N_SETS)
    ]

    # 构造 64 条 IOI 提示 + 64 条 ABC 参照
    names = filter_single_token(encode, CANDIDATE_NAMES)
    places = filter_single_token(encode, CANDIDATE_PLACES)
    objects = filter_single_token(encode, CANDIDATE_OBJECTS)
    ioi_seed = derive_seed(BASE_SEED, "gt_feas_permute", 0, "ioi_data")
    abc_seed = derive_seed(BASE_SEED, "gt_feas_permute", 0, "abc_data")
    ioi_prompts = build_ioi_dataset(
        encode,
        bos_id,
        seed=ioi_seed,
        per_cell=IOI_PERMUTE_PER_CELL,
        names=names,
        places=places,
        objects=objects,
    )
    abc_prompts = build_abc_dataset(
        encode,
        bos_id,
        seed=abc_seed,
        per_template=IOI_PERMUTE_ABC_PER_TEMPLATE,
        names=names,
        places=places,
        objects=objects,
    )

    gt_orig_runner = GreaterThanRunner(
        model, gt_prompts, gt_refs, device=device, two_digit_tokens=two_digit
    )
    gt_orig_clean = gt_orig_runner.run((), mode="mean", use_cache=True)
    gt_orig_abl = [gt_orig_runner.run(s, mode="mean", use_cache=True) for s in gt_sets]

    ioi_orig_runner = IOIRunner(model, ioi_prompts, abc_prompts, device=device)
    ioi_orig_clean = ioi_orig_runner.run(frozenset(), mode="mean", use_cache=True).ld
    ioi_orig_abl = [
        ioi_orig_runner.run(frozenset(s), mode="mean", use_cache=True).ld for s in ioi_sets
    ]

    gt_trials: list[dict[str, Any]] = []
    ioi_trials: list[dict[str, Any]] = []

    for trial_idx, perms in enumerate(perms_list):
        permuted = permute_heads_within_layer(model, perms)

        # greater-than
        gt_perm_runner = GreaterThanRunner(
            permuted, gt_prompts, gt_refs, device=device, two_digit_tokens=two_digit
        )
        gt_perm_clean = gt_perm_runner.run((), mode="mean", use_cache=False)
        gt_clean_diff = float(np.max(np.abs(gt_orig_clean - gt_perm_clean)))
        gt_set_diffs: list[float] = []
        for s_orig, orig_vec in zip(gt_sets, gt_orig_abl):
            s_mapped = map_heads(s_orig, perms)
            perm_vec = gt_perm_runner.run(s_mapped, mode="mean", use_cache=False)
            gt_set_diffs.append(float(np.max(np.abs(orig_vec - perm_vec))))
        gt_trials.append(
            {
                "trial_idx": trial_idx,
                "clean_max_abs_diff": gt_clean_diff,
                "ablated_set_max_abs_diffs": gt_set_diffs,
                "ablated_max_abs_diff": max(gt_set_diffs),
                "passed": (gt_clean_diff < PERMUTE_TOL)
                and (max(gt_set_diffs) < PERMUTE_TOL),
            }
        )

        # IOI
        ioi_perm_runner = IOIRunner(permuted, ioi_prompts, abc_prompts, device=device)
        ioi_perm_clean = ioi_perm_runner.run(frozenset(), mode="mean", use_cache=False).ld
        ioi_clean_diff = float(np.max(np.abs(ioi_orig_clean - ioi_perm_clean)))
        ioi_set_diffs: list[float] = []
        for s_orig, orig_vec in zip(ioi_sets, ioi_orig_abl):
            s_mapped = map_heads(s_orig, perms)
            perm_vec = ioi_perm_runner.run(s_mapped, mode="mean", use_cache=False).ld
            ioi_set_diffs.append(float(np.max(np.abs(orig_vec - perm_vec))))
        ioi_trials.append(
            {
                "trial_idx": trial_idx,
                "clean_max_abs_diff": ioi_clean_diff,
                "ablated_set_max_abs_diffs": ioi_set_diffs,
                "ablated_max_abs_diff": max(ioi_set_diffs),
                "passed": (ioi_clean_diff < PERMUTE_TOL)
                and (max(ioi_set_diffs) < PERMUTE_TOL),
            }
        )

        del permuted

    gt_max_clean = max(t["clean_max_abs_diff"] for t in gt_trials)
    gt_max_abl = max(t["ablated_max_abs_diff"] for t in gt_trials)
    ioi_max_clean = max(t["clean_max_abs_diff"] for t in ioi_trials)
    ioi_max_abl = max(t["ablated_max_abs_diff"] for t in ioi_trials)

    return {
        "tolerance": PERMUTE_TOL,
        "n_perms": PERMUTE_N_TRIALS,
        "n_random_sets_per_perm": PERMUTE_N_SETS,
        "gt_sets": [[head_str(h) for h in s] for s in gt_sets],
        "ioi_sets": [[head_str(h) for h in s] for s in ioi_sets],
        "greater_than": {
            "n_prompts": len(gt_prompts),
            "max_clean_abs_diff": gt_max_clean,
            "max_ablated_abs_diff": gt_max_abl,
            "all_passed": all(t["passed"] for t in gt_trials),
            "trials": gt_trials,
        },
        "ioi": {
            "n_prompts": len(ioi_prompts),
            "n_abc_prompts": len(abc_prompts),
            "max_clean_abs_diff": ioi_max_clean,
            "max_ablated_abs_diff": ioi_max_abl,
            "all_passed": all(t["passed"] for t in ioi_trials),
            "trials": ioi_trials,
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="输出目录")
    parser.add_argument("--wikitext", type=Path, default=DEFAULT_WIKITEXT_PATH, help="WikiText-2 路径")
    parser.add_argument("--device", type=str, default="cpu", help="运行设备（默认 cpu）")
    parser.add_argument("--threads", type=int, default=4, help="Torch CPU 线程数（默认 4）")
    parser.add_argument("--n-random", type=int, default=DEFAULT_RANDOM_N, help="每档随机头集数（默认 2000）")
    parser.add_argument("--force", action="store_true", help="忽略已有缓存重跑全部测量")
    parser.add_argument("--skip-random", action="store_true", help="只跑非随机测量项（调试用）")
    args = parser.parse_args(argv)

    if args.threads < 1:
        parser.error("--threads 必须为正整数。")
    torch.set_num_threads(args.threads)

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    profile_csv_path = out_dir / "profile_single_head.csv"
    timing_json_path = out_dir / "timing.json"
    random_jsonl_path = out_dir / "random_sets.jsonl"

    summary: dict[str, Any] = {}
    if summary_path.is_file() and not args.force:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

    t_global = time.perf_counter()
    print(f"[init] 载入本机 GPT-2 small ({GPT2_REPO} @ {GPT2_REVISION}), threads={args.threads}...", flush=True)
    model, tokenizer = load_gpt2(device=args.device)
    encode = _make_encode(tokenizer)
    bos_id = int(tokenizer.bos_token_id)
    two_digit = get_two_digit_tokens(encode)
    year_pairs = valid_year_pairs(encode, centuries=CENTURIES)

    # 固定种子构造三划分数据集
    split_seed = derive_seed(BASE_SEED, "gt_feas_data", 0, "splits")
    splits = build_greater_than_splits(
        encode,
        bos_id,
        seed=split_seed,
        calib_n=CALIB_N,
        query_n=QUERY_N,
        eval_n=EVAL_N,
        noun_split_counts=NOUN_SPLIT_COUNTS,
        centuries=CENTURIES,
    )
    query_prompts: list[GreaterThanPrompt] = splits["query"]["prompts"]  # type: ignore[assignment]
    query_refs: list[GreaterThanPrompt] = splits["query"]["ref_prompts"]  # type: ignore[assignment]

    by_century: dict[str, dict[str, Any]] = {}
    for xx in CENTURIES:
        yys = [yy for c, yy in year_pairs if c == xx]
        by_century[str(xx)] = {
            "count": len(yys),
            "min_yy": min(yys),
            "max_yy": max(yys),
        }

    summary["meta"] = {
        "repo": GPT2_REPO,
        "revision": GPT2_REVISION,
        "device": args.device,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "torch_num_threads": torch.get_num_threads(),
        "template": TEMPLATE,
        "prepend_bos": True,
        "bos_token_id": bos_id,
        "centuries": list(CENTURIES),
        "n_valid_year_pairs": len(year_pairs),
        "valid_years_by_century": by_century,
        "candidate_nouns": list(CANDIDATE_NOUNS),
        "split_seed": int(split_seed),
        "reference_set_G": [head_str(h) for h in GT_REFERENCE_SET],
        "reference_mlp_layers": list(REFERENCE_MLP_LAYERS),
        "target_fraction": TARGET_FRACTION,
        "protect_ratio_max": PROTECT_RATIO_MAX,
    }

    # 主执行器（query 份，200 条）
    query_runner = GreaterThanRunner(
        model, query_prompts, query_refs, device=args.device, two_digit_tokens=two_digit
    )
    query_runner.compute_means()

    # =========================================================================
    # 测量 1：全模型 PD 与截断锐度（calib / query / eval 三份）
    # =========================================================================
    if "m1_clean_splits" not in summary or args.force:
        print("[M1] 计算三份全模型 PD 与截断锐度...", flush=True)
        split_stats: dict[str, Any] = {}
        for split_name in ("calib", "query", "eval"):
            p_list: list[GreaterThanPrompt] = splits[split_name]["prompts"]  # type: ignore[assignment]
            r_list: list[GreaterThanPrompt] = splits[split_name]["ref_prompts"]  # type: ignore[assignment]
            n_list: list[str] = splits[split_name]["nouns"]  # type: ignore[assignment]
            runner_s = (
                query_runner
                if split_name == "query"
                else GreaterThanRunner(
                    model, p_list, r_list, device=args.device, two_digit_tokens=two_digit
                )
            )
            probs = runner_s.run_probs((), mode="mean")
            yys = [p.year_yy for p in p_list]
            pd = compute_pd(probs, yys)
            sharp = compute_cutoff_sharpness(probs, yys)
            mass = probs.sum(axis=1)
            split_stats[split_name] = {
                "n": len(p_list),
                "nouns": n_list,
                "pd_mean": float(pd.mean()),
                "pd_std": float(pd.std(ddof=0)),
                "sharpness_mean": float(sharp.mean()),
                "sharpness_std": float(sharp.std(ddof=0)),
                "mass_00_99_mean": float(mass.mean()),
                "mass_00_99_min": float(mass.min()),
                "yy_mean": float(np.mean(yys)),
                "yy_std": float(np.std(yys, ddof=0)),
            }
        summary["m1_clean_splits"] = {
            "paper_reference": {
                "pd_mean": 0.817,
                "pd_std": 0.193,
                "sharpness_mean": 0.060,
                "n_prompts": 10000,
            },
            "std_ddof": 0,
            "splits": split_stats,
        }
        _save_all_summaries(out_dir, summary)
        for s_name, st in split_stats.items():
            print(
                f"  [M1] {s_name}: PD={st['pd_mean']*100:.2f}%±{st['pd_std']*100:.2f}%, "
                f"sharp={st['sharpness_mean']*100:.2f}%±{st['sharpness_std']*100:.2f}%",
                flush=True,
            )

    # 基础向量（始终需要供后续测量使用，很快：2 次前向）
    pd_empty = query_runner.run((), mode="mean", use_cache=True)
    pd_g = query_runner.run(GT_REFERENCE_SET, mode="mean", use_cache=True)
    delta_g_vec = per_prompt_delta(pd_empty, pd_g)
    delta_g_mean = float(delta_g_vec.mean())
    delta_star = TARGET_FRACTION * delta_g_mean

    # =========================================================================
    # 测量 2：消融 G、MLP 8–11、G + MLP 8–11
    # =========================================================================
    if "m2_circuit_ablation" not in summary or args.force:
        print("[M2] 计算 G、MLP 8–11、G+MLP 8–11 消融效果...", flush=True)
        pd_mlp = query_runner.run((), mode="mean", mlp_layers=REFERENCE_MLP_LAYERS, use_cache=True)
        pd_g_mlp = query_runner.run(
            GT_REFERENCE_SET, mode="mean", mlp_layers=REFERENCE_MLP_LAYERS, use_cache=True
        )
        clean_mean = float(pd_empty.mean())

        def _pack_ablation(pd_vec: np.ndarray) -> dict[str, Any]:
            d_vec = per_prompt_delta(pd_empty, pd_vec)
            return {
                "pd_mean": float(pd_vec.mean()),
                "pd_std": float(pd_vec.std(ddof=0)),
                "delta_mean": float(d_vec.mean()),
                "delta_std": float(d_vec.std(ddof=0)),
                "delta_over_clean": float(d_vec.mean() / clean_mean) if clean_mean != 0 else None,
            }

        summary["m2_circuit_ablation"] = {
            "clean_pd_mean": clean_mean,
            "clean_pd_std": float(pd_empty.std(ddof=0)),
            "delta_star": float(delta_star),
            "G": _pack_ablation(pd_g),
            "MLP_8_11": _pack_ablation(pd_mlp),
            "G_plus_MLP_8_11": _pack_ablation(pd_g_mlp),
        }
        _save_all_summaries(out_dir, summary)
        print(
            f"  [M2] clean={clean_mean:.4f}, δ(G)={delta_g_mean:.4f}, "
            f"δ(MLP8-11)={summary['m2_circuit_ablation']['MLP_8_11']['delta_mean']:.4f}, "
            f"δ(G+MLP)={summary['m2_circuit_ablation']['G_plus_MLP_8_11']['delta_mean']:.4f}",
            flush=True,
        )

    # =========================================================================
    # 测量 3：144 头单头消融剖面
    # =========================================================================
    profile_rows = None if args.force else _load_profile_csv(profile_csv_path)
    if profile_rows is None or "m3_single_head_profile" not in summary or args.force:
        t0 = time.perf_counter()
        g_set = set(GT_REFERENCE_SET)
        if profile_rows is None:
            print("[M3] 逐个消融 144 个注意力头...", flush=True)
            raw_rows: list[dict[str, Any]] = []
            for layer_i in range(query_runner.n_layers):
                for head_i in range(query_runner.n_heads):
                    pd_h = query_runner.run(((layer_i, head_i),), mode="mean", use_cache=True)
                    d_h = per_prompt_delta(pd_empty, pd_h)
                    d_mean = float(d_h.mean())
                    raw_rows.append(
                        {
                            "layer": layer_i,
                            "head": head_i,
                            "head_id": head_str((layer_i, head_i)),
                            "in_G": (layer_i, head_i) in g_set,
                            "pd_mean": float(pd_h.mean()),
                            "delta_mean": d_mean,
                            "delta_std": float(d_h.std(ddof=0)),
                            "ratio_to_delta_G": d_mean / delta_g_mean,
                            "rank_by_delta": 0,
                            "attr_score": None,
                            "rank_by_attr": None,
                        }
                    )
                print(f"  [M3] 完成第 {layer_i} 层（{(layer_i+1)*12}/144）", flush=True)

            order = sorted(range(H), key=lambda idx: raw_rows[idx]["delta_mean"], reverse=True)
            for rank_idx, row_idx in enumerate(order, start=1):
                raw_rows[row_idx]["rank_by_delta"] = rank_idx
            profile_rows = raw_rows
            _write_profile_csv(profile_csv_path, profile_rows)

        sorted_by_delta = sorted(profile_rows, key=lambda r: r["rank_by_delta"])
        top7_heads = [(r["layer"], r["head"]) for r in sorted_by_delta[:K_GT]]
        pd_top7 = query_runner.run(top7_heads, mode="mean", use_cache=True)
        delta_top7 = per_prompt_delta(pd_empty, pd_top7)
        corr_top7 = fidelity_corr(delta_top7, delta_g_vec)

        g_head_ranks = [
            r for r in sorted_by_delta if r["in_G"]
        ]
        # 同时列出达到各阈值的所有头
        thresholds = (0.05, 0.10, 0.25, 0.50)
        threshold_counts: dict[str, int] = {}
        threshold_heads: dict[str, list[str]] = {}
        for th in thresholds:
            key = f"ge_{th:.2f}"
            matched = [r["head_id"] for r in sorted_by_delta if r["ratio_to_delta_G"] >= th]
            threshold_counts[key] = len(matched)
            threshold_heads[key] = matched

        summary["m3_single_head_profile"] = {
            "delta_g_mean": delta_g_mean,
            "g_head_ranks": [
                {
                    "head_id": r["head_id"],
                    "rank_by_delta": r["rank_by_delta"],
                    "delta_mean": r["delta_mean"],
                    "ratio_to_delta_G": r["ratio_to_delta_G"],
                }
                for r in g_head_ranks
            ],
            "top15_heads": [
                {
                    "head_id": r["head_id"],
                    "in_G": r["in_G"],
                    "rank_by_delta": r["rank_by_delta"],
                    "delta_mean": r["delta_mean"],
                    "ratio_to_delta_G": r["ratio_to_delta_G"],
                }
                for r in sorted_by_delta[:15]
            ],
            "threshold_counts": threshold_counts,
            "threshold_heads": threshold_heads,
            "top7_profile": {
                "heads": [head_str(h) for h in top7_heads],
                "pd_mean": float(pd_top7.mean()),
                "delta_mean": float(delta_top7.mean()),
                "ratio_to_delta_G": float(delta_top7.mean() / delta_g_mean),
                "corr": float(corr_top7),
                "overlap_with_G": len(set(top7_heads) & g_set),
                "pass_e": bool(float(delta_top7.mean()) >= delta_star),
            },
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }
        _save_all_summaries(out_dir, summary)
        print(
            f"  [M3] 完成（{summary['m3_single_head_profile']['elapsed_sec']:.1f}s）："
            f"top7 δ={delta_top7.mean():.4f} ({delta_top7.mean()/delta_g_mean*100:.1f}% δ_G), "
            f"corr={corr_top7:.4f}, overlap={len(set(top7_heads) & g_set)}/7",
            flush=True,
        )

    assert profile_rows is not None
    single_delta_map: dict[tuple[int, int], float] = {
        (r["layer"], r["head"]): float(r["delta_mean"]) for r in profile_rows
    }
    top7_profile_heads = [
        parse_head(h) for h in summary["m3_single_head_profile"]["top7_profile"]["heads"]
    ]

    # =========================================================================
    # 测量 4：G 的留一消融与 r*
    # =========================================================================
    if "m4_loo_and_r_star" not in summary or args.force:
        print("[M4] 计算 G 的 7 组留一消融与 r*...", flush=True)
        loo_records: list[dict[str, Any]] = []
        loo_deltas: list[np.ndarray] = []
        for dropped in GT_REFERENCE_SET:
            subset = [h for h in GT_REFERENCE_SET if h != dropped]
            pd_sub = query_runner.run(subset, mode="mean", use_cache=True)
            d_sub = per_prompt_delta(pd_empty, pd_sub)
            loo_deltas.append(d_sub)
            c_val = fidelity_corr(d_sub, delta_g_vec)
            loo_records.append(
                {
                    "dropped_head": head_str(dropped),
                    "heads": [head_str(h) for h in subset],
                    "pd_mean": float(pd_sub.mean()),
                    "delta_mean": float(d_sub.mean()),
                    "ratio_to_delta_G": float(d_sub.mean() / delta_g_mean),
                    "corr": float(c_val),
                }
            )
        r_star_val = r_star(delta_g_vec, loo_deltas)
        min_item = min(loo_records, key=lambda item: item["corr"])
        summary["m4_loo_and_r_star"] = {
            "r_star": float(r_star_val),
            "min_corr_dropped_head": min_item["dropped_head"],
            "loo": loo_records,
        }
        # 顺便把 top7_profile 是否通过忠实度也补充进去
        summary["m3_single_head_profile"]["top7_profile"]["pass_f"] = bool(
            summary["m3_single_head_profile"]["top7_profile"]["corr"] >= r_star_val
        )
        _save_all_summaries(out_dir, summary)
        print(
            f"  [M4] r* = {r_star_val:.4f}（去掉 {min_item['dropped_head']}）",
            flush=True,
        )

    r_star_val = float(summary["m4_loo_and_r_star"]["r_star"])

    # =========================================================================
    # 测量 5：G 内部 21 对头的成对可加性
    # =========================================================================
    if "m5_pairwise_additivity" not in summary or args.force:
        print("[M5] 计算 G 内 21 对头的成对可加性...", flush=True)
        pair_records: list[dict[str, Any]] = []
        for h1, h2 in itertools.combinations(GT_REFERENCE_SET, 2):
            pd_pair = query_runner.run((h1, h2), mode="mean", use_cache=True)
            d_pair = float(per_prompt_delta(pd_empty, pd_pair).mean())
            d1 = single_delta_map[h1]
            d2 = single_delta_map[h2]
            d_sum = d1 + d2
            ratio = d_pair / d_sum if abs(d_sum) > 1e-12 else float("nan")
            pair_records.append(
                {
                    "h1": head_str(h1),
                    "h2": head_str(h2),
                    "delta_h1": d1,
                    "delta_h2": d2,
                    "delta_sum": d_sum,
                    "delta_pair": d_pair,
                    "ratio": float(ratio),
                    "interaction": float(d_pair - d_sum),
                }
            )
        ratios = np.asarray([p["ratio"] for p in pair_records], dtype=np.float64)
        finite_r = ratios[np.isfinite(ratios)]
        summary["m5_pairwise_additivity"] = {
            "n_pairs": len(pair_records),
            "ratio_stats": {
                "min": float(finite_r.min()),
                "p25": float(np.quantile(finite_r, 0.25)),
                "median": float(np.median(finite_r)),
                "mean": float(finite_r.mean()),
                "p75": float(np.quantile(finite_r, 0.75)),
                "max": float(finite_r.max()),
                "n_super_1_05": int((finite_r > 1.05).sum()),
                "n_near_1": int(((finite_r >= 0.95) & (finite_r <= 1.05)).sum()),
                "n_sub_0_95": int((finite_r < 0.95).sum()),
            },
            "pairs": pair_records,
        }
        _save_all_summaries(out_dir, summary)
        st = summary["m5_pairwise_additivity"]["ratio_stats"]
        print(
            f"  [M5] 21 对 δ(对)/[δ1+δ2]: 中位={st['median']:.4f}, 均值={st['mean']:.4f}, "
            f"范围=[{st['min']:.4f}, {st['max']:.4f}]",
            flush=True,
        )

    # =========================================================================
    # 测量 7：WikiText-2 保护集（放在随机头集之前先跑完）
    # =========================================================================
    if "m7_protect" not in summary or args.force:
        print("[M7] 计算 WikiText-2 保护集交叉熵增量...", flush=True)
        t0 = time.perf_counter()
        chunks = load_wikitext_chunks(
            encode,
            bos_id,
            args.wikitext,
            n_chunks=PROTECT_N_CHUNKS,
            chunk_len=PROTECT_CHUNK_LEN,
            start_chunk=PROTECT_START_CHUNK,
        )
        protect_runner = ProtectRunner(model, chunks, device=args.device)
        ce_clean = float(protect_runner.ce(()))
        ce_g = float(protect_runner.ce(GT_REFERENCE_SET))
        dce_g = ce_g - ce_clean
        dce_threshold = PROTECT_RATIO_MAX * dce_g

        ce_top7 = float(protect_runner.ce(top7_profile_heads))
        dce_top7 = ce_top7 - ce_clean

        pr_rng = np.random.default_rng(
            derive_seed(BASE_SEED, "gt_feas_protect", K_GT, "random_5_sets")
        )
        rand_protect_rows: list[dict[str, Any]] = []
        for idx in range(PROTECT_N_RANDOM):
            chosen = sorted(
                divmod(int(x), query_runner.n_heads)
                for x in pr_rng.choice(H, size=K_GT, replace=False)
            )
            ce_r = float(protect_runner.ce(chosen))
            dce_r = ce_r - ce_clean
            rand_protect_rows.append(
                {
                    "idx": idx,
                    "heads": [head_str(h) for h in chosen],
                    "ce": ce_r,
                    "delta_ce": dce_r,
                    "ratio_to_g": dce_r / dce_g if dce_g != 0 else None,
                    "pass_pr": bool(dce_r <= dce_threshold),
                }
            )

        summary["m7_protect"] = {
            "wikitext_path": str(args.wikitext),
            "n_chunks": PROTECT_N_CHUNKS,
            "chunk_len": PROTECT_CHUNK_LEN,
            "start_chunk": PROTECT_START_CHUNK,
            "protect_ratio_max": PROTECT_RATIO_MAX,
            "ce_clean": ce_clean,
            "ce_g": ce_g,
            "dce_g": dce_g,
            "dce_threshold": dce_threshold,
            "top7_profile": {
                "heads": [head_str(h) for h in top7_profile_heads],
                "ce": ce_top7,
                "delta_ce": dce_top7,
                "ratio_to_g": dce_top7 / dce_g if dce_g != 0 else None,
                "pass_pr": bool(dce_top7 <= dce_threshold),
            },
            "random_5_sets": rand_protect_rows,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }
        _save_all_summaries(out_dir, summary)
        print(
            f"  [M7] 完成（{summary['m7_protect']['elapsed_sec']:.1f}s）："
            f"clean CE={ce_clean:.4f}, ΔCE(G)={dce_g:.4f}, "
            f"ΔCE(top7)={dce_top7:.4f} ({dce_top7/dce_g:.2f}x)",
            flush=True,
        )

    # =========================================================================
    # 测量 8：Attribution Patching 排序质量
    # =========================================================================
    if "m8_attribution_patching" not in summary or args.force:
        print("[M8] 计算 attribution patching 分数与排序质量...", flush=True)
        head_scores, mlp_scores = query_runner.attribution_patching()
        flat_attr = head_scores.reshape(-1)
        flat_delta = np.asarray(
            [single_delta_map[(l, h)] for l in range(12) for h in range(12)],
            dtype=np.float64,
        )
        sp_res = stats.spearmanr(flat_attr, flat_delta)
        sp_abs = stats.spearmanr(np.abs(flat_attr), np.abs(flat_delta))
        pe_res = stats.pearsonr(flat_attr, flat_delta)

        # 按梯度分数从大到小排名，并更新 profile_single_head.csv
        attr_order = sorted(range(H), key=lambda idx: float(flat_attr[idx]), reverse=True)
        attr_rank_map: dict[tuple[int, int], int] = {}
        for rank_idx, flat_idx in enumerate(attr_order, start=1):
            attr_rank_map[divmod(flat_idx, 12)] = rank_idx

        for row in profile_rows:
            key = (row["layer"], row["head"])
            row["attr_score"] = float(head_scores[key[0], key[1]])
            row["rank_by_attr"] = attr_rank_map[key]
        _write_profile_csv(profile_csv_path, profile_rows)

        g_attr_ranks = sorted(
            [
                {
                    "head_id": head_str(h),
                    "rank_by_attr": attr_rank_map[h],
                    "attr_score": float(head_scores[h[0], h[1]]),
                    "delta_mean": single_delta_map[h],
                }
                for h in GT_REFERENCE_SET
            ],
            key=lambda x: x["rank_by_attr"],
        )

        top7_attr_heads = [divmod(idx, 12) for idx in attr_order[:K_GT]]
        pd_top7_attr = query_runner.run(top7_attr_heads, mode="mean", use_cache=True)
        delta_top7_attr = per_prompt_delta(pd_empty, pd_top7_attr)
        corr_top7_attr = fidelity_corr(delta_top7_attr, delta_g_vec)

        # 统计 MLP 神经元梯度分数的层级分布（top-20 和 top-100 中落在 MLP 8-11 的比例）
        flat_mlp = mlp_scores.reshape(-1)
        mlp_top_idx = np.argsort(flat_mlp)[::-1]
        mlp_top20 = [
            {
                "layer": int(idx // query_runner.d_mlp),
                "neuron": int(idx % query_runner.d_mlp),
                "attr_score": float(flat_mlp[idx]),
            }
            for idx in mlp_top_idx[:20]
        ]
        mlp_layer_sums = [float(mlp_scores[l].sum()) for l in range(query_runner.n_layers)]
        mlp_layer_pos_sums = [
            float(np.maximum(mlp_scores[l], 0.0).sum()) for l in range(query_runner.n_layers)
        ]
        top100_in_8_11 = sum(
            1 for idx in mlp_top_idx[:100] if int(idx // query_runner.d_mlp) in REFERENCE_MLP_LAYERS
        )

        summary["m8_attribution_patching"] = {
            "spearman_rho": float(sp_res.statistic),
            "spearman_p": float(sp_res.pvalue),
            "spearman_abs_rho": float(sp_abs.statistic),
            "pearson_r": float(pe_res.statistic),
            "pearson_p": float(pe_res.pvalue),
            "g_head_attr_ranks": g_attr_ranks,
            "top15_attr_heads": [
                {
                    "head_id": head_str(divmod(idx, 12)),
                    "in_G": divmod(idx, 12) in set(GT_REFERENCE_SET),
                    "rank_by_attr": rank_i,
                    "attr_score": float(flat_attr[idx]),
                    "delta_mean": single_delta_map[divmod(idx, 12)],
                }
                for rank_i, idx in enumerate(attr_order[:15], start=1)
            ],
            "top7_attr": {
                "heads": [head_str(h) for h in top7_attr_heads],
                "delta_mean": float(delta_top7_attr.mean()),
                "ratio_to_delta_G": float(delta_top7_attr.mean() / delta_g_mean),
                "corr": float(corr_top7_attr),
                "overlap_with_G": len(set(top7_attr_heads) & set(GT_REFERENCE_SET)),
                "pass_e": bool(float(delta_top7_attr.mean()) >= delta_star),
                "pass_f": bool(corr_top7_attr >= r_star_val),
            },
            "mlp_neurons_summary": {
                "total_neurons": int(flat_mlp.size),
                "top100_in_mlp_8_11": int(top100_in_8_11),
                "layer_score_sums": mlp_layer_sums,
                "layer_positive_score_sums": mlp_layer_pos_sums,
                "top20_neurons": mlp_top20,
            },
        }
        _save_all_summaries(out_dir, summary)
        print(
            f"  [M8] Spearman ρ={sp_res.statistic:.4f} (p={sp_res.pvalue:.2e}), "
            f"top7_attr δ={delta_top7_attr.mean():.4f} ({delta_top7_attr.mean()/delta_g_mean*100:.1f}% δ_G), "
            f"overlap={len(set(top7_attr_heads) & set(GT_REFERENCE_SET))}/7",
            flush=True,
        )

    # =========================================================================
    # 测量 9：计时与全扫估算（写入 timing.json）
    # =========================================================================
    if "m9_timing" not in summary or not timing_json_path.is_file() or args.force:
        print("[M9] 计时：无消融、7 头消融、50 MLP 神经元消融（各 10 次）与 attribution patching...", flush=True)
        mlp_rng = np.random.default_rng(
            derive_seed(BASE_SEED, "gt_feas_timing", MLP_TIMING_N_NEURONS, "mlp_neurons")
        )
        total_neurons = query_runner.n_layers * query_runner.d_mlp
        sampled_50 = [
            divmod(int(x), query_runner.d_mlp)
            for x in mlp_rng.choice(total_neurons, size=MLP_TIMING_N_NEURONS, replace=False)
        ]
        sampled_1 = [sampled_50[0]]

        t_clean = _time_callable(
            lambda: query_runner.run((), mode="mean", use_cache=False),
            repeats=TIMING_REPEATS,
        )
        t_7h = _time_callable(
            lambda: query_runner.run(GT_REFERENCE_SET, mode="mean", use_cache=False),
            repeats=TIMING_REPEATS,
        )
        t_1h = _time_callable(
            lambda: query_runner.run((GT_REFERENCE_SET[0],), mode="mean", use_cache=False),
            repeats=TIMING_REPEATS,
        )
        t_mlp50 = _time_callable(
            lambda: query_runner.run((), mode="mean", mlp_neurons=sampled_50, use_cache=False),
            repeats=TIMING_REPEATS,
        )
        t_mlp1 = _time_callable(
            lambda: query_runner.run((), mode="mean", mlp_neurons=sampled_1, use_cache=False),
            repeats=TIMING_REPEATS,
        )
        t_attr = _time_callable(
            lambda: query_runner.attribution_patching(),
            repeats=ATTR_TIMING_REPEATS,
        )

        # 用对应前向中位估算：
        # 单头全扫：1 次 01 均值 + 1 次干净 + 144 次单头前向 = 146 次前向
        est_single_head_scan = 2.0 * t_clean["median_sec"] + 144.0 * t_1h["median_sec"]
        # 2,000 次随机查询：按 7 头消融中位估算
        est_random_2000 = 2000.0 * t_7h["median_sec"]
        # 36,864 个 MLP 神经元单个全扫：按单神经元消融中位（并附 50 神经元中位作对照）
        est_mlp_full_scan = float(total_neurons) * t_mlp1["median_sec"]
        est_mlp_full_scan_using_50 = float(total_neurons) * t_mlp50["median_sec"]

        timing_payload = {
            "n_prompts": len(query_prompts),
            "seq_len": query_runner.seq_len,
            "batch_size": query_runner.batch_size,
            "torch_num_threads": torch.get_num_threads(),
            "device": args.device,
            "clean_forward": t_clean,
            "ablate_1_head": t_1h,
            "ablate_7_heads": t_7h,
            "ablate_1_mlp_neuron": t_mlp1,
            "ablate_50_mlp_neurons": t_mlp50,
            "attribution_patching": t_attr,
            "estimates": {
                "single_head_full_scan_sec": est_single_head_scan,
                "single_head_full_scan_formula": "2 * median(clean) + 144 * median(ablate_1_head)",
                "random_2000_queries_sec": est_random_2000,
                "random_2000_queries_formula": "2000 * median(ablate_7_heads)",
                "mlp_36864_full_scan_sec": est_mlp_full_scan,
                "mlp_36864_full_scan_formula": "36864 * median(ablate_1_mlp_neuron)",
                "mlp_36864_full_scan_using_50_sec": est_mlp_full_scan_using_50,
            },
        }
        _write_json(timing_json_path, timing_payload)
        summary["m9_timing"] = timing_payload
        _save_all_summaries(out_dir, summary)
        print(
            f"  [M9] clean={t_clean['median_sec']:.4f}s, 7h={t_7h['median_sec']:.4f}s, "
            f"mlp50={t_mlp50['median_sec']:.4f}s, attr={t_attr['median_sec']:.4f}s | "
            f"2000 随机估 {est_random_2000/60:.1f} min",
            flush=True,
        )

    # =========================================================================
    # 测量 10：头重排不变性（greater-than 与 IOI，3 组置换 × 5 随机头集）
    # =========================================================================
    if "m10_permute_invariance" not in summary or args.force:
        print("[M10] 验证层内头重排不变性（greater-than + IOI，3 组置换 × 5 头集）...", flush=True)
        t0 = time.perf_counter()
        perm_res = _run_permute_invariance(
            model,
            encode,
            bos_id,
            query_prompts,
            query_refs,
            two_digit,
            args.device,
        )
        perm_res["elapsed_sec"] = round(time.perf_counter() - t0, 3)
        summary["m10_permute_invariance"] = perm_res
        _save_all_summaries(out_dir, summary)
        print(
            f"  [M10] 完成（{perm_res['elapsed_sec']:.1f}s）："
            f"GT clean={perm_res['greater_than']['max_clean_abs_diff']:.2e}, "
            f"abl={perm_res['greater_than']['max_ablated_abs_diff']:.2e} | "
            f"IOI clean={perm_res['ioi']['max_clean_abs_diff']:.2e}, "
            f"abl={perm_res['ioi']['max_ablated_abs_diff']:.2e}",
            flush=True,
        )

    # 非随机测量已全部完成并写入 summary.json / summary.txt
    if args.skip_random:
        print(f"[done] 跳过随机头集测量（--skip-random），总耗时 {time.perf_counter()-t_global:.1f}s。", flush=True)
        return

    # =========================================================================
    # 测量 6：随机头集通过率（j ∈ {7, 11}，各 2,000 个；单项预计超 1 小时则减到 1,000）
    # =========================================================================
    t_7h_med = float(summary["m9_timing"]["ablate_7_heads"]["median_sec"])
    est_per_size = float(args.n_random) * t_7h_med
    if args.n_random > REDUCED_RANDOM_N and est_per_size > MAX_SECONDS_PER_RANDOM_SIZE:
        n_target = REDUCED_RANDOM_N
        reduced_flag = True
        print(
            f"[M6] 单项 {args.n_random} 个随机头集预计耗时 {est_per_size/60:.1f} min > 60 min，"
            f"按约定减至 {n_target} 个。",
            flush=True,
        )
    else:
        n_target = int(args.n_random)
        reduced_flag = False

    if args.force and random_jsonl_path.is_file():
        random_jsonl_path.unlink()
    existing_random = _load_random_jsonl(random_jsonl_path)
    summary.setdefault("m6_random_sets", {})

    with random_jsonl_path.open("a", encoding="utf-8") as rand_f:
        for j in RANDOM_SIZES:
            j_seed = derive_seed(BASE_SEED, "gt_feas_random", j, "random_sets")
            rng_j = np.random.default_rng(j_seed)
            # 先按固定种子生成全部 n_target 个头集，确保续跑时序号完全一致
            all_sets_j = [
                sorted(
                    divmod(int(x), query_runner.n_heads)
                    for x in rng_j.choice(H, size=j, replace=False)
                )
                for _ in range(n_target)
            ]

            n_target_j = n_target
            reduced_j = reduced_flag
            pending_idxs = [i for i in range(n_target_j) if (j, i) not in existing_random]
            t_j0 = time.perf_counter()
            if not pending_idxs:
                print(f"[M6] j={j} 全部 {n_target_j} 个随机头集已完成，跳过。", flush=True)
            else:
                print(
                    f"[M6] j={j} 待运行 {len(pending_idxs)}/{n_target_j} 个随机头集"
                    f"（预计 {len(pending_idxs)*t_7h_med/60:.1f} min）...",
                    flush=True,
                )
                done_in_session = 0
                for idx in pending_idxs:
                    if idx >= n_target_j:
                        break
                    heads = all_sets_j[idx]
                    pd_vec = query_runner.run(heads, mode="mean", use_cache=False)
                    d_vec = per_prompt_delta(pd_empty, pd_vec)
                    d_mean = float(d_vec.mean())
                    corr_val = fidelity_corr(d_vec, delta_g_vec)
                    pass_e = bool(math.isfinite(d_mean) and d_mean >= delta_star)
                    pass_f = bool(math.isfinite(corr_val) and corr_val >= r_star_val)
                    rec = {
                        "j": int(j),
                        "idx": int(idx),
                        "heads": [head_str(h) for h in heads],
                        "pd_mean": float(pd_vec.mean()),
                        "delta": d_mean,
                        "delta_ratio": float(d_mean / delta_g_mean),
                        "corr": float(corr_val) if math.isfinite(corr_val) else None,
                        "pass_e": pass_e,
                        "pass_f": pass_f,
                        "pass_ef": bool(pass_e and pass_f),
                    }
                    rand_f.write(json.dumps(_sanitize_json(rec), ensure_ascii=False) + "\n")
                    rand_f.flush()
                    existing_random[(j, idx)] = rec
                    done_in_session += 1

                    # 在跑完 100 条后按实测速率复核是否超过 1 小时；超限则干净截断为 1,000 条
                    if (
                        done_in_session == 100
                        and not reduced_j
                        and n_target_j > REDUCED_RANDOM_N
                    ):
                        elapsed_100 = time.perf_counter() - t_j0
                        proj_sec = (elapsed_100 / 100.0) * float(len(pending_idxs))
                        if proj_sec > MAX_SECONDS_PER_RANDOM_SIZE:
                            print(
                                f"  [M6] j={j} 实测速率预计耗时 {proj_sec/60:.1f} min > 60 min，"
                                f"减至 {REDUCED_RANDOM_N} 个样本。",
                                flush=True,
                            )
                            n_target_j = REDUCED_RANDOM_N
                            reduced_j = True

                    cur_count = sum(1 for i in range(n_target_j) if (j, i) in existing_random)
                    if done_in_session % 200 == 0 or cur_count == n_target_j:
                        elapsed = time.perf_counter() - t_j0
                        rate = done_in_session / max(elapsed, 1e-9)
                        rem_items = max(0, n_target_j - cur_count)
                        rem = rem_items / max(rate, 1e-9)
                        cur_recs = [
                            existing_random[(j, i)]
                            for i in range(n_target_j)
                            if (j, i) in existing_random
                        ]
                        n_e_now = sum(1 for r in cur_recs if r["pass_e"])
                        n_ef_now = sum(1 for r in cur_recs if r["pass_ef"])
                        print(
                            f"  [M6] j={j}: {cur_count}/{n_target_j} "
                            f"({elapsed:.0f}s, 剩余约 {rem/60:.1f} min) | "
                            f"E={n_e_now}, E+F={n_ef_now}",
                            flush=True,
                        )
                        summary["m6_random_sets"][str(j)] = _summarize_random_records(
                            cur_recs,
                            j=j,
                            delta_g_mean=delta_g_mean,
                            delta_star=delta_star,
                            r_star_val=r_star_val,
                            n_target=n_target_j,
                            reduced_from_2000=reduced_j,
                            elapsed_sec=round(elapsed, 3),
                        )
                        _save_all_summaries(out_dir, summary)

            final_recs_j = [
                existing_random[(j, i)]
                for i in range(n_target_j)
                if (j, i) in existing_random
            ]
            summary["m6_random_sets"][str(j)] = _summarize_random_records(
                final_recs_j,
                j=j,
                delta_g_mean=delta_g_mean,
                delta_star=delta_star,
                r_star_val=r_star_val,
                n_target=n_target_j,
                reduced_from_2000=reduced_j,
                elapsed_sec=round(time.perf_counter() - t_j0, 3),
            )
            _save_all_summaries(out_dir, summary)

    print(
        f"[done] 全部可行性测量完成，总耗时 {(time.perf_counter()-t_global)/60:.2f} min。"
        f"输出目录：{out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
