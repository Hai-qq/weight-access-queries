"""运行 GPT-2 small IOI 找头实验、诊断、补充核对及真实模型冒烟。

用法示例：
  HF_HUB_OFFLINE=1 UV_CACHE_DIR=/private/tmp/uv-cache-wspb uv run python scripts/run_ioi.py --smoke --out runs/ioi_smoke
  HF_HUB_OFFLINE=1 UV_CACHE_DIR=/private/tmp/uv-cache-wspb uv run python scripts/run_ioi.py --out runs/ioi
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import transformers

from wspb.ioi import (
    GPT2_REPO,
    GPT2_REVISION,
    H,
    K,
    QUERY_BUDGET,
    REFERENCE_SET,
    TARGET_FRACTION,
    WANG_CLASSES,
    head_str,
    head_wang_class,
    parse_head,
)
from wspb.ioi.data import (
    CANDIDATE_NAMES,
    CANDIDATE_OBJECTS,
    CANDIDATE_PLACES,
    HELDOUT_NAMES,
    HELDOUT_OBJECTS,
    HELDOUT_PLACES,
    HELDOUT_TEMPLATES,
    IOIPrompt,
    assert_aligned_templates,
    build_abc_dataset,
    build_ioi_dataset,
    filter_single_token,
    group_by_template,
)
from wspb.ioi.diagnostics import backup_compensation, partial_curve, zero_sensitivity
from wspb.ioi.methods import IOIOracle, group_split, scan_greedy, scan_topk, weight_score
from wspb.ioi.model import IOIRunner, load_gpt2
from wspb.ioi.pairs import HEADS_PER_LAYER, pair_items, shard_items
from wspb.ioi.protect import ProtectRunner, load_wikitext_chunks
from wspb.ioi.verdicts import C0_RATIO_MIN
from wspb.ioi.weights import copy_scores, q_composition_scores, rank_heads, rank_heads_qcomp

ROOT = Path(__file__).resolve().parents[1]
ALL_PARTS = ("reference", "copy", "methods", "partial", "backup", "zero")
SUPPLEMENTAL_PARTS = ("qcomp", "protect", "heldout", "pairs")
PART_CHOICES = (*ALL_PARTS, *SUPPLEMENTAL_PARTS)
METHOD_CHOICES = ("scan_topk", "scan_greedy", "weight_score", "group_split")
MAIN_SEED = 0
ABC_SEED_OFFSET = 1000
BACKUP_SEEDS = (0, 1, 2, 3, 4, 5)


def _sanitize_json(obj: Any) -> Any:
    """将 NaN/Inf 转为 None、numpy 标量转为原生 Python 类型，保证严格 JSON。"""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _write_json(path: Path, payload: dict[str, Any], *, atomic: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(_sanitize_json(payload), ensure_ascii=False, indent=2) + "\n"
    if not atomic:
        path.write_text(content, encoding="utf-8")
        return
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", prefix=f".{path.name}.", dir=path.parent, delete=False
    ) as output:
        temporary = Path(output.name)
        try:
            output.write(content)
            output.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _unhooked_ld(
    model: transformers.GPT2LMHeadModel,
    dataset: list[IOIPrompt],
    device: str,
) -> np.ndarray:
    """不挂任何钩子，直接调用完整模型 forward 计算每条提示最后位置的 LD。"""
    dev = torch.device(device)
    ld_all = np.empty(len(dataset), dtype=np.float64)
    groups = group_by_template(dataset)
    with torch.inference_mode():
        for _t_idx, idxs in groups.items():
            toks = torch.tensor([dataset[i].token_ids for i in idxs], dtype=torch.long, device=dev)
            ios = torch.tensor([dataset[i].io_token for i in idxs], dtype=torch.long, device=dev)
            ss = torch.tensor([dataset[i].s_token for i in idxs], dtype=torch.long, device=dev)
            out = model(input_ids=toks, use_cache=False, logits_to_keep=1)
            logits_last = out.logits[:, -1, :]
            row_idx = torch.arange(len(idxs), device=dev)
            ld_batch = (
                (logits_last[row_idx, ios] - logits_last[row_idx, ss])
                .to(torch.float64)
                .cpu()
                .numpy()
            )
            ld_all[np.asarray(idxs, dtype=np.int64)] = ld_batch
    return ld_all


def _make_encode(tokenizer: transformers.GPT2TokenizerFast) -> Callable[[str], list[int]]:
    def encode(text: str) -> list[int]:
        return list(tokenizer.encode(text, add_special_tokens=False))

    return encode


def _build_copy_payload(
    scores: dict[str, np.ndarray],
    ranking: list[tuple[int, int]],
    name_count: int,
    top: int = 5,
) -> dict[str, Any]:
    score_arr = scores["score"]
    margin_arr = scores["margin"]
    neg_arr = scores["neg_score"]
    heads_ranked = []
    for idx, (layer_i, head_i) in enumerate(ranking, start=1):
        heads_ranked.append(
            {
                "rank": idx,
                "head": head_str((layer_i, head_i)),
                "layer": layer_i,
                "head_idx": head_i,
                "score": float(score_arr[layer_i, head_i]),
                "margin": float(margin_arr[layer_i, head_i]),
                "neg_score": float(neg_arr[layer_i, head_i]),
                "wang_class": head_wang_class((layer_i, head_i)),
            }
        )
    return {
        "name_count": int(name_count),
        "top": int(top),
        "ranking": [head_str(h) for h in ranking],
        "heads": heads_ranked,
        "score": score_arr.tolist(),
        "margin": margin_arr.tolist(),
        "neg_score": neg_arr.tolist(),
    }


def _load_method_done_keys(path: Path) -> set[tuple[str, int, int | None]]:
    done: set[tuple[str, int, int | None]] = set()
    if not path.is_file():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                seed_val = None if rec.get("seed") is None else int(rec["seed"])
                done.add((str(rec["method"]), int(rec["s"]), seed_val))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"methods.jsonl 第 {line_no} 行格式错误: {exc}") from exc
    return done


def _extract_mean_single_deltas(
    methods_path: Path,
    runner: IOIRunner,
) -> dict[tuple[int, int], float] | None:
    """优先从 methods.jsonl 的 scan_topk 日志或 runner 缓存中提取均值单头降幅，避免重复前向。"""
    n_expected = runner.n_layers * runner.n_heads

    if methods_path.is_file():
        with methods_path.open("r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("method") != "scan_topk":
                    continue
                qlog = rec.get("query_log") or []
                base_ld: float | None = None
                singles: dict[tuple[int, int], float] = {}
                for entry in qlog:
                    heads = entry.get("heads") or []
                    if len(heads) == 0 and base_ld is None:
                        base_ld = float(entry["mean_ld"])
                    elif len(heads) == 1:
                        singles[parse_head(heads[0])] = float(entry["mean_ld"])
                if base_ld is not None and len(singles) == n_expected:
                    return {h: base_ld - ld for h, ld in singles.items()}

    # 回退到 runner 缓存检查
    base_arr = runner._cache.get(("mean", frozenset()))
    if base_arr is not None:
        base_ld = float(base_arr.mean())
        singles = {}
        for l in range(runner.n_layers):
            for h in range(runner.n_heads):
                arr = runner._cache.get(("mean", frozenset(((l, h),))))
                if arr is None:
                    return None
                singles[(l, h)] = base_ld - float(arr.mean())
        return singles

    return None


def run_smoke(out_dir: Path, device: str) -> dict[str, Any]:
    """真实模型冒烟：不做任何带消融的前向，核对分词、对齐、均值前向、空集钩子一致性与复制分。"""
    print(f"[smoke] 载入模型 {GPT2_REPO} @ {GPT2_REVISION}（device={device}）...", flush=True)
    model, tokenizer = load_gpt2(device=device)
    encode = _make_encode(tokenizer)
    bos_id = int(tokenizer.bos_token_id)

    names = filter_single_token(encode, CANDIDATE_NAMES)
    places = filter_single_token(encode, CANDIDATE_PLACES)
    objects = filter_single_token(encode, CANDIDATE_OBJECTS)
    print(
        f"[smoke] 清单筛后个数：names={len(names)}/{len(CANDIDATE_NAMES)}，"
        f"places={len(places)}/{len(CANDIDATE_PLACES)}，"
        f"objects={len(objects)}/{len(CANDIDATE_OBJECTS)}",
        flush=True,
    )

    ioi_prompts = build_ioi_dataset(
        encode, bos_id, seed=MAIN_SEED, per_cell=32, names=names, places=places, objects=objects
    )
    abc_prompts = build_abc_dataset(
        encode,
        bos_id,
        seed=MAIN_SEED + ABC_SEED_OFFSET,
        per_template=64,
        names=names,
        places=places,
        objects=objects,
    )
    template_lengths = assert_aligned_templates(ioi_prompts, abc_prompts)
    print(
        f"[smoke] 构造完成：IOI={len(ioi_prompts)} 条，ABC={len(abc_prompts)} 条，"
        f"模板长度={template_lengths}",
        flush=True,
    )

    runner = IOIRunner(model, ioi_prompts, abc_prompts, device=device)
    t_mean0 = time.perf_counter()
    runner.compute_means()
    mean_seconds = time.perf_counter() - t_mean0
    print(
        f"[smoke] compute_means 完成：n_mean_forwards={runner.n_mean_forwards}，用时 {mean_seconds:.3f}s",
        flush=True,
    )

    # 空集合 run（挂钩但无消融）与完全不挂钩模型前向的 LD 一致性
    res_empty = runner.run(frozenset(), mode="mean", capture=False, use_cache=False)
    ld_unhooked = _unhooked_ld(model, ioi_prompts, device=device)
    max_abs_diff = float(np.max(np.abs(res_empty.ld - ld_unhooked)))
    print(f"[smoke] 空集合 run 与不挂钩前向最大绝对差：{max_abs_diff:.3e}", flush=True)

    # 计时一次不经缓存的空集合查询
    t_q0 = time.perf_counter()
    res_timed = runner.run(frozenset(), mode="mean", capture=False, use_cache=False)
    single_query_seconds = time.perf_counter() - t_q0
    ld_clean_mean = float(res_timed.ld.mean())
    io_beats_s = float((res_timed.ld > 0).mean())
    print(
        f"[smoke] 单次空集合查询用时：{single_query_seconds:.3f}s；"
        f"LD̄(∅)={ld_clean_mean:.4f}；IO>S 比例={io_beats_s:.4f}",
        flush=True,
    )

    # 只读权重复制分（0 次消融前向）
    name_token_ids = [encode(" " + w)[0] for w in names]
    t_copy0 = time.perf_counter()
    scores = copy_scores(model, name_token_ids, top=5)
    ranking = rank_heads(scores)
    copy_seconds = time.perf_counter() - t_copy0
    copy_payload = _build_copy_payload(scores, ranking, name_count=len(names), top=5)
    top22 = copy_payload["heads"][:22]
    print(f"[smoke] 复制分计算完成（{copy_seconds:.3f}s），前 22 个头：", flush=True)
    for item in top22:
        cls_label = item["wang_class"] or "-"
        print(
            f"  #{item['rank']:2d}  {item['head']:>5s}  score={item['score']:.4f}  "
            f"margin={item['margin']:+.4f}  neg={item['neg_score']:.4f}  class={cls_label}",
            flush=True,
        )

    smoke_payload: dict[str, Any] = {
        "repo": GPT2_REPO,
        "revision": GPT2_REVISION,
        "device": device,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "bos_id": bos_id,
        "counts": {
            "names_raw": len(CANDIDATE_NAMES),
            "names_kept": len(names),
            "places_raw": len(CANDIDATE_PLACES),
            "places_kept": len(places),
            "objects_raw": len(CANDIDATE_OBJECTS),
            "objects_kept": len(objects),
        },
        "names": names,
        "places": places,
        "objects": objects,
        "n_ioi_prompts": len(ioi_prompts),
        "n_abc_prompts": len(abc_prompts),
        "template_lengths": {str(k): v for k, v in template_lengths.items()},
        "n_mean_forwards": runner.n_mean_forwards,
        "mean_forward_seconds": mean_seconds,
        "max_abs_ld_diff": max_abs_diff,
        "single_query_seconds": single_query_seconds,
        "ld_clean_mean": ld_clean_mean,
        "io_beats_s_rate": io_beats_s,
        "copy_seconds": copy_seconds,
        "copy_top22": top22,
        "n_empty_forwards": runner.n_forwards,
        "n_ablated_forwards": 0,
    }
    out_path = out_dir / "smoke.json"
    _write_json(out_path, smoke_payload)
    print(f"[smoke] 已写入 {out_path}", flush=True)
    return smoke_payload


def build_method_schedule(
    group_seeds: list[int],
    methods: list[str] | None = None,
) -> list[tuple[str, int, int | None]]:
    """methods 阶段的运行清单 (方法, s, 种子)；methods 只保留其中几种方法（并行拆分用）。"""
    wanted = set(METHOD_CHOICES if methods is None else methods)
    unknown = wanted - set(METHOD_CHOICES)
    if unknown:
        raise ValueError(f"未知方法: {sorted(unknown)}")
    schedule: list[tuple[str, int, int | None]] = [
        ("scan_topk", K, None),
        ("scan_greedy", K, None),
        ("weight_score", K, None),
    ]
    for s_val in (K, 2 * K, 4 * K):
        for seed_val in group_seeds:
            schedule.append(("group_split", s_val, int(seed_val)))
    return [item for item in schedule if item[0] in wanted]


def run_full(
    out_dir: Path,
    device: str,
    parts: list[str],
    group_seeds: list[int],
    force: bool,
    methods: list[str] | None = None,
) -> None:
    """运行选定阶段的完整 IOI 实验与诊断，支持断点续跑与 --force 重跑。"""
    method_filter = set(METHOD_CHOICES if methods is None else methods)
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = set(parts)
    ordered_parts = [p for p in ALL_PARTS if p in selected]

    print(f"[ioi] 载入模型 {GPT2_REPO} @ {GPT2_REVISION}（device={device}）...", flush=True)
    model, tokenizer = load_gpt2(device=device)
    encode = _make_encode(tokenizer)
    bos_id = int(tokenizer.bos_token_id)

    names = filter_single_token(encode, CANDIDATE_NAMES)
    places = filter_single_token(encode, CANDIDATE_PLACES)
    objects = filter_single_token(encode, CANDIDATE_OBJECTS)
    name_token_ids = [encode(" " + w)[0] for w in names]
    print(
        f"[ioi] 清单筛后：names={len(names)}, places={len(places)}, objects={len(objects)}",
        flush=True,
    )

    ioi_prompts = build_ioi_dataset(
        encode, bos_id, seed=MAIN_SEED, per_cell=32, names=names, places=places, objects=objects
    )
    abc_prompts = build_abc_dataset(
        encode,
        bos_id,
        seed=MAIN_SEED + ABC_SEED_OFFSET,
        per_template=64,
        names=names,
        places=places,
        objects=objects,
    )
    assert_aligned_templates(ioi_prompts, abc_prompts)

    runner = IOIRunner(model, ioi_prompts, abc_prompts, device=device)
    mean_seconds: float | None = None

    def ensure_means() -> None:
        nonlocal mean_seconds
        if runner.means is None:
            t0 = time.perf_counter()
            runner.compute_means()
            mean_seconds = time.perf_counter() - t0
            print(f"[ioi] 主参照集 compute_means 完成（{mean_seconds:.3f}s）", flush=True)

    ref_path = out_dir / "reference.json"
    copy_path = out_dir / "copy_scores.json"
    methods_path = out_dir / "methods.jsonl"
    partial_path = out_dir / "partial.json"
    backup_path = out_dir / "backup.json"
    zero_path = out_dir / "zero.json"

    ref_data: dict[str, Any] | None = None
    copy_data: dict[str, Any] | None = None

    # 1. reference
    if "reference" in ordered_parts:
        if ref_path.is_file() and not force:
            print(f"[reference] 已存在，跳过：{ref_path}", flush=True)
            ref_data = json.loads(ref_path.read_text(encoding="utf-8"))
        else:
            ensure_means()
            forwards_before = runner.n_forwards
            runner.clear_cache()
            t0 = time.perf_counter()
            clean_res = runner.run(frozenset(), mode="mean", capture=False, use_cache=True)
            single_query_seconds = time.perf_counter() - t0
            g_res = runner.run(frozenset(REFERENCE_SET), mode="mean", capture=False, use_cache=True)

            ld_clean = float(clean_res.ld.mean())
            io_beats_s = float((clean_res.ld > 0).mean())
            ld_g = float(g_res.ld.mean())
            delta_g = ld_clean - ld_g
            delta_star = TARGET_FRACTION * delta_g

            ref_data = {
                "repo": GPT2_REPO,
                "revision": GPT2_REVISION,
                "device": device,
                "torch_version": torch.__version__,
                "transformers_version": transformers.__version__,
                "H": H,
                "k": K,
                "N": len(ioi_prompts),
                "target_fraction": TARGET_FRACTION,
                "query_budget": QUERY_BUDGET,
                "seed": MAIN_SEED,
                "abc_seed": MAIN_SEED + ABC_SEED_OFFSET,
                "reference_set": [head_str(h) for h in REFERENCE_SET],
                "names": names,
                "places": places,
                "objects": objects,
                "n_names": len(names),
                "n_places": len(places),
                "n_objects": len(objects),
                "ld_clean": ld_clean,
                "io_beats_s_rate": io_beats_s,
                "ld_g": ld_g,
                "delta_g": delta_g,
                "delta_star": delta_star,
                "single_query_seconds": single_query_seconds,
                "n_mean_forwards": runner.n_mean_forwards,
                "mean_forward_seconds": mean_seconds,
                "n_forwards": int(runner.n_forwards - forwards_before),
            }
            _write_json(ref_path, ref_data)
            print(
                f"[reference] LD̄(∅)={ld_clean:.4f}, Δ(G)={delta_g:.4f}, "
                f"Δ*={delta_star:.4f}, 单次查询={single_query_seconds:.3f}s",
                flush=True,
            )

    # 2. copy
    if "copy" in ordered_parts:
        if copy_path.is_file() and not force:
            print(f"[copy] 已存在，跳过：{copy_path}", flush=True)
            copy_data = json.loads(copy_path.read_text(encoding="utf-8"))
        else:
            t0 = time.perf_counter()
            scores = copy_scores(model, name_token_ids, top=5)
            ranking = rank_heads(scores)
            copy_data = _build_copy_payload(scores, ranking, name_count=len(names), top=5)
            _write_json(copy_path, copy_data)
            print(
                f"[copy] 复制分计算完成（{time.perf_counter() - t0:.3f}s），"
                f"前 5 头：{copy_data['ranking'][:5]}",
                flush=True,
            )

    # 3. methods
    if "methods" in ordered_parts:
        schedule = build_method_schedule(group_seeds, sorted(method_filter))

        if force:
            done_keys: set[tuple[str, int, int | None]] = set()
            if methods_path.exists():
                methods_path.write_text("", encoding="utf-8")
        else:
            done_keys = _load_method_done_keys(methods_path)

        pending = [item for item in schedule if item not in done_keys]
        if not pending:
            print(f"[methods] 全部 {len(schedule)} 次运行均已完成，跳过。", flush=True)
        else:
            ensure_means()
            # 获取 delta_star
            if ref_data is None and ref_path.is_file():
                ref_data = json.loads(ref_path.read_text(encoding="utf-8"))
            if ref_data is not None:
                delta_star = float(ref_data["delta_star"])
            else:
                ld_clean = float(runner.run(frozenset(), mode="mean").ld.mean())
                ld_g = float(runner.run(frozenset(REFERENCE_SET), mode="mean").ld.mean())
                delta_star = TARGET_FRACTION * (ld_clean - ld_g)

            # 如需 weight_score，获取复制分排名
            ranking_tuples: list[tuple[int, int]] | None = None
            if any(m == "weight_score" for m, _, _ in pending):
                if copy_data is None and copy_path.is_file():
                    copy_data = json.loads(copy_path.read_text(encoding="utf-8"))
                if copy_data is not None:
                    ranking_tuples = [parse_head(s) for s in copy_data["ranking"]]
                else:
                    scores = copy_scores(model, name_token_ids, top=5)
                    ranking_tuples = rank_heads(scores)

            with methods_path.open("a", encoding="utf-8") as f:
                for method_name, s_val, seed_val in pending:
                    t0 = time.perf_counter()
                    oracle = IOIOracle(runner, mode="mean", s_max=s_val, budget=QUERY_BUDGET)
                    if method_name == "scan_topk":
                        res = scan_topk(oracle, delta_star, k=K)
                    elif method_name == "scan_greedy":
                        res = scan_greedy(oracle, delta_star, k=K)
                    elif method_name == "weight_score":
                        assert ranking_tuples is not None
                        res = weight_score(oracle, delta_star, ranking_tuples, k=K)
                    elif method_name == "group_split":
                        assert seed_val is not None
                        res = group_split(oracle, delta_star, s=s_val, seed=seed_val, k=K)
                    else:
                        raise ValueError(f"未知方法: {method_name}")
                    elapsed = time.perf_counter() - t0
                    record = res.to_dict()
                    record["seconds"] = round(elapsed, 4)
                    f.write(json.dumps(_sanitize_json(record), ensure_ascii=False) + "\n")
                    f.flush()
                    print(
                        f"[methods] {method_name} s={s_val} seed={seed_val}: "
                        f"success={res.success} q={res.n_queries} stage={res.stage} "
                        f"delta={res.final_delta} ({elapsed:.2f}s)",
                        flush=True,
                    )

    # 4. partial (D1)
    if "partial" in ordered_parts:
        if partial_path.is_file() and not force:
            print(f"[partial] 已存在，跳过：{partial_path}", flush=True)
        else:
            ensure_means()
            t0 = time.perf_counter()
            d1 = partial_curve(runner, REFERENCE_SET, seed=20261127, max_subsets=50, mode="mean")
            _write_json(partial_path, d1)
            print(
                f"[partial] D1 完成（{time.perf_counter() - t0:.2f}s，"
                f"新增前向 {d1['n_forwards']} 次），可加性比={d1['additivity_ratio']:.4f}",
                flush=True,
            )

    # 5. backup (D2，主提示集 seed 0 + 重抽样 seed 1–5)
    if "backup" in ordered_parts:
        if backup_path.is_file() and not force:
            print(f"[backup] 已存在，跳过：{backup_path}", flush=True)
        else:
            t0 = time.perf_counter()
            by_seed: dict[str, Any] = {}
            total_forwards = 0
            total_mean_forwards = 0
            for s_seed in BACKUP_SEEDS:
                if s_seed == MAIN_SEED:
                    ensure_means()
                    seed_runner = runner
                    mean_fw_before = runner.n_mean_forwards
                    d2 = backup_compensation(seed_runner, mode="mean")
                    mean_fw_used = runner.n_mean_forwards - mean_fw_before
                else:
                    ioi_s = build_ioi_dataset(
                        encode,
                        bos_id,
                        seed=s_seed,
                        per_cell=32,
                        names=names,
                        places=places,
                        objects=objects,
                    )
                    abc_s = build_abc_dataset(
                        encode,
                        bos_id,
                        seed=s_seed + ABC_SEED_OFFSET,
                        per_template=64,
                        names=names,
                        places=places,
                        objects=objects,
                    )
                    assert_aligned_templates(ioi_s, abc_s)
                    seed_runner = IOIRunner(model, ioi_s, abc_s, device=device)
                    seed_runner.compute_means()
                    d2 = backup_compensation(seed_runner, mode="mean")
                    mean_fw_used = seed_runner.n_mean_forwards

                d2["seed"] = s_seed
                d2["abc_seed"] = s_seed + ABC_SEED_OFFSET
                d2["n_mean_forwards"] = mean_fw_used
                by_seed[str(s_seed)] = d2
                total_forwards += int(d2["n_forwards"])
                total_mean_forwards += int(mean_fw_used)
                print(
                    f"[backup] seed={s_seed}: "
                    f"ABBA R={d2['splits']['ABBA']['R']:.4f} gain={d2['splits']['ABBA']['backup_dla_gain']:+.4f}; "
                    f"BABA R={d2['splits']['BABA']['R']:.4f} gain={d2['splits']['BABA']['backup_dla_gain']:+.4f}",
                    flush=True,
                )

            payload = {
                "mode": "mean",
                "seeds": list(BACKUP_SEEDS),
                "by_seed": by_seed,
                "total_n_forwards": total_forwards,
                "total_n_mean_forwards": total_mean_forwards,
                "seconds": round(time.perf_counter() - t0, 4),
            }
            _write_json(backup_path, payload)
            print(f"[backup] D2 完成（{payload['seconds']:.2f}s）", flush=True)

    # 6. zero (D3)
    if "zero" in ordered_parts:
        if zero_path.is_file() and not force:
            print(f"[zero] 已存在，跳过：{zero_path}", flush=True)
        else:
            t0 = time.perf_counter()
            mean_singles = _extract_mean_single_deltas(methods_path, runner)
            if mean_singles is None:
                ensure_means()
            d3 = zero_sensitivity(
                runner,
                mean_single_deltas=mean_singles,
                reference_set=REFERENCE_SET,
                k=K,
                include_backup=True,
            )
            _write_json(zero_path, d3)
            print(
                f"[zero] D3 完成（{time.perf_counter() - t0:.2f}s，前向 {d3['n_forwards']} 次）："
                f"Spearman={d3['spearman_rho']:.4f}, 前 {K} 重合={d3['top_k_overlap']}/{K}",
                flush=True,
            )


def _review_sets(methods_path: Path, qcomp: dict[str, Any] | None) -> list[dict[str, Any]]:
    """保留每次方法运行的来源，并附上对照集合及已验证过的 Q 组合分集合。"""
    rows = []
    with methods_path.open(encoding="utf-8") as methods:
        for raw in methods:
            if raw.strip():
                row = json.loads(raw)
                rows.append({
                    "method": row["method"], "s": row["s"], "seed": row["seed"],
                    "heads": [head_str(h) for h in sorted(map(parse_head, row["final_set"]))],
                })
    keys = [(row["method"], row["s"], row["seed"]) for row in rows]
    expected = build_method_schedule(list(range(10)))
    if len(keys) != len(expected) or set(keys) != set(expected):
        raise ValueError(f"{methods_path} 需要含完整且无重复的 33 次方法运行。")
    rows.extend(
        {"label": label, "heads": [head_str(h) for h in sorted(heads)]}
        for label, heads in (("G", REFERENCE_SET), ("NM", WANG_CLASSES["name_mover"]), ("∅", ()))
    )
    if qcomp is not None and qcomp.get("result") is not None:
        result = qcomp["result"]
        rows.append({
            "label": "M5", "describe_only": True,
            "heads": [head_str(h) for h in sorted(map(parse_head, result["final_set"]))],
        })
    return rows


def _run_protect(
    model: transformers.GPT2LMHeadModel,
    encode: Callable[[str], list[int]],
    bos_id: int,
    device: str,
    review_sets: list[dict[str, Any]],
    smoke: bool,
) -> dict[str, Any]:
    start = time.perf_counter()
    n_chunks = 8 if smoke else 256
    n_random = 3 if smoke else 100
    chunks = load_wikitext_chunks(encode, bos_id, ROOT / "data/wikitext2/test.txt", n_chunks=n_chunks)
    runner = ProtectRunner(model, chunks, device=device)
    clean_start = time.perf_counter()
    clean_ce = runner.ce(())
    clean_forward_seconds = time.perf_counter() - clean_start
    seed = 20261128
    rng = np.random.default_rng(seed)
    method_sizes = {len(row["heads"]) for row in review_sets if "method" in row}
    # 预注册要报 G、NM 的分位：对照集合（G、NM、M5）的大小也补随机参照，空集不需要。
    extra_sizes = {len(row["heads"]) for row in review_sets if "method" not in row and row["heads"]} - method_sizes
    # 先抽预注册的参照，追加 M5 描述性参照时不改变原方法组的随机样本。
    sizes = sorted(method_sizes) + sorted(extra_sizes)
    random_sets: dict[int, list[dict[str, Any]]] = {}
    for size in sizes:
        random_sets[size] = []
        for _ in range(n_random):
            heads = sorted(divmod(int(i), HEADS_PER_LAYER) for i in rng.choice(H, size=size, replace=False))
            random_sets[size].append({
                "heads": [head_str(h) for h in heads],
                "delta_ce": runner.ce(heads) - clean_ce,
            })
    reviewed = []
    for row in review_sets:
        heads = list(map(parse_head, row["heads"]))
        delta = runner.ce(heads) - clean_ce
        controls = random_sets.get(len(heads))
        percentile = sum(item["delta_ce"] < delta for item in controls) / len(controls) if controls else None
        reviewed.append({**row, "delta_ce": delta, "percentile": percentile})
    delta_g = next(row["delta_ce"] for row in reviewed if row.get("label") == "G")
    for row in reviewed:
        row["delta_ce_over_g"] = row["delta_ce"] / delta_g if delta_g != 0 else None
    return {
        "n_chunks": n_chunks, "chunk_len": chunks.shape[1] - 1, "seed": seed,
        "ce_clean": clean_ce, "clean_forward_seconds": clean_forward_seconds,
        "review_sets": reviewed, "random_sets": random_sets,
        "n_forwards": runner.n_forwards, "n_passes": runner.n_passes,
        "seconds": time.perf_counter() - start,
    }


def _run_heldout(
    model: transformers.GPT2LMHeadModel,
    encode: Callable[[str], list[int]],
    bos_id: int,
    device: str,
    review_sets: list[dict[str, Any]],
) -> dict[str, Any]:
    start = time.perf_counter()
    lists = {
        "names": filter_single_token(encode, HELDOUT_NAMES),
        "places": filter_single_token(encode, HELDOUT_PLACES),
        "objects": filter_single_token(encode, HELDOUT_OBJECTS),
    }
    prompts = build_ioi_dataset(encode, bos_id, seed=100, per_cell=64, templates=HELDOUT_TEMPLATES, **lists)
    abc = build_abc_dataset(encode, bos_id, seed=1100, per_template=128, templates=HELDOUT_TEMPLATES, **lists)
    runner = IOIRunner(model, prompts, abc, device=device)
    ld_clean = float(runner.run(()).ld.mean())
    delta_g = ld_clean - float(runner.run(REFERENCE_SET).ld.mean())
    delta_star = TARGET_FRACTION * delta_g
    reviewed = []
    for row in review_sets:
        delta = ld_clean - float(runner.run(map(parse_head, row["heads"])).ld.mean())
        reviewed.append({**row, "delta": delta, "retained": delta >= delta_star})
    return {
        **lists, "templates": list(HELDOUT_TEMPLATES),
        "seed": 100, "abc_seed": 1100, "n_ioi_prompts": len(prompts), "n_abc_prompts": len(abc),
        "ld_clean": ld_clean, "delta_g": delta_g, "delta_star": delta_star,
        "c0": delta_g >= C0_RATIO_MIN * ld_clean, "review_sets": reviewed,
        "n_forwards": runner.n_forwards, "n_mean_forwards": runner.n_mean_forwards,
        "seconds": time.perf_counter() - start,
    }


def _run_pairs(
    runner: IOIRunner, path: Path, shard: tuple[int, int], metadata: dict[str, Any],
    smoke: bool, force: bool,
) -> None:
    import fcntl

    index, count = shard
    items = pair_items()
    items = shard_items(items[:5] if smoke else items, index, count)
    path.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    abba_mask = np.asarray([prompt.order == "ABBA" for prompt in runner.dataset], dtype=bool)
    done = set()
    assigned = set(items)
    with path.open("a+b") as output:
        try:
            fcntl.flock(output, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"已有进程正在写入分片 {path}。") from exc
        if force:
            output.truncate(0)
        else:
            output.seek(0)
            for line_no, raw in enumerate(output, start=1):
                if not raw.strip():
                    continue
                terminated = raw.endswith(b"\n")
                try:
                    row = json.loads(raw)
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    if terminated:
                        raise ValueError(f"{path}:{line_no} JSON 解析失败。") from exc
                    # 非完整的末行是未写完的记录，续跑只补这一项。
                    output.truncate(output.tell() - len(raw))
                    break
                heads = tuple(sorted(map(parse_head, row["heads"])))
                if heads not in assigned or heads in done:
                    raise ValueError(f"{path}:{line_no} 头集重复或不属于此分片。")
                if any(row.get(key) != value for key, value in metadata.items()):
                    raise ValueError(f"{path}:{line_no} 与本次运行的模型元数据不一致。")
                if any(not math.isfinite(float(row[key])) for key in ("ld", "ld_abba", "ld_baba")):
                    raise ValueError(f"{path}:{line_no} LD 无效。")
                done.add(heads)
                if not terminated:
                    output.write(b"\n")
                    break
        for heads in items:
            if heads in done:
                continue
            ld = runner.run(heads, use_cache=False).ld
            row = {
                "heads": [head_str(h) for h in heads], "ld": float(ld.mean()),
                "ld_abba": float(ld[abba_mask].mean()), "ld_baba": float(ld[~abba_mask].mean()),
                **metadata,
            }
            output.write((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
            output.flush()
    print(
        f"[pairs] {path}：新增 {len(items) - len(done)} 项，已完成 {len(items)} 项"
        f"（{time.perf_counter() - start:.2f}s）",
        flush=True,
    )


def run_supplemental(
    out_dir: Path, device: str, parts: list[str], *, smoke: bool, force: bool,
    pair_shard: tuple[int, int], source_dir: Path = ROOT / "runs/ioi",
) -> None:
    """执行 5.19 的选定核对。5.18 产物从 source_dir 读取。"""
    print(f"[ioi] 载入模型 {GPT2_REPO} @ {GPT2_REVISION}（device={device}）...", flush=True)
    model, tokenizer = load_gpt2(device=device)
    encode = _make_encode(tokenizer)
    bos_id = int(tokenizer.bos_token_id)
    metadata = {
        "repo": GPT2_REPO, "revision": GPT2_REVISION, "device": device,
        "torch_version": torch.__version__, "transformers_version": transformers.__version__,
        "torch_num_threads": torch.get_num_threads(), "smoke": smoke,
    }
    main_runner = None
    qcomp_path = out_dir / "qcomp.json"
    qcomp = None
    reads_qcomp = any(part in parts for part in ("qcomp", "protect", "heldout"))
    if reads_qcomp and qcomp_path.is_file() and not ("qcomp" in parts and force):
        qcomp = json.loads(qcomp_path.read_text(encoding="utf-8"))
    run_qcomp = "qcomp" in parts and (
        qcomp is None or any(qcomp.get(key) != value for key, value in metadata.items())
    )
    if "pairs" in parts or (run_qcomp and not smoke):
        lists = {
            "names": filter_single_token(encode, CANDIDATE_NAMES),
            "places": filter_single_token(encode, CANDIDATE_PLACES),
            "objects": filter_single_token(encode, CANDIDATE_OBJECTS),
        }
        prompts = build_ioi_dataset(encode, bos_id, seed=MAIN_SEED, **lists)
        abc = build_abc_dataset(encode, bos_id, seed=MAIN_SEED + ABC_SEED_OFFSET, **lists)
        main_runner = IOIRunner(model, prompts, abc, device=device)

    if run_qcomp:
        start = time.perf_counter()
        copy_data = json.loads((source_dir / "copy_scores.json").read_text(encoding="utf-8"))
        readers = rank_heads(copy_data)[:3]
        scores = q_composition_scores(model, readers)
        ranking = rank_heads_qcomp(scores, copy_data)
        result = None
        delta_star = None
        if not smoke:
            assert main_runner is not None
            reference = json.loads((source_dir / "reference.json").read_text(encoding="utf-8"))
            delta_star = float(reference["delta_star"])
            main_runner.compute_means()
            method_start = time.perf_counter()
            oracle = IOIOracle(main_runner, mode="mean", s_max=K, budget=QUERY_BUDGET)
            result = weight_score(oracle, delta_star, ranking, k=K).to_dict()
            result["seconds"] = round(time.perf_counter() - method_start, 4)
        qcomp = {
            **metadata, "readers": [head_str(h) for h in readers], "scores": scores.tolist(),
            "ranking": [head_str(h) for h in ranking], "delta_star": delta_star, "result": result,
            "seconds": time.perf_counter() - start,
        }
        _write_json(qcomp_path, qcomp, atomic=True)
        print(f"[qcomp] 已写入 {qcomp_path}", flush=True)
    elif "qcomp" in parts:
        print(f"[qcomp] 已存在，跳过：{qcomp_path}", flush=True)

    if "protect" in parts or "heldout" in parts:
        review_sets = _review_sets(source_dir / "methods.jsonl", None if smoke else qcomp)
        for part in ("protect", "heldout"):
            if part not in parts:
                continue
            path = out_dir / f"{part}.json"
            if path.is_file() and not force:
                previous = json.loads(path.read_text(encoding="utf-8"))
                sources = [
                    {key: row[key] for key in ("method", "s", "seed", "label", "describe_only", "heads") if key in row}
                    for row in previous["review_sets"]
                ]
                if sources == review_sets and all(previous.get(key) == value for key, value in metadata.items()):
                    print(f"[{part}] 已存在，跳过：{path}", flush=True)
                    continue
            print(f"[{part}] 开始计算 {len(review_sets)} 个受检条目。", flush=True)
            args = (model, encode, bos_id, device, review_sets)
            payload = _run_protect(*args, smoke=smoke) if part == "protect" else _run_heldout(*args)
            _write_json(path, {**metadata, **payload}, atomic=True)
            print(f"[{part}] 已写入 {path}（{payload['seconds']:.2f}s）", flush=True)

    if "pairs" in parts:
        assert main_runner is not None
        index, count = pair_shard
        _run_pairs(main_runner, out_dir / "pairs" / f"shard_{index}_of_{count}.jsonl",
                   pair_shard, metadata, smoke, force)


def _parse_pair_shard(value: str) -> tuple[int, int]:
    try:
        index, count = map(int, value.split("/"))
        if 0 <= index < count:
            return index, count
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("分片格式为 i/N，且 0 ≤ i < N。")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="输出目录（默认 runs/ioi，补充核对冒烟默认 runs/ioi_smoke）")
    parser.add_argument("--device", type=str, default="cpu", help="运行设备（默认 cpu）")
    parser.add_argument(
        "--parts",
        nargs="+",
        choices=PART_CHOICES,
        default=list(ALL_PARTS),
        help="要运行的模块（默认只跑 5.18 的模块）",
    )
    parser.add_argument(
        "--group-seeds",
        nargs="+",
        type=int,
        default=list(range(10)),
        help="group_split 使用的随机种子列表（默认 0..9）",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=METHOD_CHOICES,
        default=list(METHOD_CHOICES),
        help="methods 阶段只跑这些方法（默认全部；并行拆分时用，各进程写不同 --out 再合并 methods.jsonl）",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="跑真实模型冒烟；选定 5.19 模块时跑其冒烟版",
    )
    parser.add_argument("--pair-shard", type=_parse_pair_shard, default=(0, 1), help="穷举分片 i/N")
    parser.add_argument("--threads", type=int, default=3, help="补充核对的 Torch CPU 线程数")
    parser.add_argument(
        "--force",
        action="store_true",
        help="忽略已有输出文件强制重跑",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    supplemental = [part for part in SUPPLEMENTAL_PARTS if part in args.parts]
    out_dir = args.out or ROOT / ("runs/ioi_smoke" if args.smoke and supplemental else "runs/ioi")
    if supplemental and args.threads < 1:
        parser.error("--threads 必须为正整数。")
    if supplemental and args.smoke and out_dir.resolve() == (ROOT / "runs/ioi").resolve():
        parser.error("补充核对的冒烟输出需与正式输出目录分开。")
    if args.smoke and not supplemental:
        run_smoke(out_dir, device=args.device)
    if not args.smoke and any(part in ALL_PARTS for part in args.parts):
        run_full(
            out_dir=out_dir, device=args.device, parts=list(args.parts),
            group_seeds=list(args.group_seeds), force=args.force, methods=list(args.methods),
        )
    if supplemental:
        torch.set_num_threads(args.threads)
        run_supplemental(
            out_dir, args.device, supplemental, smoke=args.smoke, force=args.force,
            pair_shard=args.pair_shard,
        )


if __name__ == "__main__":
    main()
