"""运行 greater-than 正式实验各部分，按完整运行或随机样本保存断点。"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from statistics import mean, median
from typing import Any, Callable, Iterable

if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch

from run_ioi_step4 import (
    _append_jsonl_row,
    _lock_exclusive,
    _open_resume_jsonl,
    _parse_shard,
    _sha256_int,
    _shard_jsonl_path,
    generate_part2_sets,
    shard_slice,
)
from wspb.greater_than import K_GT, REFERENCE_SET, head_str, parse_head
from wspb.greater_than.oracle import GTQueryOracle, GTSplitSetup, Head
from wspb.head_permute import random_within_layer_perms
from wspb.ioi.criterion import STEP4_BUDGET, BilledOracle, BillingCounter, TwoRegionJudge, evaluate_s2c
from wspb.ioi.methods import group_split, scan_greedy, scan_topk

ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = ROOT / "runs/gt_formal"
WIKITEXT_PATH = ROOT / "data/wikitext2/test.txt"
SPLIT_RANGES = {
    "calib": ("calib", (0, 256)),
    "search": ("eval", (512, 768)),
    "heldout": ("query", (768, 1024)),
}
LITERATURE_LAYERS = tuple(sorted({layer for layer, _ in REFERENCE_SET}))
# 可行性报告测量 3 和 8 的两个排序，前七名是同一头集。
FEASIBILITY_PROFILE_TOP7 = ("9.1", "7.10", "8.11", "6.9", "10.7", "5.5", "8.8")
FEASIBILITY_ATTR_TOP7 = ("9.1", "7.10", "8.11", "6.9", "5.5", "10.7", "8.8")
MAX_REPAIR_STEPS = 50
PILOT_QUERIES = 20
PD_EMPTY_ATOL = 1e-5


def _job(method: str, s: int = K_GT, seed: int | None = None) -> dict[str, Any]:
    run_id = f"{method}_s{s}" if seed is None else f"{method}_s{s}_seed{seed}"
    return {"run_id": run_id, "method": method, "s": s, "seed": seed}


def build_search_jobs(part: str, *, reduced_calib: bool = False) -> list[dict[str, Any]]:
    literature_seeds = range(5 if part == "calib" else 10)
    search_seeds = range(3) if reduced_calib else literature_seeds
    # 剖面和白盒放同一分片，scan_topk 可以复用剖面前向，但提示集照常计费。
    jobs = [_job("single_head_profile"), _job("scan_topk"), _job("whitebox_attr")]
    # 将较长的逐轮扫描放到另一分片，避免叠在共享剖面和白盒修补上。
    jobs.extend([_job("literature"), _job("scan_greedy")])
    jobs.extend(_job("group_split", s, seed) for s in (7, 14, 28) for seed in search_seeds)
    jobs.extend(_job("layer_prior", K_GT, seed) for seed in search_seeds)
    jobs.extend(_job("literature", K_GT, seed) for seed in literature_seeds)

    if part == "calib":
        n_random, n_protect = (500 if reduced_calib else 1000), 100
    else:
        n_random, n_protect = 3000, 200
    manifest = generate_part2_sets(
        n_sets=n_random, n_protect_sample=n_protect, set_size=K_GT, seed_tag=f"gt_random_{part}"
    )
    jobs.extend(
        {"run_id": f"random_{row['idx']:04d}", "method": "random", "s": K_GT, **row}
        for row in manifest["sets"]
    )
    return jobs


def jobs_for_shard(
    jobs: list[dict[str, Any]], part: str, shard: tuple[int, int]
) -> list[dict[str, Any]]:
    index, count = shard
    if part == "heldout":
        return shard_slice(jobs, index, count)
    return (jobs[:3] if index == 0 else []) + shard_slice(jobs[3:], index, count)


def read_completed_part(
    out_dir: Path, part: str
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """读取完整分片，缺失、重复或混入另一种分片配置时停止。"""
    reference = json.loads((out_dir / "reference.json").read_text(encoding="utf-8"))
    config = reference["run_config"]
    if config["part"] != part:
        raise ValueError(f"{out_dir} 的 reference.json 属于 {config['part']}，预期 {part}。")
    sizes = config["shard_sizes"]
    paths = [_shard_jsonl_path(out_dir, "results", (i, len(sizes))) for i in range(len(sizes))]
    expected_paths = set(paths)
    actual_paths = set(out_dir.glob("results*.jsonl"))
    if actual_paths != expected_paths:
        raise ValueError(
            f"{out_dir} 分片不完整或配置不一致，"
            f"缺少 {sorted(p.name for p in expected_paths - actual_paths)}，"
            f"多出 {sorted(p.name for p in actual_paths - expected_paths)}。"
        )
    rows = []
    seen = set()
    for path, size in zip(paths, sizes):
        with path.open(encoding="utf-8") as handle:
            shard_rows = [json.loads(line) for line in handle if line.strip()]
        if len(shard_rows) != size:
            raise ValueError(f"{path} 仅有 {len(shard_rows)} 条记录，预期 {size} 条。")
        for row in shard_rows:
            run_id = row["run_id"]
            if run_id in seen:
                raise ValueError(f"{path} 出现重复运行 {run_id}。")
            seen.add(run_id)
        rows.extend(shard_rows)
    return reference, rows


def build_heldout_jobs(search_dir: Path) -> list[dict[str, Any]]:
    """从完整的 search 结果取真实编号，随机集仅取 search S2C 通过项。"""
    _, search_rows = read_completed_part(search_dir, "search")
    jobs = []
    for row in sorted(search_rows, key=lambda item: item["run_id"]):
        method = row["method"]
        if method == "single_head_profile" or (method == "random" and not row["success"]):
            continue
        jobs.append({
            "run_id": row["run_id"],
            "method": method,
            "heads": row["final_set"],
            "search_success": row["success"],
            "s": row["s"],
            "seed": row.get("seed"),
        })
    reference = [head_str(head) for head in REFERENCE_SET]
    jobs.extend([
        {"run_id": "reference_G", "method": "reference", "heads": reference},
        {"run_id": "reference_empty", "method": "reference", "heads": []},
        *[
            {"run_id": f"reference_drop_{head}", "method": "reference",
             "heads": [other for other in reference if other != head]}
            for head in reference
        ],
        {"run_id": "feasibility_profile_top7", "method": "reference",
         "heads": list(FEASIBILITY_PROFILE_TOP7)},
    ])
    return jobs


class GTEvaluation:
    """以本份的参考量评估头集，搜索和直接复评共用 IOI 判据。"""

    def __init__(self, setup: GTSplitSetup, reference: dict[str, Any]) -> None:
        self.setup = setup
        self.pd_empty = np.asarray(reference["pd_empty"], dtype=np.float64)
        self.delta_g = np.asarray(reference["delta_g"], dtype=np.float64)
        self.delta_g_mean = reference["delta_g_mean"]
        self.delta_star = reference["delta_star"]
        self.r_star = reference["r_star"]
        self.dce_g = reference["dce_g"]

    def judge(self, oracle: GTQueryOracle, counter: BillingCounter) -> TwoRegionJudge:
        return TwoRegionJudge(
            self.pd_empty, self.delta_g, self.r_star, self.dce_g,
            lambda heads: self.setup.protect_delta_ce(oracle.to_real_heads(heads)),
            delta_star=self.delta_star, counter=counter, max_heads=K_GT,
        )

    def ratio(self, delta: float | None) -> float | None:
        return delta / self.delta_g_mean if delta is not None and self.delta_g_mean else None

    def score(
        self, heads: Iterable[Head], pd: np.ndarray, delta_ce: float | None = None
    ) -> dict[str, Any]:
        result = evaluate_s2c(
            heads, pd, ld_empty=self.pd_empty, delta_g=self.delta_g, delta_star=self.delta_star,
            r_threshold=self.r_star, dce_g=self.dce_g, delta_ce=delta_ce, max_heads=K_GT,
        )
        return {**result, "delta_ratio": self.ratio(result["delta"])}

    def forward_counts(self) -> tuple[int, int, int]:
        return (
            self.setup.runner.n_forwards,
            self.setup.runner.n_mean_forwards,
            self.setup.protect_runner.n_passes,
        )


def single_head_profile(
    evaluation: GTEvaluation, on_query: Callable[[int], None] | None = None
) -> dict[str, Any]:
    runner = evaluation.setup.runner
    ranking = []
    for layer in range(runner.n_layers):
        for head in range(runner.n_heads):
            unit = (layer, head)
            delta = float((evaluation.pd_empty - runner.run((unit,))).mean())
            ranking.append({
                "head": head_str(unit), "in_g": unit in REFERENCE_SET,
                "delta": delta, "delta_ratio": evaluation.ratio(delta),
            })
            if on_query is not None:
                on_query(len(ranking))
    ranking.sort(key=lambda row: -row["delta"])
    for rank, row in enumerate(ranking, start=1):
        row["rank"] = rank
    heads = tuple(parse_head(row["head"]) for row in ranking[:K_GT])
    pd = runner.run(heads)
    top7 = evaluation.score(heads, pd)
    if top7["pass_o"] and top7["pass_f"]:
        top7 = evaluation.score(heads, pd, evaluation.setup.protect_delta_ce(heads))
    return {"ranking": ranking, "top7": top7}


def whitebox_repair(
    evaluation: GTEvaluation, profile: dict[str, Any]
) -> tuple[frozenset[Head], dict[str, Any]]:
    """从可行性归因前七名开始，按当前集合的去一边际贡献做贪心替换。"""
    runner = evaluation.setup.runner
    before_prompt, before_means, _ = evaluation.forward_counts()
    protect_requests = 0
    local_pds: dict[frozenset[Head], np.ndarray] = {}

    def local_pd(heads: frozenset[Head]) -> np.ndarray:
        if heads not in local_pds:
            local_pds[heads] = runner.run(heads, use_cache=False)
        return local_pds[heads]

    def local_score(heads: frozenset[Head]) -> dict[str, Any]:
        nonlocal protect_requests
        pd = local_pd(heads)
        result = evaluation.score(heads, pd)
        if result["pass_o"] and result["pass_f"]:
            protect_requests += 1
            result = evaluation.score(heads, pd, evaluation.setup.protect_delta_ce(heads))
        return result

    current = frozenset(map(parse_head, FEASIBILITY_ATTR_TOP7))
    ranked = [parse_head(row["head"]) for row in profile["ranking"]]
    replacements = [head for head in ranked if head not in current]
    initial = current_score = local_score(current)
    steps = []
    for incoming in replacements[:MAX_REPAIR_STEPS]:
        if current_score["pass_s2c"]:
            break
        # 去掉某个头后 PD 越低，说明它在当前集合中的边际贡献越小。
        weakest = min(sorted(current), key=lambda head: float(local_pd(current - {head}).mean()))
        proposed = (current - {weakest}) | {incoming}
        score = local_score(proposed)
        keep = score["pass_s2c"] or score["delta"] > current_score["delta"]
        steps.append({"removed": head_str(weakest), "added": head_str(incoming),
                      "kept": keep, **score})
        if keep:
            current, current_score = proposed, score
    prompt, means, _ = evaluation.forward_counts()
    return current, {
        "initial": initial,
        "local_final": current_score,
        "local_success": current_score["pass_s2c"],
        "local_prompt_forwards": prompt - before_prompt,
        "local_mean_forwards": means - before_means,
        "local_protect_forwards": protect_requests,
        "profile_prompt_forwards": len(profile["ranking"]) + 1,
        "local_steps": steps,
    }


def run_method(
    job: dict[str, Any], evaluation: GTEvaluation, profile: dict[str, Any] | None = None,
    on_query: Callable[[int], None] | None = None, *, part: str,
) -> dict[str, Any]:
    method, s = job["method"], job["s"]
    seed = job.get("seed")
    runner = evaluation.setup.runner
    perms = None
    permutation_seed = None
    layers = LITERATURE_LAYERS if method == "layer_prior" else None
    seed_part = "" if part == "calib" else f"{part}:"
    if method in ("literature", "layer_prior") and seed is not None:
        permutation_seed = _sha256_int(f"gt_head_permute:{seed_part}{seed}")
        perms = random_within_layer_perms(
            runner.n_layers, runner.n_heads, np.random.default_rng(permutation_seed)
        )
    oracle = GTQueryOracle(runner, s_max=s, perms=perms, layers=layers, on_query=on_query)
    counter = BillingCounter(budget=STEP4_BUDGET)
    billed = BilledOracle(oracle, counter=counter)
    judge = evaluation.judge(oracle, counter)
    detail: dict[str, Any] = {}

    if method in ("scan_topk", "scan_greedy", "group_split", "layer_prior"):
        if method == "scan_topk":
            result = scan_topk(billed, evaluation.delta_star, k=K_GT, accept=judge)
        elif method == "scan_greedy":
            result = scan_greedy(billed, evaluation.delta_star, k=K_GT, accept=judge)
        else:
            search_seed = _sha256_int(f"gt_{method}:{seed_part}{s}:{seed}")
            result = group_split(billed, evaluation.delta_star, s, search_seed, k=K_GT, accept=judge)
            detail["search_seed"] = search_seed
        heads = tuple(map(parse_head, result.final_set))
        success, delta = result.success, result.final_delta
        detail["trace"] = result.trace
    else:
        if method == "literature":
            heads = tuple(REFERENCE_SET)
        elif method == "random":
            heads = tuple(map(parse_head, job["heads"]))
        elif method == "whitebox_attr":
            if profile is None:
                raise ValueError("白盒修补缺少本份单头剖面。")
            heads, detail = whitebox_repair(evaluation, profile)
        else:
            raise ValueError(f"未知方法 {method!r}。")
        pd = billed.query(heads)
        success = judge(heads, pd)
        delta = judge.records[-1]["delta"]
        if method == "random" and job["in_protect_sample"] and judge.records[-1]["delta_ce"] is None:
            # 预先抽样的附加保护前向只用于诊断分布，按 IOI 第二部分独立统计。
            detail["sample_only_delta_ce"] = evaluation.setup.protect_delta_ce(heads)

    final_queried_set = [head_str(head) for head in sorted(heads)]
    final_set = [head_str(head) for head in sorted(oracle.to_real_heads(heads))]
    final_judgment = next(
        (row for row in reversed(judge.records) if row["heads"] == final_queried_set), None
    )
    return {
        **detail,
        "budget": STEP4_BUDGET,
        "success": success,
        "first_o_query": judge.first_o_query,
        "total_billed": counter.total,
        "n_prompt_queries": counter.n_prompt_queries,
        "n_protect_queries": counter.n_protect_queries,
        "final_set": final_set,
        "final_queried_set": final_queried_set,
        "final_delta": delta,
        "delta_ratio": evaluation.ratio(delta),
        "final_judgment": final_judgment,
        "judgments": judge.records,
        "permutation_seed": permutation_seed,
        "query_layers": list(oracle.layers),
    }


def reevaluate(job: dict[str, Any], evaluation: GTEvaluation) -> dict[str, Any]:
    heads = tuple(map(parse_head, job["heads"]))
    return evaluation.score(
        heads, evaluation.setup.runner.run(heads), evaluation.setup.protect_delta_ce(heads)
    )


@contextmanager
def _reference_lock(path: Path):
    with path.open("a+b") as handle:
        while True:
            try:
                _lock_exclusive(handle)
                break
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                time.sleep(0.5)
        yield


def _verify_shard_reference(part: str, setup: GTSplitSetup, reference: dict[str, Any]) -> None:
    metadata = setup.reference_metadata
    missing = sorted(metadata.keys() - reference.keys())
    if missing:
        fields = "、".join(missing)
        if part != "calib":
            raise ValueError(f"[{part}] reference.json 缺少一致性字段 {fields}。")
        print(f"[calib] 旧参考量，未核对缺失的字段 {fields}。", flush=True)
    for key, actual in metadata.items():
        if key in reference and reference[key] != actual:
            raise ValueError(f"[{part}] reference.json 的 {key} 不一致，预期 {reference[key]!r}，实际 {actual!r}。")

    expected = np.asarray(reference["pd_empty"], dtype=np.float64)
    actual_pd = np.asarray(setup.runner.run(()), dtype=np.float64)
    if expected.ndim != 1 or expected.size == 0 or expected.shape != actual_pd.shape:
        raise ValueError(f"[{part}] PD(∅) 形状无效或不一致，参考 {expected.shape}，实际 {actual_pd.shape}。")
    max_diff = float(np.max(np.abs(expected - actual_pd)))
    if not np.isfinite(max_diff) or max_diff > PD_EMPTY_ATOL:
        raise ValueError(f"[{part}] PD(∅) 逐提示最大绝对差 {max_diff:.6g}，上限 {PD_EMPTY_ATOL:g}。")


def run_part(
    part: str, shard: tuple[int, int], *, allow_scored: bool = False, reduced_calib: bool = False
) -> None:
    if part != "calib" and allow_scored is not True:
        raise PermissionError(f"{part} 已锁定，必须显式设置 allow_scored=True。")
    jobs = (
        build_heldout_jobs(RUN_ROOT / "search") if part == "heldout"
        else build_search_jobs(part, reduced_calib=reduced_calib)
    )
    config = {
        "part": part,
        "reduced_calib": reduced_calib,
        "shard_sizes": [len(jobs_for_shard(jobs, part, (i, shard[1]))) for i in range(shard[1])],
        "schedule_sha256": hashlib.sha256(json.dumps(jobs, sort_keys=True).encode("utf-8")).hexdigest(),
    }
    out_dir = RUN_ROOT / part
    out_dir.mkdir(parents=True, exist_ok=True)
    reference_path = out_dir / "reference.json"
    split, protect_range = SPLIT_RANGES[part]
    setup = None
    if not reference_path.exists():
        with _reference_lock(out_dir / "reference.lock"):
            if not reference_path.exists():
                print(f"[{part}] 计算参考量，提示份 {split}，保护段 {protect_range}。", flush=True)
                setup = GTSplitSetup(split, protect_range, allow_scored=allow_scored, wikitext_path=WIKITEXT_PATH)
                reference = {**setup.reference, "run_config": config}
                temp_path = out_dir / "reference.incomplete"
                temp_path.write_text(
                    json.dumps(reference, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
                temp_path.replace(reference_path)
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    if config != reference["run_config"]:
        raise ValueError(f"{out_dir} 的排程、分片数或减量选项已固定，续跑须沿用原配置。")
    if part != "calib":
        if "delta_ce_g_positive" not in reference:
            raise ValueError(f"[{part}] reference.json 缺少 delta_ce_g_positive。")
        if reference["delta_ce_g_positive"] is not True or not 0 < reference["dce_g"] < float("inf"):
            raise ValueError(f"[{part}] 前提 ΔCE(G) > 0 不成立，ΔCE(G) = {reference['dce_g']}。")

    if setup is None:
        setup = GTSplitSetup(split, protect_range, allow_scored=allow_scored, wikitext_path=WIKITEXT_PATH)
        _verify_shard_reference(part, setup, reference)

    assigned = jobs_for_shard(jobs, part, shard)
    out_path = _shard_jsonl_path(out_dir, "results", shard)
    handle, done = _open_resume_jsonl(out_path, key_fn=lambda row: row["run_id"], force=False)
    shard_label = f"{shard[0]}/{shard[1]}"
    with handle:
        expected = {job["run_id"] for job in assigned}
        if unexpected := done - expected:
            raise ValueError(f"{out_path} 出现本分片排程之外的运行 {sorted(unexpected)}。")
        pending = [job for job in assigned if job["run_id"] not in done]
        if not pending:
            print(f"[{part} {shard_label}] 已完成 {len(done)}/{len(assigned)}。", flush=True)
            return
        evaluation = GTEvaluation(setup, reference)
        profile = None
        if shard[0] == 0 and part != "heldout" and assigned[0]["run_id"] in done:
            handle.seek(0)
            profile = json.loads(handle.readline())
            handle.seek(0, os.SEEK_END)

        for number, job in enumerate(pending, start=len(done) + 1):
            started = time.perf_counter()
            before = evaluation.forward_counts()
            method = job["method"]
            label = f"[{part} {shard_label}] {number}/{len(assigned)} {job['run_id']}"

            def report_query(count: int) -> None:
                if count % 50 == 0:
                    print(f"{label} 提示查询 {count} 次。", flush=True)

            if method != "random":
                print(f"{label} 开始。", flush=True)
            if part == "heldout":
                record = reevaluate(job, evaluation)
            elif method == "single_head_profile":
                record = profile = single_head_profile(evaluation, report_query)
            else:
                record = run_method(job, evaluation, profile, report_query, part=part)
            prompt, means, protect = (end - start for end, start in zip(evaluation.forward_counts(), before))
            seconds = time.perf_counter() - started
            _append_jsonl_row(handle, {
                **job, **record, "seconds": seconds, "prompt_forwards": prompt,
                "mean_forwards": means, "protect_forwards": protect,
            })
            if method != "random" or number % 20 == 0 or number == len(assigned):
                print(f"{label} ({seconds:.1f}s)", flush=True)
    print(f"[{part} {shard_label}] 完成 -> {out_path.name}。", flush=True)


def benchmark_calib() -> None:
    """单进程实测 20 次未缓存的提示查询和两次未缓存的保护集消融。"""
    started = time.perf_counter()
    setup = GTSplitSetup(*SPLIT_RANGES["calib"], wikitext_path=WIKITEXT_PATH)
    setup.runner.compute_means()
    manifest = generate_part2_sets(n_sets=PILOT_QUERIES, n_protect_sample=0, set_size=K_GT,
                                  seed_tag="gt_calib_timing")
    heads = [tuple(map(parse_head, row["heads"])) for row in manifest["sets"]]
    prompt_seconds = []
    for units in heads:
        tick = time.perf_counter()
        setup.runner.run(units, use_cache=False)
        prompt_seconds.append(time.perf_counter() - tick)
    setup.protect_runner.ce(())
    protect_seconds = []
    for units in heads[:2]:
        tick = time.perf_counter()
        setup.protect_delta_ce(units)
        protect_seconds.append(time.perf_counter() - tick)
    timing = {
        "shard": "0/1",
        "threads": torch.get_num_threads(),
        "n_prompts": len(setup.runner.prompts),
        "prompt_seconds": prompt_seconds,
        "prompt_mean_seconds": mean(prompt_seconds),
        "prompt_median_seconds": median(prompt_seconds),
        "protect_seconds": protect_seconds,
        "protect_mean_seconds": mean(protect_seconds),
        "wall_seconds": time.perf_counter() - started,
    }
    out_dir = RUN_ROOT / "calib"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "benchmark.json").write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(timing, indent=2), flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=SPLIT_RANGES, required=True)
    parser.add_argument("--shard", type=_parse_shard, default=(0, 1))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--allow-scored", action="store_true", help="显式解锁 search / heldout")
    parser.add_argument("--reduced-calib", action="store_true", help="启用任务书规定的标定减量")
    parser.add_argument("--benchmark", action="store_true", help="在 calib 用单分片实测查询速度")
    args = parser.parse_args(argv)
    if args.part != "calib" and not args.allow_scored:
        parser.error(f"{args.part} 已锁定，必须显式传入 --allow-scored。")
    if args.threads < 1:
        parser.error("--threads 必须为正整数。")
    if args.part != "calib" and (args.benchmark or args.reduced_calib):
        parser.error("--benchmark 和 --reduced-calib 仅适用于 calib。")
    if args.benchmark and args.shard != (0, 1):
        parser.error("--benchmark 只使用单分片 0/1。")
    torch.set_num_threads(args.threads)
    if args.benchmark:
        benchmark_calib()
    else:
        run_part(args.part, args.shard, allow_scored=args.allow_scored, reduced_calib=args.reduced_calib)


if __name__ == "__main__":
    main()
