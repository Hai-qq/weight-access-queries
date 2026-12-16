"""运行 GPT-2 反馈阶梯（预注册 (c) 第一、二、五节）或复评成功头集（第三节）。

搜索按提示和保护调用合计计费，S2C 始终用原始向量。计分取整、二元和留出
复评须通过冻结锁。例：python scripts/run_gpt2_ladder.py --circuit gt
--split calib --tiers raw r0.1 --seeds 0 --smoke --budget 25
--out runs/gpt2_ladder_smoke。复评用 --circuit gt --reeval-heldout
--allow-scored，--out 同时指定计分结果来源和复评输出目录。
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from run_gt_formal import (
    PD_EMPTY_ATOL,
    SPLIT_RANGES,
    WIKITEXT_PATH,
    GTEvaluation,
    _reference_lock,
    _verify_shard_reference,
    reevaluate,
)
from run_ioi_step4 import (
    FRESH_PROTECT_START_CHUNK,
    FRESH_SEED,
    _build_runners_from_reference,
    _make_encode,
    _parse_shard,
    _runtime_metadata,
    _sanitize_json,
    _sha256_int,
    run_prepare,
    shard_slice,
)
from wspb.greater_than import K_GT
from wspb.greater_than.oracle import GTQueryOracle, GTSplitSetup
from wspb.ioi import H, K, head_str, parse_head
from wspb.ioi.criterion import (
    STEP4_BUDGET,
    BilledOracle,
    BillingCounter,
    TwoRegionJudge,
    evaluate_s2c,
)
from wspb.ioi.methods import BudgetExhausted, IOIOracle, group_split
from wspb.ioi.model import load_gpt2
from wspb.prereg_lock import NotFrozenError, import_closure, verify_frozen

ROOT = Path(__file__).resolve().parents[1]
PREREG_PATH = ROOT / "prereg/2026-12-08_gpt2_ladder.md"
# 冻结检查时第七节必须钉住的文件（相对 code/）；完整清单以预注册第七节为准。
# 计分汇总读的已有记录：greater-than eval 份的 raw 运行、3,000 个随机集合和单头剖面，IOI seed 200 份的 raw 运行，
# IOI seed 0 的单头剖面。tests/test_gpt2_ladder.py 核对计分汇总实际读的文件都在 REQUIRED_FILES 里。
LEGACY_DATA = (
    *(f"runs/gt_formal/search/results_shard_{i}_of_4.jsonl" for i in range(4)),
    *(f"runs/ioi_step4/part3_shard_{i}_of_8.jsonl" for i in range(8)),
    "runs/ioi/reference.json", "runs/ioi/methods.jsonl",
)
# 计分前必须由第七节钉住的文件：两个入口的项目内导入闭包（含 greater_than、ioi 各模块）+ 参考集 + 已有记录。
REQUIRED_FILES = (
    *import_closure(("scripts/run_gpt2_ladder.py", "scripts/analyze_gpt2_ladder.py")),
    "runs/gt_formal/search/reference.json", "runs/ioi_step4/fresh_reference.json",
    # 留出复评读的参考量：greater-than query 份、IOI 的 H 份（预注册 (a) 的 prepare 输出，冻结 (c) 前已写出）。
    "runs/gt_formal/heldout/reference.json", "runs/ioi_heldout/prepare_H.json",
    *LEGACY_DATA,
    "prereg/2026-12-08_supp_gpt2_ladder.md",  # 第二次批准的补充说明（阈值的出处）
)
RUNS = ROOT / "runs"
DEFAULT_OUT = RUNS / "gpt2_ladder"
SMOKE_OUT = RUNS / "gpt2_ladder_smoke"
SPLITS = {"gt": ("calib", "eval"), "ioi": ("seed0", "seed200")}
GRIDS = {"raw": None, "r0.1": 0.1, "r0.5": 0.5, "binary": None}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as stream:
        stream.write(content)
        temporary = Path(stream.name)
    temporary.replace(path)


def json_text(value, *, indent=None):
    return json.dumps(_sanitize_json(value), ensure_ascii=False, allow_nan=False, indent=indent) + "\n"


def round_feedback(delta, delta_g, g):
    return g * math.floor(delta / (g * delta_g) + 0.5)


def on_grid(value, g):
    return math.isfinite(value) and math.isclose(value / g, round(value / g), abs_tol=1e-9, rel_tol=0)


class _EvaluationChannel:
    """只保留最近一次提示查询，供评测端核验。"""

    __slots__ = ("_billed", "_baseline", "_delta_g", "_g", "_last_heads", "_last_vector")

    def __init__(self, billed, ld_empty, delta_g, g):
        if not math.isfinite(delta_g) or delta_g <= 0:
            raise ValueError("取整阶梯要求有限且为正的 Δ(G)。")
        self._billed = billed
        self._baseline = float(np.asarray(ld_empty).mean())
        self._delta_g = delta_g
        self._g = g
        self._last_heads = None
        self._last_vector = None

    def _query(self, heads):
        self._last_vector = self._billed.query(heads)
        self._last_heads = heads
        if not heads:
            return 0.0
        delta = self._baseline - float(self._last_vector.mean())
        return round_feedback(delta, self._delta_g, self._g)

    def _accept(self, judge):
        def accept(heads, _shown):
            assert frozenset(heads) == self._last_heads, "核验头集须与最近一次查询一致。"
            return judge(heads, self._last_vector)

        return accept


class RoundedView:
    """交给 group_split 的接口，只返回长度 1 的负取整降幅。"""

    __slots__ = ("_read_total", "_request", "budget", "s_max", "n_layers", "n_heads", "log")

    def __init__(self, channel):
        billed = channel._billed
        self.budget = billed.budget
        self.s_max = billed.s_max
        self.n_layers = billed.n_layers
        self.n_heads = billed.n_heads
        self.log = []

        def request(heads):
            return channel._query(heads)

        self._request = request
        self._read_total = lambda: billed.n_queries

    @property
    def n_queries(self):
        return self._read_total()

    def query(self, heads):
        heads = frozenset(heads)
        shown = self._request(heads)
        self.log.append({"heads": [head_str(head) for head in sorted(heads)], "mean_ld": -shown})
        return np.array([-shown], dtype=np.float64)


def attempt_seed(circuit, split, tier, seed, attempt):
    if attempt == 0:
        if circuit == "ioi":
            return int(seed)
        seed_part = "" if split == "calib" else "search:"
        return _sha256_int(f"gt_group_split:{seed_part}7:{seed}")
    g = "raw" if tier == "raw" else str(GRIDS[tier])
    return _sha256_int(f"gpt2_ladder:{circuit}:{split}:{g}:{seed}:{attempt}")


def _group_search(billed, judge, circuit, split, tier, seed, k):
    g = GRIDS[tier]
    if g is None:
        oracle, accept, delta_star = billed, judge, judge.delta_star
    else:
        channel = _EvaluationChannel(billed, judge.ld_empty, judge.delta_g_mean, g)
        oracle = RoundedView(channel)
        accept, delta_star = channel._accept(judge), 0.9

    seeds, trace = [], []
    success = False
    while billed.n_queries < billed.budget:
        search_seed = attempt_seed(circuit, split, tier, seed, len(seeds))
        seeds.append(search_seed)
        log_start = len(oracle.log)
        result = group_split(oracle, delta_star, s=k, seed=search_seed, k=k, accept=accept)
        trace.append({"seed": search_seed, "trace": result.trace})
        success = result.success
        if success:
            break
        assert len(oracle.log) > log_start, "每次尝试至少应计费一次提示查询。"

    if g is None:
        mean_key = "mean_pd" if circuit == "gt" and oracle.log and "mean_pd" in oracle.log[0] else "mean_ld"
        baseline = oracle.log[0][mean_key] if oracle.log else 0.0
        shown = sorted({baseline - row[mean_key] for row in oracle.log})
        grid = None
    else:
        shown = sorted({0.0 if row["mean_ld"] == 0 else -row["mean_ld"] for row in oracle.log})
        grid = all(on_grid(value, g) for value in shown)
    return success, seeds, trace, shown, grid


def _binary_search(billed, judge, split, seed):
    rng_seed = _sha256_int(f"gpt2_ladder:gt:{split}:binary:{seed}")
    rng = np.random.default_rng(rng_seed)
    trace = []
    success = False
    while billed.n_queries < billed.budget:
        indices = sorted(rng.choice(H, size=K_GT, replace=False))
        heads = [divmod(int(index), billed.n_heads) for index in indices]
        pd = billed.query(heads)
        try:
            success = judge(heads, pd)
        except BudgetExhausted:
            success = False
        trace.append({
            "heads": [head_str(head) for head in heads],
            "shown": int(success),
            "total_billed": billed.n_queries,
        })
        if success:
            break
    shown = sorted({step["shown"] for step in trace})
    return success, [rng_seed], trace, shown, all(value in (0, 1) for value in shown)


def run_search(billed, judge, circuit, split, tier, seed, reference_heads, reference_check, metadata):
    """运行一个种子，评测端从判定记录提取真实的最终指标。"""
    start = time.perf_counter()
    k = judge.max_heads
    if tier == "binary":
        if circuit != "gt":
            raise ValueError("IOI 二元档引用预注册 (a) 的结果。")
        success, seeds, trace, shown, grid = _binary_search(billed, judge, split, seed)
    else:
        success, seeds, trace, shown, grid = _group_search(billed, judge, circuit, split, tier, seed, k)

    final = judge.records[-1] if judge.records else {}
    first_o = next((row for row in judge.records if row["pass_o"]), None)
    # O 在提示查询结束时已达标，扣掉同一次核验后追加的保护计费。
    first_o_billed = (
        first_o["total_billed"] - int(first_o["delta_ce"] is not None)
        if first_o is not None else None
    )
    heads = final.get("heads", [])
    return {
        "run_id": f"{tier}_seed{seed}", "circuit": circuit, "split": split,
        "tier": tier, "g": GRIDS[tier], "seed": seed, "k": k, "s": k, "budget": billed.budget,
        "success": success, "censored": not success,
        "total_billed": billed.n_queries,
        "n_prompt_queries": billed.n_prompt_queries, "n_protect_queries": billed.n_protect_queries,
        "first_o_billed": first_o_billed,
        "n_restarts": max(0, len(seeds) - 1), "attempt_seeds": seeds, "final_set": heads,
        "final_delta_ratio": final["delta"] / judge.delta_g_mean if final else None,
        "final_corr": final.get("corr"), "final_delta_ce": final.get("delta_ce"),
        "overlap_with_G": len(set(heads).intersection(reference_heads)) if final else None,
        "shown_values": shown, "shown_on_grid": grid, "reference_check": reference_check,
        "judgments": judge.records, "trace": trace,
        "seconds": time.perf_counter() - start, **metadata,
    }


def _baseline_check(expected, actual):
    expected, actual = np.asarray(expected, dtype=np.float64), np.asarray(actual, dtype=np.float64)
    if expected.ndim != 1 or expected.size == 0 or expected.shape != actual.shape:
        raise ValueError(f"基线形状无效或不一致，参考 {expected.shape}，实际 {actual.shape}。")
    max_diff = float(np.max(np.abs(expected - actual)))
    if not math.isfinite(max_diff) or max_diff > PD_EMPTY_ATOL:
        raise ValueError(f"逐提示基线最大绝对差 {max_diff:.6g}，上限 {PD_EMPTY_ATOL:g}。")
    return {"max_abs_diff": max_diff, "passed": True}


def _open_gt(part, allow_scored):
    split, protect_range = SPLIT_RANGES[part]
    reference = read_json(RUNS / "gt_formal" / part / "reference.json")
    if reference["split"] != split or tuple(reference["protect_range"]) != protect_range:
        raise ValueError("GT 参考量的提示份或保护段与排程不一致。")
    setup = GTSplitSetup(split, protect_range, allow_scored=allow_scored, wikitext_path=WIKITEXT_PATH)
    _verify_shard_reference(part, setup, reference)
    check = _baseline_check(reference["pd_empty"], setup.runner.run(()))
    return GTEvaluation(setup, reference), reference, check


def _open_ioi(split, out):
    if split == "heldout":
        path = RUNS / "ioi_heldout/prepare_H.json"
        seed, start = 300, 1024
    elif split == "seed200":
        path = RUNS / "ioi_step4/fresh_reference.json"
        seed, start = FRESH_SEED, FRESH_PROTECT_START_CHUNK
    else:
        path = out / "ioi_seed0/fresh_reference.json"
        seed, start = 0, 0

    if split != "seed0" or path.is_file():
        reference = read_json(path)
        loaded = load_gpt2()
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _reference_lock(path.parent / "reference.lock"):
            loaded = load_gpt2()
            reference = run_prepare(
                path.parent, seed=0, abc_seed=1000, exclude_main_seed=None,
                protect_start_chunk=0, protect_n_chunks=256, loaded_model=loaded,
            )
    if (reference["seed"], reference["protect_start_chunk"], reference["protect_n_chunks"]) != (seed, start, 256):
        raise ValueError("IOI 参考量的种子或保护段与排程不一致。")

    model, tokenizer = loaded
    runner, protect = _build_runners_from_reference(
        reference, model=model, encode=_make_encode(tokenizer), wikitext_path=WIKITEXT_PATH, device="cpu"
    )
    runner.compute_means()
    check = _baseline_check(reference["ld_empty"], runner.run((), mode="mean").ld)

    def protect_dce(heads):
        return protect.ce(heads) - protect.ce(())

    return runner, protect_dce, reference, check


def _run_shard(args):
    jobs = shard_slice(sorted({(tier, seed) for tier in args.tiers for seed in args.seeds}), *args.shard)
    destination = args.out / f"{args.circuit}_{args.split}"
    for tier, seed in jobs:
        existing = destination / f"{tier}_seed{seed}.json"
        if existing.exists():
            old = read_json(existing)
            if old.get("budget") != args.budget or bool(old.get("smoke")) != bool(args.smoke):
                raise SystemExit(f"{existing} 的预算或冒烟标记和本次不同（预算 {old.get('budget')}），换输出目录。")
    pending = [(tier, seed) for tier, seed in jobs if not (destination / f"{tier}_seed{seed}.json").exists()]
    if not pending:
        print(f"分片 {args.shard[0]}/{args.shard[1]} 无待跑作业。", flush=True)
        return

    print(f"{args.circuit} {args.split} 核对参考量，共 {len(pending)} 个待跑作业。", flush=True)
    metadata = _runtime_metadata("cpu", smoke=args.smoke)
    if args.circuit == "gt":
        part = "calib" if args.split == "calib" else "search"
        evaluation, reference, check = _open_gt(part, args.allow_scored)
        reference_heads = reference["reference_heads"]
    else:
        runner, protect_dce, reference, check = _open_ioi(args.split, args.out)
        reference_heads = reference["reference_set"]
    print(f"参考量通过，逐提示最大绝对差 {check['max_abs_diff']:.6g}。", flush=True)

    for tier, seed in pending:
        print(f"{args.circuit} {args.split} {tier} 种子 {seed} 开始。", flush=True)
        counter = BillingCounter(args.budget)
        if args.circuit == "gt":
            oracle = GTQueryOracle(evaluation.setup.runner, s_max=K_GT)
            judge = evaluation.judge(oracle, counter)
        else:
            oracle = IOIOracle(runner, mode="mean", s_max=K, budget=args.budget)
            judge = TwoRegionJudge(
                reference["ld_empty"], reference["delta_g"], reference["r_star"], reference["dce_g"],
                protect_dce, delta_star=reference["delta_star"], counter=counter, max_heads=K,
            )
        row = run_search(
            BilledOracle(oracle, counter), judge, args.circuit, args.split, tier, seed,
            reference_heads, check, metadata,
        )
        write_atomic(destination / f"{row['run_id']}.json", json_text(row, indent=2))
        print(f"{row['run_id']}：S2C {'通过' if row['success'] else '删失'}，计费 {row['total_billed']}。", flush=True)


def _reeval_heldout(args):
    from analyze_gpt2_ladder import load_scored_runs, scored_runs_missing

    scored = load_scored_runs(args.out, RUNS, circuit=args.circuit)
    if missing := scored_runs_missing(scored):
        raise ValueError(f"{args.circuit} 的计分运行还没齐：{missing}；齐了再复评，免得用残缺的输入重写 {args.circuit}_heldout_reeval.jsonl。")
    successful = [row for rows in scored.values() for row in rows if row["success"]]
    if not successful:
        raise ValueError(f"{args.out} 没有 {args.circuit} 的成功计分运行。")

    if args.circuit == "gt":
        evaluation, _, check = _open_gt("heldout", args.allow_scored)

        def score(names):
            return reevaluate({"heads": names}, evaluation)
    else:
        runner, protect_dce, ref, check = _open_ioi("heldout", args.out)

        def score(names):
            heads = tuple(map(parse_head, names))
            return evaluate_s2c(
                heads, runner.run(heads, mode="mean", use_cache=False).ld,
                ld_empty=ref["ld_empty"], delta_g=ref["delta_g"], delta_star=ref["delta_star"],
                r_threshold=ref["r_star"], dce_g=ref["dce_g"], delta_ce=protect_dce(heads), max_heads=K,
            )

    output = []
    for row in successful:
        output.append(json_text({
            "run_id": row["run_id"], "circuit": args.circuit, "tier": row["tier"],
            "source_split": args.split, "reference_check": check, **score(row["final_set"]),
        }))
    write_atomic(args.out / f"{args.circuit}_heldout_reeval.jsonl", "".join(output))
    print(f"{args.circuit} 留出份复评 {len(output)} 个运行。", flush=True)


def _validate_args(parser, args):
    calib, scored = SPLITS[args.circuit]
    if args.reeval_heldout:
        if args.split not in (None, scored) or args.tiers is not None or args.seeds is not None:
            parser.error("留出复评只接受本电路的计分份，不接收 --tiers 或 --seeds。")
        args.split = scored
    elif args.split not in (calib, scored) or not args.tiers or not args.seeds:
        parser.error(f"{args.circuit} 搜索须指定 --split {calib}|{scored}、--tiers 和 --seeds。")

    if args.split == scored:
        if not args.allow_scored:
            parser.error("计分份或留出复评必须显式传 --allow-scored。")
        if args.reeval_heldout or any(tier != "raw" for tier in args.tiers):
            try:
                verify_frozen(PREREG_PATH, required=REQUIRED_FILES)
            except NotFrozenError as exc:
                parser.error(str(exc))
        if not args.reeval_heldout and "raw" in args.tiers and set(args.seeds) - {0, 1}:
            parser.error("计分 raw 只重跑 K2 种子 0、1。")
        if not args.reeval_heldout:
            allowed = {"raw": {0, 1}, "r0.1": set(range(10)), "r0.5": set(range(10)), "binary": set(range(7))}
            for tier in args.tiers:
                if set(args.seeds) - allowed[tier]:
                    parser.error(f"计分份 {tier} 档只许种子 {min(allowed[tier])}–{max(allowed[tier])}（预注册第二节）；分档分别启动。")

    if not args.reeval_heldout:
        if args.circuit == "ioi" and "binary" in args.tiers:
            parser.error("IOI 二元档引用预注册 (a) 的结果。")
        if any(seed < 0 for seed in args.seeds):
            parser.error("种子必须为非负整数。")
    if args.threads < 1 or not 0 < args.budget <= STEP4_BUDGET:
        parser.error("线程数须为正，预算须为 1 至 1000。")
    if args.budget != STEP4_BUDGET and not args.smoke:
        parser.error("只有 --smoke 可改小预算。")
    if args.smoke:
        if args.split != calib:
            parser.error("--smoke 只允许 calib 或 seed0。")
        out = args.out.resolve()
        temp = Path(tempfile.gettempdir()).resolve()
        inside_test_temp = out != temp and out.is_relative_to(temp) and not out.is_relative_to(ROOT)
        if out != SMOKE_OUT.resolve() and not inside_test_temp:
            parser.error("--smoke 只允许写入 runs/gpt2_ladder_smoke 或系统临时目录下的测试目录。")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--circuit", choices=SPLITS, required=True)
    parser.add_argument("--split", choices=[split for pair in SPLITS.values() for split in pair])
    parser.add_argument("--tiers", "--tier", nargs="+", choices=GRIDS)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--shard", type=_parse_shard, default=(0, 1))
    parser.add_argument("--budget", type=int, default=STEP4_BUDGET)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--allow-scored", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--reeval-heldout", action="store_true")
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.reeval_heldout:
        _reeval_heldout(args)
    else:
        _run_shard(args)


if __name__ == "__main__":
    main()
