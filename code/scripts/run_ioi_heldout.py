"""运行 IOI 留出复评与随机 11 头搜索，对应预注册 (a) 第一、二、六节。

  python scripts/run_ioi_heldout.py prepare --split H --allow-scored
  python scripts/run_ioi_heldout.py reeval --split Hprime --shard 0/4 --allow-scored
  python scripts/run_ioi_heldout.py random --shard 0/8 --allow-scored
  python scripts/run_ioi_heldout.py reeval --split seed200 --out runs/ioi_heldout_precheck
  python scripts/run_ioi_heldout.py random --smoke --out runs/ioi_heldout_smoke

冻结前只允许 seed 200 复评及使用独立种子键的随机冒烟。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from run_ioi_step4 import (
    DEFAULT_WIKITEXT_PATH, PROTECT_CHUNK_LEN, ROOT, _append_jsonl_row, _lock_exclusive,
    _build_runners_from_reference, _chunks_sha256, _make_encode, _open_resume_jsonl,
    _parse_shard, _runtime_metadata, _sanitize_json, _serialize_prompt, _sha256_int,
    _write_json as _write_step4_json, shard_slice,
)
from wspb.ioi import GPT2_REVISION, H, K, REFERENCE_SET, TARGET_FRACTION, head_str, parse_head
from wspb.ioi.criterion import (
    PROTECT_RATIO_MAX, STEP4_BUDGET, BilledOracle, BillingCounter, TwoRegionJudge,
    evaluate_s2c, fidelity_corr, per_prompt_delta, r_star,
)
from wspb.ioi.data import (
    CANDIDATE_NAMES, CANDIDATE_OBJECTS, CANDIDATE_PLACES, HELDOUT_NAMES,
    HELDOUT_OBJECTS, HELDOUT_PLACES, HELDOUT_TEMPLATES, TEMPLATES, build_abc_dataset,
    build_ioi_dataset, build_ioi_dataset_excluding, filter_single_token,
)
from wspb.ioi.methods import BudgetExhausted, IOIOracle
from wspb.ioi.model import IOIRunner, load_gpt2
from wspb.ioi.protect import ProtectRunner, load_wikitext_chunks
from wspb.ioi.verdicts import C0_RATIO_MIN
from wspb.prereg_lock import NotFrozenError, import_closure, verify_frozen

PREREG_PATH = ROOT / "prereg/2026-12-08_ioi_heldout.md"
# 冻结检查时第七节必须钉住的文件（相对 code/）；完整清单以预注册第七节为准。
# 计分前必须由第七节钉住的文件：两个入口的项目内导入闭包（含 run_ioi_step4、feas_greater_than、analyze_gpt2_heads_llm 等）+ 数据。
REQUIRED_FILES = (
    *import_closure(("scripts/run_ioi_heldout.py", "scripts/analyze_ioi_heldout.py")),
    "data/wikitext2/test.txt", "runs/ioi_step4/fresh_reference.json", "runs/ioi_step4/part2_sets.json",
    "runs/ioi_step4/part1.jsonl", "prereg/2026-12-08_ioi_heldout_objects.json",
    *(f"runs/ioi_step4/part{part}_shard_{index}_of_8.jsonl" for part in (2, 3) for index in range(8)),
)
# 冻结前由 build_objects() 生成、随预注册冻结的对象清单（LLM 会话目录太大，不逐个钉哈希）；H、H′ 复评必须和它逐项相同。
OBJECTS_PIN = ROOT / "prereg/2026-12-08_ioi_heldout_objects.json"
STEP4_DIR = ROOT / "runs/ioi_step4"
LLM_DIR = ROOT / "runs/gpt2_heads_llm"
DEFAULT_OUT = ROOT / "runs/ioi_heldout"
SMOKE_OUT = ROOT / "runs/ioi_heldout_smoke"
SPLITS = {
    "H": (300, 1300, 32, 64, 1024, TEMPLATES),
    "Hprime": (400, 1400, 64, 128, 1280, HELDOUT_TEMPLATES),
}
MAIN_RUNS = 32
MAIN_SETS = 20
RANDOM_S2C_SETS = 17
RANDOM_RUNS = 30
SMOKE_RUNS = 2
SMOKE_BUDGET = 30
PROTECT_N_CHUNKS = 256
MIN_WIKITEXT_CHUNKS = 1536
LD_ATOL = 1e-5


def _metadata(*, smoke=False):
    return {**_runtime_metadata("cpu", smoke=smoke), "git": None}


def _write_json(path, payload):
    # 第 4 步负责原子替换，先用严格 JSON 验证写入内容。
    payload = _sanitize_json(payload)
    json.dumps(payload, allow_nan=False)
    _write_step4_json(path, payload)


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def reference_sha256(ref):
    content = json.dumps(ref, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def read_jsonl(paths):
    rows = []
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"{path} 第 {line_no} 行不是完整 JSON") from exc
    return rows


def part3_rows(step4_dir):
    return read_jsonl(step4_dir / f"part3_shard_{i}_of_8.jsonl" for i in range(8))


def _vocab(encode, heldout):
    word_lists = (
        (HELDOUT_NAMES, HELDOUT_PLACES, HELDOUT_OBJECTS) if heldout
        else (CANDIDATE_NAMES, CANDIDATE_PLACES, CANDIDATE_OBJECTS)
    )
    return {
        field: filter_single_token(encode, words)
        for field, words in zip(("names", "places", "objects"), word_lists)
    }


def _exclusions(split, encode, bos_id):
    texts = set()
    sources = []

    def record(source, seed, rows):
        texts.update(rows)
        sources.append({"source": source, "seed": seed, "n_prompts": len(rows)})

    if split == "H":
        from feas_greater_than import BASE_SEED, IOI_PERMUTE_PER_CELL, derive_seed
        from run_ioi import BACKUP_SEEDS

        vocab = _vocab(encode, heldout=False)
        for seed in BACKUP_SEEDS:
            prompts = build_ioi_dataset(encode, bos_id, seed=seed, per_cell=32, **vocab)
            record("run_ioi.py 主集及备份", seed, [prompt.text for prompt in prompts])
        ref = _load_reference("seed200")
        record("ioi_step4/fresh_reference.json", 200, [row["text"] for row in ref["ioi_prompts"]])
        seed = derive_seed(BASE_SEED, "gt_feas_permute", 0, "ioi_data")
        prompts = build_ioi_dataset(encode, bos_id, seed=seed, per_cell=IOI_PERMUTE_PER_CELL, **vocab)
        record("feas_greater_than.py 头置换检查", seed, [prompt.text for prompt in prompts])

    prompts = build_ioi_dataset(
        encode, bos_id, seed=100, per_cell=64, templates=HELDOUT_TEMPLATES,
        **_vocab(encode, heldout=True),
    )
    record("run_ioi.py K2 留出集", 100, [prompt.text for prompt in prompts])
    return texts, sources


def _heldout_prompts(split, encode, bos_id):
    seed, abc_seed, per_cell, abc_per_template, _, templates = SPLITS[split]
    vocab = _vocab(encode, heldout=split == "Hprime")
    excluded, sources = _exclusions(split, encode, bos_id)
    prompts, rejected = build_ioi_dataset_excluding(
        encode, bos_id, seed=seed, exclude_texts=excluded, per_cell=per_cell,
        templates=templates, **vocab,
    )
    abc = build_abc_dataset(
        encode, bos_id, seed=abc_seed, per_template=abc_per_template, templates=templates, **vocab,
    )
    return prompts, abc, vocab, sources, rejected


def _all_wikitext_chunks(encode, bos_id, path):
    return load_wikitext_chunks(
        encode, bos_id, path, n_chunks=MIN_WIKITEXT_CHUNKS, chunk_len=PROTECT_CHUNK_LEN,
    )


def _abc_means_sha256(means):
    digest = hashlib.sha256()
    for template in sorted(means):
        digest.update(bytes.fromhex(_chunks_sha256(means[template])))
    return digest.hexdigest()


def _ratio(value, base):
    return value / base if value is not None and base else None


def _threshold(value):
    return math.nan if value is None else float(value)


def _run_prepare(args):
    """同一份的 prepare 只许一个进程算：锁住 prepare_<split>.lock 后在锁内再查一次，已有就跳过。"""
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / f"prepare_{args.split}.lock").open("a+b") as handle:
        try:
            _lock_exclusive(handle)
        except OSError:
            raise SystemExit(f"[prepare] {args.split} 正由另一进程计算，本进程退出。") from None
        _run_prepare_locked(args)


def _run_prepare_locked(args):
    split = args.split
    path = args.out / f"prepare_{split}.json"
    if path.is_file():
        _load_reference(split, args.out)
        print(f"[prepare] 已有参考量，跳过 {path}", flush=True)
        return
    start = time.perf_counter()
    seed, abc_seed, _, _, protect_start, templates = SPLITS[split]
    model, tokenizer = load_gpt2()
    encode = _make_encode(tokenizer)
    bos_id = int(tokenizer.bos_token_id)
    chunks = _all_wikitext_chunks(encode, bos_id, args.wikitext)[
        protect_start:protect_start + PROTECT_N_CHUNKS
    ]
    prompts, abc, vocab, sources, rejected = _heldout_prompts(split, encode, bos_id)
    runner = IOIRunner(model, prompts, abc)
    means_sha = _abc_means_sha256(runner.compute_means())

    ld_empty = runner.run((), mode="mean").ld
    ld_g = runner.run(REFERENCE_SET, mode="mean").ld
    delta_g = per_prompt_delta(ld_empty, ld_g)
    delta_g_mean = float(delta_g.mean())
    ld_empty_mean = float(ld_empty.mean())
    delta_star = TARGET_FRACTION * delta_g_mean
    c0_ratio = _ratio(delta_g_mean, ld_empty_mean) if ld_empty_mean > 0 else None
    c0_pass = c0_ratio is not None and c0_ratio >= C0_RATIO_MIN

    loo_records = []
    loo_deltas = []
    for dropped in REFERENCE_SET:
        subset = sorted(set(REFERENCE_SET) - {dropped})
        ld_loo = runner.run(subset, mode="mean").ld
        delta = per_prompt_delta(ld_empty, ld_loo)
        loo_deltas.append(delta)
        loo_records.append({
            "dropped_head": head_str(dropped), "heads": list(map(head_str, subset)),
            "delta": float(delta.mean()), "corr": fidelity_corr(delta, delta_g),
        })

    threshold = r_star(delta_g, loo_deltas)
    protect = ProtectRunner(model, chunks)
    ce_clean = float(protect.ce(()))
    ce_g = float(protect.ce(REFERENCE_SET))
    dce_g = ce_g - ce_clean
    g = evaluate_s2c(
        REFERENCE_SET, ld_g, ld_empty=ld_empty, delta_g=delta_g,
        r_threshold=threshold, dce_g=dce_g, delta_ce=dce_g, delta_star=delta_star,
    )
    ih0 = c0_pass and dce_g > 0
    payload = {
        **_metadata(), **vocab,
        "split": split, "templates": list(templates), "exclude_sources": sources,
        "seed": seed, "abc_seed": abc_seed, "exclude_main_seed": 0 if split == "H" else None,
        "n_rejected": rejected, "N": len(prompts), "N_abc": len(abc), "bos_id": bos_id,
        "n_layers": runner.n_layers, "n_heads": runner.n_heads, "k": K,
        "target_fraction": TARGET_FRACTION, "protect_ratio_max": PROTECT_RATIO_MAX,
        "reference_set": list(map(head_str, REFERENCE_SET)),
        "protect_start_chunk": protect_start, "protect_n_chunks": PROTECT_N_CHUNKS,
        "protect_chunk_len": PROTECT_CHUNK_LEN, "protect_chunks_sha256": _chunks_sha256(chunks),
        "ld_empty_mean": ld_empty_mean, "ld_g_mean": float(ld_g.mean()),
        "delta_g_mean": delta_g_mean, "delta_star": delta_star,
        "io_beats_s_rate": float((ld_empty > 0).mean()), "c0_ratio": c0_ratio, "c0_pass": c0_pass,
        "r_star": threshold, "g_corr": g["corr"], "g_pass_e": g["pass_e"], "g_pass_f": g["pass_f"],
        "ce_clean": ce_clean, "ce_g": ce_g, "dce_g": dce_g, "dce_threshold": PROTECT_RATIO_MAX * dce_g,
        "IH0": ih0, "i4_0_pass": ih0 and g["pass_e"] and g["pass_f"], "loo_subsets": loo_records,
        "ld_empty": ld_empty.tolist(), "ld_g": ld_g.tolist(), "delta_g": delta_g.tolist(),
        "ioi_prompts": [_serialize_prompt(prompt) for prompt in prompts],
        "abc_prompts": [_serialize_prompt(prompt) for prompt in abc], "abc_means_sha256": means_sha,
        "n_prompt_forwards": runner.n_forwards, "n_mean_forwards": runner.n_mean_forwards,
        "n_protect_passes": protect.n_passes, "n_protect_forwards": protect.n_forwards,
        "seconds": round(time.perf_counter() - start, 4),
    }
    _write_json(path, payload)
    print(f"[prepare] {split} 完成，剔除 {rejected} 条，IH0 {'通过' if ih0 else '未通过'}。", flush=True)


def _load_reference(split, out=None):
    if split == "seed200":
        path = STEP4_DIR / "fresh_reference.json"
        seed, abc_seed, protect_start = 200, 1200, 256
    else:
        path = out / f"prepare_{split}.json"
        seed, abc_seed, _, _, protect_start, templates = SPLITS[split]
    ref = _read_json(path)
    expected = {
        "seed": seed, "abc_seed": abc_seed, "revision": GPT2_REVISION,
        "N": 512, "N_abc": 512, "k": K, "n_layers": 12, "n_heads": 12,
        "protect_start_chunk": protect_start, "protect_n_chunks": PROTECT_N_CHUNKS,
        "protect_chunk_len": PROTECT_CHUNK_LEN,
    }
    if split != "seed200":
        expected.update(split=split, templates=list(templates))
        if not ref.get("abc_means_sha256"):
            raise ValueError(f"{path} 缺 ABC 均值哈希。")
    for field, value in expected.items():
        if ref.get(field) != value:
            raise ValueError(f"{path} 的 {field} 应为 {value!r}，实际是 {ref.get(field)!r}。")
    if not ref.get("protect_chunks_sha256"):
        raise ValueError(f"{path} 缺保护段哈希。")
    delta_g = per_prompt_delta(ref["ld_empty"], ref["ld_g"])
    loo_corrs = [row["corr"] for row in ref["loo_subsets"]]
    if not np.array_equal(delta_g, np.asarray(ref["delta_g"])) or len(loo_corrs) != K:
        raise ValueError(f"{path} 的逐提示 Δ(G) 或去一子集记录不一致。")
    expected_thresholds = {
        "ld_empty_mean": float(np.mean(ref["ld_empty"])),
        "delta_g_mean": float(delta_g.mean()),
        "delta_star": TARGET_FRACTION * float(delta_g.mean()),
        "dce_g": ref["ce_g"] - ref["ce_clean"],
        "r_star": None if None in loo_corrs else min(loo_corrs),
    }
    for field, value in expected_thresholds.items():
        actual = ref[field]
        matches = (
            actual is None if value is None
            else actual is not None and math.isclose(actual, value, rel_tol=1e-12, abs_tol=1e-12)
        )
        if not matches:
            raise ValueError(f"{path} 的 {field} 与参考向量或去一子集记录不一致。")
    return ref


def _start_runners(ref, wikitext_path, *, check_wikitext_capacity):
    model, tokenizer = load_gpt2()
    encode = _make_encode(tokenizer)
    bos_id = int(tokenizer.bos_token_id)
    if ref["bos_id"] != bos_id:
        raise ValueError("参考量的 BOS token 与模型 tokenizer 不一致。")
    for prompt_field, count_field in (("ioi_prompts", "N"), ("abc_prompts", "N_abc")):
        if len(ref[prompt_field]) != ref[count_field]:
            raise ValueError(f"{prompt_field} 条数与参考量不一致。")
        for index, row in enumerate(ref[prompt_field]):
            if (
                row["token_ids"] != [bos_id, *encode(row["text"])]
                or encode(" " + row["io_name"]) != [row["io_token"]]
                or encode(" " + row["s_name"]) != [row["s_token"]]
            ):
                raise ValueError(f"{prompt_field} 第 {index + 1} 条 token 与参考量不一致。")
    if check_wikitext_capacity:
        _all_wikitext_chunks(encode, bos_id, wikitext_path)
    runner, protect = _build_runners_from_reference(
        ref, model=model, encode=encode, wikitext_path=wikitext_path, device="cpu",
    )
    # 第 4 步未记录均值哈希，先按原种子核对整个 ABC 参照集，再重算均值。
    if "abc_means_sha256" not in ref:
        abc = build_abc_dataset(
            encode, bos_id, seed=ref["abc_seed"], per_template=64,
            **{key: ref[key] for key in ("names", "places", "objects")},
        )
        if [_serialize_prompt(prompt) for prompt in abc] != ref["abc_prompts"]:
            raise ValueError("seed 200 的 ABC 参照集与原种子重建结果不一致。")
    means_sha = _abc_means_sha256(runner.compute_means())
    expected_means_sha = ref.get("abc_means_sha256")
    if expected_means_sha is not None and expected_means_sha != means_sha:
        raise ValueError("重算的 ABC 均值哈希与参考量不一致。")
    ld_empty = runner.run((), mode="mean", use_cache=False).ld
    ld_diff = float(np.max(np.abs(per_prompt_delta(ref["ld_empty"], ld_empty))))
    if not ld_diff <= LD_ATOL:
        raise ValueError(f"逐提示 LD(∅) 最大差 {ld_diff:.8g} 超过 {LD_ATOL:g}。")
    return runner, protect, ld_empty, {"ld_empty_max_abs_diff": ld_diff, "abc_means_sha256": means_sha}


def canonical_heads(heads):
    parsed = sorted({parse_head(head) for head in heads})
    if any(max(head) >= 12 for head in parsed):
        raise ValueError(f"头号超出 GPT-2 small 范围 {heads!r}。")
    return list(map(head_str, parsed))


def _set_key(heads):
    return ",".join(heads) if heads else "empty"


def build_objects(step4_dir=STEP4_DIR, llm_dir=LLM_DIR):
    """构造按 id 排序的对象清单，同一头集的对象共享 set_key。"""
    from analyze_gpt2_heads_llm import load_sessions

    objects = []

    def add(category, source_id, heads, **details):
        heads = canonical_heads(heads)
        objects.append({
            "id": f"{category}:{source_id}", "category": category,
            "heads": heads, "set_key": _set_key(heads), **details,
        })

    for row in part3_rows(step4_dir):
        category = "main" if row["success"] else "desc_fail"
        add(
            category, row["run_id"], row["final_set"], run_id=row["run_id"],
            method=row["method"], s=row["s"], seed=row["seed"],
        )
    part2 = read_jsonl(step4_dir / f"part2_shard_{i}_of_8.jsonl" for i in range(8))
    for row in part2:
        if row["pass_s2c"]:
            add("random_s2c", row["idx"], row["heads"], idx=row["idx"])

    reference = list(map(head_str, REFERENCE_SET))
    add("reference", "G", reference)
    add("reference", "empty", [])
    for head in reference:
        add("reference", f"drop_{head}", [h for h in reference if h != head], dropped_head=head)
    for row in read_jsonl([step4_dir / "part1.jsonl"]):
        if row["method"] == "group_split" and not row["pass_s2c"]:
            add(
                "desc_fail", f"part1:{row['candidate_id']}", row["heads"],
                method=row["method"], s=row["s"], seed=row["seed"], candidate_id=row["candidate_id"],
            )

    for session in load_sessions(llm_dir):
        plan = session.plan
        # 照 scripts/heldout_gpt2_heads_llm.py：只按电路和成败筛，不按 design_condition 筛（预注册第二节）。
        if plan["circuit"] != "ioi" or not session.success:
            continue
        evaluation = session.evaluation
        if evaluation.get("prompt_split") != "eval":
            continue
        heads = evaluation.get("real_heads")
        if not isinstance(heads, list) or not all(isinstance(head, str) for head in heads):
            raise ValueError(f"{session.sid} 的 evaluation 缺少真实头集。")
        if not 1 <= len(canonical_heads(heads)) == len(heads) <= K:
            raise ValueError(f"{session.sid} 的 evaluation 含无效真实头集。")
        add(
            "llm", session.sid, heads, session_id=session.sid,
            source_session_id=session.result.path.parent.name, arm=plan["arm"],
            design_condition=plan["design_condition"],
        )

    counts = Counter(row["category"] for row in objects)
    main_sets = {row["set_key"] for row in objects if row["category"] == "main"}
    if counts["main"] != MAIN_RUNS or len(main_sets) != MAIN_SETS:
        raise ValueError(f"预期主对象 {MAIN_RUNS} 个、不同集合 {MAIN_SETS} 个，实得 {counts['main']}、{len(main_sets)}。")
    if counts["random_s2c"] != RANDOM_S2C_SETS:
        raise ValueError(f"预期随机通过对象 {RANDOM_S2C_SETS} 个，实得 {counts['random_s2c']}。")
    if len({row["id"] for row in objects}) != len(objects):
        raise ValueError("对象清单有重复 id。")
    return sorted(objects, key=lambda row: row["id"])


def _ensure_objects(path, objects):
    if not path.is_file():
        try:
            _write_json(path, {"objects": objects, "metadata": _metadata()})
        except OSError:
            # Windows 上另一分片可能已经写好清单并正在读取。
            if not path.is_file():
                raise
    if _read_json(path)["objects"] != objects:
        raise ValueError(f"{path} 与第 4 步及 LLM 会话生成的对象清单不一致。")


def _shard_path(out, stem, shard):
    index, count = shard
    return out / f"{stem}_shard_{index}_of_{count}.jsonl"


def _score(heads, ld, ld_empty, delta_g, ref, dce):
    return evaluate_s2c(
        heads, ld, ld_empty=ld_empty, delta_g=delta_g,
        r_threshold=_threshold(ref["r_star"]), dce_g=_threshold(ref["dce_g"]),
        delta_ce=dce, delta_star=_threshold(ref["delta_star"]), max_heads=K,
    )


def _run_reeval(args):
    split = args.split
    objects = build_objects()
    if split in SPLITS:
        if not OBJECTS_PIN.is_file():
            raise ValueError(f"缺少钉住的对象清单 {OBJECTS_PIN}。")
        if _read_json(OBJECTS_PIN)["objects"] != objects:
            raise ValueError(f"当前生成的对象清单和钉住的对象清单 {OBJECTS_PIN.name} 不一致。")
    ref = _load_reference(split, args.out)
    seed200 = _load_reference("seed200") if split != "seed200" else None
    groups = {}
    for obj in objects:
        rows = groups.setdefault(obj["set_key"], [])
        rows.append(obj)
    shard_items = shard_slice(sorted(groups.items()), *args.shard)
    reference_hashes = {split: reference_sha256(ref)}
    if seed200 is not None:
        reference_hashes["seed200"] = reference_sha256(seed200)

    _ensure_objects(args.out / "objects.json", objects)
    path = _shard_path(args.out, f"reeval_{split}", args.shard)

    def resume_key(row):
        if row["split"] != split or row["reference_sha256"] != reference_hashes:
            raise ValueError(f"{path} 的已有记录与当前参考量不一致。")
        return row["set_key"]

    handle, done = _open_resume_jsonl(path, key_fn=resume_key, force=False)
    with handle:
        if done - {key for key, _ in shard_items}:
            raise ValueError(f"{path} 含不属于该分片的头集。")
        pending = [(key, rows) for key, rows in shard_items if key not in done]
        if not pending:
            print(f"[reeval] {path} 已完成，跳过。", flush=True)
            return

        print(f"[reeval] {split} 分片 {args.shard[0]}/{args.shard[1]} 待评 {len(pending)} 个不同头集。", flush=True)
        runner, protect, ld_empty, checks = _start_runners(
            ref, args.wikitext, check_wikitext_capacity=split != "seed200",
        )
        ce_clean = float(protect.ce(()))
        delta_g = np.asarray(ref["delta_g"], dtype=np.float64)
        metadata = _metadata()
        for index, (key, rows) in enumerate(pending, 1):
            heads = tuple(map(parse_head, rows[0]["heads"]))
            ld = runner.run(heads, mode="mean", use_cache=False).ld
            dce = float(protect.ce(heads)) - ce_clean
            result = _score(heads, ld, ld_empty, delta_g, ref, dce)
            record = {
                "split": split, "set_key": key, "objects": [row["id"] for row in rows],
                **result, "delta_ratio": _ratio(result["delta"], ref["delta_g_mean"]),
                "delta_ce_ratio": _ratio(dce, ref["dce_g"]), "metadata": metadata,
                "reference_checks": checks, "reference_sha256": reference_hashes,
                "n_prompt_forwards": runner.n_forwards,
                "n_mean_forwards": runner.n_mean_forwards, "n_protect_passes": protect.n_passes,
                "n_protect_forwards": protect.n_forwards,
            }
            if seed200 is not None:
                # 逐提示相关仍用本份 G；换的是 seed 200 的三个门槛。
                alternate = _score(heads, ld, ld_empty, delta_g, seed200, dce)
                record["seed200_thresholds"] = {
                    field: value for field, value in alternate.items() if field.startswith("pass_")
                }
            _append_jsonl_row(handle, record)
            print(f"[reeval] {split} {args.shard[0]}/{args.shard[1]} 已写 {index}/{len(pending)}。", flush=True)


def seed_tag(seed, *, smoke):
    if smoke:
        return f"ioi_random_search:smoke:{seed}"
    return f"ioi_random_search:step4:{seed}"


def _run_random_search(oracle, ref, protect_dce, *, seed, smoke, budget):
    """用共享计费搜索；S2C 由 TwoRegionJudge 判，未通过的运行在用完预算时右删失。"""
    start = time.perf_counter()
    tag = seed_tag(seed, smoke=smoke)
    rng = np.random.default_rng(_sha256_int(tag))
    counter = BillingCounter(budget=budget)
    billed = BilledOracle(oracle, counter)
    judge = TwoRegionJudge(
        ld_empty=ref["ld_empty"], delta_g=ref["delta_g"], r_star=ref["r_star"],
        dce_g=ref["dce_g"], delta_star=ref["delta_star"], protect_dce=protect_dce,
        counter=counter, max_heads=K,
    )
    first_o_billed = None
    success = False
    refused = False
    while counter.total < budget:
        heads = [divmod(int(idx), 12) for idx in sorted(rng.choice(H, size=K, replace=False))]
        ld = billed.query(heads)
        prompt_billed = counter.total
        try:
            success = judge(heads, ld)
        except BudgetExhausted:
            if not judge.records or not judge.records[-1].get("budget_exhausted_at_protect"):
                raise
            refused = True
        if first_o_billed is None and judge.first_o_query is not None:
            first_o_billed = prompt_billed
        if success or refused:
            break

    draws = judge.records
    final = draws[-1] if draws else {}
    return {
        "run_id": f"random_seed{seed}", "seed": seed, "seed_tag": tag, "budget": budget,
        "success": success, "censored": not success, "n_draws": len(draws),
        "total_billed": counter.total, "n_prompt_queries": counter.n_prompt_queries,
        "n_protect_queries": counter.n_protect_queries,
        "n_ef_pass": sum(row["pass_e"] and row["pass_f"] for row in draws),
        "protect_refused_at_budget": refused, "first_o_draw": judge.first_o_query,
        "first_o_billed": first_o_billed, "final_set": final.get("heads"),
        "final_delta_ratio": _ratio(final.get("delta"), judge.delta_g_mean),
        "final_corr": final.get("corr"), "final_delta_ce": final.get("delta_ce"),
        "draws": draws, "seconds": round(time.perf_counter() - start, 4),
    }


def _run_random(args):
    ref = _load_reference("seed200")
    count, budget = (SMOKE_RUNS, SMOKE_BUDGET) if args.smoke else (RANDOM_RUNS, STEP4_BUDGET)
    seeds = shard_slice(range(count), *args.shard)
    allowed = {f"random_seed{seed}": seed for seed in seeds}

    def resume_key(row):
        run_id = row["run_id"]
        if (
            run_id not in allowed or row["seed"] != allowed[run_id] or row["budget"] != budget
            or row["seed_tag"] != seed_tag(row["seed"], smoke=args.smoke)
        ):
            raise ValueError(f"已有记录 {run_id} 与本次运行的模式或分片不一致。")
        return run_id

    path = _shard_path(args.out, "random", args.shard)
    handle, done = _open_resume_jsonl(path, key_fn=resume_key, force=False)
    with handle:
        pending = [seed for run_id, seed in allowed.items() if run_id not in done]
        if not pending:
            print(f"[random] {path} 已完成，跳过。", flush=True)
            return

        print(f"[random] 待跑 {len(pending)} 个运行，每个预算 {budget}。", flush=True)
        runner, protect, _, checks = _start_runners(
            ref, args.wikitext, check_wikitext_capacity=not args.smoke,
        )
        ce_clean = None

        def protect_dce(heads):
            nonlocal ce_clean
            if ce_clean is None:
                ce_clean = float(protect.ce(()))
            return float(protect.ce(heads)) - ce_clean

        metadata = _metadata(smoke=args.smoke)
        for seed in pending:
            oracle = IOIOracle(runner, mode="mean", s_max=K, budget=10**9)
            result = _run_random_search(oracle, ref, protect_dce, seed=seed, smoke=args.smoke, budget=budget)
            _append_jsonl_row(handle, {**result, "metadata": metadata, "reference_checks": checks})
            outcome = "通过" if result["success"] else "右删失"
            print(f"[random] 种子 {seed} {outcome}，计费 {result['total_billed']}。", flush=True)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", type=Path, default=DEFAULT_OUT)
    common.add_argument("--threads", type=int, default=2)
    common.add_argument("--wikitext", type=Path, default=DEFAULT_WIKITEXT_PATH)
    common.add_argument("--allow-scored", action="store_true")
    common.add_argument("--smoke", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare", parents=[common], help="生成留出份参考量")
    prepare.add_argument("--split", choices=tuple(SPLITS), required=True)
    reeval = sub.add_parser("reeval", parents=[common], help="复评预注册对象")
    reeval.add_argument("--split", choices=(*SPLITS, "seed200"), required=True)
    random = sub.add_parser("random", parents=[common], help="在 seed 200 上随机搜索")
    for command in (reeval, random):
        command.add_argument("--shard", type=_parse_shard, default=(0, 1))
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.smoke and args.command != "random":
        parser.error("--smoke 只适用于 random。")

    scored = (
        args.command == "prepare"
        or (args.command == "reeval" and args.split != "seed200")
        or (args.command == "random" and not args.smoke)
    )
    if scored:
        if not args.allow_scored:
            parser.error("计分路径已锁定，必须显式传入 --allow-scored。")
        try:
            frozen = dict(verify_frozen(PREREG_PATH, required=REQUIRED_FILES))
        except NotFrozenError as exc:
            parser.error(str(exc))
        # 自定义路径可指向同一份文件的副本，计分保护语料的内容由冻结表固定。
        wikitext_key = DEFAULT_WIKITEXT_PATH.relative_to(ROOT).as_posix()
        if wikitext_key not in frozen:
            parser.error(f"冻结表缺保护语料 {wikitext_key} 的哈希。")
        if args.wikitext.resolve() != DEFAULT_WIKITEXT_PATH.resolve():
            try:
                with args.wikitext.open("rb") as handle:
                    wikitext_hash = hashlib.file_digest(handle, "sha256").hexdigest()
            except OSError as exc:
                parser.error(f"无法读取指定的 WikiText 文件：{exc}")
            if wikitext_hash != frozen[wikitext_key]:
                parser.error("指定的 WikiText 文件与冻结表的 SHA-256 不一致。")

    out = args.out.resolve()
    if args.smoke and out != SMOKE_OUT.resolve():
        temp_dir = Path(tempfile.gettempdir()).resolve()
        if out == temp_dir or not out.is_relative_to(temp_dir) or out.is_relative_to(DEFAULT_OUT.resolve()):
            parser.error("--smoke 的 --out 必须是 runs/ioi_heldout_smoke 或测试临时目录。")
    elif not args.smoke and out == SMOKE_OUT.resolve():
        parser.error("runs/ioi_heldout_smoke 只接受 random --smoke。")
    if args.threads < 1:
        parser.error("--threads 必须为正整数。")
    torch.set_num_threads(args.threads)
    {"prepare": _run_prepare, "reeval": _run_reeval, "random": _run_random}[args.command](args)


if __name__ == "__main__":
    main()
