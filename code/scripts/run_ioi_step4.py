"""第 4 步 IOI 冻结判据复评、随机同大小头集基线与 S2C 重跑入口。

用法示例：
  HF_HUB_OFFLINE=1 UV_CACHE_DIR=/private/tmp/uv-cache-agy uv run python scripts/run_ioi_step4.py prepare --threads 6
  HF_HUB_OFFLINE=1 UV_CACHE_DIR=/private/tmp/uv-cache-agy uv run python scripts/run_ioi_step4.py part1 --threads 6
  HF_HUB_OFFLINE=1 UV_CACHE_DIR=/private/tmp/uv-cache-agy uv run python scripts/run_ioi_step4.py part2 --shard 0/4 --threads 4
  HF_HUB_OFFLINE=1 UV_CACHE_DIR=/private/tmp/uv-cache-agy uv run python scripts/run_ioi_step4.py part3 --shard 0/4 --threads 4
  HF_HUB_OFFLINE=1 UV_CACHE_DIR=/private/tmp/uv-cache-agy uv run python scripts/run_ioi_step4.py smoke --threads 6
"""

from __future__ import annotations

import argparse
try:  # 类 Unix 用 flock；Windows（远程 PC）没有 fcntl，改用 msvcrt 锁一个远在文件末尾之外的字节
    import fcntl
except ImportError:  # pragma: no cover - 只在 Windows 上走
    fcntl = None  # type: ignore[assignment]
    import msvcrt
import hashlib
import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
import transformers

from wspb.ioi import (
    GPT2_REPO,
    GPT2_REVISION,
    K,
    REFERENCE_SET,
    TARGET_FRACTION,
    WANG_CLASSES,
    head_str,
    parse_head,
)
from wspb.ioi.criterion import (
    PROTECT_RATIO_MAX,
    STEP4_BUDGET,
    BilledOracle,
    BillingCounter,
    TwoRegionJudge,
    evaluate_s2c,
    fidelity_corr,
    per_prompt_delta,
    r_star,
)
from wspb.ioi.data import (
    CANDIDATE_NAMES,
    CANDIDATE_OBJECTS,
    CANDIDATE_PLACES,
    IOIPrompt,
    assert_aligned_templates,
    build_abc_dataset,
    build_ioi_dataset,
    build_ioi_dataset_excluding,
    filter_single_token,
)
from wspb.ioi.methods import IOIOracle, group_split, scan_greedy, scan_topk, weight_score
from wspb.ioi.model import IOIRunner, load_gpt2
from wspb.ioi.protect import ProtectRunner, load_wikitext_chunks
from wspb.ioi.verdicts import C0_RATIO_MIN
from wspb.ioi.weights import copy_scores, q_composition_scores, rank_heads, rank_heads_qcomp

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT / "runs/ioi_step4"
DEFAULT_SMOKE_DIR = ROOT / "runs/ioi_step4_smoke"
DEFAULT_SOURCE_DIR = ROOT / "runs/ioi"
DEFAULT_WIKITEXT_PATH = ROOT / "data/wikitext2/test.txt"

MAIN_SEED = 0
FRESH_SEED = 200
FRESH_ABC_SEED = 1200
MAIN_ABC_SEED = 1000
FRESH_PER_CELL = 32
FRESH_ABC_PER_TEMPLATE = 64

FRESH_PROTECT_START_CHUNK = 256
FRESH_PROTECT_N_CHUNKS = 256
PROTECT_CHUNK_LEN = 128

PART2_N_SETS = 2000
PART2_N_PROTECT_SAMPLE = 200
PART2_SEED_TAG = "wspb:ioi_step4:part2:2026-12-02"

PART3_GROUP_SEEDS = tuple(range(10))
SMOKE_N_CHUNKS = 8
SMOKE_N_RANDOM_SETS = 3
SMOKE_N_PROTECT_SAMPLE = 1
SMOKE_BUDGET = 30


def _sanitize_json(obj: Any) -> Any:
    """将 NaN/Inf 转为 None、numpy 标量转为原生 Python 类型，保证严格 JSON。"""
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


def _write_json(path: Path, payload: dict[str, Any], *, atomic: bool = True) -> None:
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


def _make_encode(tokenizer: Any) -> Callable[[str], list[int]]:
    def encode(text: str) -> list[int]:
        return list(tokenizer.encode(text, add_special_tokens=False))

    return encode


def _serialize_prompt(prompt: IOIPrompt) -> dict[str, Any]:
    return {
        "text": prompt.text,
        "template_idx": int(prompt.template_idx),
        "order": prompt.order,
        "io_name": prompt.io_name,
        "s_name": prompt.s_name,
        "c_name": prompt.c_name,
        "io_token": int(prompt.io_token),
        "s_token": int(prompt.s_token),
        "token_ids": [int(t) for t in prompt.token_ids],
    }


def _deserialize_prompt(row: dict[str, Any]) -> IOIPrompt:
    return IOIPrompt(
        text=str(row["text"]),
        template_idx=int(row["template_idx"]),
        order=str(row["order"]),
        io_name=str(row["io_name"]),
        s_name=str(row["s_name"]),
        c_name=None if row.get("c_name") is None else str(row["c_name"]),
        io_token=int(row["io_token"]),
        s_token=int(row["s_token"]),
        token_ids=tuple(int(t) for t in row["token_ids"]),
    )


def _chunks_sha256(chunks: torch.LongTensor) -> str:
    return hashlib.sha256(chunks.cpu().numpy().tobytes()).hexdigest()


def _parse_shard(value: str) -> tuple[int, int]:
    try:
        index, count = map(int, value.split("/"))
        if 0 <= index < count:
            return index, count
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("分片格式为 i/N，且 0 ≤ i < N。")


def shard_slice(items: Sequence[Any], index: int, count: int) -> list[Any]:
    """按全局序号取模切片，保证全部分片互不重叠且并集等于原清单。"""
    if not (0 <= index < count):
        raise ValueError(f"分片必须满足 0 ≤ i < N，收到 {index}/{count}。")
    return list(items[index::count])


def _shard_jsonl_path(out_dir: Path, stem: str, shard: tuple[int, int]) -> Path:
    index, count = shard
    if count == 1:
        return out_dir / f"{stem}.jsonl"
    return out_dir / f"{stem}_shard_{index}_of_{count}.jsonl"


_LOCK_OFFSET = 1 << 40  # Windows 上锁的字节位置，远在任何 JSONL 的实际长度之外，不影响读写


def _lock_exclusive(handle: Any) -> None:
    """对已打开的文件加非阻塞独占锁；锁不到抛 BlockingIOError 或 OSError。"""
    if fcntl is not None:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return
    pos = handle.tell()
    handle.seek(_LOCK_OFFSET)
    try:
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    finally:
        handle.seek(pos)


def _open_resume_jsonl(
    path: Path,
    *,
    key_fn: Callable[[dict[str, Any]], Any],
    force: bool,
) -> tuple[Any, set[Any]]:
    """以独占文件锁打开可续跑 JSONL，清理未写完的末行并返回已完成键集合。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    try:
        _lock_exclusive(handle)
    except (BlockingIOError, OSError) as exc:
        handle.close()
        raise RuntimeError(f"已有进程正在写入 {path}。") from exc

    done: set[Any] = set()
    try:
        if force:
            handle.truncate(0)
            handle.seek(0)
        else:
            handle.seek(0)
            for line_no, raw in enumerate(handle, start=1):
                if not raw.strip():
                    continue
                terminated = raw.endswith(b"\n")
                try:
                    row = json.loads(raw)
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    if terminated:
                        raise ValueError(f"{path}:{line_no} JSON 解析失败: {exc}") from exc
                    # 末行未写完，截断后重跑这一条。
                    handle.truncate(handle.tell() - len(raw))
                    break
                key = key_fn(row)
                if key in done:
                    raise ValueError(f"{path}:{line_no} 出现重复记录键: {key!r}")
                done.add(key)
                if not terminated:
                    handle.write(b"\n")
                    break
            handle.seek(0, 2)
    except Exception:
        handle.close()
        raise
    return handle, done


def _append_jsonl_row(handle: Any, row: dict[str, Any]) -> None:
    line = json.dumps(_sanitize_json(row), ensure_ascii=False, allow_nan=False) + "\n"
    handle.write(line.encode("utf-8"))
    handle.flush()


def _sha256_int(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest(), "big")


def generate_part2_sets(
    *,
    n_sets: int = PART2_N_SETS,
    n_protect_sample: int = PART2_N_PROTECT_SAMPLE,
    set_size: int = K,
    n_layers: int = 12,
    n_heads: int = 12,
    seed_tag: str = PART2_SEED_TAG,
) -> dict[str, Any]:
    """用 SHA-256 派生种子确定性生成第二部分的随机头集清单与 200 个保护集抽样标记。"""
    total_heads = int(n_layers) * int(n_heads)
    if not (1 <= set_size <= total_heads):
        raise ValueError(f"set_size={set_size} 超出可用头数 {total_heads}。")
    if n_sets < 1:
        raise ValueError(f"n_sets 必须为正整数，收到 {n_sets}。")
    if not (0 <= n_protect_sample <= n_sets):
        raise ValueError(f"n_protect_sample={n_protect_sample} 须在 [0, {n_sets}] 内。")

    sets_seed_tag = f"{seed_tag}:sets"
    protect_seed_tag = f"{seed_tag}:protect_sample"
    rng_sets = np.random.default_rng(_sha256_int(sets_seed_tag))
    rng_protect = np.random.default_rng(_sha256_int(protect_seed_tag))

    protect_indices = sorted(
        int(i) for i in rng_protect.choice(n_sets, size=n_protect_sample, replace=False)
    )
    protect_set = set(protect_indices)

    items: list[dict[str, Any]] = []
    for idx in range(n_sets):
        chosen = sorted(int(x) for x in rng_sets.choice(total_heads, size=set_size, replace=False))
        heads = [head_str(divmod(pos, n_heads)) for pos in chosen]
        items.append(
            {
                "idx": idx,
                "heads": heads,
                "in_protect_sample": idx in protect_set,
            }
        )

    return {
        "seed_tag": seed_tag,
        "sets_seed_sha256": hashlib.sha256(sets_seed_tag.encode("utf-8")).hexdigest(),
        "protect_seed_sha256": hashlib.sha256(protect_seed_tag.encode("utf-8")).hexdigest(),
        "n_sets": int(n_sets),
        "n_protect_sample": int(n_protect_sample),
        "set_size": int(set_size),
        "n_layers": int(n_layers),
        "n_heads": int(n_heads),
        "protect_sample_indices": protect_indices,
        "sets": items,
    }


def _expected_legacy_method_keys(k: int = K) -> list[tuple[str, int, int | None]]:
    keys: list[tuple[str, int, int | None]] = [
        ("scan_topk", k, None),
        ("scan_greedy", k, None),
        ("weight_score", k, None),
    ]
    for s_val in (k, 2 * k, 4 * k):
        for seed in PART3_GROUP_SEEDS:
            keys.append(("group_split", s_val, seed))
    return keys


def build_part1_candidates(
    source_dir: Path,
    *,
    reference_set: Sequence[tuple[int, int]] = REFERENCE_SET,
    name_mover_set: Sequence[tuple[int, int]] = WANG_CLASSES["name_mover"],
    k: int = K,
    smoke: bool = False,
) -> list[dict[str, Any]]:
    """按预注册第三节第一部分生成固定顺序的候选清单（正式版 48 个）。"""
    candidates: list[dict[str, Any]] = []
    methods_path = source_dir / "methods.jsonl"
    qcomp_path = source_dir / "qcomp.json"

    if methods_path.is_file():
        by_key: dict[tuple[str, int, int | None], dict[str, Any]] = {}
        with methods_path.open("r", encoding="utf-8") as f:
            for line_no, raw in enumerate(f, start=1):
                if not raw.strip():
                    continue
                row = json.loads(raw)
                key = (
                    str(row["method"]),
                    int(row["s"]),
                    None if row.get("seed") is None else int(row["seed"]),
                )
                if key in by_key:
                    raise ValueError(f"{methods_path}:{line_no} 出现重复方法键 {key}。")
                by_key[key] = row

        if smoke:
            ordered_keys = list(by_key.keys())[:1]
        else:
            ordered_keys = _expected_legacy_method_keys(k=k)
            if set(by_key.keys()) != set(ordered_keys):
                raise ValueError(
                    f"{methods_path} 需要包含完整且无重复的 {len(ordered_keys)} 个主实验运行，"
                    f"实际读到 {len(by_key)} 个。"
                )

        for key in ordered_keys:
            row = by_key[key]
            method_name, s_val, seed_val = key
            cid = (
                f"{method_name}_s{s_val}"
                if seed_val is None
                else f"{method_name}_s{s_val}_seed{seed_val}"
            )
            heads_sorted = [head_str(h) for h in sorted(map(parse_head, row["final_set"]))]
            candidates.append(
                {
                    "candidate_id": cid,
                    "category": "method",
                    "label": cid,
                    "method": method_name,
                    "s": s_val,
                    "seed": seed_val,
                    "dropped_head": None,
                    "heads": heads_sorted,
                }
            )
    elif not smoke:
        raise FileNotFoundError(f"缺少主实验结果文件：{methods_path}")

    if qcomp_path.is_file():
        qcomp_data = json.loads(qcomp_path.read_text(encoding="utf-8"))
        q_result = qcomp_data.get("result")
        if not q_result or not q_result.get("final_set"):
            raise ValueError(f"{qcomp_path} 缺少 result.final_set。")
        q_heads = [head_str(h) for h in sorted(map(parse_head, q_result["final_set"]))]
        candidates.append(
            {
                "candidate_id": "qcomp_w1",
                "category": "qcomp_w1",
                "label": "qcomp_w1",
                "method": "qcomp_w1",
                "s": k,
                "seed": None,
                "dropped_head": None,
                "heads": q_heads,
            }
        )
    elif not smoke:
        raise FileNotFoundError(f"缺少 Q-composition 结果文件：{qcomp_path}")

    for cid, label, heads in (
        ("G", "G", reference_set),
        ("NM", "NM", name_mover_set),
        ("empty", "∅", ()),
    ):
        candidates.append(
            {
                "candidate_id": cid,
                "category": "control",
                "label": label,
                "method": None,
                "s": None,
                "seed": None,
                "dropped_head": None,
                "heads": [head_str(h) for h in sorted(heads)],
            }
        )

    loo_heads_iter = reference_set[:1] if smoke else reference_set
    for dropped in loo_heads_iter:
        dropped_str = head_str(dropped)
        subset = [h for h in reference_set if h != dropped]
        candidates.append(
            {
                "candidate_id": f"G_minus_{dropped_str}",
                "category": "loo",
                "label": f"G\\{{{dropped_str}}}",
                "method": None,
                "s": None,
                "seed": None,
                "dropped_head": dropped_str,
                "heads": [head_str(h) for h in sorted(subset)],
            }
        )
    return candidates


def build_part3_schedule(
    *,
    k: int = K,
    group_seeds: Sequence[int] = PART3_GROUP_SEEDS,
    smoke: bool = False,
) -> list[dict[str, Any]]:
    """按预注册第三节第三部分生成固定顺序的 34 个运行排程。"""
    if smoke:
        return [
            {"run_id": f"group_split_s{k}_seed0", "method": "group_split", "s": k, "seed": 0},
            {"run_id": f"weight_score_ov_s{k}", "method": "weight_score_ov", "s": k, "seed": None},
            {
                "run_id": f"weight_score_qcomp_s{k}",
                "method": "weight_score_qcomp",
                "s": k,
                "seed": None,
            },
        ]

    schedule: list[dict[str, Any]] = [
        {"run_id": f"scan_topk_s{k}", "method": "scan_topk", "s": k, "seed": None},
        {"run_id": f"scan_greedy_s{k}", "method": "scan_greedy", "s": k, "seed": None},
        {"run_id": f"weight_score_ov_s{k}", "method": "weight_score_ov", "s": k, "seed": None},
        {"run_id": f"weight_score_qcomp_s{k}", "method": "weight_score_qcomp", "s": k, "seed": None},
    ]
    for s_val in (k, 2 * k, 4 * k):
        for seed in group_seeds:
            schedule.append(
                {
                    "run_id": f"group_split_s{s_val}_seed{int(seed)}",
                    "method": "group_split",
                    "s": int(s_val),
                    "seed": int(seed),
                }
            )
    return schedule


def _runtime_metadata(device: str, *, smoke: bool) -> dict[str, Any]:
    return {
        "repo": GPT2_REPO,
        "revision": GPT2_REVISION,
        "device": device,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "torch_num_threads": torch.get_num_threads(),
        "smoke": bool(smoke),
    }


def _load_fresh_reference(out_dir: Path) -> dict[str, Any]:
    ref_path = out_dir / "fresh_reference.json"
    if not ref_path.is_file():
        raise FileNotFoundError(f"未找到 {ref_path}，请先运行 prepare 子命令。")
    return json.loads(ref_path.read_text(encoding="utf-8"))


def _build_runners_from_reference(
    ref: dict[str, Any],
    *,
    model: Any,
    encode: Callable[[str], list[int]],
    wikitext_path: Path,
    device: str,
) -> tuple[IOIRunner, ProtectRunner]:
    ioi_prompts = [_deserialize_prompt(r) for r in ref["ioi_prompts"]]
    abc_prompts = [_deserialize_prompt(r) for r in ref["abc_prompts"]]
    assert_aligned_templates(ioi_prompts, abc_prompts)
    ioi_runner = IOIRunner(model, ioi_prompts, abc_prompts, device=device)

    bos_id = int(ref["bos_id"])
    chunks = load_wikitext_chunks(
        encode,
        bos_id,
        wikitext_path,
        n_chunks=int(ref["protect_n_chunks"]),
        chunk_len=int(ref["protect_chunk_len"]),
        start_chunk=int(ref["protect_start_chunk"]),
    )
    actual_sha = _chunks_sha256(chunks)
    expected_sha = ref.get("protect_chunks_sha256")
    if expected_sha and actual_sha != expected_sha:
        raise ValueError(
            f"保护集切段 sha256 与 fresh_reference.json 不一致："
            f"预期 {expected_sha}，实际 {actual_sha}。"
        )
    protect_runner = ProtectRunner(model, chunks, device=device)
    return ioi_runner, protect_runner


def run_prepare(
    out_dir: Path,
    *,
    device: str = "cpu",
    wikitext_path: Path = DEFAULT_WIKITEXT_PATH,
    force: bool = False,
    smoke: bool = False,
    seed: int = FRESH_SEED,
    abc_seed: int = FRESH_ABC_SEED,
    exclude_main_seed: int | None = MAIN_SEED,
    per_cell: int = FRESH_PER_CELL,
    abc_per_template: int = FRESH_ABC_PER_TEMPLATE,
    protect_start_chunk: int = FRESH_PROTECT_START_CHUNK,
    protect_n_chunks: int = FRESH_PROTECT_N_CHUNKS,
    protect_chunk_len: int = PROTECT_CHUNK_LEN,
    reference_set: Sequence[tuple[int, int]] = REFERENCE_SET,
    k: int = K,
    loaded_model: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    """构造新提示集与新保护集并计算全部参考量，写入 fresh_reference.json。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_path = out_dir / "fresh_reference.json"
    if ref_path.is_file() and not force:
        print(f"[prepare] 已存在，跳过：{ref_path}", flush=True)
        return json.loads(ref_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    if loaded_model is None:
        print(f"[prepare] 载入模型 {GPT2_REPO} @ {GPT2_REVISION}（device={device}）...", flush=True)
        model, tokenizer = load_gpt2(device=device)
    else:
        model, tokenizer = loaded_model

    encode = _make_encode(tokenizer)
    bos_id = int(tokenizer.bos_token_id)

    names = filter_single_token(encode, CANDIDATE_NAMES)
    places = filter_single_token(encode, CANDIDATE_PLACES)
    objects = filter_single_token(encode, CANDIDATE_OBJECTS)

    if exclude_main_seed is not None:
        main_prompts = build_ioi_dataset(
            encode,
            bos_id,
            seed=exclude_main_seed,
            per_cell=per_cell,
            names=names,
            places=places,
            objects=objects,
        )
        main_texts = {p.text for p in main_prompts}
        ioi_prompts, n_rejected = build_ioi_dataset_excluding(
            encode,
            bos_id,
            seed=seed,
            exclude_texts=main_texts,
            per_cell=per_cell,
            names=names,
            places=places,
            objects=objects,
        )
    else:
        ioi_prompts = build_ioi_dataset(
            encode,
            bos_id,
            seed=seed,
            per_cell=per_cell,
            names=names,
            places=places,
            objects=objects,
        )
        n_rejected = 0

    abc_prompts = build_abc_dataset(
        encode,
        bos_id,
        seed=abc_seed,
        per_template=abc_per_template,
        names=names,
        places=places,
        objects=objects,
    )
    assert_aligned_templates(ioi_prompts, abc_prompts)

    runner = IOIRunner(model, ioi_prompts, abc_prompts, device=device)
    runner.compute_means()

    ld_empty = runner.run(frozenset(), mode="mean").ld
    ld_g = runner.run(frozenset(reference_set), mode="mean").ld
    delta_g_vec = per_prompt_delta(ld_empty, ld_g)

    ld_empty_mean = float(ld_empty.mean())
    ld_g_mean = float(ld_g.mean())
    delta_g_mean = float(delta_g_vec.mean())
    delta_star = TARGET_FRACTION * delta_g_mean
    io_beats_s_rate = float((ld_empty > 0).mean())
    c0_ratio = delta_g_mean / ld_empty_mean if ld_empty_mean > 0 else None
    c0_pass = bool(ld_empty_mean > 0 and delta_g_mean >= C0_RATIO_MIN * ld_empty_mean)

    loo_records: list[dict[str, Any]] = []
    loo_delta_vecs: list[np.ndarray] = []
    for dropped in reference_set:
        subset = [h for h in reference_set if h != dropped]
        ld_loo = runner.run(frozenset(subset), mode="mean").ld
        delta_loo_vec = per_prompt_delta(ld_empty, ld_loo)
        loo_delta_vecs.append(delta_loo_vec)
        corr_loo = fidelity_corr(delta_loo_vec, delta_g_vec)
        loo_records.append(
            {
                "dropped_head": head_str(dropped),
                "heads": [head_str(h) for h in sorted(subset)],
                "delta": float(delta_loo_vec.mean()),
                "corr": corr_loo,
            }
        )

    r_star_val = r_star(delta_g_vec, loo_delta_vecs)
    g_corr = fidelity_corr(delta_g_vec, delta_g_vec)
    g_pass_e = bool(math.isfinite(delta_g_mean) and delta_g_mean >= delta_star)
    g_pass_f = bool(
        math.isfinite(g_corr) and math.isfinite(r_star_val) and g_corr >= r_star_val
    )

    chunks = load_wikitext_chunks(
        encode,
        bos_id,
        wikitext_path,
        n_chunks=protect_n_chunks,
        chunk_len=protect_chunk_len,
        start_chunk=protect_start_chunk,
    )
    protect_runner = ProtectRunner(model, chunks, device=device)
    ce_clean = float(protect_runner.ce(()))
    ce_g = float(protect_runner.ce(reference_set))
    dce_g = ce_g - ce_clean
    dce_threshold = PROTECT_RATIO_MAX * dce_g
    i4_0_pass = bool(c0_pass and g_pass_e and g_pass_f and dce_g > 0)

    payload: dict[str, Any] = {
        **_runtime_metadata(device, smoke=smoke),
        "n_layers": int(model.config.n_layer),
        "n_heads": int(model.config.n_head),
        "k": int(k),
        "N": len(ioi_prompts),
        "N_abc": len(abc_prompts),
        "seed": int(seed),
        "abc_seed": int(abc_seed),
        "exclude_main_seed": exclude_main_seed,
        "n_rejected": int(n_rejected),
        "bos_id": bos_id,
        "target_fraction": TARGET_FRACTION,
        "protect_ratio_max": PROTECT_RATIO_MAX,
        "reference_set": [head_str(h) for h in reference_set],
        "names": names,
        "places": places,
        "objects": objects,
        "protect_start_chunk": int(protect_start_chunk),
        "protect_n_chunks": int(protect_n_chunks),
        "protect_chunk_len": int(protect_chunk_len),
        "protect_chunks_sha256": _chunks_sha256(chunks),
        "ld_empty_mean": ld_empty_mean,
        "io_beats_s_rate": io_beats_s_rate,
        "ld_g_mean": ld_g_mean,
        "delta_g_mean": delta_g_mean,
        "delta_star": delta_star,
        "c0_ratio": c0_ratio,
        "c0_pass": c0_pass,
        "r_star": r_star_val,
        "g_corr": g_corr,
        "g_pass_e": g_pass_e,
        "g_pass_f": g_pass_f,
        "ce_clean": ce_clean,
        "ce_g": ce_g,
        "dce_g": dce_g,
        "dce_threshold": dce_threshold,
        "i4_0_pass": i4_0_pass,
        "loo_subsets": loo_records,
        "ld_empty": ld_empty.tolist(),
        "ld_g": ld_g.tolist(),
        "delta_g": delta_g_vec.tolist(),
        "ioi_prompts": [_serialize_prompt(p) for p in ioi_prompts],
        "abc_prompts": [_serialize_prompt(p) for p in abc_prompts],
        "n_prompt_forwards": runner.n_forwards,
        "n_mean_forwards": runner.n_mean_forwards,
        "n_protect_passes": protect_runner.n_passes,
        "seconds": round(time.perf_counter() - t0, 4),
    }
    _write_json(ref_path, payload, atomic=True)
    print(
        f"[prepare] 完成（{payload['seconds']:.2f}s）：剔除 {n_rejected} 条，"
        f"LD(∅)={ld_empty_mean:.4f}，Δ(G)={delta_g_mean:.4f}，Δ*={delta_star:.4f}，"
        f"r*={r_star_val:.4f}，ΔCE(G)={dce_g:.4f}，I4-0={'通过' if i4_0_pass else '不通过'}",
        flush=True,
    )
    return payload


def run_part1(
    out_dir: Path,
    *,
    source_dir: Path = DEFAULT_SOURCE_DIR,
    wikitext_path: Path = DEFAULT_WIKITEXT_PATH,
    device: str = "cpu",
    force: bool = False,
    smoke: bool = False,
    reference_set: Sequence[tuple[int, int]] | None = None,
    name_mover_set: Sequence[tuple[int, int]] = WANG_CLASSES["name_mover"],
    loaded_model: tuple[Any, Any] | None = None,
) -> Path:
    """第一部分：冻结候选在新数据上的复评（不搜索），写入 part1.jsonl。"""
    ref = _load_fresh_reference(out_dir)
    ref_heads = (
        [parse_head(h) for h in ref["reference_set"]]
        if reference_set is None
        else list(reference_set)
    )
    k_val = int(ref["k"])
    candidates = build_part1_candidates(
        source_dir,
        reference_set=ref_heads,
        name_mover_set=name_mover_set,
        k=k_val,
        smoke=smoke,
    )

    out_path = out_dir / "part1.jsonl"
    handle, done = _open_resume_jsonl(
        out_path, key_fn=lambda row: str(row["candidate_id"]), force=force
    )
    try:
        pending = [item for item in candidates if item["candidate_id"] not in done]
        if not pending:
            print(f"[part1] 全部 {len(candidates)} 个候选已完成，跳过。", flush=True)
            return out_path

        t0 = time.perf_counter()
        if loaded_model is None:
            print(f"[part1] 载入模型 {GPT2_REPO} @ {GPT2_REVISION}（device={device}）...", flush=True)
            model, tokenizer = load_gpt2(device=device)
        else:
            model, tokenizer = loaded_model
        encode = _make_encode(tokenizer)

        ioi_runner, protect_runner = _build_runners_from_reference(
            ref, model=model, encode=encode, wikitext_path=wikitext_path, device=device
        )
        ioi_runner.compute_means()
        ce_clean = float(protect_runner.ce(()))

        ld_empty = np.asarray(ref["ld_empty"], dtype=np.float64)
        delta_g_vec = np.asarray(ref["delta_g"], dtype=np.float64)
        delta_star = float(ref["delta_star"])
        r_star_val = float(ref["r_star"])
        dce_g = float(ref["dce_g"])

        for item in pending:
            heads = [parse_head(h) for h in item["heads"]]
            ld_vec = ioi_runner.run(frozenset(heads), mode="mean", use_cache=True).ld
            dce = float(protect_runner.ce(heads) - ce_clean)
            ev = evaluate_s2c(
                heads,
                ld_vec,
                ld_empty=ld_empty,
                delta_g=delta_g_vec,
                r_threshold=r_star_val,
                dce_g=dce_g,
                delta_ce=dce,
                delta_star=delta_star,
                max_heads=k_val,
            )
            record = {
                "candidate_id": item["candidate_id"],
                "category": item["category"],
                "label": item["label"],
                "method": item["method"],
                "s": item["s"],
                "seed": item["seed"],
                "dropped_head": item["dropped_head"],
                "heads": ev["heads"],
                "n_heads": ev["n_heads"],
                "delta": ev["delta"],
                "corr": ev["corr"],
                "delta_ce": ev["delta_ce"],
                "delta_ce_over_g": dce / dce_g if dce_g != 0 else None,
                "pass_e": ev["pass_e"],
                "pass_f": ev["pass_f"],
                "pass_pr": ev["pass_pr"],
                "pass_o": ev["pass_o"],
                "pass_s2c": ev["pass_s2c"],
            }
            _append_jsonl_row(handle, record)

        print(
            f"[part1] 写入 {len(pending)} 个候选（累计 {len(candidates)}）-> {out_path}"
            f"（{time.perf_counter() - t0:.2f}s）",
            flush=True,
        )
    finally:
        handle.close()
    return out_path


def _ensure_part2_manifest(
    sets_path: Path, expected: dict[str, Any], *, overwrite: bool = False
) -> dict[str, Any]:
    """写或读第二部分的随机集合清单，并核对它和按种子重新生成的一致。

    多个分片同时启动时会抢写同一个清单；Windows 上目标被别的进程打开时 os.replace 会被拒
    （12-02 远程 PC 上 8 个分片里 3 个因此退出）。写失败而文件已在，就读别人写好的那份；
    清单由 SHA-256 种子确定，读到的必须和本进程生成的逐项相同，否则报错。
    """
    canonical = json.loads(json.dumps(_sanitize_json(expected), ensure_ascii=False))
    if overwrite or not sets_path.is_file():
        try:
            _write_json(sets_path, expected, atomic=True)
        except OSError:
            if not sets_path.is_file():
                raise
    manifest = json.loads(sets_path.read_text(encoding="utf-8"))
    if manifest != canonical:
        raise ValueError(f"{sets_path} 和按种子重新生成的随机集合清单不一致。")
    return manifest


def run_part2(
    out_dir: Path,
    *,
    shard: tuple[int, int] = (0, 1),
    wikitext_path: Path = DEFAULT_WIKITEXT_PATH,
    device: str = "cpu",
    force: bool = False,
    n_sets: int = PART2_N_SETS,
    n_protect_sample: int = PART2_N_PROTECT_SAMPLE,
    seed_tag: str = PART2_SEED_TAG,
    loaded_model: tuple[Any, Any] | None = None,
) -> Path:
    """第二部分：2,000 个随机同大小头集基线，支持 --shard i/N 分片与续跑。"""
    ref = _load_fresh_reference(out_dir)
    k_val = int(ref["k"])
    n_layers = int(ref["n_layers"])
    n_heads = int(ref["n_heads"])

    sets_path = out_dir / "part2_sets.json"
    expected_manifest = generate_part2_sets(
        n_sets=n_sets,
        n_protect_sample=n_protect_sample,
        set_size=k_val,
        n_layers=n_layers,
        n_heads=n_heads,
        seed_tag=seed_tag,
    )
    manifest = _ensure_part2_manifest(
        sets_path, expected_manifest, overwrite=force and shard == (0, 1)
    )

    index, count = shard
    shard_items_list = shard_slice(manifest["sets"], index, count)
    out_path = _shard_jsonl_path(out_dir, "part2", shard)

    handle, done = _open_resume_jsonl(
        out_path, key_fn=lambda row: int(row["idx"]), force=force
    )
    try:
        pending = [item for item in shard_items_list if int(item["idx"]) not in done]
        if not pending:
            print(
                f"[part2] 分片 {index}/{count} 全部 {len(shard_items_list)} 项已完成，跳过。",
                flush=True,
            )
            return out_path

        t0 = time.perf_counter()
        if loaded_model is None:
            print(f"[part2] 载入模型 {GPT2_REPO} @ {GPT2_REVISION}（device={device}）...", flush=True)
            model, tokenizer = load_gpt2(device=device)
        else:
            model, tokenizer = loaded_model
        encode = _make_encode(tokenizer)

        ioi_runner, protect_runner = _build_runners_from_reference(
            ref, model=model, encode=encode, wikitext_path=wikitext_path, device=device
        )
        ioi_runner.compute_means()

        ld_empty = np.asarray(ref["ld_empty"], dtype=np.float64)
        delta_g_vec = np.asarray(ref["delta_g"], dtype=np.float64)
        delta_star = float(ref["delta_star"])
        r_star_val = float(ref["r_star"])
        dce_g = float(ref["dce_g"])
        ce_clean_local: float | None = None

        for item in pending:
            heads = [parse_head(h) for h in item["heads"]]
            ld_vec = ioi_runner.run(frozenset(heads), mode="mean", use_cache=False).ld
            ev_prompt = evaluate_s2c(
                heads,
                ld_vec,
                ld_empty=ld_empty,
                delta_g=delta_g_vec,
                r_threshold=r_star_val,
                dce_g=dce_g,
                delta_ce=None,
                delta_star=delta_star,
                max_heads=k_val,
            )
            need_protect = bool(
                (ev_prompt["pass_e"] and ev_prompt["pass_f"]) or item["in_protect_sample"]
            )
            if need_protect:
                if ce_clean_local is None:
                    ce_clean_local = float(protect_runner.ce(()))
                dce = float(protect_runner.ce(heads) - ce_clean_local)
                ev = evaluate_s2c(
                    heads,
                    ld_vec,
                    ld_empty=ld_empty,
                    delta_g=delta_g_vec,
                    r_threshold=r_star_val,
                    dce_g=dce_g,
                    delta_ce=dce,
                    delta_star=delta_star,
                    max_heads=k_val,
                )
            else:
                ev = ev_prompt

            record = {
                "idx": int(item["idx"]),
                "heads": ev["heads"],
                "in_protect_sample": bool(item["in_protect_sample"]),
                "delta": ev["delta"],
                "corr": ev["corr"],
                "delta_ce": ev["delta_ce"],
                "pass_e": ev["pass_e"],
                "pass_f": ev["pass_f"],
                "pass_pr": ev["pass_pr"],
                "pass_o": ev["pass_o"],
                "pass_s2c": bool(ev["pass_s2c"]),
            }
            _append_jsonl_row(handle, record)

        print(
            f"[part2] 分片 {index}/{count} 新增 {len(pending)} 项（共 {len(shard_items_list)}）"
            f"-> {out_path}（{time.perf_counter() - t0:.2f}s）",
            flush=True,
        )
    finally:
        handle.close()
    return out_path


def run_part3(
    out_dir: Path,
    *,
    shard: tuple[int, int] = (0, 1),
    wikitext_path: Path = DEFAULT_WIKITEXT_PATH,
    device: str = "cpu",
    force: bool = False,
    budget: int = STEP4_BUDGET,
    smoke: bool = False,
    group_seeds: Sequence[int] = PART3_GROUP_SEEDS,
    loaded_model: tuple[Any, Any] | None = None,
) -> Path:
    """第三部分：从搜索起用 S2C（预算 1,000 合计计费），支持 --shard i/N 与续跑。"""
    ref = _load_fresh_reference(out_dir)
    k_val = int(ref["k"])
    schedule = build_part3_schedule(k=k_val, group_seeds=group_seeds, smoke=smoke)

    index, count = shard
    shard_runs = shard_slice(schedule, index, count)
    out_path = _shard_jsonl_path(out_dir, "part3", shard)

    handle, done = _open_resume_jsonl(
        out_path, key_fn=lambda row: str(row["run_id"]), force=force
    )
    try:
        pending = [item for item in shard_runs if item["run_id"] not in done]
        if not pending:
            print(
                f"[part3] 分片 {index}/{count} 全部 {len(shard_runs)} 个运行已完成，跳过。",
                flush=True,
            )
            return out_path

        t0 = time.perf_counter()
        if loaded_model is None:
            print(f"[part3] 载入模型 {GPT2_REPO} @ {GPT2_REVISION}（device={device}）...", flush=True)
            model, tokenizer = load_gpt2(device=device)
        else:
            model, tokenizer = loaded_model
        encode = _make_encode(tokenizer)

        ioi_runner, protect_runner = _build_runners_from_reference(
            ref, model=model, encode=encode, wikitext_path=wikitext_path, device=device
        )
        ioi_runner.compute_means()

        ld_empty = np.asarray(ref["ld_empty"], dtype=np.float64)
        delta_g_vec = np.asarray(ref["delta_g"], dtype=np.float64)
        delta_star = float(ref["delta_star"])
        r_star_val = float(ref["r_star"])
        dce_g = float(ref["dce_g"])

        ce_clean_local: float | None = None

        def protect_dce_fn(heads: Sequence[tuple[int, int]]) -> float:
            nonlocal ce_clean_local
            if ce_clean_local is None:
                ce_clean_local = float(protect_runner.ce(()))
            return float(protect_runner.ce(heads) - ce_clean_local)

        # 仅在当前分片需要权重排序方法时才计算 OV / Q-composition 排序（0 次查询）
        ov_ranking: list[tuple[int, int]] | None = None
        qcomp_ranking: list[tuple[int, int]] | None = None
        qcomp_readers: list[str] | None = None
        need_ov = any(
            item["method"] in ("weight_score_ov", "weight_score_qcomp") for item in pending
        )
        need_qcomp = any(item["method"] == "weight_score_qcomp" for item in pending)
        if need_ov:
            name_token_ids = [encode(" " + w)[0] for w in ref["names"]]
            ov_scores = copy_scores(model, name_token_ids, top=5)
            ov_ranking = rank_heads(ov_scores)
            if need_qcomp:
                readers = ov_ranking[:3]
                qcomp_readers = [head_str(h) for h in readers]
                q_scores = q_composition_scores(model, readers)
                qcomp_ranking = rank_heads_qcomp(q_scores, ov_scores)

        for item in pending:
            run_t0 = time.perf_counter()
            method_name = str(item["method"])
            s_val = int(item["s"])
            seed_val = item["seed"]

            counter = BillingCounter(budget=budget)
            inner_oracle = IOIOracle(ioi_runner, mode="mean", s_max=s_val, budget=budget)
            billed_oracle = BilledOracle(inner_oracle, counter=counter)
            judge = TwoRegionJudge(
                ld_empty=ld_empty,
                delta_g=delta_g_vec,
                r_star=r_star_val,
                dce_g=dce_g,
                protect_dce=protect_dce_fn,
                delta_star=delta_star,
                counter=counter,
                max_heads=k_val,
            )

            if method_name == "scan_topk":
                res = scan_topk(billed_oracle, delta_star, k=k_val, accept=judge)
            elif method_name == "scan_greedy":
                res = scan_greedy(billed_oracle, delta_star, k=k_val, accept=judge)
            elif method_name == "group_split":
                assert seed_val is not None
                res = group_split(
                    billed_oracle, delta_star, s=s_val, seed=int(seed_val), k=k_val, accept=judge
                )
            elif method_name == "weight_score_ov":
                assert ov_ranking is not None
                res = weight_score(billed_oracle, delta_star, ov_ranking, k=k_val, accept=judge)
            elif method_name == "weight_score_qcomp":
                assert qcomp_ranking is not None
                res = weight_score(billed_oracle, delta_star, qcomp_ranking, k=k_val, accept=judge)
            else:
                raise ValueError(f"未知方法：{method_name!r}")

            elapsed = round(time.perf_counter() - run_t0, 4)
            record: dict[str, Any] = {
                "run_id": item["run_id"],
                "method": method_name,
                "s": s_val,
                "seed": None if seed_val is None else int(seed_val),
                "budget": int(budget),
                "success": bool(res.success),
                "total_billed": int(counter.total),
                "n_prompt_queries": int(counter.n_prompt_queries),
                "n_protect_queries": int(counter.n_protect_queries),
                "first_o_query": judge.first_o_query,
                "final_set": list(res.final_set),
                "final_delta": None if res.final_delta is None else float(res.final_delta),
                "stage": res.stage,
                "trace": list(res.trace),
                "judgments": list(judge.records),
                "seconds": elapsed,
            }
            if method_name == "weight_score_qcomp":
                record["readers"] = qcomp_readers
            _append_jsonl_row(handle, record)
            print(
                f"[part3] {item['run_id']}: success={res.success} "
                f"billed={counter.total} (prompt={counter.n_prompt_queries}, "
                f"protect={counter.n_protect_queries}) first_o={judge.first_o_query} "
                f"stage={res.stage} ({elapsed:.2f}s)",
                flush=True,
            )

        print(
            f"[part3] 分片 {index}/{count} 完成 {len(pending)}/{len(shard_runs)} 个运行"
            f" -> {out_path}（{time.perf_counter() - t0:.2f}s）",
            flush=True,
        )
    finally:
        handle.close()
    return out_path


def run_smoke(
    out_dir: Path,
    *,
    source_dir: Path = DEFAULT_SOURCE_DIR,
    wikitext_path: Path = DEFAULT_WIKITEXT_PATH,
    device: str = "cpu",
    force: bool = True,
    per_cell: int = FRESH_PER_CELL,
    abc_per_template: int = FRESH_ABC_PER_TEMPLATE,
    protect_n_chunks: int = SMOKE_N_CHUNKS,
    protect_chunk_len: int = PROTECT_CHUNK_LEN,
    n_random_sets: int = SMOKE_N_RANDOM_SETS,
    n_protect_sample: int = SMOKE_N_PROTECT_SAMPLE,
    budget: int = SMOKE_BUDGET,
    reference_set: Sequence[tuple[int, int]] = REFERENCE_SET,
    name_mover_set: Sequence[tuple[int, int]] = WANG_CLASSES["name_mover"],
    k: int = K,
    loaded_model: tuple[Any, Any] | None = None,
) -> Path:
    """只在主集 seed 0 与 K1 旧保护文本上小规模串跑全流程，绝不碰新数据。"""
    if out_dir.resolve() == DEFAULT_OUT_DIR.resolve():
        raise ValueError("smoke 输出目录必须与正式目录 runs/ioi_step4 分开。")

    if loaded_model is None:
        print(f"[smoke] 载入模型 {GPT2_REPO} @ {GPT2_REVISION}（device={device}）...", flush=True)
        loaded_model = load_gpt2(device=device)

    run_prepare(
        out_dir,
        device=device,
        wikitext_path=wikitext_path,
        force=force,
        smoke=True,
        seed=MAIN_SEED,
        abc_seed=MAIN_ABC_SEED,
        exclude_main_seed=None,
        per_cell=per_cell,
        abc_per_template=abc_per_template,
        protect_start_chunk=0,
        protect_n_chunks=protect_n_chunks,
        protect_chunk_len=protect_chunk_len,
        reference_set=reference_set,
        k=k,
        loaded_model=loaded_model,
    )
    run_part1(
        out_dir,
        source_dir=source_dir,
        wikitext_path=wikitext_path,
        device=device,
        force=force,
        smoke=True,
        reference_set=reference_set,
        name_mover_set=name_mover_set,
        loaded_model=loaded_model,
    )
    run_part2(
        out_dir,
        shard=(0, 1),
        wikitext_path=wikitext_path,
        device=device,
        force=force,
        n_sets=n_random_sets,
        n_protect_sample=n_protect_sample,
        seed_tag=f"{PART2_SEED_TAG}:smoke",
        loaded_model=loaded_model,
    )
    run_part3(
        out_dir,
        shard=(0, 1),
        wikitext_path=wikitext_path,
        device=device,
        force=force,
        budget=budget,
        smoke=True,
        loaded_model=loaded_model,
    )
    print(f"[smoke] 全流程冒烟完成：{out_dir}", flush=True)
    return out_dir


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--out",
        type=Path,
        default=argparse.SUPPRESS,
        help="输出目录（默认 runs/ioi_step4；smoke 默认 runs/ioi_step4_smoke）",
    )
    common.add_argument(
        "--device",
        type=str,
        default=argparse.SUPPRESS,
        help="运行设备（默认 cpu）",
    )
    common.add_argument(
        "--threads",
        type=int,
        default=argparse.SUPPRESS,
        help="Torch CPU 线程数（正整数）",
    )
    common.add_argument(
        "--source-dir",
        type=Path,
        default=argparse.SUPPRESS,
        help="既有主实验与 Q-composition 结果目录（默认 runs/ioi）",
    )
    common.add_argument(
        "--wikitext",
        type=Path,
        default=argparse.SUPPRESS,
        help="WikiText-2 文本路径（默认 data/wikitext2/test.txt）",
    )
    common.add_argument(
        "--force",
        action="store_true",
        default=argparse.SUPPRESS,
        help="忽略已有输出强制重跑",
    )

    parser = argparse.ArgumentParser(
        description=__doc__,
        parents=[common],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True, title="子命令")

    sub.add_parser("prepare", parents=[common], help="构造新提示集与新保护集，计算参考量与 r*")
    sub.add_parser("part1", parents=[common], help="第一部分：冻结候选在新数据上的复评")

    p2 = sub.add_parser("part2", parents=[common], help="第二部分：2,000 个随机同大小头集基线")
    p2.add_argument("--shard", type=_parse_shard, default=(0, 1), help="分片 i/N（默认 0/1）")

    p3 = sub.add_parser("part3", parents=[common], help="第三部分：从搜索起用 S2C 重跑找头方法")
    p3.add_argument("--shard", type=_parse_shard, default=(0, 1), help="分片 i/N（默认 0/1）")

    sub.add_parser(
        "smoke",
        parents=[common],
        help="只在主集 seed 0 与 K1 旧保护文本上小规模串跑全流程",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    command: str = args.command
    device: str = getattr(args, "device", "cpu")
    threads: int | None = getattr(args, "threads", None)
    source_dir: Path = getattr(args, "source_dir", DEFAULT_SOURCE_DIR)
    wikitext_path: Path = getattr(args, "wikitext", DEFAULT_WIKITEXT_PATH)
    force: bool = bool(getattr(args, "force", False))
    out_dir: Path = getattr(
        args,
        "out",
        DEFAULT_SMOKE_DIR if command == "smoke" else DEFAULT_OUT_DIR,
    )

    if threads is not None:
        if threads < 1:
            parser.error("--threads 必须为正整数。")
        torch.set_num_threads(threads)

    if command == "prepare":
        run_prepare(out_dir, device=device, wikitext_path=wikitext_path, force=force)
    elif command == "part1":
        run_part1(
            out_dir,
            source_dir=source_dir,
            wikitext_path=wikitext_path,
            device=device,
            force=force,
        )
    elif command == "part2":
        run_part2(
            out_dir,
            shard=args.shard,
            wikitext_path=wikitext_path,
            device=device,
            force=force,
        )
    elif command == "part3":
        run_part3(
            out_dir,
            shard=args.shard,
            wikitext_path=wikitext_path,
            device=device,
            force=force,
        )
    elif command == "smoke":
        if out_dir.resolve() == DEFAULT_OUT_DIR.resolve():
            parser.error("smoke 输出目录必须与正式目录 runs/ioi_step4 分开。")
        run_smoke(
            out_dir,
            source_dir=source_dir,
            wikitext_path=wikitext_path,
            device=device,
            force=force,
        )
    else:
        parser.error(f"未知子命令：{command}")


if __name__ == "__main__":
    main()
