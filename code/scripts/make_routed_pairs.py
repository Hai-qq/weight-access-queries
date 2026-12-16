"""生成 S4 L2.5 删项系数 ±1、±3 配对，增量写入 data/sweep。

用法：python scripts/make_routed_pairs.py [--n-specs 14] [--from-index 5] [--pair-count 6]
11-23 第一批用默认值（规格 05–14 里收满 6 对）；11-26 第二批用 --n-specs 30 --from-index 12 --pair-count 6。
"""

from __future__ import annotations

import argparse
import ast
import json
import signal
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from make_routed_tasks import summarize_routed_task
from wspb.families.patterns import PatternTaskSpec
from wspb.families.sweep import generate_sweep_specs
from wspb.families.sweep_routed import (
    WIDTH_FACTORS,
    make_routed_task_with_meta,
    routed_task_id,
    with_removed_coef_magnitude,
)
from wspb.tasks import EditTask

SCALE = "S4"
MAGNITUDES = (1, 3)
PAIR_COUNT = 6
TASK_TIMEOUT = 1200.0


def pair_task_id_and_seed(index: int, magnitude: int) -> tuple[str, int]:
    """按规格序号和变体的系数绝对值计算任务名与训练起始种子。"""
    return (
        f"{routed_task_id(SCALE, index)}c{magnitude}",
        9_700_000 + index * 10_000 + magnitude * 1_000,
    )


def _spec_terms(spec: PatternTaskSpec) -> list[list[str | int]]:
    return [[term.kind, term.coeff] for term in spec.terms]


def _abort_training(signum: int, frame: object) -> None:
    raise TimeoutError(f"Task reached the {TASK_TIMEOUT:.0f}s wall-clock limit.")


def _train_variant(
    spec: PatternTaskSpec, magnitude: int, width_factor: float
) -> tuple[EditTask, dict]:
    task_id, seed = pair_task_id_and_seed(spec.index, magnitude)
    print(f"[START] {task_id} wf={width_factor} seed={seed}", flush=True)
    started = time.perf_counter()
    # 训练函数在种子之间检查超时，定时器也覆盖正在训练的种子。
    old_handler = signal.signal(signal.SIGALRM, _abort_training)
    try:
        signal.setitimer(signal.ITIMER_REAL, TASK_TIMEOUT)
        task, meta = make_routed_task_with_meta(
            SCALE,
            spec,
            m=4,
            seed=seed,
            width_factors=(width_factor,),
            task_id=task_id,
            timeout_seconds=TASK_TIMEOUT,
            verbose=True,
        )
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)
    terms = _spec_terms(spec)
    entry = summarize_routed_task(
        task,
        scale=SCALE,
        spec_terms=terms,
        removed_term=terms[spec.remove_idx],
        meta=meta,
        gen_seconds=time.perf_counter() - started,
    )
    print(
        f"[OK] {task_id} H={entry['H']} K={entry['K_width']} k={entry['k']} "
        f"wf={width_factor} attempts={entry['train_attempts']} revivals={entry['revivals']} "
        f"({entry['gen_seconds']:.2f}s)",
        flush=True,
    )
    return task, entry


def _record_failure(failures: Counter[str], exc: RuntimeError | TimeoutError) -> None:
    # 现有生成器把种子失败计数放在异常消息的末尾。
    _, sep, counts = str(exc).rpartition("fail_counts=")
    if sep:
        failures.update(ast.literal_eval(counts[: counts.index("}") + 1]))
    if isinstance(exc, TimeoutError):
        failures["timeout"] += 1
    elif not sep:
        failures[type(exc).__name__] += 1


def _save_pair(summary_path: Path, variants: list[tuple[EditTask, dict]]) -> None:
    """暂存两份模型和新 summary，写入失败时撤回本次发布的模型。"""
    out_dir = summary_path.parent
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    entries = summary["tasks"]
    with TemporaryDirectory(dir=out_dir) as stage_dir:
        stage = Path(stage_dir)
        staged_files = []
        for task, entry in variants:
            if task.task_id in entries:
                raise FileExistsError(f"{task.task_id} already exists in {summary_path}")
            entries[task.task_id] = entry
            staged = stage / f"{task.task_id}.pkl"
            task.save(staged)
            staged_files.append(staged)
        summary["n_tasks"] = len(entries)
        staged_summary = stage / summary_path.name
        staged_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        published = []
        try:
            for staged in staged_files:
                dest = out_dir / staged.name
                dest.hardlink_to(staged)
                published.append(dest)
            staged_summary.replace(summary_path)
        except OSError:
            for dest in published:
                dest.unlink()
            raise


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="生成 S4 L2.5 系数配对")
    ap.add_argument("--n-specs", type=int, default=14, help="generate_sweep_specs 的规格总数（前缀不随它变）")
    ap.add_argument("--from-index", type=int, default=5, help="只从规格编号 >= 此值的规格里收配对")
    ap.add_argument("--pair-count", type=int, default=PAIR_COUNT, help="在这些规格里收满几对就停")
    args = ap.parse_args(argv)
    if args.from_index < 5:
        raise SystemExit("--from-index 不能小于 5（规格 01–04 是原 L2.5 任务）")
    pair_count = args.pair_count
    torch.set_num_threads(1)
    out_dir = Path(__file__).resolve().parents[1] / "data" / "sweep"
    summary_path = out_dir / "summary.json"
    existing = json.loads(summary_path.read_text(encoding="utf-8"))["tasks"]
    specs = generate_sweep_specs(SCALE, n_tasks=args.n_specs)
    for spec in specs[:4]:
        task_id = routed_task_id(SCALE, spec.index)
        entry = existing.get(task_id, {})
        terms = _spec_terms(spec)
        if entry.get("terms") != terms or entry.get("removed_term") != terms[spec.remove_idx]:
            raise SystemExit(f"[STOP] {task_id} terms 或 removed_term 与现有 summary 不一致")
    print("[CHECK] S4 规格 01–04 与现有 L2.5 summary 一致", flush=True)

    accepted = 0
    started = time.perf_counter()
    for spec in specs[4:]:
        if spec.index < args.from_index:
            continue
        pair_id = routed_task_id(SCALE, spec.index).removeprefix("sweep_")
        task_ids = [pair_task_id_and_seed(spec.index, magnitude)[0] for magnitude in MAGNITUDES]
        in_summary = [task_id in existing for task_id in task_ids]
        on_disk = [(out_dir / f"{task_id}.pkl").is_file() for task_id in task_ids]
        if all(in_summary) and all(on_disk):
            print(f"[EXISTING] {pair_id}", flush=True)
            accepted += 1
        elif any(in_summary) or any(on_disk):
            raise SystemExit(f"[STOP] {pair_id} 的 summary 与 pkl 配对不完整")
        else:
            orig_coef = spec.terms[spec.remove_idx].coeff
            print(f"[PAIR] {pair_id} 原系数={orig_coef}", flush=True)
            failures: Counter[str] = Counter()
            for width_factor in WIDTH_FACTORS:
                variants = []
                for magnitude in MAGNITUDES:
                    variant_spec = with_removed_coef_magnitude(spec, magnitude)
                    try:
                        task, entry = _train_variant(variant_spec, magnitude, width_factor)
                    except (RuntimeError, TimeoutError) as exc:
                        _record_failure(failures, exc)
                        print(f"[FAILED] {pair_id} c{magnitude} wf={width_factor}: {exc}", flush=True)
                        continue
                    entry.update(coef_variant=magnitude, pair_id=pair_id, orig_removed_coef=orig_coef)
                    variants.append((task, entry))
                if len(variants) == len(MAGNITUDES):
                    _save_pair(summary_path, variants)
                    accepted += 1
                    print(f"[ACCEPTED] {pair_id} wf={width_factor} ({accepted}/{pair_count})", flush=True)
                    break
            else:
                print(f"[ABANDONED] {pair_id} fail_counts={dict(failures)}", flush=True)
        if accepted == pair_count:
            break

    print(f"[DONE] {accepted}/{pair_count} 对，用时 {time.perf_counter() - started:.2f}s", flush=True)
    if accepted < pair_count:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
