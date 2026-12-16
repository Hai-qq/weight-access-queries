"""按规格 × 种子各训 1 个 RT 版本，算陷阱指标，供挑「陷阱版本」用（DESIGN 5.10 节末）。

每个候选是一个只有 1 个版本的 RT 任务（m=1），种子由 (task_id, 宽度, 序号) 经 SHA-256 派生，可复现。
结果写进 --out 目录：候选任务 `<task_id>_w<宽度>_s<序号>.pkl`，每个候选一行 `candidates.jsonl`
（收下与否、用时、激活版 AUC、陷阱计数、被删窗口里冒充者比最弱真副本高出的最大差距 `max_impostor_margin`）。
已有记录的候选跳过，可续跑。不写 data/。

用法：python scripts/make_trap_candidates.py --scale S2 --r 1 2 --specs 1 2 3 4 --seeds 20 --widths 1.0 --out DIR --jobs 16
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def _init_worker() -> None:
    import torch

    torch.set_num_threads(1)


def impostor_margins(task, task_id: str, v: int) -> list[dict]:
    """被删项每个窗口：最弱真副本得分、组外最高得分单元及其是否诱饵、两者之差。"""
    import numpy as np

    from analyze_redundant_traps import abs_corr, indicator, window_labels

    bits = np.rint(task.inputs).astype(np.int64)
    net = task.versions[v]
    activation = np.maximum(task.inputs @ net.weights[0].T + net.biases[0], 0)
    solution = set(task.solutions[v])
    out = []
    for (kind, pos), group in zip(window_labels(task_id), task.window_groups[v]):
        if pos is None or not set(group) <= solution:
            continue
        scores = abs_corr(activation, indicator(kind, pos, bits))
        others = [u for u in range(len(scores)) if u not in group]
        best = max(others, key=lambda u: scores[u])
        weakest = min(scores[u] for u in group)
        out.append({"window": f"{kind}@{pos}", "weakest_true": round(float(weakest), 4),
                    "impostor": int(best), "impostor_score": round(float(scores[best]), 4),
                    "margin": round(float(scores[best] - weakest), 4)})
    return out


def run_job(job: tuple) -> dict:
    scale, r, spec_idx, i, width, out = job
    from analyze_redundant_traps import version_traps
    from wspb.families.redundant_trained import RTTrainingError, make_redundant_trained_task_with_meta
    from wspb.families.sweep import generate_sweep_specs

    spec = next(s for s in generate_sweep_specs(scale) if s.index == spec_idx)
    task_id = f"red_{scale}_RT_r{r}_{spec_idx:02d}"
    seed = int.from_bytes(hashlib.sha256(f"trapcand|{task_id}|w{width}|{i}".encode()).digest()[:8], "little")
    record = {"task_id": task_id, "i": i, "width": width, "seed": seed}
    started = time.perf_counter()
    try:
        task, entry = make_redundant_trained_task_with_meta(
            scale, r, spec, m=1, seed=seed, width_factors=(width,), max_tries_per_version=2,
        )
    except RTTrainingError as error:
        return {**record, "ok": False, "sec": round(time.perf_counter() - started), "err": str(error)[:300]}
    path = Path(out) / f"{task_id}_w{width}_s{i}.pkl"
    task.save(path)
    margins = impostor_margins(task, task_id, 0)
    return {**record, "ok": True, "sec": round(time.perf_counter() - started), "file": path.name,
            "auc": entry["legibility_auc_act"][0], **{k: int(c) for k, c in version_traps(task, task_id, 0).items()},
            "max_impostor_margin": max(m["margin"] for m in margins), "windows_detail": margins}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default="S2", choices=["S2", "S3", "S4"])
    ap.add_argument("--r", type=int, nargs="+", default=[2])
    ap.add_argument("--specs", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--seeds", type=int, default=6, help="每个（r，规格，宽度）训多少个候选")
    ap.add_argument("--seed-offset", type=int, default=0, help="候选序号从这里开始，续加一批时用")
    ap.add_argument("--widths", type=float, nargs="+", default=[2.0])
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = out / "candidates.jsonl"
    done = set()
    if log.is_file():
        for line in log.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            done.add((d["task_id"], d["width"], d["i"]))
    jobs = [
        (args.scale, r, s, i, w, str(out))
        for r in args.r for s in args.specs for w in args.widths
        for i in range(args.seed_offset, args.seed_offset + args.seeds)
        if (f"red_{args.scale}_RT_r{r}_{s:02d}", w, i) not in done
    ]
    # r 大的先跑，减少最后只剩慢任务的时间
    jobs.sort(key=lambda j: -j[1])
    print(f"{len(jobs)} jobs ({len(done)} already done)", flush=True)
    if not jobs:
        return
    with mp.get_context("spawn").Pool(min(args.jobs, len(jobs)), initializer=_init_worker) as pool, \
            log.open("a", encoding="utf-8") as f:
        for res in pool.imap_unordered(run_job, jobs):
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
            f.flush()
            brief = {k: v for k, v in res.items() if k != "windows_detail"}
            print(json.dumps(brief, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
