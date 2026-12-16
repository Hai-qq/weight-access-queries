"""诊断（探索用，只在版本 0、1）：scanfit 扫描后各生成器给出的候选，逐个真查，看成功候选的排名和出处。

不是计分代码，不进预注册。输出 runs/round_distill_diag/pool_v01.jsonl。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from run_blackbox import derive_seed  # noqa: E402
from run_feedback_curves import TASK_DIR, TASK_IDS  # noqa: E402
from wspb import round_distill as rd  # noqa: E402
from wspb.blackbox import QueryOracle, TaskSpec, _raw_matches_spec  # noqa: E402
from wspb.patches import Patch  # noqa: E402
from wspb.tasks import load_task  # noqa: E402


def sources(diff, target, k, rng, cfg):
    gram, proj = diff @ diff.T, diff @ target
    out = {}
    w = np.linalg.lstsq(diff.T, target, rcond=None)[0]
    order = np.argsort(-w, kind="stable")
    ow = w[order]
    for name, sel in (("b1_w>0.3", order[ow > 0.3]), ("b1_w>0.4", order[ow > 0.4]), ("b1_w>0.5", order[ow > 0.5]),
                      ("b1_|w-1|<0.3", order[np.abs(ow - 1) < 0.3]), ("b1_topk", order)):
        if len(sel[:k]):
            out.setdefault(tuple(sorted(sel[:k].tolist())), []).append(name)
    for i, p in enumerate(rd._greedy_prefixes(gram, proj, k), 1):
        out.setdefault(p, []).append(f"b2_prefix{i}")
    for s in sorted(list(out)):
        out.setdefault(rd._local_search(gram, proj, k, s), []).append("b3_from_" + "+".join(out[s][:1]))
    c, _ = rd._milp_candidate(diff, target, k, rng, n_sub=cfg.n_sub, time_limit=cfg.milp_time_limit)
    if c is not None:
        out.setdefault(c, []).append("b4")
    return out


def main():
    cfg = rd.DEFAULT_CONFIG
    dest = ROOT / "runs" / "round_distill_diag" / "pool_v01.jsonl"
    with dest.open("w", encoding="utf-8") as f:
        for tid in TASK_IDS:
            task = load_task(TASK_DIR / f"{tid}.pkl")
            for v in (0, 1):
                spec = TaskSpec.from_task(task, v)
                oracle = QueryOracle(task, v, "round")
                rng = np.random.default_rng(derive_seed(0, tid, v, "round_distill_scanfit"))
                k = min(spec.k, spec.n_hidden)
                base = np.asarray(oracle.query(Patch(zero_units=())))
                diff = np.array([base - np.asarray(oracle.query(Patch(zero_units=(u,)))) for u in range(spec.n_hidden)], float)
                expected = np.where(spec.target_mask, spec.target_fn, spec.orig_fn)
                target = base - expected
                src = sources(diff, target, k, rng, cfg)
                ranked = rd._rank_candidates(src, diff, base, expected)
                rows = []
                for rank, units in enumerate(ranked, 1):
                    obs = np.asarray(oracle.query(Patch(zero_units=units)))
                    err = diff[list(units)].sum(axis=0) - target
                    pred = np.rint(base - diff[list(units)].sum(axis=0))
                    rows.append({"rank": rank, "size": len(units), "sse": float(err @ err),
                                 "mismatch": int(np.count_nonzero(pred != expected)),
                                 "tgt_mis": int(np.count_nonzero((pred != expected) & spec.target_mask)),
                                 "prot_mis": int(np.count_nonzero((pred != expected) & ~spec.target_mask)),
                                 "success": bool(_raw_matches_spec(obs, spec)), "src": src[units]})
                ok = [r for r in rows if r["success"]]
                rec = {"task_id": tid, "version_idx": v, "H": spec.n_hidden, "k": k,
                       "target_acc": spec.target_acc, "protect_acc": spec.protect_acc,
                       "n_target": int(spec.target_mask.sum()), "n_inputs": int(len(expected)),
                       "pool": len(rows), "n_success": len(ok),
                       "success_ranks": [r["rank"] for r in ok], "rows": rows}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                print(tid, v, "H", spec.n_hidden, "k", k, "pool", len(rows), "success ranks", rec["success_ranks"],
                      [r["src"] for r in ok][:3], flush=True)


if __name__ == "__main__":
    main()
