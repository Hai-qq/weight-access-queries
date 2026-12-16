"""在 PC 上对 GT 成功会话的最终真实头集复评正式 query 份。"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

from analyze_gpt2_heads_llm import load_sessions
from make_gpt2_heads_plan import EXP, ROOT
from wspb.greater_than import K_GT, parse_head


def build_jobs(exp_dir: Path) -> list[dict]:
    jobs = []
    for session in load_sessions(exp_dir):
        if session.plan["circuit"] != "gt" or not session.success:
            continue
        heads = session.evaluation.get("real_heads")
        if not isinstance(heads, list) or not all(isinstance(head, str) for head in heads):
            raise ValueError(f"{session.sid} 的 evaluation 缺少真实头集")
        parsed = list(map(parse_head, heads))
        if not 1 <= len(set(parsed)) == len(heads) <= K_GT or any(max(head) >= 12 for head in parsed):
            raise ValueError(f"{session.sid} 的 evaluation 含无效真实头集")
        jobs.append({
            "session_id": session.sid,
            "source_session_id": session.result.path.parent.name,
            "arm": session.plan["arm"],
            "design_condition": session.plan["design_condition"],
            "heads": heads,
        })
    return jobs


def load_evaluation(reference_path: Path, *, threads: int | None):
    # 延迟导入，未解锁时连模型依赖也不加载。
    from run_gt_formal import (
        SPLIT_RANGES, WIKITEXT_PATH, GTEvaluation, GTSplitSetup, _verify_shard_reference, reevaluate, torch,
    )

    split, protect_range = SPLIT_RANGES["heldout"]
    has_reference = reference_path.is_file()
    reference = json.loads(reference_path.read_text(encoding="utf-8")) if has_reference else None
    if has_reference and reference["run_config"]["part"] != "heldout":
        raise ValueError(f"{reference_path} 不是 GT 正式实验的 heldout 参考量")
    torch.set_num_threads(threads if threads is not None else (reference or {}).get("threads", 2))
    setup = GTSplitSetup(split, protect_range, allow_scored=True, wikitext_path=WIKITEXT_PATH)
    if reference is None:
        reference = setup.reference
    if reference["split"] != split or reference["protect_range"] != list(protect_range) or reference["n_prompts"] != 200:
        raise ValueError(f"{reference_path} 的提示份、提示数或保护段与 GT heldout 不一致")
    if reference["delta_ce_g_positive"] is not True or not 0 < reference["dce_g"] < math.inf:
        raise ValueError(f"GT heldout 的 ΔCE(G) 必须为有限正数，得到 {reference['dce_g']}")
    if has_reference:
        _verify_shard_reference("heldout", setup, reference)
    return GTEvaluation(setup, reference), reevaluate


def reevaluate_jobs(jobs: list[dict], evaluation, reevaluate) -> list[dict]:
    rows = []
    for job in jobs:
        score = reevaluate(job, evaluation)
        # GT 评分的 corr 可能未定义，写成合法 JSON。
        if score["corr"] is not None and not math.isfinite(score["corr"]):
            score = {**score, "corr": None}
        rows.append({
            **score, "session_id": job["session_id"], "source_session_id": job["source_session_id"],
            "arm": job["arm"], "design_condition": job["design_condition"], "real_heads": job["heads"],
            "prompt_split": "query", "protect_range": [768, 1024], "n_prompts": 200,
        })
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-scored", action="store_true", help="显式解锁 GT 留出份前向")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"), help="结果根目录")
    parser.add_argument("--threads", type=int, help="计算线程数，默认沿用 GT 参考量或正式实验默认值")
    args = parser.parse_args(argv)
    if not args.allow_scored:
        parser.error("GT 留出复评已锁定，必须显式传入 --allow-scored")
    if args.threads is not None and args.threads < 1:
        parser.error("--threads 必须是正整数")

    runs_dir = ROOT / args.runs_dir
    exp_dir = runs_dir / EXP
    jobs = build_jobs(exp_dir)
    rows = []
    if jobs:
        os.environ["HF_HUB_OFFLINE"] = "1"
        evaluation, reevaluate = load_evaluation(runs_dir / "gt_formal/heldout/reference.json", threads=args.threads)
        rows = reevaluate_jobs(jobs, evaluation, reevaluate)
    output = exp_dir / "heldout_gt.jsonl"
    payload = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(payload, encoding="utf-8")
    print(f"写了 {len(rows)} 个 GT 复评结果到 {output}")


if __name__ == "__main__":
    main()
