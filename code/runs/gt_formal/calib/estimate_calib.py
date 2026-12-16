"""根据单分片计时和实际排程估算四分片的标定墙钟时间。"""

import json
import sys
from math import ceil
from pathlib import Path

calib_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(calib_dir.parents[2] / "scripts"))
from run_gt_formal import build_search_jobs, jobs_for_shard


def estimated_passes(job):
    method = job["method"]
    if method == "group_split" or method == "layer_prior":
        pools = 144 if method == "group_split" else 60
        # 搜完整棵分块二叉树，再给每个定位到的头预留一次验证。
        return 1 + 2 * pools - ceil(pools / job["s"]) + max(pools - 7 + 1, 0), 10
    if method == "random":
        return 1, int(job["in_protect_sample"])
    return {
        "single_head_profile": (145, 1),
        "scan_topk": (2, 1),
        "scan_greedy": (1 + sum(range(138, 145)), 10),
        "literature": (1, 1),
        "whitebox_attr": (402, 51),
    }[method]


timing = json.loads((calib_dir / "benchmark.json").read_text(encoding="utf-8"))
estimates = {}
for reduced in (False, True):
    jobs = build_search_jobs("calib", reduced_calib=reduced)
    shard_estimates = []
    for index in range(4):
        counts = [estimated_passes(job) for job in jobs_for_shard(jobs, "calib", (index, 4))]
        # 每分片预留 01 均值和保护集干净前向，参考量另在一个分片生成。
        prompt = sum(pair[0] for pair in counts) + 1 + (9 if index == 0 else 0)
        protect = sum(pair[1] for pair in counts) + 1 + (1 if index == 0 else 0)
        seconds = prompt * timing["prompt_mean_seconds"] + protect * timing["protect_mean_seconds"]
        shard_estimates.append({"prompt": prompt, "protect": protect, "seconds": seconds})
    hours = max(shard["seconds"] for shard in shard_estimates) / 3600
    estimates["reduced" if reduced else "full"] = {
        "shards": shard_estimates, "hours": hours, "hours_with_30pct_parallel_margin": 1.3 * hours,
    }
estimates["use_reduced"] = estimates["full"]["hours_with_30pct_parallel_margin"] > 10
report = json.dumps(estimates, indent=2) + "\n"
(calib_dir / "estimate.json").write_text(report, encoding="utf-8")
print(report, end="")
