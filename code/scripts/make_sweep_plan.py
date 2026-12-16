"""生成难度扫描的会话计划：data/sweep/ 里的每个任务取 2 个版本，只跑看权重、q=0。

用法：uv run python scripts/make_sweep_plan.py --editor agy:gemini-4-neon-xhigh --out data/plans/sweep_neon.jsonl [--only S1,S2]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--editor", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="", help="只取这些规模档，逗号分隔，如 S1,S2")
    ap.add_argument("--versions", default="0,1")
    args = ap.parse_args()

    only = {x for x in args.only.split(",") if x}
    versions = [int(v) for v in args.versions.split(",")]
    rows = []
    for path in sorted((ROOT / "data" / "sweep").glob("sweep_*.pkl")):
        task_id = path.stem
        size = task_id.split("_")[1]
        if only and size not in only:
            continue
        for v in versions:
            rows.append(
                {
                    "session_id": f"{task_id}_v{v}_white_q0",
                    "task_path": str(path),
                    "version_idx": v,
                    "condition": "white",
                    "q": 0,
                    "editor": args.editor,
                }
            )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(f"写了 {len(rows)} 个会话到 {out}")


if __name__ == "__main__":
    main()
