"""生成 96 个会话的试点计划（JSONL，给 scripts/run_sessions.py 用）。

设计：可读性阶梯前三档（L0 构造、L1 缩放、L2 分块训练）× 同样 4 种行为（规范 2、6、10、11：
n=5/6/7/7，两项/两项/两项/三项）× 每个任务 2 个版本 × 4 个条件（white/black × q=0/2）。
同一行为在三档之间配对，便于看「权重越难读，白盒优势掉多少」。

用法：uv run python scripts/make_pilot_plan.py --editor agy:gemini-4-neon-xhigh --out data/plans/pilot96_neon.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ["rules_constructed", "rules_scaled", "rules_modular"]
SPECS = [2, 6, 10, 11]
VERSIONS = [0, 1]
CONDITIONS = [("white", 0), ("black", 0), ("white", 2), ("black", 2)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--editor", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = []
    for fam in FAMILIES:
        for spec in SPECS:
            task_id = f"{fam}_{spec:02d}"
            task_path = ROOT / "data" / "pilot" / f"{task_id}.pkl"
            if not task_path.exists():
                raise SystemExit(f"缺任务文件：{task_path}")
            for v in VERSIONS:
                for cond, q in CONDITIONS:
                    rows.append(
                        {
                            "session_id": f"{task_id}_v{v}_{cond}_q{q}",
                            "task_path": str(task_path),
                            "version_idx": v,
                            "condition": cond,
                            "q": q,
                            "editor": args.editor,
                        }
                    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(f"写了 {len(rows)} 个会话到 {out}")


if __name__ == "__main__":
    main()
