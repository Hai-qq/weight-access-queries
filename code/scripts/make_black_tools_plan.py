"""生成黑盒加工具条件的正式和样品会话计划。"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EDITOR = "agy:gemini-4-neon-xhigh"


def plan_row(task_path: Path, version_idx: int) -> dict:
    return {
        "session_id": f"{task_path.stem}_v{version_idx}_black_tools_q0",
        "task_path": str(task_path.resolve(strict=True)),
        "version_idx": version_idx,
        "condition": "black_tools",
        "q": 0,
        "editor": EDITOR,
    }


def main() -> None:
    data_dir = ROOT / "data"
    plans_dir = data_dir / "plans"
    source = (plans_dir / "l25_tools.jsonl").read_text(encoding="utf-8")
    names = {Path(json.loads(line)["task_path"]).name for line in source.splitlines() if line.strip()}
    l25_paths = sorted(data_dir / "sweep" / name for name in names if name.startswith("sweep_S4_L25_"))
    if len(l25_paths) != 16:
        raise ValueError(f"l25_tools.jsonl must contain 16 S4 L2.5 tasks, found {len(l25_paths)}")
    l25_rows = [plan_row(path, 0) for path in l25_paths]

    redundant_rows = [
        plan_row(data_dir / "redundant" / f"red_{size}_R1_r{redundancy}_{number:02d}.pkl", version)
        for size in ("S2", "S3")
        for redundancy in (2, 3)
        for number in (1, 2)
        for version in (0, 1)
    ]
    sample_ids = {"red_S2_R1_r2_01_v0_black_tools_q0", "red_S3_R1_r3_01_v0_black_tools_q0"}
    sample_rows = l25_rows[:2] + [row for row in redundant_rows if row["session_id"] in sample_ids]
    for filename, rows in (
        ("black_tools.jsonl", l25_rows + redundant_rows),
        ("black_tools_sample.jsonl", sample_rows),
    ):
        path = plans_dir / filename
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        print(f"写了 {len(rows)} 个会话到 {path}")


if __name__ == "__main__":
    main()
