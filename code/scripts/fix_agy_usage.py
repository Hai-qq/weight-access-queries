"""按原始事件补正多轮 agy 会话的 token 用量，默认只预览。

usage.csv 里多轮 agy 会话的数值仍是旧口径。
"""

from __future__ import annotations

import argparse
import json
import os
import stat
from pathlib import Path
from tempfile import NamedTemporaryFile

from wspb.harness.editors import _parse_ndjson, agy_turn_usage
from wspb.harness.session import _merge_usage


def _write_result(path: Path, result: dict) -> None:
    """在同一目录写临时文件，再原子替换原结果。"""
    temp_file = NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
    )
    temp_path = Path(temp_file.name)
    try:
        with temp_file:
            json.dump(result, temp_file, ensure_ascii=False, indent=2)
            temp_file.write("\n")
        temp_path.chmod(stat.S_IMODE(path.stat().st_mode))
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def fix_agy_usage(runs_dir: Path, *, write: bool = False) -> None:
    """预览或写回已有多轮 agy 会话的用量。"""
    processed = skipped = 0
    old_output = new_output = 0
    for result_path in sorted(runs_dir.glob("*/*/result.json")):
        result = json.loads(result_path.read_text(encoding="utf-8"))
        n_turns = result.get("n_turns", 0)
        if result.get("editor") != "agy" or n_turns <= 1:
            continue

        session = result_path.parent.relative_to(runs_dir)
        if "usage_before_1123fix" in result:
            print(f"{session} 跳过，已补正")
            skipped += 1
            continue

        new_usage = None
        skip_reason = None
        for turn in range(1, n_turns + 1):
            raw_path = result_path.parent / "turns" / f"turn_{turn:02d}_raw.jsonl"
            try:
                raw = raw_path.read_text(encoding="utf-8", errors="replace")
            except FileNotFoundError:
                skip_reason = f"缺少 {raw_path.name}"
                break
            events, _ = _parse_ndjson(raw)
            turn_usage = agy_turn_usage(events)
            if turn_usage is None:
                skip_reason = f"{raw_path.name} 缺少 agent_response usage"
                break
            new_usage = _merge_usage(new_usage, turn_usage)

        if skip_reason is not None:
            print(f"{session} 跳过，{skip_reason}")
            skipped += 1
            continue

        old_usage = result.get("usage")
        print(f"{session} 旧 usage {old_usage}，新 usage {new_usage}")
        if write:
            result["usage_before_1123fix"] = old_usage
            result["usage"] = new_usage
            _write_result(result_path, result)

        processed += 1
        old_output += (old_usage or {}).get("output_tokens") or 0
        new_output += (new_usage or {}).get("output_tokens") or 0

    print(f"汇总：处理 {processed}，跳过 {skipped}，旧 output 合计 {old_output}，新 output 合计 {new_output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="将补正结果写回 result.json")
    args = parser.parse_args()
    fix_agy_usage(Path(__file__).resolve().parents[1] / "runs", write=args.write)


if __name__ == "__main__":
    main()
