"""按原始事件补正被墙钟结束的 Claude 会话的 token 用量，默认只预览。

11-27 之前，这类会话没有结果事件，usage 只记了最后一段 assistant 消息（几个 token）；
现在 `ClaudeEditor._parse_stream` 改用命令行每次请求的思考 token 估计值之和。旧值留在 `usage_before_1127fix`。
usage.csv 里的数值仍是旧口径。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fix_agy_usage import _write_result
from wspb.harness.editors import ClaudeEditor
from wspb.harness.session import _merge_usage


def fix_claude_timeout_usage(runs_dir: Path, *, write: bool = False) -> None:
    """预览或写回已有 Claude 超时会话的用量。"""
    processed = skipped = 0
    for result_path in sorted(runs_dir.glob("*/*/result.json")):
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result.get("editor") != "claude" or not str(result.get("error") or "").startswith("timeout"):
            continue
        session = result_path.parent.relative_to(runs_dir)
        if "usage_before_1127fix" in result:
            print(f"{session} 跳过，已补正")
            skipped += 1
            continue

        new_usage = None
        missing = None
        for turn in range(1, result.get("n_turns", 0) + 1):
            raw_path = result_path.parent / "turns" / f"turn_{turn:02d}_raw.jsonl"
            if not raw_path.is_file():
                missing = raw_path.name
                break
            _, turn_usage, _, _, _ = ClaudeEditor("replay")._parse_stream(
                raw_path.read_text(encoding="utf-8", errors="replace")
            )
            if turn_usage is None:
                missing = f"{raw_path.name} 里的用量"
                break
            new_usage = _merge_usage(new_usage, turn_usage)
        if missing is not None:
            print(f"{session} 跳过，缺少 {missing}")
            skipped += 1
            continue

        old_usage = result.get("usage")
        if new_usage == old_usage:
            continue
        old_output = (old_usage or {}).get("output_tokens") or 0
        if ((new_usage or {}).get("output_tokens") or 0) < old_output:
            # 只补漏记的，不把已有的数改小
            print(f"{session} 跳过，重算的 output_tokens 比原值小（{new_usage}，原 {old_usage}）")
            skipped += 1
            continue
        print(f"{session} 旧 usage {old_usage}，新 usage {new_usage}")
        if write:
            result["usage_before_1127fix"] = old_usage
            result["usage"] = new_usage
            _write_result(result_path, result)
        processed += 1
    action = "已写回" if write else "预览"
    print(f"{action} {processed} 个会话，跳过 {skipped} 个")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=Path, default=Path(__file__).resolve().parents[1] / "runs")
    ap.add_argument("--write", action="store_true", help="写回 result.json（默认只预览）")
    args = ap.parse_args()
    fix_claude_timeout_usage(args.runs_dir, write=args.write)


if __name__ == "__main__":
    main()
