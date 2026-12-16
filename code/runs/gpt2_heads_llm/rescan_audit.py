"""补充说明三第五节：用修后的工具审计重扫 GPT-2 两臂会话的 tool_calls，报告有效性变化。只读，不改任何会话文件。

用法（在 code/ 下）：
  PYTHONPATH=src .venv/bin/python -B <本文件> --patched <修后 session.py> --runs runs/gpt2_heads_llm [--runs 另一个目录] --out <tsv>

每个会话同时用冻结版（项目 src 里的 session.py）重算一遍，和 result.json 里存的 tool_audit 对照，
确认重扫环境能复现原审计；再用修后版算，列出新增、消失的标记。
编辑者的会话 UUID 不在 result.json 里，按 harness 的做法从 turns/turn_*_raw.jsonl 依次解析，取最后一个非空值。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import wspb.harness.session as frozen
from wspb.harness.editors import AgyEditor, ClaudeEditor


def load_patched(path: Path):
    spec = importlib.util.spec_from_file_location("patched_session", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_editor(result: dict, session_dir: Path):
    name, model = result["editor"], result["model"]
    if name == "claude":
        editor = ClaudeEditor(model, allow_tools=True)
    elif name == "agy":
        editor = AgyEditor(model)
    else:
        raise ValueError(f"{session_dir.name}: 不认识的编辑者 {name}")
    for raw in sorted((session_dir / "turns").glob("turn_*_raw.jsonl")):
        conv_id = editor._parse_stream(raw.read_text(encoding="utf-8", errors="replace"))[3]
        if conv_id:
            editor.conversation_id = conv_id
    return editor


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--patched", type=Path, required=True)
    parser.add_argument("--runs", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    patched = load_patched(args.patched)

    rows, mismatched = [], []
    for runs in args.runs:
        for result_path in sorted(runs.glob("*/result.json")):
            session_dir = result_path.parent
            result = json.loads(result_path.read_text(encoding="utf-8"))
            calls = result.get("tool_calls") or []
            stored = (result.get("tool_audit") or {}).get("flags") or []
            if not result.get("workdir"):
                # 远程 init 就失败的会话没有工作目录，也没有工具调用，无可重扫。
                print(f"跳过（无 workdir，工具调用 {len(calls)} 个）：{session_dir.name}")
                continue
            editor = build_editor(result, session_dir)
            work_dir = Path(result["workdir"])
            old = frozen._audit_tool_calls(calls, work_dir, frozen._own_output_pattern(editor))["flags"]
            new = patched._audit_tool_calls(calls, work_dir, patched._own_output_pattern(editor))["flags"]
            if old != stored:
                mismatched.append(session_dir.name)
            added = [flag for flag in new if flag not in stored]
            removed = [flag for flag in stored if flag not in new]
            rows.append({
                "session": f"{runs.name}/{session_dir.name}",
                "editor": result["editor"],
                "condition": result.get("condition"),
                "conv_id": editor.conversation_id or "",
                "n_tool_calls": len(calls),
                "stored_flags": len(stored),
                "frozen_recomputed_flags": len(old),
                "patched_flags": len(new),
                "valid_frozen": not stored,
                "valid_patched": not new,
                "added": " | ".join(added),
                "removed": " | ".join(removed),
            })

    columns = list(rows[0]) if rows else []
    lines = ["\t".join(columns)] + ["\t".join(str(row[c]) for c in columns) for row in rows]
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    changed = [row["session"] for row in rows if row["valid_frozen"] != row["valid_patched"]]
    print(f"会话 {len(rows)} 个；冻结版重算和存档不一致 {len(mismatched)} 个 {mismatched}")
    print(f"修后新增标记的会话 {sum(bool(r['added']) for r in rows)} 个；有效性变化 {len(changed)} 个 {changed}")
    print(f"没解析出会话 UUID 的 {[r['session'] for r in rows if not r['conv_id']]}")
    return 1 if mismatched else 0


if __name__ == "__main__":
    sys.exit(main())
