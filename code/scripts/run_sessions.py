#!/usr/bin/env python3
"""批量执行 wspb 编辑者会话的命令行入口。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from wspb.harness.editors import DEFAULT_TIMEOUT_SECONDS
from wspb.harness.remote import RemoteConfig
from wspb.harness.runner import (
    DEFAULT_TOOLS_PYTHON_BIN,
    ToolsPythonError,
    check_tools_python,
    format_dry_run_lines,
    load_plan,
    run_plan,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run wspb editor sessions from a JSONL plan file.",
    )
    parser.add_argument(
        "--plan",
        required=True,
        type=Path,
        help="Path to the session plan JSONL file.",
    )
    parser.add_argument(
        "--exp",
        required=True,
        type=str,
        help="Experiment name (outputs written under runs/<exp>/).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=2,
        help="Maximum number of concurrent sessions (default: 2).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"Per-turn subprocess timeout in seconds (default: {DEFAULT_TIMEOUT_SECONDS}).",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("runs"),
        help="Base runs directory (default: runs).",
    )
    parser.add_argument(
        "--tools-python-bin",
        type=Path,
        default=DEFAULT_TOOLS_PYTHON_BIN,
        help=f"Bin directory for white_tools Python (default: {DEFAULT_TOOLS_PYTHON_BIN}).",
    )
    parser.add_argument(
        "--remote",
        action="store_true",
        help="Run scripts, queries, and evaluations on the PC via SSH (default host: remote-pc).",
    )
    parser.add_argument(
        "--remote-threads",
        type=int,
        default=4,
        help="Threads per remote worker (default: 4).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned sessions and command lines without invoking any editor.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.remote_threads < 1:
        parser.error("--remote-threads must be positive")
    remote = RemoteConfig(threads=args.remote_threads) if args.remote else None

    try:
        if args.dry_run:
            items = load_plan(args.plan)
            if remote is None:
                check_tools_python(items, args.tools_python_bin)
            else:
                check_tools_python(items, args.tools_python_bin, remote=remote, dry_run=True)
            for line in format_dry_run_lines(
                items,
                exp=args.exp,
                runs_dir=args.runs_dir,
                timeout=args.timeout,
                tools_python_bin=args.tools_python_bin,
                remote=remote,
            ):
                print(line)
            return 0

        summary = run_plan(
            args.plan,
            exp=args.exp,
            concurrency=args.concurrency,
            runs_dir=args.runs_dir,
            timeout=args.timeout,
            tools_python_bin=args.tools_python_bin,
            remote=remote,
        )
    except ToolsPythonError as exc:
        print(exc, file=sys.stderr)
        return 1

    print(
        f"exp={args.exp} total={summary.total} skipped={summary.skipped} "
        f"completed={summary.completed} succeeded={summary.succeeded} failed={summary.failed} "
        f"not_started_quota={summary.not_started_due_to_quota}"
    )

    if summary.stopped_quota:
        print(
            f"STOPPED DUE TO QUOTA/RATE LIMIT. See: {summary.quota_file}",
            file=sys.stderr,
        )
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
