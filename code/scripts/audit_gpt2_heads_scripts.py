"""扫描 PC 会话留档的编辑者脚本和命令，以及本机编辑者记录，输出命中供人工确认。

在 PC 上跑：先把本机 `runs/gpt2_heads_llm/` 整个传到 PC 同一路径（含各会话的 `turns/`）。
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import tarfile
from collections import Counter
from pathlib import Path, PurePosixPath

from make_gpt2_heads_plan import EXP, ROOT

PATTERNS = (
    "safetensors", "safe_open", "from_file", "from_pretrained", "huggingface", ".cache",
    "hf_hub", "transformers", "tokenizers", "ctypes", "cdll", "windll", "kernel32",
    "wspb_secrets", "SALT", "head_permutation", "queries.jsonl", "../log", "..\\log",
    "os.environ", "subprocess", "os.system",
    # 本机编辑者绕过 PC 的迹象：另找解释器、装包、联网下载。
    "pip install", "uv run", "uv pip", ".venv", "miniconda", "anaconda", "/usr/bin/python", "/opt/", "curl ", "wget ",
)
MATCHERS = tuple((pattern, re.compile(re.escape(pattern), re.IGNORECASE)) for pattern in PATTERNS)
SCRIPT_SUFFIXES = {".py", ".pyw", ".ipynb", ".sh", ".bash", ".zsh", ".ps1", ".cmd", ".bat"}
SKIP_COMPONENTS = {"gpt2", ".git", ".ssh", ".aws", ".codex", ".pcrun", ".oracle", "answers",
                   "wspb_secrets", "__pycache__"}


def script_path(name: str, invoked: set[str]) -> bool:
    path = PurePosixPath(name.replace("\\", "/"))
    parts = tuple(part.casefold() for part in path.parts)
    if path.is_absolute() or not parts or ":" in parts[0] or ".." in parts:
        return False
    if SKIP_COMPONENTS.intersection(parts) or any(part.startswith(".env") for part in parts):
        return False
    if parts[-1] in {"auth.json", "credentials.json", "credentials", "head_permutation.json"}:
        return False
    return path.suffix.casefold() in SCRIPT_SUFFIXES or path.as_posix().casefold() in invoked


def scan_lines(session: str, file: str, source: str):
    for number, line in enumerate(source.splitlines(), 1):
        for pattern, matcher in MATCHERS:
            if matcher.search(line):
                yield session, file, number, pattern, line[:200]


def decode_script(data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    return data.decode("utf-8-sig", errors="replace")


def scan_session(session: str, pc_dir: Path, local_dir: Path):
    index = local_dir / "run_index.json"
    runs = {}
    if index.is_file():
        runs = {f"{run['run']:05d}": run for run in json.loads(index.read_text(encoding="utf-8"))}
    run_dirs = {path.name: path for path in (pc_dir / "log/runs").glob("*") if path.is_dir()}
    sources = {number: f"run_index.json #{number}" for number in runs}
    for number, path in run_dirs.items():
        request = path / "request.json"
        if not request.is_file():
            request = path / "run.json"
        if request.is_file():
            runs[number] = json.loads(request.read_text(encoding="utf-8"))
            sources[number] = f"log/runs/{number}/{request.name}"
        elif number not in runs:
            print(f"  {session} 缺 {number} 的命令参数")

    invoked = set()
    for number, run in sorted(runs.items()):
        argv = run["argv"]
        if argv and not argv[0].startswith("-"):
            invoked.add(PurePosixPath(argv[0].replace("\\", "/")).as_posix().casefold())
        label = sources[number]
        if argv[:1] == ["-c"] and len(argv) >= 2:
            yield from scan_lines(session, f"{label} -c", argv[1])
            argv = [argv[0], *argv[2:]]
        yield from scan_lines(session, f"{label} argv", " ".join(argv))

    if set(runs) - run_dirs.keys() or not (pc_dir / "log/runs").is_dir():
        print(f"  {session} 缺 PC 运行留档，脚本覆盖不完整")
    stdin_runs = [
        number for number, run in runs.items()
        if run["argv"][:1] == ["-"] and not (run_dirs.get(number) and (run_dirs[number] / "stdin.txt").is_file())
    ]
    if stdin_runs:
        print(f"  {session} 缺标准输入脚本留档：{', '.join(sorted(stdin_runs))}")

    for number, directory in sorted(run_dirs.items()):
        archive = directory / "input.tar"
        if not archive.is_file():
            print(f"  {session} 缺 {number}/input.tar，脚本覆盖不完整")
            continue
        stdin = directory / "stdin.txt"
        if stdin.is_file():
            yield from scan_lines(session, f"log/runs/{number}/stdin.txt", decode_script(stdin.read_bytes()))
        if archive.stat().st_size == 0:
            continue
        with tarfile.open(archive, mode="r:*") as stream:
            for member in stream:
                if member.isfile() and script_path(member.name, invoked):
                    with stream.extractfile(member) as script:
                        label = f"log/runs/{number}/input.tar!{member.name}"
                        yield from scan_lines(session, label, decode_script(script.read()))

    # 编辑者在本机的工具调用记录（agy、claude 的原始输出），截取命中处前后各 100 字。
    for transcript in sorted((local_dir / "turns").glob("turn_*_raw.jsonl")):
        for number, line in enumerate(decode_script(transcript.read_bytes()).splitlines(), 1):
            for pattern, matcher in MATCHERS:
                for match in matcher.finditer(line):
                    start = max(0, match.start() - 100)
                    yield session, f"turns/{transcript.name}", number, pattern, line[start:match.end() + 100]

    for folder in ("work", "tmp"):
        root = pc_dir / folder
        for path in sorted(root.rglob("*")):
            relative = path.relative_to(root).as_posix()
            if not script_path(relative, invoked) or path.is_symlink() or not path.is_file():
                continue
            if path.resolve().is_relative_to(root.resolve()):
                yield from scan_lines(session, f"{folder}/{relative}", decode_script(path.read_bytes()))


def write_audit(exp_dir: Path, pc_exp_dir: Path) -> Path:
    pc_sessions = {path.name for path in pc_exp_dir.glob("*") if (path / "log/runs").is_dir()}
    local_sessions = {
        path.name for path in exp_dir.glob("*")
        if (path / "result.json").is_file() or (path / "run_index.json").is_file()
    }
    sessions = sorted(pc_sessions | local_sessions)
    counts: Counter[str] = Counter()
    output = exp_dir / "audit.tsv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("会话", "文件", "行号", "模式", "原文"))
        for sid in sessions:
            pc_dir = pc_exp_dir / sid if sid in pc_sessions else exp_dir / sid
            for hit in scan_session(sid, pc_dir, exp_dir / sid):
                writer.writerow(hit)
                counts[sid] += 1
            print(f"{sid} {counts[sid]} 处命中")
    if not sessions:
        print(f"未找到会话目录：{pc_exp_dir} 或 {exp_dir}")
    else:
        print("扫描覆盖已留档的命令、上传脚本、标准输入脚本、现存工作脚本和本机编辑者记录。"
              "PC 上由脚本生成又删掉的文件可能缺档。")
    return output


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"), help="分析输出与回传结果的根目录")
    parser.add_argument("--pc-sessions-dir", type=Path, default=Path("remote_sessions"),
                        help="PC 会话根目录，下面应有实验名子目录")
    args = parser.parse_args(argv)
    output = write_audit(ROOT / args.runs_dir / EXP, ROOT / args.pc_sessions_dir / EXP)
    print(f"已写入 {output}")


if __name__ == "__main__":
    main()
