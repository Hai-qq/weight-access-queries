"""守卫：runs/ 下的汇总文件不许带本机路径、用户名和 macOS 临时目录编号。

这些汇总文件随代码仓库公开，论文的出处注释也指向它们（12-01 已清过一遍）。
分析脚本重跑时如果传了绝对路径，会把本机路径写回文件；这条测试拦住这种情况。
范围：runs/ 顶层和下一层的 .txt、.md 汇总文件。会话目录在更深一层，公不公开另定，不在这里查。
"""

from __future__ import annotations

import re
from pathlib import Path

RUNS = Path(__file__).resolve().parents[1] / "runs"

# 清理时用的占位符：<user> 代替用户名，<tmpid> 代替 macOS 每个用户各不相同的临时目录编号。
LOCAL_PATTERNS = [
    (re.compile(r"/Users/(?!<user>)[A-Za-z0-9._-]+"), "macOS 用户目录"),
    (re.compile(r"-Users-(?!<user>)[A-Za-z0-9]"), "按路径改名的会话目录（如 -Users-name-Projects）"),
    (re.compile(r"/home/[A-Za-z0-9._-]+"), "Linux 用户目录"),
    (re.compile(r"[A-Za-z]:\\+Users\\+"), "Windows 用户目录"),
    (re.compile(r"/var/folders/(?!<tmpid>)[A-Za-z0-9_]+"), "macOS 临时目录编号"),
    (re.compile(r"-var-folders-(?!<tmpid>)[A-Za-z0-9_]+"), "macOS 临时目录编号（改名形式）"),
]


def summary_files() -> list[Path]:
    files = [p for p in RUNS.glob("*") if p.is_file() and p.suffix in {".txt", ".md"}]
    files += [p for p in RUNS.glob("*/*") if p.is_file() and p.suffix in {".txt", ".md"}]
    return sorted(files)


def find_local_paths(text: str) -> list[tuple[int, str, str]]:
    hits = []
    for no, line in enumerate(text.splitlines(), 1):
        for pattern, kind in LOCAL_PATTERNS:
            for match in pattern.finditer(line):
                hits.append((no, kind, match.group(0)))
    return hits


def test_detector_catches_local_paths():
    # 用编造的名字自测，别把真实用户名写进公开仓库。
    samples = [
        "数据目录：/Users/alice/Projects/x/code/data",
        "cwd=/private/tmp/claude-501/-Users-alice-Projects-x/scratch",
        "/home/bob/work/runs",
        r"C:\Users\carol\runs",
        "/private/var/folders/ab/cd12_ef/T/tmp1",
        "-private-var-folders-ab-cd12ef-T-s1",
    ]
    for sample in samples:
        assert find_local_paths(sample), sample
    clean = "绝对路径越界 [Path] /Users/<user>/.gemini/x; cwd=/private/var/folders/<tmpid>/T/s1; data/redundant_traps"
    assert find_local_paths(clean) == []


def test_runs_summaries_have_no_local_paths():
    files = summary_files()
    assert files, f"{RUNS} 下没找到汇总文件"
    problems = []
    for path in files:
        for no, kind, text in find_local_paths(path.read_text(encoding="utf-8", errors="replace")):
            problems.append(f"{path.relative_to(RUNS.parent)}:{no}: {kind} {text!r}")
    assert not problems, (
        "汇总文件里有本机路径。重跑分析脚本时传仓库内相对路径（如 data/redundant_traps、runs/x），"
        "或把路径前缀改成相对路径、用户名改成 <user>、临时目录编号改成 <tmpid>，并保持行数不变"
        "（论文的 % src 按行号引用这些文件）：\n" + "\n".join(problems[:20])
    )
