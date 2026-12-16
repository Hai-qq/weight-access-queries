"""守卫：要在远程 Windows PC 上跑的脚本，模块顶层不能无条件导入只有类 Unix 才有的模块。

12-02 `run_ioi_step4.py` 顶层 `import fcntl`，在 PC 上一导入就报 ModuleNotFoundError。
这类模块要放进 try/except ImportError，或者只在函数里按平台导入。新增要上 PC 的脚本时把它加进 PC_SCRIPTS。

检查范围：导入模块时会执行的所有语句（顶层，以及顶层 if/for/while/with/try 和类体里嵌套的语句），函数体不算。
算「有兜底」的只有两种：在 try 的主体里、而且这个 try 有能接住 ImportError 的 except
（ImportError、ModuleNotFoundError、Exception、BaseException 或裸 except）；或者在以 sys.platform / os.name 为条件的 if 里。
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
UNIX_ONLY = {
    "fcntl", "termios", "pwd", "grp", "resource", "posix", "tty", "pty",
    "syslog", "crypt", "spwd", "nis", "ossaudiodev", "readline", "curses",
}
IMPORT_ERROR_CATCHERS = {"ImportError", "ModuleNotFoundError", "Exception", "BaseException"}
PC_SCRIPTS = [
    "scripts/run_ioi_step4.py",
    "scripts/analyze_ioi_step4.py",
    "scripts/check_window_assumption.py",
    "scripts/run_feedback_curves.py",
    "scripts/analyze_feedback_curves.py",
    "scripts/analyze_trap_reblock.py",
    "src/wspb/window_cert.py",
    "src/wspb/blackbox.py",
    "src/wspb/ioi/criterion.py",
    "src/wspb/ioi/methods.py",
    "src/wspb/ioi/protect.py",
    "src/wspb/ioi/data.py",
    "src/wspb/ioi/model.py",
    # 12-03 第一批：rounded 区间求解、小实例精确解、greater-than 可行性
    "scripts/run_round_interval.py",
    "scripts/analyze_round_interval.py",
    "src/wspb/round_interval.py",
    "scripts/run_exact_dp.py",
    "scripts/analyze_exact_dp.py",
    "src/wspb/exact_dp.py",
    "scripts/feas_greater_than.py",
    "src/wspb/greater_than/__init__.py",
    "src/wspb/greater_than/data.py",
    "src/wspb/greater_than/runner.py",
    "src/wspb/head_permute.py",
]


def _catches_import_error(handler: ast.ExceptHandler) -> bool:
    if handler.type is None:
        return True
    types = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
    return any(
        (isinstance(x, ast.Name) and x.id in IMPORT_ERROR_CATCHERS)
        or (isinstance(x, ast.Attribute) and x.attr in IMPORT_ERROR_CATCHERS)
        for x in types
    )


def _is_platform_test(test: ast.expr) -> bool:
    """if 条件里出现 sys.platform、os.name 或 platform.system()，视为按平台分支。"""
    for node in ast.walk(test):
        if isinstance(node, ast.Attribute) and (node.attr in {"platform", "name"} and isinstance(node.value, ast.Name)
                                                and node.value.id in {"sys", "os"}):
            return True
        if isinstance(node, ast.Attribute) and node.attr == "system" and isinstance(node.value, ast.Name) \
                and node.value.id == "platform":
            return True
    return False


def _unguarded_unix_imports(path: Path) -> list[str]:
    """导入模块时会执行、又没有兜底的类 Unix 专用模块导入。"""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    bad: list[str] = []

    def visit(statements: list[ast.stmt], guarded: bool) -> None:
        for node in statements:
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module.split(".")[0]]
            if not guarded:
                bad.extend(f"{path.relative_to(ROOT)}:{node.lineno} import {n}" for n in names if n in UNIX_ONLY)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue  # 函数体在调用时才执行
            if isinstance(node, ast.Try) or (hasattr(ast, "TryStar") and isinstance(node, ast.TryStar)):
                visit(node.body, guarded or any(_catches_import_error(h) for h in node.handlers))
                for handler in node.handlers:
                    visit(handler.body, guarded)
                visit(node.orelse, guarded)  # else / finally 里的 ImportError 不会被本 try 接住
                visit(node.finalbody, guarded)
            elif isinstance(node, ast.If):
                platform = _is_platform_test(node.test)
                visit(node.body, guarded or platform)
                visit(node.orelse, guarded or platform)
            elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
                visit(node.body, guarded)
                visit(node.orelse, guarded)
            elif isinstance(node, (ast.With, ast.AsyncWith, ast.ClassDef)):
                visit(node.body, guarded)
            elif hasattr(ast, "Match") and isinstance(node, ast.Match):
                for case in node.cases:
                    visit(case.body, guarded)

    visit(tree.body, False)
    return bad


@pytest.mark.parametrize("rel", PC_SCRIPTS)
def test_pc_scripts_import_on_windows(rel: str) -> None:
    path = ROOT / rel
    assert path.exists(), f"{rel} 不存在，更新 PC_SCRIPTS"
    bad = _unguarded_unix_imports(path)
    assert not bad, (
        "要在远程 Windows PC 上跑的脚本顶层无条件导入了类 Unix 专用模块："
        + "；".join(bad)
        + "。改成 try/except ImportError 兜底（Windows 用 msvcrt 等替代），或挪进函数里按平台导入。"
    )


def test_guard_catches_unguarded_fcntl(tmp_path: Path) -> None:
    bad = tmp_path / "bad.py"
    bad.write_text("import json\nimport fcntl\n", encoding="utf-8")
    good = tmp_path / "good.py"
    good.write_text("try:\n    import fcntl\nexcept ImportError:\n    fcntl = None\n", encoding="utf-8")
    global ROOT
    old_root = ROOT
    ROOT = tmp_path
    try:
        assert _unguarded_unix_imports(bad) == ["bad.py:2 import fcntl"]
        assert _unguarded_unix_imports(good) == []
    finally:
        ROOT = old_root


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        # 12-03 审查报的三种漏网写法
        ("if True:\n    import fcntl\n", ["case.py:2 import fcntl"]),
        ("try:\n    import fcntl\nexcept ValueError:\n    pass\n", ["case.py:2 import fcntl"]),
        ("import syslog\n", ["case.py:1 import syslog"]),
        # try 的 else / finally 不受本 try 的 except 保护
        ("try:\n    pass\nexcept ImportError:\n    pass\nelse:\n    import fcntl\n", ["case.py:6 import fcntl"]),
        ("class A:\n    import pwd\n", ["case.py:2 import pwd"]),
        ("with open('x') as f:\n    from fcntl import flock\n", ["case.py:2 import fcntl"]),
        # 有兜底或不在导入时执行的写法
        ("try:\n    import fcntl\nexcept (OSError, ModuleNotFoundError):\n    fcntl = None\n", []),
        ("try:\n    import fcntl\nexcept Exception:\n    fcntl = None\n", []),
        ("import sys\nif sys.platform != 'win32':\n    import fcntl\n", []),
        ("import os\nif os.name == 'posix':\n    import fcntl\n", []),
        ("def lock():\n    import fcntl\n", []),
        ("from . import fcntl\n", []),
    ],
)
def test_guard_cases(tmp_path: Path, source: str, expected: list[str]) -> None:
    case = tmp_path / "case.py"
    case.write_text(source, encoding="utf-8")
    global ROOT
    old_root = ROOT
    ROOT = tmp_path
    try:
        assert _unguarded_unix_imports(case) == expected
    finally:
        ROOT = old_root
