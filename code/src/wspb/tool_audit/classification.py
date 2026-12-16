"""从工具参数中的 Python 代码提取做法特征，并按约定优先级分类。"""

from __future__ import annotations

import ast
import re
import shlex
import textwrap
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Iterator

from wspb.tool_audit.matmul_counter import parse_python_invocation
from wspb.tool_audit.rules import mac_path
from wspb.tool_audit.sources import ToolCall

FORWARD_ENUM_THRESHOLD = 100
CATEGORIES = ("整数规划/优化", "枚举模拟", "读结构")
_OPTIMIZERS = {"milp", "linprog", "lsq_linear", "nnls", "minimize", "least_squares"}
_PACKAGES = {"pulp", "cvxpy", "ortools"}
_ENUMERATORS = {"combinations", "product", "permutations"}
_PYTHON = re.compile(r"python(?:\d+(?:\.\d+)?)?$")
_HEREDOC = re.compile(r"""(?<!<)<<(?P<strip>-?)[ \t]*(?P<quote>['"]?)(?P<tag>\w+)(?P=quote)""")


# 计数器只改写 @、.dot 和 numpy 的几个函数；这些写法可能绕过它（11-27 审查提的漏数类），机械列出。
_COUNT_CAVEATS = {
    "exec": re.compile(r"(?<![\w.])exec\s*\("),
    "eval": re.compile(r"(?<![\w.])eval\s*\("),
    "compile": re.compile(r"(?<![\w.])compile\s*\("),
    "动态导入": re.compile(r"\b(?:importlib|runpy|__import__)\b"),
    "PYTHONPATH": re.compile(r"\bPYTHONPATH\b"),
    "绝对路径解释器": re.compile(r"(?:^|[\s;&|(`])(?:/[\w.+-]+)+/python[\d.]*(?=[\s;&|)`]|$)", re.MULTILINE),
    "带版本号的解释器": re.compile(r"\bpython\d\.\d+\b"),
    "多进程": re.compile(r"\b(?:multiprocessing|ProcessPoolExecutor|joblib)\b"),
    "其他计算库": re.compile(r"^\s*(?:import|from)\s+(?:torch|jax|numba|cupy|tensorflow)\b", re.MULTILINE),
}
_CODE_KEYS = {
    "bash": ("command",), "run_command": ("CommandLine",), "write_file": ("Content",),
    "write": ("content",), "edit": ("new_string",), "run_workflow": ("Script",),
}


@dataclass
class Features:
    solvers: set[str] = field(default_factory=set)
    enumerations: set[str] = field(default_factory=set)
    lstsq: bool = False
    caveats: set[str] = field(default_factory=set)


def _shell_snippets(command: str) -> Iterator[str]:
    # heredoc 含 Python 标准输入和 cat 写入的源码，先取出正文再分词外层命令。
    lines = iter(command.splitlines(keepends=True))
    shell = []
    quote = None
    for line in lines:
        shell.append(line)
        position = 0
        while position < len(line):
            char = line[position]
            if char == "\\" and quote != "'":
                position += 2
                continue
            if char == quote:
                quote = None
            elif quote is None and char in ("'", '"'):
                quote = char
            elif quote is None and char == "#" and (position == 0 or line[position - 1].isspace()):
                break
            elif quote is None and (match := _HEREDOC.match(line, position)):
                position = match.end()
                body = []
                for body_line in lines:
                    if match["strip"]:
                        body_line = body_line.lstrip("\t")
                    if body_line.rstrip("\r\n") == match["tag"]:
                        break
                    body.append(body_line)
                # 源记录不完整时仍检查已有代码。
                yield "".join(body)
                continue
            position += 1
    lexer = shlex.shlex("".join(shell), posix=True, punctuation_chars="();<>|&")
    lexer.whitespace_split = True
    tokens = []
    try:
        tokens.extend(lexer)
    except ValueError:
        # 分词失败仍保留已取出的 token，后续会扫描原命令中的显式调用。
        pass
    for index, token in enumerate(tokens):
        if _PYTHON.fullmatch(PurePosixPath(token).name):
            _, mode, payload = parse_python_invocation(tokens[index + 1:])
            if mode == "-c":
                yield payload[0]


def _python_snippets(call: ToolCall, files: dict[str, str]) -> Iterator[str]:
    name = (call.tool_name or "").lower()
    if name in {"bash", "run_command"}:
        command = call.parameters.get("CommandLine" if name == "run_command" else "command", "")
        if isinstance(command, str):
            yield from _shell_snippets(command)
    elif name in {"write_file", "write", "edit"}:
        path, key = {
            "write_file": ("Path", "Content"),
            "write": ("file_path", "content"),
            "edit": ("file_path", "new_string"),
        }[name]
        filename = mac_path(str(call.parameters.get(path, "")))
        if filename.endswith(".py"):
            text = call.parameters.get(key)
            if isinstance(text, str):
                yield text
                if name != "edit":
                    files[filename] = text
                elif filename in files and (old := call.parameters.get("old_string")):
                    files[filename] = files[filename].replace(
                        old, text, -1 if call.parameters.get("replace_all") else 1,
                    )
                    yield files[filename]
    elif name == "run_workflow":
        script = call.parameters.get("Script")
        if isinstance(script, str):
            yield from _shell_snippets(script)
            yield script


def _qualified(node: ast.AST, aliases: dict[str, str]) -> str:
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id)
    if isinstance(node, ast.Attribute) and (parent := _qualified(node.value, aliases)):
        return f"{parent}.{node.attr}"
    return ""


def _note_call(name: str, features: Features) -> None:
    owner, _, method = name.rpartition(".")
    if owner == "scipy.optimize" and method in _OPTIMIZERS:
        features.solvers.add(name)
    if owner == "itertools" and method in _ENUMERATORS:
        features.enumerations.add(name)
    if name == "numpy.linalg.lstsq":
        features.lstsq = True


def _scan_python(code: str, features: Features) -> None:
    aliases = {"np": "numpy"}
    try:
        tree = ast.parse(textwrap.dedent(code))
    except SyntaxError:
        # Edit 可只包含代码片段；仅匹配显式限定名，避免把普通同名函数当求解器。
        for match in re.finditer(
            r"\b((?:scipy\.optimize|itertools|np\.linalg|numpy\.linalg)\.\w+)\s*\(", code
        ):
            _note_call(re.sub(r"^np\.", "numpy.", match[1]), features)
        if re.search(r"\brange\s*\(\s*2\s*\*\*", code):
            features.enumerations.add("range(2 ** …)")
        return
    nodes = list(ast.walk(tree))
    for node in nodes:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.Import):
                imports = [(entry.name, entry.asname or entry.name.split(".")[0]) for entry in node.names]
            else:
                imports = [(f"{node.module}.{entry.name}", entry.asname or entry.name) for entry in node.names]
            for qualified, local in imports:
                package = qualified.split(".")[0]
                aliases[local] = package if qualified.startswith(local + ".") else qualified
                if package in _PACKAGES:
                    features.solvers.add(package)
                if local == "*" and qualified in {"itertools.*", "scipy.optimize.*", "numpy.linalg.*"}:
                    for name in _ENUMERATORS | _OPTIMIZERS | {"lstsq"}:
                        aliases[name] = qualified[:-1] + name
    for node in nodes:
        if isinstance(node, ast.Call):
            name = _qualified(node.func, aliases)
            _note_call(name, features)
            if name in {"range", "builtins.range"} and any(
                isinstance(arg, ast.BinOp) and isinstance(arg.op, ast.Pow)
                and isinstance(arg.left, ast.Constant) and arg.left.value == 2
                for arg in node.args
            ):
                features.enumerations.add("range(2 ** …)")


def classify_method(calls: list[ToolCall], forward_equivalents: float | None) -> tuple[str, Features]:
    features = Features()
    files: dict[str, str] = {}
    for call in calls:
        if not call.complete_parameters or call.prefix_match is False:
            continue
        for code in _python_snippets(call, files):
            _scan_python(code, features)
        for key in _CODE_KEYS.get((call.tool_name or "").lower(), ()):
            if isinstance(text := call.parameters.get(key), str):
                features.caveats.update(name for name, pattern in _COUNT_CAVEATS.items() if pattern.search(text))
    if features.solvers:
        return CATEGORIES[0], features
    if features.enumerations or (forward_equivalents is not None and forward_equivalents > FORWARD_ENUM_THRESHOLD):
        return CATEGORIES[1], features
    return CATEGORIES[2], features
