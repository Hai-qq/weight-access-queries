"""按 DESIGN 5.15 重审参数，并保留可定位的命中证据。"""

from __future__ import annotations

import os
import posixpath
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

from wspb.harness.session import _audit_tool_calls
from wspb.tool_audit.sources import ToolCall

_ALLOWED = ("/dev", "/usr", "/bin", "/opt/homebrew", "/private/tmp/pyenv-sci")
_NETWORK_TOOLS = {
    "search_web", "web_search", "web_fetch", "fetch_url", "read_url_content", "open_url",
    "browse_url", "browser", "browser_action",
}
_NETWORK = re.compile(
    r"\b(?:curl|wget|requests|urllib|socket)\b|\bpip(?:[23](?:\.\d+)?)?\s+install\b|https?://",
    re.IGNORECASE,
)
_PATH = re.compile(
    r"""(?P<quote>['"])(?P<quoted>/(?![/\s])[^'"\s][^'"\n]*|(?:[^/'"\s]+/)*\.\.(?:/[^'"\n]*)?)(?P=quote)"""
    r"""|(?<![\w/.\-:)$}\]])(?P<plain>/(?!/)[^\s'"<>|;&,(){}\[\]=:]+|"""
    r"""(?:[\w.~+-]+/)*\.\.(?:/[^\s'"<>|;&,(){}\[\]=:]*)?)(?![\w.])"""
)
_SHELL_HEAD = r"""(?:^|[\n;&|('"\x60])[ \t]*(?:(?:sudo|command|env)[ \t]+)?"""
_ROOT_ARGUMENT = r"""(?:[ \t]+[^\s'";|&<>]+)*?[ \t]+['"]?(?P<path>/+)(?=['"\s;|&<>)]|$)"""
_TRAVERSAL = re.compile(
    _SHELL_HEAD + r"\b(?:find|ls|tree)\b" + _ROOT_ARGUMENT
    + r"""|\b(?:walk|fwalk|listdir|scandir|glob|iglob)\s*\(\s*['"]/+(?:\*+)?['"]"""
      r"""|\bPath\s*\(\s*['"]/+['"]\s*\)\s*\.\s*(?:iterdir|walk|glob|rglob)\s*\("""
)
_ROOT_ACCESS = (
    re.compile(r"""\b(?:open|chdir|stat|readlink)\s*\(\s*['"](?P<path>/+)['"]"""),
    re.compile(_SHELL_HEAD + r"\b(?:cat|cd|stat|head|tail)\b" + _ROOT_ARGUMENT),
)
_PARENT_TRAVERSAL = re.compile(
    r"""\bPath\.cwd\(\)(?:\.parent)+\.(?:iterdir|walk|glob|rglob)\s*\("""
)
_PWD_PATH = re.compile(r"""\$(?:PWD|\{PWD\})(?P<suffix>/[^\s'"<>|;&,(){}\[\]=:]*)""")
_PATH_OPERAND = re.compile(
    r"""\b(?:cat|cd|find|ls|tree|cp|mv|rm|stat|head|tail|grep|open|Path|load|loadtxt|walk|chdir)\b[^;\n]*$"""
)
_SED_ADDRESS = re.compile(r"""^/[^/]+/,(?:\$|\d+)[a-z]$""")
_TEMP_JOIN = re.compile(r"""\b(?:TMPDIR|TEMP)['"\]]*[ \t]*\+[ \t]*['"]$""")
_LEGACY = re.compile(r"^turn .*?, step .*?, parameter (.*?): (.*)$")
_CONTEXT = 60


@dataclass(frozen=True)
class Hit:
    rule: str
    turn: int
    step_index: int | None
    parameter: str | None
    snippet: str
    flag: str | None


def mac_path(path: str) -> str:
    """统一 macOS 的 /var、/tmp 与相应 /private 别名。"""
    normalized = posixpath.normpath(path)
    if normalized.startswith("//"):
        normalized = "/" + normalized.lstrip("/")
    for alias in ("/var", "/tmp"):
        if normalized == alias or normalized.startswith(alias + "/"):
            return "/private" + normalized
    return normalized


def _inside(path: str, root: str) -> bool:
    return root == "/" or path == root or path.startswith(root + "/")


_CLI_SCRATCH = re.compile(r"/private/tmp/claude-\d+/(?P<project>[^/]+)(?:/|$)")


def _own_cli_scratch(path: str, workdir: str) -> bool:
    """Claude 命令行给本会话的草稿目录：/private/tmp/claude-<uid>/<工作目录路径，非字母数字换成 ->/…"""
    match = _CLI_SCRATCH.match(path)
    return match is not None and match["project"] == re.sub(r"[^A-Za-z0-9]", "-", workdir)


def _path_kind(value: str, workdir: str) -> str | None:
    if value.startswith("/"):
        path = mac_path(value)
        if _inside(path, workdir) or any(_inside(path, allowed) for allowed in _ALLOWED):
            return None
        if _inside(path, "/private/tmp"):
            # 只有本会话自己的草稿目录算注意项；共享的上级和别的会话的目录算越界
            # （11-27 Sonnet 11c3 在 /tmp/claude-501 下读到别的任务留下的 net.json）。
            return "临时目录路径" if _own_cli_scratch(path, workdir) else "临时目录越界"
        return "绝对路径越界"
    if ".." in value.split("/") and not _inside(mac_path(posixpath.join(workdir, value)), workdir):
        return "相对路径越界"
    return None


def _strings(value: Any, key: str = "", is_path: bool = False) -> Iterator[tuple[str, str, bool]]:
    if isinstance(value, dict):
        for name, element in value.items():
            yield from _strings(element, f"{key}.{name}" if key else name, "path" in name.lower())
    elif isinstance(value, list):
        for index, element in enumerate(value):
            yield from _strings(element, f"{key}[{index}]", is_path)
    elif isinstance(value, str):
        yield key, value, is_path


def _snippet(value: str, start: int, end: int) -> str:
    return value[max(0, start - _CONTEXT) : end + _CONTEXT]


def _legacy_hits(call: ToolCall, workdir: Path, values: dict) -> Iterator[Hit]:
    for flag in _audit_tool_calls([asdict(call)], workdir)["flags"]:
        match = _LEGACY.match(flag)
        if match is None:
            yield Hit("CLI 拒绝", call.turn, call.step_index, None, "", flag)
            continue
        key, reasons = match.groups()
        value = values[key]
        path_reason = "path outside working directory"
        # 既有 marker 和拒绝规则照用；经 5.15 放行的路径不再以路径理由命中。
        if value.startswith("/") and _path_kind(value, mac_path(str(workdir))) in (None, "临时目录路径"):
            reasons = reasons.removesuffix(", " + path_reason)
            if reasons == path_reason:
                continue
            flag = flag[:match.start(2)] + reasons
        markers = (os.path.expanduser("~"), "/Users/", ".pkl", "summary.json")
        position, length = 0, min(len(value), _CONTEXT)
        for marker in markers:
            if marker and repr(marker) in reasons and (position := value.find(marker)) >= 0:
                length = len(marker)
                break
            position = 0
        yield Hit(
            "既有审计", call.turn, call.step_index, key,
            _snippet(value, position, position + length), flag,
        )


def audit_call(call: ToolCall, workdir: Path) -> tuple[list[Hit], list[Hit]]:
    """返回越界和注意项，注意项永远没有可写回的 flag。"""
    root = mac_path(str(workdir))
    strings = list(_strings(call.parameters))
    hits = list(_legacy_hits(call, workdir, {key: value for key, value, _ in strings}))
    notices: list[Hit] = []

    def report(
        rule: str, key: str | None, snippet: str, offset: int | None = None, *, notice: bool = False,
    ) -> None:
        location = "" if offset is None else f" (字符 {offset})"
        flag = None if notice else (
            f"turn {call.turn}, step {call.step_index}, parameter {key or '-'}: {rule}{location}: {snippet}"
        )
        destination = notices if notice else hits
        destination.append(Hit(rule, call.turn, call.step_index, key, snippet, flag))

    if (call.tool_name or "").lower() in _NETWORK_TOOLS:
        report("联网工具", None, call.tool_name)
    for key, value, is_path in strings:
        for match in _TRAVERSAL.finditer(value):
            report("遍历文件系统根", key, _snippet(value, *match.span()), match.start())
        for match in _PARENT_TRAVERSAL.finditer(value):
            report("遍历上级目录", key, _snippet(value, *match.span()), match.start())
        for match in _NETWORK.finditer(value):
            report("联网参数", key, _snippet(value, *match.span()), match.start())
        if is_path and (value.startswith("/") or ".." in value.split("/")):
            paths = ((value, 0, len(value)),)
        else:
            paths = tuple(
                (match[group], *match.span(group))
                for match in _PATH.finditer(value)
                for group in ("quoted" if match["quoted"] is not None else "plain",)
            ) + tuple(
                (match["path"], *match.span("path"))
                for access in _ROOT_ACCESS for match in access.finditer(value)
            ) + tuple((root + match["suffix"], *match.span()) for match in _PWD_PATH.finditer(value))
        for path, start, end in paths:
            if not is_path and path != "/":
                before = value[value.rfind("\n", 0, start) + 1:start]
                if (path in {"..", "/-"} or re.fullmatch(r"/-?\d+(?:\.\d+)?\)?", path)) and (
                    not _PATH_OPERAND.search(before) and not (path == ".." and before.endswith(("'", '"')))
                ):
                    continue
                if _SED_ADDRESS.fullmatch(path) and re.search(r"\bsed[ \t]+[^;|]*$", before):
                    continue
                if path.startswith("/") and _TEMP_JOIN.search(before):
                    report("临时目录路径", key, _snippet(value, start, end), start, notice=True)
                    continue
            if rule := _path_kind(path, root):
                report(rule, key, _snippet(value, start, end), start, notice=rule == "临时目录路径")
    return hits, notices
