"""冻结锁：计分前核对预注册第七节的文件哈希和 OpenTimestamps 回执。

预注册冻结 = 第七节每行都填了 64 位十六进制 sha256、文件现状和哈希一致，
且预注册旁边有 `<文件名>.ots` 回执、回执里记的摘要就是预注册现在的 sha256。缺一条就拒绝计分，
避免没冻结的代码碰留出数据。
第七节表格行的写法：| `相对 code/ 的路径` | `sha256` |；哈希格里有别的字（如「冻结前填」）都算没填。
表头（| 文件 | sha256 |）和分隔行以外，第七节里以 | 开头却不合这个写法的行、重复的路径都算问题，
不会被跳过。调用方用 `required` 列出自己必须被哈希钉住的文件，代码依赖用 `import_closure` 生成。
"""

from __future__ import annotations

import ast
import hashlib
import re
from collections.abc import Iterable
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[2]
_SECTION = "## 七、"
_ROW = re.compile(r"^\|\s*`([^`]+)`\s*\|(.*)\|\s*$")
_HASH_CELL = re.compile(r"`([0-9a-f]{64})`")
_HEADER = re.compile(r"^\|\s*文件\s*\|\s*sha256\s*\|$")
_SEPARATOR = re.compile(r"^\|\s*:?-{3,}:?\s*\|\s*:?-{3,}:?\s*\|$")  # 只认两列的分隔行
# OpenTimestamps 回执头：魔数、版本 1、文件摘要操作 sha256（0x08），后面紧跟 32 字节摘要。
OTS_HEADER = b"\x00OpenTimestamps\x00\x00Proof\x00\xbf\x89\xe2\xe8\x84\xe8\x92\x94" + b"\x01" + b"\x08"
# 证明的 8 字节类型：日历服务器的待定证明、比特币区块证明（证明树里写作 0x00 + 类型 + varbytes 载荷）。
OTS_ATTESTATIONS = (bytes.fromhex("83dfe30d2ef90c8e"), bytes.fromhex("0588960d73d71901"))


class NotFrozenError(RuntimeError):
    """预注册还没冻结，或冻结后文件被改过。"""


def _parse_table(prereg: Path) -> tuple[list[tuple[str, str | None]], list[str]]:
    """返回第七节的 [(路径, 哈希或 None)] 和不合写法的行。"""
    rows: list[tuple[str, str | None]] = []
    malformed: list[str] = []
    inside = False
    for line in prereg.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            inside = line.startswith(_SECTION)
            continue
        stripped = line.strip()
        if not inside or not stripped.startswith("|"):
            continue
        if _HEADER.match(stripped) or _SEPARATOR.match(stripped):
            continue
        match = _ROW.match(stripped)
        if match is None:
            malformed.append(stripped)
            continue
        cell = _HASH_CELL.fullmatch(match.group(2).strip())
        rows.append((match.group(1), cell.group(1) if cell else None))
    return rows, malformed


def hash_table(prereg: Path) -> list[tuple[str, str | None]]:
    """读第七节表格，返回 [(路径, 哈希或 None)]；哈希格不是恰好一个反引号包住的 sha256 就记 None。"""
    return _parse_table(Path(prereg))[0]


def ots_digest(receipt: Path) -> str | None:
    """回执头里记的 sha256；不是 sha256 文件摘要的 OpenTimestamps 回执就返回 None。"""
    data = Path(receipt).read_bytes()
    if not data.startswith(OTS_HEADER) or len(data) < len(OTS_HEADER) + 32:
        return None
    return data[len(OTS_HEADER):len(OTS_HEADER) + 32].hex()


# 证明树里的操作码（同 opentimestamps-python core/op.py）：一元操作直接接下一层；append、prepend 先带一个 1–4,096 字节的参数。
_UNARY_OPS = frozenset({0x02, 0x03, 0x08, 0x67, 0xF2, 0xF3})  # sha1、ripemd160、sha256、keccak256、reverse、hexlify
_BINARY_OPS = frozenset({0xF0, 0xF1})  # append、prepend
_MAX_OP_ARG, _MAX_PAYLOAD, _MAX_DEPTH = 4096, 8192, 256


def _byte(data: bytes, pos: int) -> tuple[int, int]:
    if pos >= len(data):
        raise ValueError(f"在第 {pos} 字节截断")
    return data[pos], pos + 1


def _varbytes_end(data: bytes, pos: int, low: int, high: int) -> int:
    """读 varuint 长度和那么多字节，返回读完后的位置。"""
    length = shift = 0
    while True:
        byte, pos = _byte(data, pos)
        length |= (byte & 0x7F) << shift
        shift += 7
        if not byte & 0x80:
            break
    if not low <= length <= high:
        raise ValueError(f"第 {pos} 字节处的长度 {length} 不在 {low}–{high}")
    if pos + length > len(data):
        raise ValueError(f"在第 {len(data)} 字节截断（还差 {pos + length - len(data)} 字节）")
    return pos + length


def _timestamp_end(data: bytes, pos: int, tags: list[bytes], depth: int = 0) -> int:
    """照 Timestamp.deserialize 读一棵子树：若干「0xff + 分支」，再跟最后一个分支；分支是证明（0x00 + 8 字节类型 + 载荷）或操作 + 子树。"""
    if depth > _MAX_DEPTH:
        raise ValueError("证明树嵌套过深")

    def branch(tag: int, pos: int) -> int:
        if tag == 0x00:
            if pos + 8 > len(data):
                raise ValueError(f"在第 {len(data)} 字节截断（证明类型不全）")
            tags.append(data[pos:pos + 8])
            return _varbytes_end(data, pos + 8, 0, _MAX_PAYLOAD)
        if tag in _BINARY_OPS:
            pos = _varbytes_end(data, pos, 1, _MAX_OP_ARG)
        elif tag not in _UNARY_OPS:
            raise ValueError(f"第 {pos - 1} 字节是未知操作码 0x{tag:02x}")
        return _timestamp_end(data, pos, tags, depth + 1)

    tag, pos = _byte(data, pos)
    while tag == 0xFF:
        inner, pos = _byte(data, pos)
        pos = branch(inner, pos)
        tag, pos = _byte(data, pos)
    return branch(tag, pos)


def ots_tree_problem(data: bytes) -> str | None:
    """回执头和摘要之后的证明树必须整棵读完、恰好到文件末尾，且至少有一个日历待定证明或比特币证明；有问题返回说明。

    只查结构（和 `ots verify` 读回执时一样严），不联网核验证明本身。在任何位置截断（包括截在分叉之间）、
    末尾多出字节、出现未知操作码的回执都过不了；未知类型的证明（OpenTimestamps 的扩展类型）照常读过去。
    """
    tags: list[bytes] = []
    try:
        end = _timestamp_end(data, len(OTS_HEADER) + 32, tags)
    except ValueError as exc:
        return f"证明树读不完：{exc}"
    except RecursionError:
        return "证明树嵌套过深"
    if end != len(data):
        return f"证明树读完后还多出 {len(data) - end} 字节"
    if not set(tags).intersection(OTS_ATTESTATIONS):
        return "证明树里没有日历待定证明或比特币证明"
    return None


# 计分入口运行时 sys.path 上的项目目录：入口所在的 scripts/，和 PYTHONPATH 指的 src/。
_IMPORT_ROOTS = ("scripts", "src")


def _module_file(name: str, root: Path) -> list[Path]:
    """模块名 a.b.c 对应的项目内文件：在 scripts/ 和 src/ 下逐层找 a/__init__.py、a.py、a/b/__init__.py、a/b.py……

    包（含 scripts/ 下的包）每层实际加载的 __init__.py 都算；找不到的名字（标准库、第三方包）不算。
    """
    found = []
    for top in _IMPORT_ROOTS:
        base = root / top
        for part in name.split("."):
            base = base / part
            found += [path for path in (base / "__init__.py", base.with_suffix(".py")) if path.is_file()]
    return found


def import_closure(entries: Iterable[str], root: Path = CODE_ROOT) -> tuple[str, ...]:
    """从入口文件出发，沿 import 语句（函数里的也算）求项目内文件的传递闭包，返回排好序的相对路径。

    只解析语法树，不导入。计分入口用它生成 `required`：冻结后新加的 import 没被第七节钉住就会被拒，
    不靠手抄依赖清单。项目里没有相对导入和动态导入；碰到相对导入直接报错，免得漏算。
    """
    root = Path(root)
    seen: set[Path] = set()
    todo = [root / entry for entry in entries]
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        if not path.is_file():
            raise FileNotFoundError(f"import_closure：找不到 {path}")
        seen.add(path)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    raise ValueError(f"import_closure：{path.relative_to(root)} 第 {node.lineno} 行是相对导入，改成绝对导入")
                names = [node.module or ""] + [f"{node.module}.{alias.name}" for alias in node.names]
            else:
                continue
            for name in names:
                todo += [hit for hit in _module_file(name, root) if hit not in seen]
    return tuple(sorted(path.relative_to(root).as_posix() for path in seen))


def verify_frozen(prereg: Path, root: Path = CODE_ROOT, required: Iterable[str] = ()) -> list[tuple[str, str]]:
    """核对冻结；通过时返回 [(路径, sha256)]，不通过抛 NotFrozenError 并列出全部问题。"""
    prereg = Path(prereg)
    problems: list[str] = []
    if not prereg.is_file():
        raise NotFrozenError(f"找不到预注册文件 {prereg}")
    receipt = prereg.with_name(prereg.name + ".ots")
    if not receipt.is_file():
        problems.append(f"缺少 OpenTimestamps 回执 {receipt.name}")
    else:
        digest = ots_digest(receipt)
        actual = hashlib.sha256(prereg.read_bytes()).hexdigest()
        if digest is None:
            problems.append(f"{receipt.name} 不是 sha256 文件摘要的 OpenTimestamps 回执")
        elif digest != actual:
            problems.append(f"{receipt.name} 记的摘要 {digest} 和预注册现在的 sha256 {actual} 不一致")
        elif (tree := ots_tree_problem(receipt.read_bytes())) is not None:
            problems.append(f"{receipt.name} 的{tree}（截断、没盖完或不是 ots 写的），重新 ots stamp")
    rows, malformed = _parse_table(prereg)
    problems.extend(f"第七节有不合写法的行：{line}" for line in malformed)
    if not rows:
        problems.append("第七节没有文件哈希表")
    seen: set[str] = set()
    for rel, expected in rows:
        if rel in seen:
            problems.append(f"{rel}：第七节里重复出现")
            continue
        seen.add(rel)
        path = Path(root) / rel
        if expected is None:
            problems.append(f"{rel}：哈希没填")
        elif not path.is_file():
            problems.append(f"{rel}：文件不存在")
        elif (actual := hashlib.sha256(path.read_bytes()).hexdigest()) != expected:
            problems.append(f"{rel}：sha256 {actual} 和冻结值 {expected} 不一致")
    problems.extend(f"{rel}：必须由第七节钉住，表里没有" for rel in required if rel not in seen)
    if problems:
        raise NotFrozenError(f"{prereg.name} 没有冻结或冻结后被改过：\n  " + "\n  ".join(problems))
    return [(rel, expected) for rel, expected in rows if expected is not None]


__all__ = [
    "CODE_ROOT", "OTS_ATTESTATIONS", "OTS_HEADER", "NotFrozenError", "hash_table", "import_closure", "ots_digest", "ots_tree_problem",
    "verify_frozen",
]
