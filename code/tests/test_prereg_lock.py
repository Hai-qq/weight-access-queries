"""冻结锁的单元测试：只用临时目录里的假文件。"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from wspb.prereg_lock import (
    OTS_ATTESTATIONS, OTS_HEADER, NotFrozenError, hash_table, import_closure, ots_digest, ots_tree_problem, verify_frozen,
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


A_PY = _sha(b"print(1)\n")
B_JSON = _sha(b"{}")
PENDING, BITCOIN = OTS_ATTESTATIONS


def _varuint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte, value = value & 0x7F, value >> 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def _varbytes(data: bytes) -> bytes:
    return _varuint(len(data)) + data


def _attestation(tag: bytes, payload: bytes) -> bytes:
    return b"\x00" + tag + _varbytes(payload)


def _fork(*branches: bytes) -> bytes:
    """一个节点下挂几条分支：前面每条带 0xff 前缀，最后一条不带（同 Timestamp.serialize）。"""
    return b"".join(b"\xff" + branch for branch in branches[:-1]) + branches[-1]


def _calendar(name: bytes) -> bytes:
    return b"\xf1" + _varbytes(name[:4]) + b"\x08" + _attestation(PENDING, _varbytes(b"https://" + name + b".example"))


# ots stamp 写出的形状：追加随机数、sha256，再分叉到两个日历服务器，各自以待定证明收尾。
TREE = b"\xf0" + _varbytes(b"n" * 16) + b"\x08" + _fork(_calendar(b"alice"), _calendar(b"bob"))


def _stamp(prereg: Path, digest: bytes | None = None, tree: bytes = TREE) -> None:
    """写一个结构合法的假 OTS 回执：回执头、摘要（默认取预注册现在的 sha256）和证明树。"""
    digest = hashlib.sha256(prereg.read_bytes()).digest() if digest is None else digest
    prereg.with_name(prereg.name + ".ots").write_bytes(OTS_HEADER + digest + tree)


def _setup(tmp_path: Path, cells: list[tuple[str, str]], *, ots: bool = True, extra: str = "") -> Path:
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/a.py").write_bytes(b"print(1)\n")
    (tmp_path / "b.json").write_bytes(b"{}")
    table = "\n".join(f"| `{rel}` | {cell} |" for rel, cell in cells)
    prereg = tmp_path / "p.md"
    prereg.write_text(
        "# 标题\n\n## 六、代码\n\n| `scripts/a.py` | 不在第七节，不读 |\n\n"
        f"## 七、文件哈希\n\n| 文件 | sha256 |\n|---|---|\n{table}\n{extra}\n## 八、别的\n| `x` | `{'0' * 64}` |\n",
        encoding="utf-8",
    )
    if ots:
        _stamp(prereg)
    return prereg


def test_frozen_passes(tmp_path: Path) -> None:
    prereg = _setup(tmp_path, [("scripts/a.py", f"`{A_PY}`"), ("b.json", f"`{B_JSON}`")])
    assert [rel for rel, _ in verify_frozen(prereg, tmp_path)] == ["scripts/a.py", "b.json"]


def test_only_section_seven_is_read(tmp_path: Path) -> None:
    prereg = _setup(tmp_path, [("b.json", f"`{B_JSON}`")])
    assert hash_table(prereg) == [("b.json", B_JSON)]


@pytest.mark.parametrize("cell", ["（冻结前填）", f"`{'a' * 64}`（冻结前复核）", f"{'a' * 64}", f"`{'A' * 64}`"])
def test_unfilled_or_annotated_cell_refused(tmp_path: Path, cell: str) -> None:
    prereg = _setup(tmp_path, [("b.json", cell)])
    with pytest.raises(NotFrozenError, match="哈希没填"):
        verify_frozen(prereg, tmp_path)


def test_missing_ots_refused(tmp_path: Path) -> None:
    prereg = _setup(tmp_path, [("b.json", f"`{B_JSON}`")], ots=False)
    with pytest.raises(NotFrozenError, match=r"\.ots"):
        verify_frozen(prereg, tmp_path)


def test_changed_or_missing_file_refused(tmp_path: Path) -> None:
    prereg = _setup(tmp_path, [("b.json", f"`{_sha(b'old')}`"), ("gone.py", f"`{_sha(b'x')}`")])
    with pytest.raises(NotFrozenError) as info:
        verify_frozen(prereg, tmp_path)
    assert "b.json：sha256" in str(info.value) and "gone.py：文件不存在" in str(info.value)


def test_empty_table_refused(tmp_path: Path) -> None:
    prereg = _setup(tmp_path, [])
    with pytest.raises(NotFrozenError, match="没有文件哈希表"):
        verify_frozen(prereg, tmp_path)


def test_receipt_must_stamp_current_prereg(tmp_path: Path) -> None:
    prereg = _setup(tmp_path, [("b.json", f"`{B_JSON}`")])
    assert ots_digest(prereg.with_name("p.md.ots")) == _sha(prereg.read_bytes())
    prereg.write_text(prereg.read_text(encoding="utf-8") + "\n冻结后又改了一行\n", encoding="utf-8")
    with pytest.raises(NotFrozenError, match="记的摘要"):
        verify_frozen(prereg, tmp_path)


@pytest.mark.parametrize("receipt", [b"ots", b"\x00OpenTimestamps" + b"\x00" * 64])
def test_receipt_that_is_not_ots_refused(tmp_path: Path, receipt: bytes) -> None:
    prereg = _setup(tmp_path, [("b.json", f"`{B_JSON}`")])
    prereg.with_name("p.md.ots").write_bytes(receipt)
    with pytest.raises(NotFrozenError, match="不是 sha256 文件摘要"):
        verify_frozen(prereg, tmp_path)


@pytest.mark.parametrize("line", ["| scripts/a.py | `" + "0" * 64 + "` |", "| `scripts/a.py` `" + "0" * 64 + "`"])
def test_malformed_row_is_not_skipped(tmp_path: Path, line: str) -> None:
    prereg = _setup(tmp_path, [("b.json", f"`{B_JSON}`")], extra=line + "\n")
    with pytest.raises(NotFrozenError, match="不合写法的行"):
        verify_frozen(prereg, tmp_path)


def test_duplicate_row_refused(tmp_path: Path) -> None:
    prereg = _setup(tmp_path, [("b.json", f"`{B_JSON}`"), ("b.json", f"`{B_JSON}`")])
    with pytest.raises(NotFrozenError, match="重复出现"):
        verify_frozen(prereg, tmp_path)


def test_required_file_must_be_pinned(tmp_path: Path) -> None:
    prereg = _setup(tmp_path, [("b.json", f"`{B_JSON}`")])
    assert verify_frozen(prereg, tmp_path, required=["b.json"]) == [("b.json", B_JSON)]
    with pytest.raises(NotFrozenError, match="scripts/a.py：必须由第七节钉住"):
        verify_frozen(prereg, tmp_path, required=["b.json", "scripts/a.py"])


HEAD = OTS_HEADER + b"\x11" * 32


def test_every_proper_prefix_of_receipt_refused() -> None:
    """在摘要之后任何位置截断（包括截在两个日历分叉之间）都过不了；完整的那份能过。"""
    assert ots_tree_problem(HEAD + TREE) is None
    fork_boundary = len(HEAD + b"\xf0" + _varbytes(b"n" * 16) + b"\x08" + b"\xff" + _calendar(b"alice"))
    assert ots_tree_problem((HEAD + TREE)[:fork_boundary]) is not None
    for cut in range(len(HEAD), len(HEAD + TREE)):
        assert ots_tree_problem((HEAD + TREE)[:cut]) is not None, cut


def test_receipt_cut_between_forks_refused_by_lock(tmp_path: Path) -> None:
    prereg = _setup(tmp_path, [("b.json", f"`{B_JSON}`")])
    first_fork_only = b"\xf0" + _varbytes(b"n" * 16) + b"\x08" + b"\xff" + _calendar(b"alice")
    _stamp(prereg, tree=first_fork_only)
    with pytest.raises(NotFrozenError, match="证明树读不完"):
        verify_frozen(prereg, tmp_path)


@pytest.mark.parametrize("tree, ok", [
    # 已升级：一条分支是比特币证明，另一条仍是待定证明，最后一条以扩展类型的证明结尾。
    (_fork(b"\x08" + _attestation(BITCOIN, _varuint(870_000)), _calendar(b"alice"),
           b"\x08" + _attestation(bytes.fromhex("0686" + "9a0d73d71b45"), b"ext")), True),
    # 载荷 ≥ 128 字节（多字节长度），载荷里还夹着证明标记的字节。
    (b"\x08" + _attestation(PENDING, b"x" * 200 + b"\x00" + PENDING + b"\x05abcde"), True),
    (TREE + b"\x00", False),  # 读完后多出字节
    (b"\x42" + TREE, False),  # 未知操作码
    (b"\xf0" + _varbytes(b"") + b"\x08" + _attestation(PENDING, b"p"), False),  # append 参数不能为空
    (b"\x08" + _attestation(bytes.fromhex("0686" + "9a0d73d71b45"), b"ext"), False),  # 只有扩展类型，没有日历或比特币证明
    (b"", False),
])
def test_tree_structure_cases(tree: bytes, ok: bool) -> None:
    assert (ots_tree_problem(HEAD + tree) is None) == ok


def test_real_receipts_in_repo_pass_structure_check() -> None:
    """项目里已冻结的回执（若在）都要能过结构检查：摘要对得上、证明树完整。"""
    prereg_dir = Path(__file__).resolve().parents[1] / "prereg"
    receipts = [path for path in prereg_dir.glob("*.md.ots")]
    if not receipts:
        pytest.skip("没有已冻结的回执")
    for receipt in receipts:
        stamped = receipt.with_suffix("")
        assert ots_digest(receipt) == _sha(stamped.read_bytes()), receipt.name
        assert ots_tree_problem(receipt.read_bytes()) is None, (receipt.name, ots_tree_problem(receipt.read_bytes()))


@pytest.mark.parametrize("line", ["| : | : |", "|---|---|---|", "| - | - |"])
def test_only_two_column_separator_is_skipped(tmp_path: Path, line: str) -> None:
    prereg = _setup(tmp_path, [("b.json", f"`{B_JSON}`")], extra=line + "\n")
    with pytest.raises(NotFrozenError, match="不合写法的行"):
        verify_frozen(prereg, tmp_path)


def _tree(tmp_path: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text, encoding="utf-8")


def test_import_closure_follows_function_level_and_package_imports(tmp_path: Path) -> None:
    _tree(tmp_path, {
        "scripts/entry.py": "import json\nimport numpy as np\nfrom wspb.pkg import mod\n\ndef late():\n    from helper import X\n",
        "scripts/helper.py": "import wspb.other\nX = 1\n",
        "scripts/unused.py": "",
        "src/wspb/__init__.py": "",
        "src/wspb/pkg/__init__.py": "",
        "src/wspb/pkg/mod.py": "from wspb.leaf import Y\n",
        "src/wspb/leaf.py": "Y = 2\n",
        "src/wspb/other.py": "",
    })
    assert import_closure(["scripts/entry.py"], tmp_path) == (
        "scripts/entry.py", "scripts/helper.py", "src/wspb/__init__.py", "src/wspb/leaf.py", "src/wspb/other.py",
        "src/wspb/pkg/__init__.py", "src/wspb/pkg/mod.py",
    )


def test_import_closure_refuses_relative_import(tmp_path: Path) -> None:
    _tree(tmp_path, {"scripts/entry.py": "from wspb import a\n", "src/wspb/__init__.py": "", "src/wspb/a.py": "from . import b\n"})
    with pytest.raises(ValueError, match="相对导入"):
        import_closure(["scripts/entry.py"], tmp_path)


def test_import_closure_follows_packages_under_scripts(tmp_path: Path) -> None:
    _tree(tmp_path, {
        "scripts/entry.py": "import score_helpers.limits\nfrom plain_ns.inner import thing\n",
        "scripts/score_helpers/__init__.py": "",
        "scripts/score_helpers/limits.py": "LIMIT = 3\n",
        "scripts/plain_ns/inner.py": "thing = 1\n",  # 没有 __init__.py 的命名空间包
    })
    assert import_closure(["scripts/entry.py"], tmp_path) == (
        "scripts/entry.py", "scripts/plain_ns/inner.py", "scripts/score_helpers/__init__.py",
        "scripts/score_helpers/limits.py",
    )
