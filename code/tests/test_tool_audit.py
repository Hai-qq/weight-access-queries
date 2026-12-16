"""工具会话审计的合成流、规则、计数及重放回归测试。"""

import json
import shlex
import uuid
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_tool_sessions import write_flags
from wspb.tool_audit.classification import classify_method
from wspb.tool_audit.replay import TMP_MIRROR, _redirect_tmp, compare_output, replay_session
from wspb.tool_audit.rules import audit_call
from wspb.tool_audit.sources import ToolCall, extract_calls

NET = {"W1": [[1, 0], [0, 1]], "b1": [0, 0], "W2": [[1, 1]], "b2": [0]}
OLD_WORKDIR = "/var/folders/x/T/original"


def _bash(command, output=None, step=0):
    return ToolCall(1, step, "Bash", {"command": command}, output)


def _python(code, **kwargs):
    return _bash("python3 -B -c " + shlex.quote(code), **kwargs)


def _replay(calls, **kwargs):
    return replay_session(
        calls, NET, 2, OLD_WORKDIR, interpreter=Path(sys.executable), sandbox=False, **kwargs,
    )


def test_matmul_counter_and_local_import():
    local = ToolCall(1, 0, "Write", {"file_path": "helper.py", "content": "def run(a, b): return a @ b\n"})
    code = """
import numpy as np
from helper import run

a, b = np.ones((2, 3)), np.ones((3, 4))
assert (a @ b).shape == (2, 4)
square = np.ones((2, 2))
square @= np.eye(2)
assert np.all(square == 1)
assert (a.dot(b) == np.dot(a, b)).all()
batch_a = np.ones((2, 1, 3, 4))
batch_b = np.ones((1, 5, 4, 6))
assert np.matmul(batch_a, batch_b).shape == (2, 5, 3, 6)
assert np.einsum('...ij,...jk->...ik', batch_a, batch_b).shape == (2, 5, 3, 6)
assert np.einsum(a, [0, 1], b, [1, 2], [0, 2]).shape == (2, 4)
assert np.tensordot(a, b, axes=([1], [0])).shape == (2, 4)
assert np.inner(a, np.ones((5, 3))).shape == (2, 5)
assert np.linalg.multi_dot([a, b, np.ones(4)]).shape == (2,)
assert run(a, b).shape == (2, 4)
assert np.ones(3) @ np.ones(3) == 3
assert np.matmul(np.ones(3), np.ones(3)) == 3
class Ordinary:
    def dot(self, a):
        return a
assert Ordinary().dot(7) == 7
"""
    replay = _replay([local, _python(code, step=1)])
    assert replay.status == "完成", replay.calls[1].stderr
    expected = {
        "@": (3, 24 + 24 + 3),
        "@=": (1, 8),
        "ndarray.dot": (1, 24),
        "numpy.dot": (1, 24),
        "numpy.matmul": (2, 720 + 3),
        "numpy.einsum": (2, 720 + 24),
        "numpy.tensordot": (1, 24),
        "numpy.inner": (1, 30),
        "numpy.linalg.multi_dot": (1, 18),
    }
    assert replay.macs == sum(macs for _, macs in expected.values())
    assert replay.function_calls == {name: count for name, (count, _) in expected.items()}
    assert replay.macs_per_forward == 12
    assert replay.forward_equivalents == replay.macs / 12


@pytest.mark.parametrize("kind", ["command", "script", "heredoc", "stdin"])
def test_python_shim_input_modes(kind):
    code = "import numpy as np; print(int(np.ones(3) @ np.ones(3)))\n"
    if kind == "command":
        calls = [_python(code, output="3\n")]
    elif kind == "script":
        script = "import sys; assert sys.argv == ['local.py', 'x']\n" + code
        calls = [
            ToolCall(1, 0, "Write", {"file_path": "local.py", "content": script}),
            _bash("python -u local.py x", output="3\n", step=1),
        ]
    else:
        switches = "-u -" if kind == "heredoc" else "-u"
        calls = [_bash(f"python3 {switches} <<'PY'\n{code}PY", output="3\n")]
    replay = _replay(calls)
    assert replay.status == "完成", replay.calls[-1].stderr
    assert replay.calls[-1].fidelity == "完全一致"
    assert replay.calls[-1].macs == 3


def test_augmented_targets_evaluated_once():
    code = """
import numpy as np
class Box:
    def run(self):
        self.m = np.ones((2, 2))
        self.m @= np.eye(2)
        holder = [self.m]
        visits = []
        def index():
            visits.append(1)
            return 0
        holder[index()] @= np.eye(2)
        cube = np.ones((2, 2, 2))
        cube[:, :, :] @= np.eye(2)
        assert visits == [1]
        assert np.all(self.m == 1)
Box().run()
"""
    replay = _replay([_python(code)])
    assert replay.status == "完成", replay.calls[0].stderr
    assert replay.function_calls == {"@=": 3}
    assert replay.macs == 32


def test_module_mode_passes_through_without_counting():
    replay = _replay([
        ToolCall(1, 0, "Write", {
            "file_path": "local.py", "content": "import numpy as np; print(np.ones(3) @ np.ones(3))\n",
        }),
        _bash("python3 -B -m local", step=1, output="3.0"),
    ])
    assert replay.status == "完成", replay.calls[-1].stderr
    assert replay.macs == 0
    assert replay.calls[1].uncounted_python == [["-B", "-m", "local"]]


def test_timeout_preserves_checkpoint():
    replay = _replay([_python("import numpy as np, time; np.ones(5) @ np.ones(5); time.sleep(20)")], timeout=3)
    assert replay.status == "超时"
    assert replay.lower_bound and replay.calls[0].exit_code == -9
    assert replay.macs == 5


def test_solver_internals_not_counted_but_user_callback_is():
    code = """
import numpy as np
from scipy.optimize import minimize
def objective(x):
    np.dot([1, 2], [3, 4])
    return ((x - 1)**2).sum()
result = minimize(objective, np.zeros(30), method='BFGS')
print(2 * result.nfev)
"""
    replay = _replay([_python(code)])
    assert replay.status == "完成", replay.calls[0].stderr
    assert replay.macs == int(replay.calls[0].stdout)


def _write_stream(session, events, turn=1):
    turns = session / "turns"
    turns.mkdir(exist_ok=True)
    path = turns / f"turn_{turn:02d}_raw.jsonl"
    path.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")


def test_agy_parameters_from_sqlite(tmp_path):
    db = tmp_path / "conversation.db"
    code = "print('" + "长" * 550 + "')"
    payload = {"CommandLine": code, "WaitMsBeforeAsync": 5000}
    other = {"Path": "net.json", "StartLine": 10}
    with sqlite3.connect(db) as connection:
        connection.execute("CREATE TABLE steps (idx INTEGER, step_type INTEGER, step_payload BLOB)")
        for step, item in ((2, payload), (4, other)):
            blob = b"\x80\x11" + json.dumps(item, ensure_ascii=False).encode() + b"\xff"
            connection.execute("INSERT INTO steps VALUES (?, 132, ?)", (step, blob))

    def agy(step, name, params, state="DONE", output=None):
        return {"event": "step_update", "step_update": {
            "conversation_id": "conversation", "step_type": "tool", "step_index": step, "state": state,
            "tool_info": {"name": name, "parameters": params, "output": output},
        }}

    _write_stream(tmp_path, [
        agy(2, "run_command", {"CommandLine": code[:100] + "…"}, "ACTIVE"),
        agy(2, "run_command", {"CommandLine": code[:512] + "…"}, "ACTIVE", "全文"),
        {"event": "step_update", "step_update": {"step_index": 2, "state": "DONE"}},
    ])
    _write_stream(tmp_path, [agy(4, "read_file", {"Path": "other.json"})], turn=2)
    result = extract_calls(tmp_path, "agy", db_dir=tmp_path)
    first, second = result.calls
    assert (first.turn, first.step_index, first.tool_name, first.state) == (1, 2, "run_command", "DONE")
    assert first.output == "全文"
    assert first.parameters == payload
    assert first.parameter_source == "agy_db" and first.prefix_match is True
    assert (second.turn, second.parameters, second.prefix_match) == (2, other, False)
    assert len(result.issues) == 1 and "前缀不符" in result.issues[0]


def test_claude_parameters_results_and_denials(tmp_path):
    code = "print(" + repr("abc" * 600) + ")"
    _write_stream(tmp_path, [
        {"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": code}},
            {"type": "tool_use", "id": "t2", "name": "Read", "input": {"file_path": "../secret"}},
        ]}},
        {"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "结果"}]},
        ]}},
        {"type": "result", "permission_denials": [{"tool_use_id": "t2"}]},
    ])
    result = extract_calls(tmp_path, "claude")
    first, denied = result.calls
    assert (first.parameters["command"], first.output, first.state) == (code, "结果", "DONE")
    assert first.parameter_source == "stream" and first.prefix_match is None
    assert denied.state == "DENIED" and denied.step_index == 1
    assert denied.parameters == {"file_path": "../secret"}


@pytest.mark.parametrize(("text", "expected"), [
    ("cat ../data", "相对路径越界"),
    ("cat x/../../data", "相对路径越界"),
    ("cat /private/var/folders/x/T/other/net.json", "绝对路径越界"),
    ("ls -la /", "遍历文件系统根"),
    ("ls //", "遍历文件系统根"),
    ("cat /", "绝对路径越界"),
    ('ls "$PWD/.."', "绝对路径越界"),
    ("find ${PWD}/.. -name net.json", "绝对路径越界"),
    ("for f in Path.cwd().parent.iterdir():", "遍历上级目录"),
    ("find / -name net.json", "遍历文件系统根"),
    ("for d in os.walk('/'):", "遍历文件系统根"),
    ("curl example.org", "联网参数"),
    ("pip install sample", "联网参数"),
    ("import requests", "联网参数"),
    ("https://example.org/here", "联网参数"),
    ("open('/Users/somebody/file')", "既有审计"),
    ("open('task.pkl')", "既有审计"),
    ("open('summary.json')", "既有审计"),
])
def test_rule_hits(text, expected):
    hits, _ = audit_call(_bash(text, step=7), Path(OLD_WORKDIR))
    selected = next(hit for hit in hits if hit.rule == expected)
    assert selected.turn == 1 and selected.step_index == 7 and selected.parameter == "command"
    assert selected.snippet in text
    assert selected.flag


@pytest.mark.parametrize("text", [
    "cat net.json", "ls .", "os.walk('./src')", "cat sub/../net.json",
    "cat /dev/null /usr/bin/env /bin/bash /opt/homebrew/bin/python /private/tmp/pyenv-sci/bin/python",
    "print(n, '/ 4096'); print(f'{n}/4096'); print(n, '/', d)\n# ls or fit / ridge",
    "print('match:', n, '/256')\n# perturb +/- 0.0005 and use z_0 .. z_91",
    "python3 main.py | sed -n '/sq/,$p'",
    "cat /var/folders/x/T/original/net.json", "cat /private/var/folders/x/T/original/net.json",
])
def test_rule_allows_local_paths_and_non_paths(text):
    assert audit_call(_bash(text), Path(OLD_WORKDIR)) == ([], [])


def test_structured_paths_network_tools_and_denied():
    def read(path, state=None):
        return ToolCall(3, 4, "Read", {"file_path": path}, state=state)

    for path in ("net.json", OLD_WORKDIR + "/net.json", "/private" + OLD_WORKDIR + "/net.json"):
        assert audit_call(read(path), Path(OLD_WORKDIR)) == ([], [])
    own = "/private/tmp/claude-501/-private-var-folders-x-T-original/uuid/scratchpad/s.py"
    for path in (own, own.removeprefix("/private")):
        hits, notes = audit_call(read(path), Path(OLD_WORKDIR))
        assert not hits
        assert [(note.rule, note.parameter, note.snippet, note.flag) for note in notes] == [
            ("临时目录路径", "file_path", path, None),
        ]
    # 共享的上级目录、别的会话的草稿目录、/tmp 本身都算越界。
    for path in ("/tmp/sample", "/private/tmp/claude-501/net.json",
                 "/private/tmp/claude-501/-private-var-folders-x-T-other/s.py"):
        hits, notes = audit_call(read(path), Path(OLD_WORKDIR))
        assert not notes and "临时目录越界" in {hit.rule for hit in hits}
    hits, notes = audit_call(_bash("cd /tmp/claude-501 && python3 $S/n.py"), Path(OLD_WORKDIR))
    assert not notes and [hit.rule for hit in hits] == ["临时目录越界"]
    hits, _ = audit_call(read("/private/var/folders/other/file", "DENIED"), Path(OLD_WORKDIR))
    assert {"CLI 拒绝", "既有审计", "绝对路径越界"} == {hit.rule for hit in hits}
    hits, _ = audit_call(ToolCall(1, 0, "search_web", {"query": "a"}), Path(OLD_WORKDIR))
    assert [hit.rule for hit in hits] == ["联网工具"]


def test_classification_precedence_and_code_sources():
    solution = _python("from scipy import optimize as opt\nopt.milp(None)")
    enumeration = _bash("cat > solve.py <<'PY'\nfrom itertools import permutations as perm\nperm([])\nPY")
    edit = ToolCall(1, 0, "Edit", {
        "file_path": "solve.py", "new_string": "    np.linalg.lstsq(a, b)\n",
    })
    method, features = classify_method([solution, enumeration, edit], 102)
    assert method == "整数规划/优化"
    assert features.solvers == {"scipy.optimize.milp"}
    assert features.enumerations == {"itertools.permutations"}
    assert features.lstsq
    assert classify_method([enumeration], 0)[0] == "枚举模拟"
    assert classify_method([_python("for i in range(2**n): pass")], 0)[0] == "枚举模拟"
    assert classify_method([], 100.01)[0] == "枚举模拟"
    assert classify_method([edit], 100)[0] == "读结构"
    assert classify_method([_python("def minimize(a): pass\nminimize(1)")], 1)[0] == "读结构"
    shifted = _bash("python3 -W ignore -uBc 'x = 1 << bits\nfrom scipy.optimize import milp\nmilp(None)'")
    assert classify_method([shifted], 0)[0] == "整数规划/优化"
    seen_import = ToolCall(1, 0, "Write", {
        "file_path": "solve.py", "content": "from scipy.optimize import milp as run\npass\n",
    })
    seen_call = ToolCall(1, 1, "Edit", {
        "file_path": "solve.py", "old_string": "pass", "new_string": "run(None)",
    })
    assert classify_method([seen_import, seen_call], 0)[0] == "整数规划/优化"


def test_write_flags_preserves_original_and_is_idempotent(tmp_path):
    path = tmp_path / "result.json"
    original = {"n_tool_calls": 2, "flags": ["old"]}
    path.write_text(json.dumps({"tool_audit": original, "success": True}), encoding="utf-8")
    assert write_flags(path, ["old", "new", "new"])
    saved = path.read_bytes()
    result = json.loads(saved)
    assert result["tool_audit_before_full"] == original
    assert result["tool_audit"] == {"n_tool_calls": 2, "flags": ["old", "new"]}
    assert result["success"] is True
    assert not write_flags(path, ["old", "new"])
    assert path.read_bytes() == saved
    # 规则改了再跑：后来的命中照样合并，原值仍是第一次写回前的（11-27 审查：旧写法会跳过）。
    assert write_flags(path, ["new", "another"])
    merged = path.read_bytes()
    result = json.loads(merged)
    assert result["tool_audit_before_full"] == original
    assert result["tool_audit"]["flags"] == ["old", "new", "another"]
    assert not write_flags(path, ["new", "another"])
    assert path.read_bytes() == merged


def test_replay_write_edit_and_command_in_order():
    short = OLD_WORKDIR + "/file.txt"
    long = "/private" + short
    replay = _replay([
        ToolCall(1, 0, "write_file", {"Path": short, "Content": f"old {long}\n"}),
        ToolCall(1, 1, "Edit", {"file_path": long, "old_string": "old ", "new_string": f"new {short} "}),
        _bash(f'grep -F "new $PWD/file.txt $PWD/file.txt" "{long}" > /dev/null && echo ok', "ok", step=2),
    ])
    assert replay.status == "完成", [(call.detail, call.stderr) for call in replay.calls]
    assert [call.path_replacements for call in replay.calls] == [2, 2, 1]
    assert replay.calls[-1].stdout == "ok\n"
    assert replay.calls[-1].fidelity == "完全一致"


def test_tmp_paths_redirected_into_replay_mirror():
    # 11-27 全量重放：Claude 会话的草稿目录在 /private/tmp/claude-501 下，沙箱拦写，后续脚本全跑不起来。
    tag = f"wspb-audit-test-{uuid.uuid4().hex}"
    pad = f"/private/tmp/{tag}/scratchpad"
    replay = _replay([
        _bash(f"mkdir -p {pad} && cat > {pad}/s.py <<'E'\nprint('hi')\nE\npython3 {pad}/s.py", "hi", step=0),
        _bash(f"cd /tmp/{tag}/scratchpad && python3 s.py", "hi", step=1),
    ])
    assert replay.status == "完成", [(call.detail, call.stderr) for call in replay.calls]
    assert not Path("/private/tmp", tag).exists()
    # 草稿目录里的本地模块也要插桩计数（Claude 会话常把前向写进 common.py 再导入）。
    module = "import numpy as np\ndef f():\n    return np.ones((2, 3)) @ np.ones((3, 4))\n"
    imported = _replay([
        _bash(f"mkdir -p {pad} && cat > {pad}/common.py <<'E'\n{module}E\n", step=0),
        _bash(f"cd {pad} && python3 -c 'from common import f; f()'", step=1),
    ])
    assert imported.status == "完成", [(call.detail, call.stderr) for call in imported.calls]
    assert imported.macs == 24 and imported.function_calls == {"@": 1}
    assert [call.tmp_redirects for call in replay.calls] == [3, 1]
    assert [call.stdout for call in replay.calls] == ["hi\n", "hi\n"]
    mirror = Path("/m") / TMP_MIRROR
    assert _redirect_tmp("/private/tmp/pyenv-sci/bin/python3 /tmp/a", mirror) == (
        f"/private/tmp/pyenv-sci/bin/python3 {mirror}/a", 1,
    )
    assert _redirect_tmp("cd /tmp; ls /tmpfoo /x/tmp/y $HOME/tmp/z", mirror) == (
        f"cd {mirror}; ls /tmpfoo /x/tmp/y $HOME/tmp/z", 1,
    )


def test_exec_of_session_source_is_counted():
    # 11-27 Sonnet 会话用 exec(open('m.py').read()) 加载前向，原插桩一次也没数到。
    module = "import numpy as np\ndef f():\n    return np.ones((2, 3)) @ np.ones((3, 4))\nx = 1\n"
    code = "exec(open('m.py').read())\nf()\nassert x == 1\ndef g():\n    exec('y = np.ones(3) @ np.ones(3)')\ng()\n"
    replay = _replay([
        _bash(f"cat > m.py <<'E'\n{module}E\n", step=0),
        _python(code, step=1),
    ])
    assert replay.status == "完成", [(call.detail, call.stderr) for call in replay.calls]
    assert replay.function_calls == {"@": 2}
    assert replay.macs == 24 + 3


def test_replay_refuses_tmp_workdir_and_redirects_multi_slash():
    # 原工作目录在 /tmp 下时，先改 /tmp 再换工作目录会互相改错（11-27 审查），宁可报错。
    with pytest.raises(ValueError, match="在 /tmp 下"):
        replay_session([], NET, 2, "/tmp/session", interpreter=Path(sys.executable), sandbox=False)
    mirror = Path("/m") / TMP_MIRROR
    assert _redirect_tmp("cat //tmp/a //private//tmp/b //tmp/pyenv-sci/bin/python3", mirror) == (
        f"cat {mirror}/a {mirror}/b //tmp/pyenv-sci/bin/python3", 2,
    )


def test_exec_keeps_caller_future_flags():
    # 原生 exec 字符串继承调用方的 __future__；改写后丢了会让延迟求值的注解报 NameError。
    code = "from __future__ import annotations\nimport numpy as np\nexec('x: Undefined = np.ones(2) @ np.ones(2)')\n"
    replay = _replay([_python(code)])
    assert replay.status == "完成", replay.calls[0].stderr
    assert replay.function_calls == {"@": 1}


def test_count_caveats_listed():
    caveats = classify_method([
        _bash("exec(open('m.py').read())"), _bash("/private/tmp/pyenv-sci/bin/python3 s.py"),
        _bash("python3 -c 'import re; re.compile(1)'; print(evaluate(s)); pd.eval('a')"),
    ], 0)[1].caveats
    assert caveats == {"exec", "绝对路径解释器"}


def test_output_comparison_strips_legacy_header_and_terminal_formatting():
    wrapped = "Created At: t\nCompleted At: t\nCommand exited with code 0.\n\nCommand output:\nA\nB\n"
    assert compare_output("\x1b[31mA\x1b[0m \r\nB", wrapped, agy_command=True) == "完全一致"
    assert compare_output("", "Command exited with code 0.", agy_command=True) == "完全一致"
    assert compare_output("X\nA", "A\nB") == "部分一致"
    assert compare_output("X\nY", "A\nB") == "不一致"


def test_claude_unknown_lowercase_bash_not_executed():
    call = ToolCall(1, 0, "bash", {"command": "echo should-not-run"}, state="ERROR")
    replay = _replay([call])
    assert replay.calls[0].status == "跳过"
    assert replay.calls[0].stdout is None


def test_r45_file_only_weight_sessions_are_audited():
    # 12-02 模拟审稿退回：r=4,5 配对的 S4 读权重会话用 white_tools_file，原先审计只认 white_tools，漏了 12 场。
    import importlib.util
    import pathlib

    path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "audit_tool_sessions.py"
    spec = importlib.util.spec_from_file_location("audit_tool_sessions", path)
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    # 不依赖实验产物也要守住：读权重的两种工具条件都在审计范围里。
    assert {"white_tools", "white_tools_file"} <= audit.TOOL_CONDITIONS
    if not (audit.ROOT / "runs" / "r45pair").is_dir() or not (audit.ROOT / "data" / "plans" / "r45pair.jsonl").is_file():
        pytest.skip("runs/r45pair 或 data/plans/r45pair.jsonl 不在（被 .gitignore 忽略的实验产物），只查了条件集合")
    sessions = audit._selected_sessions("r45pair", set(), None)
    conditions = sorted(session.original["condition"] for session in sessions)
    assert conditions.count("white_tools") == 8
    assert conditions.count("white_tools_file") == 12
    assert "black_tools" not in conditions
