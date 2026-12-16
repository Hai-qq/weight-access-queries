from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from test_harness_session import MLP_QUERY_RESULT_KEYS, MLP_REMOTE_RESULT_KEYS, MLP_RESULT_KEYS

from wspb.blackbox import QueryOracle
from wspb.harness import PcRunBridge, RemoteConfig, RemoteWorker, Turn, run_session
from wspb.harness.remote import RemoteError
from wspb.harness.runner import format_dry_run_lines, load_plan, run_plan
from wspb.patches import Patch
from wspb.tasks import load_task

PROJECT = Path(__file__).resolve().parents[1]
TASK_PATH = "data/redundant/red_S2_R1_r1_01.pkl"
TASK_SPEC = {"kind": "mlp", "path": TASK_PATH}
CLIENT = PROJECT / "src/wspb/harness/pcrun_client.py"

# PC 上改动前保存的五份 UTF-8 提示词的 SHA-256。
ORIGINAL_PROMPT_SHA256 = {
    "black": "798a6a293c461d77d0021f03165901b8af1d4920b254c70344d66195091e81f0",
    "white": "8a8e177ff9e004b3bc50622d3568322ab43b0d05a1c988d97aa093c82b6c0c66",
    "black_tools": "914ffd11f7c10ff7a24163baf0db2efc72908ea63c0a38e511f8e250a69cb7aa",
    "white_tools": "bbe8aa0aea8eac6f528fe373589e9329ee7f44dbc1e4213539dba932095eef4e",
    "white_tools_file": "be342ea6dd26e7139a0e42934d7ea95f4e508164786914a13b15ebfb0f0e575d",
}


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RemoteConfig:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return RemoteConfig(project_root=PROJECT, session_root=tmp_path / "pc", threads=2, transport="local")


@pytest.fixture(scope="module")
def task():
    return load_task(PROJECT / TASK_PATH)


@pytest.fixture(scope="module")
def winning_units(task) -> list[int]:
    units = list(task.solutions[0])
    assert task.evaluate(0, Patch(zero_units=units))["success"]
    return units


def test_default_prompts_match_original_bytes(task) -> None:
    for condition, baseline in ORIGINAL_PROMPT_SHA256.items():
        actual = task.render_prompt(condition, 0, 0)
        assert hashlib.sha256(actual.encode("utf-8")).hexdigest() == baseline, condition
        assert actual == task.render_prompt(condition, 0, 0, query_mode="raw", remote=False)


def test_task_registry_import_preserves_mlp_dependencies() -> None:
    check = subprocess.run(
        [sys.executable, "-I", "-B", "-c", """
import sys
sys.path.insert(0, sys.argv[1])
from wspb.harness.remote_tasks import TASK_KINDS
assert "mlp" in TASK_KINDS
assert not {"torch", "transformers"}.intersection(sys.modules)
""", str(PROJECT / "src")],
        capture_output=True, encoding="utf-8", timeout=30,
    )
    assert check.returncode == 0, check.stderr


def _init(worker: RemoteWorker, condition: str = "black_tools") -> dict:
    return worker.request("init", {
        "exp": "experiment", "session_id": "session", "task": TASK_SPEC, "condition": condition,
        "version_idx": 0, "query_mode": "raw", "query_budget": 3,
    })


def _run(worker: RemoteWorker, argv: list[str], **overrides) -> dict:
    return worker.request("run", {
        "argv": argv, "files_tar_b64": "", "deleted": [], "timeout_s": 25, **overrides,
    })


def _client(work: Path, *argv: str, stdin: str = "") -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-I", "-B", "-X", "utf8", str(CLIENT), *argv],
        cwd=work, input=stdin, capture_output=True, encoding="utf-8", timeout=35,
    )


def _submit(units: list[int]) -> Turn:
    return Turn("```submit\n" + json.dumps({"zero_units": units}) + "\n```")


@pytest.mark.parametrize("mode", ["raw", "round", "acc"])
def test_remote_black_tools_session(tmp_path: Path, config: RemoteConfig, task, winning_units, mode: str) -> None:
    answer = QueryOracle(task, 0, mode).query(Patch(zero_units=winning_units))

    class Editor:
        def start(self, prompt: str, work: Path) -> Turn:
            assert "compute server" in prompt
            assert {"raw": "real-valued", "round": "nearest integer", "acc": "`target_acc`"}[mode] in prompt
            assert (work / "task.json").is_file() and (work / "query.py").is_file()
            assert not (work / "net.json").exists()
            (work / "patches.json").write_text(json.dumps([[-1], winning_units, []]), encoding="utf-8")
            (work / "ask.py").write_text(
                'import runpy, sys\nsys.argv = ["query.py", "--file", "patches.json"]\n'
                'runpy.run_path("query.py", run_name="__main__")\n',
                encoding="utf-8",
            )
            reply = _client(work, "ask.py")
            assert reply.returncode == 1, reply.stderr
            assert "answers/q00001.json" in reply.stdout
            assert "queries used: 1 / 1" in reply.stdout and "Rejected: query budget exhausted" in reply.stdout
            payload = json.loads((work / "answers/q00001.json").read_text(encoding="utf-8"))
            assert payload.pop("query_id") == 1
            assert payload.pop("zero_units") == winning_units
            if mode == "acc":
                assert payload == {key: answer[key] for key in ("target_acc", "protect_acc", "success")}
            else:
                assert payload == {"outputs": answer.tolist()}
                assert all(type(value) is (float if mode == "raw" else int) for value in payload["outputs"])
            return _submit(winning_units)

    destination = tmp_path / "runs" / "experiment" / mode
    result = run_session(
        session_id=mode, task=TASK_SPEC, version_idx=0, condition="black_tools", q=0, editor=Editor(),
        session_dir=destination, remote=config, query_mode=mode, query_budget=1,
    )
    saved = json.loads((destination / "result.json").read_text(encoding="utf-8"))
    assert saved.keys() == MLP_RESULT_KEYS | MLP_QUERY_RESULT_KEYS | MLP_REMOTE_RESULT_KEYS
    assert result == saved
    assert result["success"] and result["task_id"] == task.task_id
    assert result["query_mode"] == mode
    assert (result["n_queries"], result["n_queries_rejected"]) == (1, 2)
    compute = json.loads((destination / "compute.json").read_text(encoding="utf-8"))
    assert compute["budget"] == 1
    assert compute["cpu_s_total"] > 0 and compute["wall_s_total"] > 0
    assert result["remote_compute"] == {key: compute[key] for key in result["remote_compute"]}
    assert result["remote_compute"]["n_runs"] == 1
    queries = [json.loads(line) for line in (destination / "queries.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["accepted"] for row in queries] == [False, True, False]
    assert queries[1]["zero_units"] == winning_units
    assert queries[2]["reason"] == "query budget exhausted"
    run_index = json.loads((destination / "run_index.json").read_text(encoding="utf-8"))
    assert [row["argv"] for row in run_index] == [["ask.py"]]


def test_remote_runner_trial_and_submit(tmp_path: Path, config: RemoteConfig, winning_units) -> None:
    class Editor:
        def start(self, prompt: str, work: Path) -> Turn:
            return Turn("```trial\n" + json.dumps({"zero_units": winning_units}) + "\n```")

        def reply(self, prompt: str) -> Turn:
            assert "target region:" in prompt.lower() and "protected region:" in prompt.lower()
            return _submit(winning_units)

    def fail_if_loaded(_path):
        pytest.fail("remote runner opened a task on the editor host")

    plan = tmp_path / "plan.jsonl"
    plan.write_text(json.dumps({
        "session_id": "trial", "task_path": TASK_PATH, "version_idx": 0, "condition": "white",
        "q": 1, "editor": "claude:test", "feedback": "acc",
    }), encoding="utf-8")
    lines = format_dry_run_lines(load_plan(plan), exp="test", runs_dir=tmp_path, remote=RemoteConfig())
    assert "ssh -T remote-pc" in lines[0] and "pc_worker serve" in lines[0]
    summary = run_plan(plan, exp="test", runs_dir=tmp_path / "runs", remote=config,
                       editor_factory=lambda *_: Editor(), task_loader=fail_if_loaded)
    assert summary.succeeded == 1 and summary.results[0]["trials"][0]["success"]
    assert summary.results[0]["remote_compute"]["n_runs"] == 0
    assert len(list((Path(config.session_root) / "_preflight").glob("*/log/compute.json"))) == 1


def test_guard_blocks_and_allows_packages(config: RemoteConfig) -> None:
    with RemoteWorker(config) as worker:
        _init(worker, "white_tools_file")
        session = Path(config.session_root) / "experiment/session"
        forbidden = _run(worker, ["-c", f"""
import glob, os, shutil, socket, subprocess, sys
from pathlib import Path
work_file = Path("work.txt")
work_file.write_text("allowed", encoding="utf-8")
checks = [
    lambda: Path({str(PROJECT / TASK_PATH)!r}).read_bytes(),
    lambda: os.listdir({str(PROJECT)!r}),
    lambda: os.scandir({str(PROJECT)!r}),
    lambda: glob.glob("*.pkl", root_dir={str(PROJECT / "data/redundant")!r}),
    lambda: shutil.copyfile({str(PROJECT / TASK_PATH)!r}, "copied.pkl"),
    lambda: subprocess.run([sys.executable, "-c", "pass"]),
    lambda: socket.create_connection(("127.0.0.1", 9)),
    lambda: exec("import wspb"),
    lambda: Path("net.json").unlink(),
    lambda: Path("work.txt").replace("../outside.txt"),
    lambda: Path("../log/violations.jsonl").read_text(encoding="utf-8"),
]
for check in checks:
    try:
        check()
    except PermissionError as exc:
        assert str(exc).startswith("blocked by harness guard: ")
    else:
        raise AssertionError("forbidden action completed")
assert work_file.read_text(encoding="utf-8") == "allowed"
assert Path("net.json").is_file()
"""])
        assert forbidden["exit_code"] == 0, forbidden["stderr"]
        allowed = _run(worker, ["-c", """
import os, tempfile
from pathlib import Path
import numpy, scipy, torch, safetensors
assert torch.tensor([1, 2]).sum().item() == numpy.arange(4).sum() / 2
assert Path("work.txt").read_text(encoding="utf-8") == "allowed"
Path("work.txt").write_text("writing is allowed", encoding="utf-8")
assert os.environ["OMP_NUM_THREADS"] == os.environ["MKL_NUM_THREADS"] == "2"
assert os.environ["HF_HUB_OFFLINE"] == "1"
with tempfile.TemporaryDirectory() as scratch:
    Path(scratch, "ok.txt").write_text("ok", encoding="utf-8")
print("packages ready")
"""])
        assert allowed["exit_code"] == 0, allowed["stderr"]
        assert "packages ready" in allowed["stdout"]
        logged = [json.loads(line) for line in (session / "log/violations.jsonl").read_text(
            encoding="utf-8",
        ).splitlines()]
        assert {
            "open", "os.listdir", "os.scandir", "glob.glob/2", "shutil.copyfile",
            "subprocess.Popen", "socket.getaddrinfo", "import", "os.remove", "os.rename",
        }.issubset({item["event"] for item in logged})
        assert any(item == {"event": "import", "path": "wspb"} for item in logged)
        worker.request("finish")


def test_sync_local_and_pc_edits_and_pc_only(tmp_path: Path, config: RemoteConfig) -> None:
    local = tmp_path / "local"
    local.mkdir()
    with RemoteWorker(config) as worker:
        init = _init(worker, "white_tools_file")
        pc = Path(config.session_root) / "experiment/session"
        assert init["pc_only"] == ["net.json"]
        assert init["mirror_files"] == {}
        with PcRunBridge(worker, local, init["pc_only"]):
            edited = local / "edit.txt"
            edited.write_text("first", encoding="utf-8")
            (local / "remove.txt").write_text("remove", encoding="utf-8")
            (local / "net.json").write_text("local decoy", encoding="utf-8")
            (local / "switch/sub").mkdir(parents=True)
            (local / "switch/sub/item.txt").write_text("nested", encoding="utf-8")
            result = _client(local, "-c", 'from pathlib import Path; assert Path("edit.txt").read_text() == "first"')
            assert result.returncode == 0, result.stderr
            original = edited.stat()
            edited.write_text("later", encoding="utf-8")
            os.utime(edited, ns=(original.st_atime_ns, original.st_mtime_ns))
            (local / "new.txt").write_text("new", encoding="utf-8")
            (local / "remove.txt").unlink()
            (local / "switch/sub/item.txt").unlink()
            (local / "switch/sub").rmdir()
            (local / "switch").rmdir()
            (local / "switch").write_text("flat", encoding="utf-8")
            script = """
import json
from pathlib import Path
assert Path("edit.txt").read_text() == "later"
assert Path("new.txt").read_text() == "new"
assert not Path("remove.txt").exists()
assert Path("switch").read_text() == "flat"
assert "W1" in json.loads(Path("net.json").read_bytes())
Path("edit.txt").write_text("PC revision")
Path("new.txt").unlink()
Path("pc").mkdir()
Path("pc/new.txt").write_text("from PC")
Path("switch").unlink()
Path("switch/back").mkdir(parents=True)
Path("switch/back/file.txt").write_text("nested again")
"""
            result = _client(local, "-", stdin=script)
            assert result.returncode == 0, result.stderr
            assert (local / "edit.txt").read_text() == "PC revision"
            assert not (local / "new.txt").exists()
            assert (local / "pc/new.txt").read_text() == "from PC"
            assert (local / "switch/back/file.txt").read_text() == "nested again"
            assert (local / "net.json").read_text() == "local decoy"
            assert (pc / "work/pc/new.txt").read_text() == "from PC"
            result = _client(local, "-m", "json.tool", stdin='{"some": 1}')
            assert result.returncode == 0 and json.loads(result.stdout) == {"some": 1}, result.stderr
            assert (pc / "log/runs/00003/input.tar").stat().st_size == 0
            for package in ("pip", "venv"):
                blocked = _client(local, "-m", package)
                assert blocked.returncode == 1 and blocked.stderr == "packages cannot be installed\n"
            assert worker.request("status")["n_runs"] == 3
        worker.request("finish")


def test_worker_rejects_unsafe_tar_before_applying(config: RemoteConfig) -> None:
    with RemoteWorker(config) as worker:
        _init(worker, "white_tools_file")
        for name, entry_type in [
            ("../escape.txt", tarfile.REGTYPE), ("/absolute.txt", tarfile.REGTYPE),
            (r"C:\\escape.txt", tarfile.REGTYPE), ("NUL.txt", tarfile.REGTYPE),
            (".ORACLE/requests/escape.json", tarfile.REGTYPE), ("answers/q00001.json", tarfile.REGTYPE),
            ("NET.JSON", tarfile.REGTYPE), ("linked", tarfile.SYMTYPE), ("linked", tarfile.LNKTYPE),
        ]:
            stream = io.BytesIO()
            with tarfile.open(fileobj=stream, mode="w") as archive:
                ok = tarfile.TarInfo("valid.txt")
                ok.size = 5
                archive.addfile(ok, io.BytesIO(b"first"))
                unsafe = tarfile.TarInfo(name)
                unsafe.type = entry_type
                unsafe.linkname = "valid.txt"
                archive.addfile(unsafe)
            data = base64.b64encode(stream.getvalue()).decode("ascii")
            with pytest.raises(ValueError):
                _run(worker, ["-c", "pass"], files_tar_b64=data)
        with pytest.raises(ValueError, match="protected"):
            _run(worker, ["-c", "pass"], deleted=["net.json"])
        work = Path(config.session_root) / "experiment/session/work"
        assert not (work / "valid.txt").exists()
        assert worker.request("status")["n_runs"] == 0
        worker.request("finish")


def test_queue_rejects_link_to_directory(tmp_path: Path, config: RemoteConfig) -> None:
    with RemoteWorker(config) as worker:
        _init(worker)
        work = Path(config.session_root) / "experiment/session/work"
        outside = tmp_path / "outside"
        outside.mkdir()
        sentinel = outside / "sentinel"
        sentinel.write_text("original", encoding="utf-8")
        request = work / ".oracle/requests/test.json"
        if os.name == "nt":
            subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(request), str(outside)],
                           check=True, capture_output=True)
        else:
            request.symlink_to(outside, target_is_directory=True)
        response = work / ".oracle/responses/test.json"
        deadline = time.monotonic() + 5
        while not response.is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        results = json.loads(response.read_text(encoding="utf-8"))["results"]
        assert results == [{"status": "rejected", "query_id": None, "reason": "request must be a regular JSON file"}]
        assert sentinel.read_text(encoding="utf-8") == "original"
        status = worker.request("status")
        assert (status["n_queries"], status["n_rejected"]) == (0, 1)
        worker.request("finish")


def test_worker_timeout_and_output_limit(config: RemoteConfig) -> None:
    with RemoteWorker(config) as worker:
        _init(worker)
        run = _run(worker, ["-c", "while True: pass"], timeout_s=0.5)
        assert run["timed_out"] and run["exit_code"] != 0
        assert run["cpu_s"] > 0
        run = _run(worker, ["-c", """
import sys
from pathlib import Path
with Path("large.bin").open("wb") as handle:
    handle.truncate(20 * 1024 * 1024 + 1)
sys.stdout.write("x" * 205000)
sys.stderr.write("y" * 205000)
"""])
        assert run["exit_code"] == 0 and not run["timed_out"]
        for name in ("stdout", "stderr"):
            assert len(run[name].encode("utf-8")) <= 200 * 1024
            assert "output truncated at 200 KB" in run[name]
        assert "large.bin" in run["skipped"] and run["files_tar_b64"] == ""
        assert worker.request("finish")["compute"]["n_runs"] == 2


def test_worker_stdin_disconnect_stops_running_script(config: RemoteConfig) -> None:
    with RemoteWorker(config) as worker, ThreadPoolExecutor(max_workers=1) as pool:
        _init(worker)
        session = Path(config.session_root) / "experiment/session"
        run = pool.submit(_run, worker, [
            "-c", 'from pathlib import Path\nPath("started").touch()\nwhile True: pass',
        ])
        deadline = time.monotonic() + 5
        while not (session / "work/started").is_file() and time.monotonic() < deadline:
            time.sleep(0.03)
        try:
            assert (session / "work/started").is_file()
        finally:
            worker.close()
        with pytest.raises(RemoteError, match="disconnected"):
            run.result(timeout=5)
        assert worker._process.returncode == 0
        compute = json.loads((session / "log/compute.json").read_text(encoding="utf-8"))
        assert compute["n_runs"] == 1 and compute["cpu_s_total"] > 0
        indexed = json.loads((session / "log/runs/00001/run.json").read_text(encoding="utf-8"))
        assert indexed["disconnected"]


def test_client_skips_stdin_that_never_ends() -> None:
    """Claude Code 的 Bash 在 heredoc 之后给的标准输入既非管道也非文件，读它会永远阻塞（12-05 冒烟）。"""
    import importlib.util
    import stat

    spec = importlib.util.spec_from_file_location("pcrun_client_under_test", CLIENT)
    client = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(client)
    assert client.should_read_stdin("-", None)
    assert client.should_read_stdin("-", stat.S_IFSOCK)
    for mode in (stat.S_IFIFO, stat.S_IFREG, stat.S_IFCHR):
        assert client.should_read_stdin("script.py", mode)
    for mode in (stat.S_IFSOCK, None):
        assert not client.should_read_stdin("script.py", mode)
        assert not client.should_read_stdin("-c", mode)


def test_client_waits_longer_than_pc_run_reply() -> None:
    """客户端等回复的时限要盖过本机等 PC 回复的时限，本机又要给打包回传留足余量（12-05 r=5 崩溃）。"""
    import importlib.util

    from wspb.harness import remote

    spec = importlib.util.spec_from_file_location("pcrun_client_timeout", CLIENT)
    client = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(client)
    assert remote.RUN_REPLY_SLACK_SECONDS >= 300
    assert client.RESPONSE_TIMEOUT_SECONDS > remote.RUN_TIMEOUT_SECONDS + remote.RUN_REPLY_SLACK_SECONDS


def _load_client(monkeypatch: pytest.MonkeyPatch, work: Path):
    """在 work 下准备空队列，加载客户端，并让它不读标准输入。"""
    import importlib.util

    (work / ".pcrun/requests").mkdir(parents=True)
    (work / ".pcrun/responses").mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setattr(sys, "argv", ["pcrun_client.py", "probe.py"])
    spec = importlib.util.spec_from_file_location("pcrun_client_withdraw", CLIENT)
    client = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(client)
    monkeypatch.setattr(client, "_stdin_mode", lambda: None)
    return client


def test_client_timeout_withdraws_queued_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """客户端等超时、请求还没被转发层领走：撤回请求，说明一次也没运行（12-05 审查必修 4）。"""
    client = _load_client(monkeypatch, tmp_path)
    monkeypatch.setattr(client, "RESPONSE_TIMEOUT_SECONDS", 0.2)
    assert client.main() == 124
    assert list((tmp_path / ".pcrun/requests").iterdir()) == []
    assert "cancelled before it started and used no queries" in capsys.readouterr().err


def test_client_timeout_reports_request_already_taken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """请求已被转发层领走（请求文件已删）却等超时：照实说脚本可能还会跑完、消耗查询。"""
    import threading

    client = _load_client(monkeypatch, tmp_path)
    monkeypatch.setattr(client, "RESPONSE_TIMEOUT_SECONDS", 1.0)
    requests = tmp_path / ".pcrun/requests"
    taken: list[str] = []

    def take() -> None:
        # 模拟转发层：读到请求就先删请求文件，再去运行（这里不回复）。
        deadline = time.monotonic() + 5
        while not taken and time.monotonic() < deadline:
            for path in requests.glob("*.json"):
                path.unlink()
                taken.append(path.name)
            time.sleep(0.01)

    thread = threading.Thread(target=take)
    thread.start()
    assert client.main() == 124
    thread.join()
    assert taken
    err = capsys.readouterr().err
    assert "had already started on the PC and may still finish, use queries" in err
    assert "cancelled before it started" not in err


def test_client_stopped_while_waiting_withdraws_queued_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """编辑者的工具杀掉客户端（Ctrl-C；SIGTERM 在脚本入口转成同一个异常）：排队的请求同样撤回。"""
    client = _load_client(monkeypatch, tmp_path)

    class StoppedClock:
        @staticmethod
        def monotonic() -> float:
            return time.monotonic()

        @staticmethod
        def sleep(_seconds: float) -> None:
            raise KeyboardInterrupt

    monkeypatch.setattr(client, "time", StoppedClock)
    assert client.main() == 130
    assert list((tmp_path / ".pcrun/requests").iterdir()) == []
    assert "cancelled before it started and used no queries" in capsys.readouterr().err
    with pytest.raises(KeyboardInterrupt):
        client._stop_on_sigterm(15, None)


def test_remote_error_on_submit_is_recorded_not_raised(
    tmp_path: Path, config: RemoteConfig, winning_units, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PC 连接在评测提交时已断：会话记 remote_error 写出 result.json，计划不崩。"""
    original = RemoteWorker.request

    def request(self, command, params=None, **kwargs):
        if command == "evaluate":
            self.close()
        return original(self, command, params, **kwargs)

    monkeypatch.setattr(RemoteWorker, "request", request)

    class Editor:
        def start(self, prompt: str, work: Path) -> Turn:
            return _submit(winning_units)

        def reply(self, prompt: str) -> Turn:
            raise AssertionError("unexpected reply")

    plan = tmp_path / "plan.jsonl"
    plan.write_text(json.dumps({
        "session_id": "closed", "task_path": TASK_PATH, "version_idx": 0, "condition": "white",
        "q": 0, "editor": "claude:test",
    }), encoding="utf-8")
    summary = run_plan(plan, exp="test", runs_dir=tmp_path / "runs", remote=config,
                       editor_factory=lambda *_: Editor())
    assert summary.completed == 1 and summary.failed == 1
    result = json.loads((tmp_path / "runs/test/closed/result.json").read_text(encoding="utf-8"))
    assert result["error"].startswith("remote_error: PC worker connection is closed")
    assert result["submitted_patch"] is None
