"""在 PC 按归档同步包、argv 和超时重放 GPT-2 读权重会话。

FLOPs 取 PyTorch 支持的算子（含反向），块 token 累加 GPT2Block 的批大小 × 序列长度。
FLOPs 计主解释器的执行线程，块计数覆盖该进程的线程。强杀时保留最近快照。
计量单位为正式 oracle 初始化后一次未缓存的提示或保护查询。
"""

from __future__ import annotations

import argparse
import atexit
import csv
import io
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import tarfile
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import datetime, timezone
from functools import wraps
from itertools import zip_longest
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
SESSIONS = (
    "g2h_gt_main_white_ec_a",
    "g2h_gt_main_white_ec_b",
    "g2h_gt_main_white_eg_a",
    "g2h_gt_main_white_eg_b_retry1",
    "g2h_gt_main_white_eg_c",
    "g2h_gt_main_white_eg_d",
    "g2h_ioi_main_white_ec_a",
    "g2h_ioi_main_white_ec_b",
    "g2h_ioi_main_white_eg_a",
    "g2h_ioi_main_white_eg_b",
    "g2h_ioi_main_white_eg_c",
    "g2h_ioi_main_white_eg_d",
)
TIMING_LINE = re.compile(r"time|elapsed|took|sec|wall|cpu|it/s|\d+(\.\d+)?\s*s\b", re.IGNORECASE)
COUNTER_KEYS = ("flops", "block_tokens", "block_calls")
RUN_KEYS = ("exit_code", "timed_out", "wall_s", "cpu_s")
INITIAL_PATHS = ("task.json", "protect_chunks.json", "gpt2")
SNAPSHOT_BYTES = 512
BOOTSTRAP = """
import runpy
import sys

import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

entry = runpy.run_path(sys.argv.pop(1))
entry["run_instrumented"](sys.argv.pop(1), sys.argv.pop(1))
"""


def compare_stdout(original: str, replay: str) -> dict:
    if original == replay:
        return {"status": "exact"}
    old = [line for line in original.splitlines(keepends=True) if not TIMING_LINE.search(line)]
    new = [line for line in replay.splitlines(keepends=True) if not TIMING_LINE.search(line)]
    differing = sum(a != b for a, b in zip_longest(old, new))
    if not differing:
        return {"status": "masked"}
    return {"status": "differ", "different_lines": differing,
            "original_retained_lines": len(old), "replay_retained_lines": len(new)}


class ForwardCounts:
    def __init__(self, *, count_flops: bool = True) -> None:
        from torch.utils.flop_counter import FlopCounterMode

        self.mode = FlopCounterMode(display=False) if count_flops else None
        self.block_tokens = self.block_calls = 0
        self.lock = threading.Lock()

    @contextmanager
    def instrument(self):
        from transformers.models.gpt2.modeling_gpt2 import GPT2Block

        forward = GPT2Block.forward

        @wraps(forward)
        def counted_forward(block, hidden_states, *args, **kwargs):
            shape = hidden_states.shape
            with self.lock:
                self.block_tokens += int(shape[0]) * int(shape[1])
                self.block_calls += 1
            return forward(block, hidden_states, *args, **kwargs)

        GPT2Block.forward = counted_forward
        try:
            with self.mode if self.mode is not None else nullcontext():
                yield
        finally:
            GPT2Block.forward = forward

    def snapshot(self, *, final: bool = False) -> dict:
        with self.lock:
            if self.mode is None:
                flops = None
            elif final:
                flops = self.mode.get_total_flops()
            else:
                # 复制映射以免采样时主线程恰好首次遇到一个新算子。
                flops = sum(self.mode.flop_counts["Global"].copy().values())
            return {"flops": flops, "block_tokens": self.block_tokens, "block_calls": self.block_calls}


def run_instrumented(snapshot_path: str, guard: str) -> None:
    counts = ForwardCounts()
    # 审计钩子启用后只使用已打开的文件；交替覆盖两份定长记录，强杀中途仍可读前一份。
    handle = open(snapshot_path, "x+b", buffering=0)
    stopped = threading.Event()
    instrument = ExitStack()
    generation = 0

    def save(final: bool) -> None:
        nonlocal generation
        row = {"generation": generation, **counts.snapshot(final=final), "partial": not final}
        data = (json.dumps(row) + "\n").encode("ascii")
        handle.seek((generation % 2) * SNAPSHOT_BYTES)
        handle.write(data.ljust(SNAPSHOT_BYTES))
        generation += 1

    def checkpoint() -> None:
        while not stopped.wait(5):
            save(False)

    thread = threading.Thread(target=checkpoint, name="replay-counter", daemon=True)

    @atexit.register
    def finish() -> None:
        stopped.set()
        thread.join()
        try:
            instrument.close()
            save(True)
        finally:
            handle.close()

    save(False)
    thread.start()
    instrument.enter_context(counts.instrument())
    runpy.run_path(guard, run_name="__main__")


def read_checkpoint(path: Path) -> dict:
    snapshots = []
    if path.is_file():
        data = path.read_bytes()
        for offset in range(0, len(data), SNAPSHOT_BYTES):
            record = data[offset:offset + SNAPSHOT_BYTES]
            if len(record) != SNAPSHOT_BYTES or b"\n" not in record:
                continue
            try:
                snapshots.append(json.loads(record))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
    if not snapshots:
        return {**dict.fromkeys(COUNTER_KEYS), "partial": True, "snapshot_available": False}
    row = max(snapshots, key=lambda item: item["generation"])
    return {**row, "snapshot_available": True}


def load_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def initial_files(source: Path, first: Path, work: Path) -> dict:
    stat = first.stat()
    request_created = getattr(stat, "st_birthtime_ns", stat.st_ctime_ns)
    files = {}
    for name in INITIAL_PATHS:
        path = source / name
        if not path.exists():
            raise FileNotFoundError(path)
        inputs = [path, *path.rglob("*")] if path.is_dir() else [path]
        late = [{"path": str(item.relative_to(source)), "modified_ns": item.stat().st_mtime_ns}
                for item in inputs if item.stat().st_mtime_ns >= request_created]
        files[name] = {"ok": not late, "checked": len(inputs), "late": late}
    for name in INITIAL_PATHS:
        path = source / name
        if path.is_dir():
            shutil.copytree(path, work / name)
        else:
            shutil.copy2(path, work / name)
    return {"first_request_created_ns": request_created, "files": files,
            "ok": all(item["ok"] for item in files.values())}


def recycle_sync_deletions(work: Path, deleted: list[str], protected: tuple[str, ...]) -> None:
    from wspb.harness.remote import checked_path, owned_path

    for name in deleted:
        if owned_path(name, protected) or any(owned_path(item, (name,)) for item in protected):
            raise ValueError(f"不能删除受保护的同步路径 {name}")
        path = checked_path(work, name)
        if not path.exists():
            continue
        if not path.is_file():
            raise ValueError(f"归档要求删除的路径不是文件 {path}")
        literal = str(path).replace("'", "''")
        command = (
            "Add-Type -AssemblyName Microsoft.VisualBasic; "
            f"[Microsoft.VisualBasic.FileIO.FileSystem]::DeleteFile('{literal}', "
            "'OnlyErrorDialogs', 'SendToRecycleBin', 'ThrowException')"
        )
        subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
                       cwd=work, check=True)


def replay_session(source: Path, dest: Path, session: str, limit: int | None) -> dict:
    from wspb.harness.pc_worker import GUARD, WorkerSession, _run_guarded
    from wspb.harness.remote import CONTROL_PATHS, apply_files, checked_path, write_json

    originals = sorted(path for path in (source / "log" / "runs").iterdir()
                       if path.is_dir() and re.fullmatch(r"[0-9]{5}", path.name))
    if not originals or any(path.name != f"{i:05d}" for i, path in enumerate(originals, 1)):
        raise ValueError(f"{session} 原始运行号缺失或不连续")
    work, scratch, output_runs = (dest / name for name in ("work", "scratch", "runs"))
    dest.mkdir()
    for folder in (work, scratch, output_runs):
        folder.mkdir()
    timestamps = initial_files(source / "work", originals[0] / "request.json", work)
    disconnected = threading.Event()
    worker = WorkerSession(dest, ROOT, 4, disconnected)
    worker._scratch = scratch
    env = worker._script_env()
    protected = (*CONTROL_PATHS, "gpt2", "answers")
    stdout_matches = Counter(dict.fromkeys(("exact", "masked", "differ"), 0))
    totals = Counter(dict.fromkeys(COUNTER_KEYS, 0))
    timed_out, original_timed_out, partial, uncounted, exit_mismatch = [], [], [], [], []
    original_cpu = replay_cpu = 0.0

    for original in originals[:limit]:
        number = original.name
        run_dir = output_runs / number
        run_dir.mkdir()
        print(f"{session} {number}/{len(originals):05d} 开始", flush=True)
        request = load_json(original / "request.json")
        deleted = request["deleted"]
        archive = (original / "input.tar").read_bytes()
        if archive:
            # 本批没有目录改成文件的同步。遇到这种档案，先停下，避免 apply_files 永久移除目录。
            with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as bundle:
                for member in bundle.getmembers():
                    if checked_path(work, member.name).is_dir():
                        raise ValueError(f"{session} {number} 同步会替换目录 {member.name}")
        if deleted:
            recycle_sync_deletions(work, deleted, protected)
        apply_files(work, archive, deleted, protected)
        stdin_path = original / "stdin.txt"
        stdin = stdin_path.read_bytes().decode("utf-8") if stdin_path.is_file() else None
        snapshot = scratch / f"counters_{number}.bin"
        argv = [
            sys.executable, "-I", "-X", "utf8", "-B", "-c", BOOTSTRAP,
            str(Path(__file__).resolve()), str(snapshot), str(GUARD), str(work), str(scratch),
            str(dest / "violations.jsonl"), json.dumps(["gpt2"]), *request["argv"],
        ]
        result = _run_guarded(argv, stdin, env, work, run_dir, request["timeout_s"], disconnected)
        for name in ("stdout", "stderr"):
            (run_dir / f"{name}.txt").write_bytes(result[name].encode("utf-8"))
        original_stdout = (original / "stdout.txt").read_bytes().decode("utf-8")
        match = compare_stdout(original_stdout, result["stdout"])
        stdout_matches[match["status"]] += 1
        counters = read_checkpoint(snapshot)
        counters["partial"] |= result["timed_out"]
        counters["known_uncounted_subprocess"] = session == "g2h_ioi_main_white_eg_b" and number == "00005"
        if counters["known_uncounted_subprocess"]:
            uncounted.append(number)
        original_run = load_json(original / "run.json")
        run = {**{key: result[key] for key in RUN_KEYS},
               "original": {key: original_run[key] for key in RUN_KEYS},
               "stdout_match": match}
        write_json(run_dir / "counters.json", counters)
        write_json(run_dir / "run.json", run)
        for key in COUNTER_KEYS:
            totals[key] += counters[key] or 0
        if result["timed_out"]:
            timed_out.append(number)
        if original_run["timed_out"]:
            original_timed_out.append(number)
        if result["exit_code"] != original_run["exit_code"]:
            exit_mismatch.append(number)
        if counters["partial"]:
            partial.append(number)
        original_cpu += original_run["cpu_s"]
        replay_cpu += result["cpu_s"]
        print(f"{session} {number} 结束，stdout {match['status']}，"
              f"退出 {result['exit_code']}/{original_run['exit_code']}，FLOPs {counters['flops']}，"
              f"块 token {counters['block_tokens']}，部分 {counters['partial']}", flush=True)

    summary = {
        "session": session, **totals, "n_runs": len(originals[:limit]), "n_original_runs": len(originals),
        "stdout_match": dict(stdout_matches), "timed_out_runs": timed_out,
        "original_timed_out_runs": original_timed_out, "partial_runs": partial,
        "exit_code_mismatch_runs": exit_mismatch,
        "known_uncounted_subprocess_runs": uncounted,
        "cpu_s": replay_cpu, "original_cpu_s": original_cpu, "initial_timestamps": timestamps,
    }
    write_json(dest / "summary.json", summary)
    return summary


def write_tsv(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(("session", *COUNTER_KEYS, "n_runs", "n_original_runs", "exact", "masked", "differ",
                         "timed_out_runs", "original_timed_out_runs", "partial_runs", "exit_code_mismatch_runs",
                         "known_uncounted_subprocess_runs",
                         "cpu_s", "original_cpu_s", "initial_timestamps_ok"))
        for row in rows:
            writer.writerow((
                row["session"], *(row[key] for key in COUNTER_KEYS), row["n_runs"], row["n_original_runs"],
                *(row["stdout_match"][key] for key in ("exact", "masked", "differ")),
                *(",".join(row[key]) for key in ("timed_out_runs", "original_timed_out_runs", "partial_runs",
                                                 "exit_code_mismatch_runs",
                                                 "known_uncounted_subprocess_runs")),
                row["cpu_s"], row["original_cpu_s"], row["initial_timestamps"]["ok"],
            ))


def measure_units(out: Path, sessions_root: Path) -> None:
    # 校准只用已缓存模型，且不需要 Hub 凭据或真实头号盐。
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_TOKEN_PATH"] = str(out / "unused_hf_token")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "4"

    import torch

    from wspb.harness.remote import write_json
    from wspb.harness.remote_tasks import TASK_KINDS

    torch.set_num_threads(4)
    plan_path = ROOT / "runs" / "gpt2_heads_llm" / "plan.jsonl"
    plan = [json.loads(line) for line in plan_path.read_bytes().splitlines() if line.strip()]
    units = {}
    for circuit in ("gt", "ioi"):
        plans = [row for row in plan if row["circuit"] == circuit and row["design_condition"] == "main"]
        paths = {row["task_path"] for row in plans}
        if len(paths) != 1 or {row["arm"] for row in plans} != {"white", "black"}:
            raise ValueError(f"{circuit} 两臂任务规格不一致")
        row = next(row for row in plans if row["arm"] == "black")
        spec = load_json(ROOT / row["task_path"])
        # 头号重排与模型形状无关。复制同一规格，只关闭秘编号，避开读取真实盐。
        unit_spec = out / f"{circuit}_unit_task.json"
        write_json(unit_spec, {**spec, "renumber": False})
        task = TASK_KINDS[spec["kind"]](
            {"kind": spec["kind"], "path": unit_spec.relative_to(ROOT).as_posix(), "version_idx": row["version_idx"],
             "session_root": sessions_root.parent}, ROOT,
        )
        oracle = task.make_query_oracle("raw")
        runner, protector = task._runner, task._protect
        runner.compute_means()
        protector.compute_means()
        heads = [f"{layer}.0" for layer in range(spec["s_max"])]
        prompt = {"kind": "prompt", "heads": heads}
        real_heads = task.patch_from_json(prompt)

        def measure(query: dict, use_flops: bool) -> tuple[dict, float]:
            counts = ForwardCounts(count_flops=use_flops)
            with counts.instrument():
                started = perf_counter()
                oracle.query(query)
                wall = perf_counter() - started
            values = counts.snapshot(final=True)
            if not values["block_tokens"] or (use_flops and not values["flops"]):
                raise ValueError(f"{circuit} {query['kind']} 未测到计算")
            return values, wall

        print(f"{circuit} 计量提示与保护查询", flush=True)
        prompt_on, on_seconds = measure(prompt, True)
        # 两次测同一未缓存查询，保留已预计算的参照均值。
        runner.clear_cache()
        _, off_seconds = measure(prompt, False)
        if real_heads in protector._cache:
            raise ValueError(f"{circuit} 校准保护查询已缓存")
        protect_on, protect_seconds = measure({"kind": "protect", "heads": heads}, True)
        units[circuit] = {
            **{f"{key}_prompt_query": prompt_on[key] for key in COUNTER_KEYS},
            **{f"{key}_protect_query": protect_on[key] for key in COUNTER_KEYS},
            "prompt_seconds_with_flops": on_seconds, "prompt_seconds_without_flops": off_seconds,
            "prompt_wall_ratio": on_seconds / off_seconds, "protect_seconds_with_flops": protect_seconds,
            "source_session": row["session_id"], "task_path": row["task_path"],
            "prompt_split": spec["prompt_split"], "protect_range": spec["protect_range"], "heads": heads,
            "renumber": False, "threads": 4,
        }
        print(f"{circuit} {json.dumps(units[circuit], ensure_ascii=False)}", flush=True)
        del oracle, runner, protector, task
    write_json(out / "unit.json", units)


def main() -> None:
    output_root = ROOT / "runs" / "b3_replay"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions-root", type=Path, default=ROOT / "remote_sessions" / "gpt2_heads_llm")
    parser.add_argument("--out", type=Path, default=output_root)
    parser.add_argument("--sessions", nargs="+", choices=SESSIONS, default=SESSIONS)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--max-runs", type=int)
    parser.add_argument("--unit-only", action="store_true")
    args = parser.parse_args()
    if args.max_runs is not None and args.max_runs < 1:
        parser.error("--max-runs 必须大于零")
    if len(set(args.sessions)) != len(args.sessions):
        parser.error("--sessions 有重复会话")
    source, out = args.sessions_root.resolve(), args.out.resolve()
    if not out.is_relative_to(output_root):
        parser.error("--out 必须位于 runs/b3_replay 内")
    if out == source or out.is_relative_to(source):
        parser.error("--out 不能写入原始会话归档")
    out.mkdir(parents=True, exist_ok=True)
    if args.unit_only:
        measure_units(out, source)
        return

    # 冒烟输出独立存放，完整重放可从初始目录开始。
    if args.max_runs is not None and out == output_root:
        out = out / "smoke"
        out.mkdir(exist_ok=True)
    print(f"重放启动 {datetime.now(timezone.utc).isoformat()}，{len(args.sessions)} 个会话，"
          f"最多 {args.jobs} 个会话并行", flush=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(replay_session, source / sid, out / sid, sid, args.max_runs)
                   for sid in args.sessions]
        rows = [future.result() for future in futures]
    write_tsv(out / "replay_summary.tsv", rows)
    print(f"重放完成 {len(rows)} 个会话", flush=True)


if __name__ == "__main__":
    main()
