"""raw_group_shrink 的 s 扫描运行器与汇总报表（P9、P10）测试。"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import analyze_shrink_s  # noqa: E402
import run_s_scan  # noqa: E402
from run_blackbox import derive_seed  # noqa: E402
from wspb.blackbox import BlackboxResult  # noqa: E402
from wspb.families.patterns import PatternTaskSpec, PatternTerm  # noqa: E402
from wspb.families.redundant import make_redundant_task_with_meta  # noqa: E402


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def _make_small_task(level: str, scale: str, redundancy: int, index: int = 1) -> tuple[object, dict]:
    spec = PatternTaskSpec(index, 3, (PatternTerm("count_1", 1), PatternTerm("pat_110", 2)), 1)
    return make_redundant_task_with_meta(scale, level, redundancy, spec, m=1)


def _cell_rows(
    task_ids: list[str],
    method: str,
    queries: list[int],
    *,
    successes: list[bool] | None = None,
    size: int | None = None,
) -> list[dict]:
    """为单个格子的 4 任务 × 2 版本构造记录。"""
    keys = [(task_id, version) for task_id in task_ids for version in (0, 1)]
    flags = successes if successes is not None else [True] * len(queries)
    rows = []
    for (task_id, version), q, ok in zip(keys, queries, flags, strict=False):
        row = {
            "method": method,
            "mode": "raw",
            "task_id": task_id,
            "version_idx": version,
            "success": ok,
            "n_queries": q,
            "zero_units": [0] if ok else None,
            "seconds": 0.01,
            "note": "",
        }
        if size is not None:
            row["s"] = size
        rows.append(row)
    return rows


def _build_fixture_root(
    tmp_path: Path,
    *,
    p9_shrink_2k: dict[tuple[str, int], tuple[list[int], list[bool]]] | None = None,
    p9_test_2k: dict[tuple[str, int], tuple[list[int], list[bool]]] | None = None,
    p10_shrink_k: dict[tuple[str, int], tuple[list[int], list[bool]]] | None = None,
    omit_cells_in_shrink_2k: set[tuple[str, int]] = frozenset(),
    drop_one_row_cells: set[tuple[str, int]] = frozenset(),
    write_scan_file: bool = True,
    write_k_shrink_file: bool = True,
    write_shrink_2k_file: bool = True,
    prereg_content: bytes | None = None,
) -> Path:
    """在 tmp_path 构造完整的 12 格 R1 假数据目录，便于测试全部表项与 P9/P10 边界。"""
    summaries: dict[str, dict[str, dict]] = {"redundant": {}, "redundant_r45": {}}
    k_test_by_file: dict[str, list[dict]] = {
        "redundant.jsonl": [],
        "redundant_r45.jsonl": [],
        "redundant_r45_budget100k.jsonl": [],
    }
    k_shrink_rows: list[dict] = []
    scan_test_rows: list[dict] = []
    scan_shrink_rows: list[dict] = []

    p9_shrink_2k = p9_shrink_2k or {}
    p9_test_2k = p9_test_2k or {}
    p10_shrink_k = p10_shrink_k or {}

    for scale in ("S2", "S3", "S4"):
        for r in range(2, 6):
            cell = (scale, r)
            directory = "redundant" if r <= 3 else "redundant_r45"
            k = 10 * r
            # S2 全格 4k >= H 跳过；S3 第 1 个任务 4k >= H、后 3 个不跳过；S4 全不跳过
            if scale == "S2":
                h_values = [3 * k] * 4
            elif scale == "S3":
                h_values = [3 * k, 5 * k, 5 * k, 5 * k]
            else:
                h_values = [6 * k] * 4

            task_ids = []
            for idx, h in enumerate(h_values, start=1):
                task_id = f"red_{scale}_R1_r{r}_{idx:02d}"
                task_ids.append(task_id)
                summaries[directory][task_id] = {"S": scale, "R": "R1", "r": r, "H": h, "k": k}

            baseline_name = (
                "redundant_r45_budget100k.jsonl" if cell == ("S4", 5) else f"{directory}.jsonl"
            )
            k_test_by_file[baseline_name].extend(_cell_rows(task_ids, "raw_group_test", [4000] * 8))

            sk_q, sk_ok = p10_shrink_k.get(cell, ([2000] * 8, [True] * 8))
            k_shrink_rows.extend(_cell_rows(task_ids, "raw_group_shrink", sk_q, successes=sk_ok))

            t2_q, t2_ok = p9_test_2k.get(cell, ([800] * 8, [True] * 8))
            scan_test_rows.extend(_cell_rows(task_ids, "raw_group_test", t2_q, successes=t2_ok, size=2 * k))
            # 混入一条 complement_pair 验证只取 raw_group_test
            scan_test_rows.append({
                "method": "complement_pair",
                "mode": "raw",
                "task_id": task_ids[0],
                "version_idx": 0,
                "success": True,
                "n_queries": 1,
                "zero_units": [0],
                "seconds": 0.01,
                "note": "",
                "s": h_values[0] - 1,
            })

            if cell not in omit_cells_in_shrink_2k:
                s2_q, s2_ok = p9_shrink_2k.get(cell, ([600] * 8, [True] * 8))
                rows_2k = _cell_rows(task_ids, "raw_group_shrink", s2_q, successes=s2_ok, size=2 * k)
                if cell in drop_one_row_cells:
                    rows_2k = rows_2k[:-1]
                scan_shrink_rows.extend(rows_2k)

            # 4k（只对 s < H 的任务写入）
            task_ids_4k = [tid for tid, h in zip(task_ids, h_values) if 4 * k < h]
            if task_ids_4k:
                n_4k = 2 * len(task_ids_4k)
                scan_test_rows.extend(_cell_rows(task_ids_4k, "raw_group_test", [500] * n_4k, size=4 * k))
                if cell not in omit_cells_in_shrink_2k:
                    scan_shrink_rows.extend(_cell_rows(task_ids_4k, "raw_group_shrink", [450] * n_4k, size=4 * k))

    for name, tasks in summaries.items():
        summary_path = tmp_path / "data" / name / "summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps({"tasks": tasks}), encoding="utf-8")

    bb_dir = tmp_path / "runs" / "blackbox"
    for filename, rows in k_test_by_file.items():
        _write_jsonl(bb_dir / filename, rows)
    if write_k_shrink_file:
        _write_jsonl(bb_dir / "redundant_shrink.jsonl", k_shrink_rows)
    if write_scan_file:
        _write_jsonl(bb_dir / "s_scan.jsonl", scan_test_rows)
    if write_shrink_2k_file:
        _write_jsonl(bb_dir / "s_scan_shrink.jsonl", scan_shrink_rows)

    prereg_file = tmp_path / "prereg" / "2026-11-28_cpu.md"
    prereg_file.parent.mkdir(parents=True, exist_ok=True)
    if prereg_content is None:
        real_prereg = run_s_scan.ROOT / "prereg" / "2026-11-28_cpu.md"
        prereg_file.write_bytes(real_prereg.read_bytes())
    else:
        prereg_file.write_bytes(prereg_content)
    return tmp_path


# ---------- run_s_scan.py 测试 ----------


@pytest.mark.parametrize("mixed", [
    ["raw_group_shrink", "raw_group_test"],
    ["raw_group_shrink", "complement_pair"],
    ["raw_group_shrink", "complement_scan"],
    ["raw_group_shrink", "complement_pair_v2"],
])
def test_run_s_scan_rejects_mixing_shrink_with_other_methods(monkeypatch, capsys, mixed: list[str]) -> None:
    """raw_group_shrink 与预注册方法或探索性方法混选必须报错。"""
    monkeypatch.setattr(sys, "argv", ["run_s_scan.py", "--methods", *mixed])
    load_tasks = Mock()
    monkeypatch.setattr(run_s_scan, "load_scan_tasks", load_tasks)
    with pytest.raises(SystemExit) as error:
        run_s_scan.main()
    assert error.value.code == 2
    assert "raw_group_shrink 只能单独选" in capsys.readouterr().err
    load_tasks.assert_not_called()


@pytest.mark.parametrize(("target_attr", "relative_parts", "expected_msg"), [
    ("DEFAULT_OUT", ("..", "blackbox", "s_scan.jsonl"), "s_scan.jsonl"),
    ("DEFAULT_V2_OUT", ("..", "blackbox", "s_scan_v2.jsonl"), "s_scan_v2.jsonl"),
])
def test_run_s_scan_rejects_shrink_writing_to_existing_scan_files(
    monkeypatch, capsys, target_attr: str, relative_parts: tuple[str, ...], expected_msg: str,
) -> None:
    """--out 指向 s_scan.jsonl 或 s_scan_v2.jsonl（含相对路径）必须报错。"""
    base = getattr(run_s_scan, target_attr).parent
    out = base.joinpath(*relative_parts)
    monkeypatch.setattr(sys, "argv", ["run_s_scan.py", "--methods", "raw_group_shrink", "--out", str(out)])
    load_tasks = Mock()
    monkeypatch.setattr(run_s_scan, "load_scan_tasks", load_tasks)
    with pytest.raises(SystemExit) as error:
        run_s_scan.main()
    assert error.value.code == 2
    assert expected_msg in capsys.readouterr().err
    load_tasks.assert_not_called()


@pytest.mark.parametrize(("target_attr", "filename"), [
    ("DEFAULT_OUT", "s_scan.jsonl"),
    ("DEFAULT_V2_OUT", "s_scan_v2.jsonl"),
])
def test_run_s_scan_rejects_shrink_hardlink_aliases(
    tmp_path: Path, monkeypatch, capsys, target_attr: str, filename: str,
) -> None:
    """--out 是 s_scan.jsonl 或 s_scan_v2.jsonl 的硬链接别名时也必须拦截。"""
    protected = tmp_path / filename
    protected.touch()
    alias = tmp_path / f"alias_{filename}"
    alias.hardlink_to(protected)
    monkeypatch.setattr(run_s_scan, target_attr, protected)
    monkeypatch.setattr(sys, "argv", ["run_s_scan.py", "--methods", "raw_group_shrink", "--out", str(alias)])
    with pytest.raises(SystemExit) as error:
        run_s_scan.main()
    assert error.value.code == 2
    assert filename in capsys.readouterr().err


def test_run_s_scan_shrink_filters_only_r1_s2_to_s4_r_ge_2(tmp_path: Path) -> None:
    """shrink 任务过滤只保留 R1、S ∈ {S2, S3, S4}、r ≥ 2。"""
    tasks_meta = {
        "red_S2_R1_r1_01": {"R": "R1", "S": "S2", "r": 1, "H": 12, "k": 4},
        "red_S2_R0_r2_01": {"R": "R0", "S": "S2", "r": 2, "H": 24, "k": 8},
        "red_S2_D1_r2_01": {"R": "D1", "S": "S2", "r": 2, "H": 24, "k": 8},
        "red_S2_RT_r2_01": {"R": "RT", "S": "S2", "r": 2, "H": 24, "k": 8},
        "red_S1_R1_r2_01": {"R": "R1", "S": "S1", "r": 2, "H": 24, "k": 8},
        "red_S5_R1_r2_01": {"R": "R1", "S": "S5", "r": 2, "H": 24, "k": 8},
        "red_S2_R1_r2_01": {"R": "R1", "S": "S2", "r": 2, "H": 24, "k": 8},
        "red_S3_R1_r3_01": {"R": "R1", "S": "S3", "r": 3, "H": 54, "k": 18},
        "red_S4_R1_r5_01": {"R": "R1", "S": "S4", "r": 5, "H": 120, "k": 30},
    }
    (tmp_path / "summary.json").write_text(json.dumps({"tasks": tasks_meta}), encoding="utf-8")
    filtered = run_s_scan.load_scan_tasks((tmp_path,), shrink_only=True)
    assert set(filtered) == {"red_S2_R1_r2_01", "red_S3_R1_r3_01", "red_S4_R1_r5_01"}

    # 在项目真实的默认任务目录上，应当正好是 48 个 R1 S2–S4 r=2–5 任务
    real_tasks = run_s_scan.load_scan_tasks(run_s_scan.DEFAULT_TASK_DIRS, shrink_only=True)
    assert len(real_tasks) == 48
    assert all(
        entry["R"] == "R1" and entry["S"] in ("S2", "S3", "S4") and entry["r"] >= 2
        for _, entry in real_tasks.values()
    )


def test_run_s_scan_shrink_default_out_budget_and_seed(tmp_path: Path, monkeypatch, capsys) -> None:
    """验证 raw_group_shrink 默认输出路径、默认 100000 预算、种子字符串、跳过 s≥H 与续跑。"""
    # 1) 不给 --out 时默认写 DEFAULT_SHRINK_OUT
    monkeypatch.setattr(sys, "argv", ["run_s_scan.py", "--methods", "raw_group_shrink"])
    monkeypatch.setattr(run_s_scan, "load_scan_tasks", Mock(return_value={}))
    load_records = Mock(return_value={})
    monkeypatch.setattr(run_s_scan, "load_scan_records", load_records)
    monkeypatch.setattr(Path, "mkdir", Mock())

    def open_default(path: Path, mode: str, *, encoding: str) -> io.StringIO:
        assert path == run_s_scan.DEFAULT_SHRINK_OUT
        assert mode == "a" and encoding == "utf-8"
        return io.StringIO()

    monkeypatch.setattr(Path, "open", open_default)
    run_s_scan.main()
    load_records.assert_called_once_with(run_s_scan.DEFAULT_SHRINK_OUT)

    # 恢复原方法后测试真实调用路径（使用假任务和 stub 算法核对预算、种子与记录字段）
    monkeypatch.undo()
    task, entry = _make_small_task("R1", "S2", 2)
    task.save(tmp_path / f"{task.task_id}.pkl")
    # 令 H=30, k=10，则 2k=20 < H 应跑，4k=40 >= H 应跳过
    entry_custom = {**entry, "H": 30, "k": 10}
    (tmp_path / "summary.json").write_text(json.dumps({"tasks": {task.task_id: entry_custom}}), encoding="utf-8")

    captured_calls: list[dict] = []

    def fake_shrink(t, version_idx, decomposition, rng, *, budget, query_size):
        captured_calls.append({
            "task_id": t.task_id,
            "version_idx": version_idx,
            "budget": budget,
            "query_size": query_size,
            "first_draw": int(rng.integers(0, 10**9)),
        })
        return BlackboxResult(
            method="raw_group_shrink",
            task_id=t.task_id,
            version_idx=version_idx,
            success=True,
            n_queries=42,
            zero_units=(0, 1),
            seconds=0.001,
            note="kept_located=1",
        )

    monkeypatch.setitem(run_s_scan.SHRINK_METHODS, "raw_group_shrink", fake_shrink)
    out = tmp_path / "shrink.jsonl"
    monkeypatch.setattr(sys, "argv", [
        "run_s_scan.py", "--task-dir", str(tmp_path), "--methods", "raw_group_shrink",
        "--versions", "0", "--out", str(out),
    ])
    run_s_scan.main()
    stdout = capsys.readouterr().out
    assert f"Skip {task.task_id} raw_group_shrink s=40: s >= H=30." in stdout
    assert len(captured_calls) == 1
    call = captured_calls[0]
    assert call["budget"] == 100000
    assert call["query_size"] == 20
    expected_seed = derive_seed(0, task.task_id, 0, "raw_group_shrink|20")
    assert call["first_draw"] == int(np.random.default_rng(expected_seed).integers(0, 10**9))

    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["method"] == "raw_group_shrink"
    assert rows[0]["s"] == 20
    assert rows[0]["n_queries"] == 42

    # 续跑不应重复执行已完成的 key
    run_s_scan.main()
    assert len(captured_calls) == 1

    # 显式传入 --budget 时使用显式预算
    monkeypatch.setattr(sys, "argv", [
        "run_s_scan.py", "--task-dir", str(tmp_path), "--methods", "raw_group_shrink",
        "--versions", "1", "--budget", "777", "--out", str(out),
    ])
    run_s_scan.main()
    assert len(captured_calls) == 2
    assert captured_calls[1]["budget"] == 777
    expected_seed_v1 = derive_seed(0, task.task_id, 1, "raw_group_shrink|20")
    assert captured_calls[1]["first_draw"] == int(np.random.default_rng(expected_seed_v1).integers(0, 10**9))


def test_run_s_scan_preserves_default_budget_20000_for_prereg_methods(tmp_path: Path, monkeypatch) -> None:
    """现有预注册方法未显式给 --budget 时仍保持默认 20000。"""
    task, entry = _make_small_task("R1", "S2", 2)
    task.save(tmp_path / f"{task.task_id}.pkl")
    entry_custom = {**entry, "H": 30, "k": 10}
    (tmp_path / "summary.json").write_text(json.dumps({"tasks": {task.task_id: entry_custom}}), encoding="utf-8")

    seen_budgets: list[int] = []

    def fake_group_test(t, version_idx, decomposition, rng, *, budget, query_size, round_delta, adaptive_size):
        seen_budgets.append(budget)
        return BlackboxResult("raw_group_test", t.task_id, version_idx, True, 10, (0,), 0.001, "ambiguous=0")

    monkeypatch.setattr(run_s_scan, "raw_group_test", fake_group_test)
    out = tmp_path / "regular.jsonl"
    monkeypatch.setattr(sys, "argv", [
        "run_s_scan.py", "--task-dir", str(tmp_path), "--methods", "raw_group_test",
        "--versions", "0", "--s-multipliers", "2", "--out", str(out),
    ])
    run_s_scan.main()
    assert seen_budgets == [20000]


# ---------- analyze_shrink_s.py 测试 ----------


def test_analyze_shrink_s_full_pass_and_table_columns(tmp_path: Path) -> None:
    """验证正常完整数据：sha256 一致、表列、4k 跳过与部分跳过、7/8 可比、中位仅取成功版本、P9/P10 成立。"""
    # S4 r5：shrink 7/8 成功，失败那条查询 100000 不进中位（成功版本中位 500），test 7/8 成功（中位 500，等于也算满足 P9）
    # S4 r4：shrink 8/8 中位 400 < test 500，且 < s=k 1572
    # S3 r5：shrink 8/8 中位 300 < test 400
    root = _build_fixture_root(
        tmp_path,
        p9_shrink_2k={
            ("S4", 5): ([500, 500, 500, 500, 500, 500, 500, 100000], [True] * 7 + [False]),
            ("S4", 4): ([400] * 8, [True] * 8),
            ("S3", 5): ([300] * 8, [True] * 8),
        },
        p9_test_2k={
            ("S4", 5): ([500, 500, 500, 500, 500, 500, 500, 100], [True] * 7 + [False]),
            ("S4", 4): ([500] * 8, [True] * 8),
            ("S3", 5): ([400] * 8, [True] * 8),
        },
        p10_shrink_k={
            ("S4", 5): ([3519, 3520] * 4, [True] * 8),
            ("S4", 4): ([1572] * 8, [True] * 8),
        },
    )
    report = analyze_shrink_s.format_report(root)
    assert f"预注册核对：一致（2026-11-28_cpu.md，sha256={analyze_shrink_s.PREREG_SHA256}）" in report
    # S2 全格 4k 跳过；S3 4k 只跑 3 个任务 = 6/6；S4 4k 8/8
    assert "S2 r2 | 60 | 20 | 8/8 4000 | 8/8 2000 | 8/8 800 | 8/8 600 | 跳过 | 跳过 | 0.75" in report
    assert "S3 r2 | 60-100 | 20 | 8/8 4000 | 8/8 2000 | 8/8 800 | 8/8 600 | 6/6 500 | 6/6 450 | 0.75" in report
    assert "S4 r5 | 300 | 50 | 8/8 4000 | 8/8 3519.5 | 7/8 500 | 7/8 500 | 8/8 500 | 8/8 450 | 1" in report
    assert "P9 成立 | 满足 3/3 格" in report
    assert "P10 成立 | 满足 2/2 格" in report


@pytest.mark.parametrize(("met_cells", "expected_status"), [
    (3, "成立"),
    (2, "部分成立"),
    (1, "不成立"),
    (0, "不成立"),
])
def test_p9_verdict_thresholds_3_2_1_0(tmp_path: Path, met_cells: int, expected_status: str) -> None:
    """P9 三格满足数 3/2/1/0 对应 成立/部分成立/不成立/不成立。"""
    cells = (("S4", 5), ("S4", 4), ("S3", 5))
    shrink_2k = {
        cell: ([500 if idx < met_cells else 501] * 8, [True] * 8)
        for idx, cell in enumerate(cells)
    }
    test_2k = {cell: ([500] * 8, [True] * 8) for cell in cells}
    root = _build_fixture_root(tmp_path, p9_shrink_2k=shrink_2k, p9_test_2k=test_2k)
    report = analyze_shrink_s.format_report(root)
    assert f"P9 {expected_status} | 满足 {met_cells}/3 格" in report


def test_p9_incomparable_counts_as_not_met(tmp_path: Path) -> None:
    """P9：6/8 不可比算不满足（即使成功版本中位更低）。"""
    # 情形 1：三格中位都满足，但 S4 r5 shrink 仅 6/8 → 满足 2/3 → 部分成立
    root_one_incomp = _build_fixture_root(
        tmp_path / "one",
        p9_shrink_2k={
            ("S4", 5): ([100] * 6 + [100000, 100000], [True] * 6 + [False, False]),
            ("S4", 4): ([400] * 8, [True] * 8),
            ("S3", 5): ([300] * 8, [True] * 8),
        },
        p9_test_2k={
            ("S4", 5): ([800] * 8, [True] * 8),
            ("S4", 4): ([500] * 8, [True] * 8),
            ("S3", 5): ([400] * 8, [True] * 8),
        },
    )
    report_one = analyze_shrink_s.format_report(root_one_incomp)
    assert "P9 部分成立 | 满足 2/3 格" in report_one
    assert "S4 r5 | shrink=6/8 100，test=8/8 800 | 不可比（算不满足）" in report_one

    # 情形 2：S4 r5 shrink 6/8 且 S4 r4 test 6/8 → 仅剩 S3 r5 满足 1/3 → 不成立
    root_two_incomp = _build_fixture_root(
        tmp_path / "two",
        p9_shrink_2k={
            ("S4", 5): ([100] * 6 + [100000, 100000], [True] * 6 + [False, False]),
            ("S4", 4): ([400] * 8, [True] * 8),
            ("S3", 5): ([300] * 8, [True] * 8),
        },
        p9_test_2k={
            ("S4", 5): ([800] * 8, [True] * 8),
            ("S4", 4): ([500] * 6 + [20000, 20000], [True] * 6 + [False, False]),
            ("S3", 5): ([400] * 8, [True] * 8),
        },
    )
    report_two = analyze_shrink_s.format_report(root_two_incomp)
    assert "P9 不成立 | 满足 1/3 格" in report_two


def test_p10_all_states_strict_inequality_and_incomparable(tmp_path: Path) -> None:
    """P10：成立/部分成立/不成立、严格小于（相等不算满足）、以及不可比算不满足。"""
    # 1) S4 r5 严格小于（1000 < 3519.5），S4 r4 恰好相等（1572 == 1572 不算满足）→ 部分成立
    root_partial = _build_fixture_root(
        tmp_path / "partial",
        p9_shrink_2k={
            ("S4", 5): ([1000] * 8, [True] * 8),
            ("S4", 4): ([1572] * 8, [True] * 8),
        },
        p10_shrink_k={
            ("S4", 5): ([3519, 3520] * 4, [True] * 8),
            ("S4", 4): ([1572] * 8, [True] * 8),
        },
    )
    report_partial = analyze_shrink_s.format_report(root_partial)
    assert "P10 部分成立 | 满足 1/2 格" in report_partial
    assert "S4 r4 | s=2k shrink=8/8 1572，s=k shrink=8/8 1572 | 不满足" in report_partial

    # 2) 两格都 >= s=k 中位 → 不成立
    root_fail = _build_fixture_root(
        tmp_path / "fail",
        p9_shrink_2k={
            ("S4", 5): ([3520] * 8, [True] * 8),
            ("S4", 4): ([1573] * 8, [True] * 8),
        },
        p10_shrink_k={
            ("S4", 5): ([3519, 3520] * 4, [True] * 8),
            ("S4", 4): ([1572] * 8, [True] * 8),
        },
    )
    assert "P10 不成立 | 满足 0/2 格" in analyze_shrink_s.format_report(root_fail)

    # 3) S4 r5 shrink 2k 仅 6/8 成功（不可比），S4 r4 满足 → 部分成立
    root_incomp = _build_fixture_root(
        tmp_path / "incomp",
        p9_shrink_2k={
            ("S4", 5): ([100] * 6 + [100000, 100000], [True] * 6 + [False, False]),
            ("S4", 4): ([1000] * 8, [True] * 8),
        },
        p10_shrink_k={
            ("S4", 5): ([3519, 3520] * 4, [True] * 8),
            ("S4", 4): ([1572] * 8, [True] * 8),
        },
    )
    report_incomp = analyze_shrink_s.format_report(root_incomp)
    assert "P10 部分成立 | 满足 1/2 格" in report_incomp
    assert "S4 r5 | s=2k shrink=6/8 100，s=k shrink=8/8 3519.5 | 不可比（算不满足）" in report_incomp


def test_analyze_shrink_s_missing_files_and_partial_rows_undecidable(tmp_path: Path) -> None:
    """缺文件或缺行时不报错退出，表里写「缺」，相关判定记「无从判定」。"""
    # 1) 缺 s_scan_shrink.jsonl：P9 和 P10 都无从判定
    root_no_shrink = _build_fixture_root(tmp_path / "no_shrink", write_shrink_2k_file=False)
    report_no_shrink = analyze_shrink_s.format_report(root_no_shrink)
    assert "P9 无从判定" in report_no_shrink
    assert "P10 无从判定" in report_no_shrink
    assert "| 缺 | 跳过 | 跳过 | 缺" in report_no_shrink

    # 2) S4 r5 仅跑了 7/8 行（缺 1 行，虽然全成功但不是 7/8 可比！）→ P9、P10 均无从判定
    root_drop1 = _build_fixture_root(tmp_path / "drop1", drop_one_row_cells={("S4", 5)})
    report_drop1 = analyze_shrink_s.format_report(root_drop1)
    assert "7/7 600（缺 1/8）" in report_drop1
    assert "P9 无从判定" in report_drop1
    assert "P10 无从判定" in report_drop1

    # 3) 只缺 S3 r5：P9 无从判定，P10 只看 S4 r5/r4 仍正常判成立
    root_omit_s3r5 = _build_fixture_root(tmp_path / "omit_s3r5", omit_cells_in_shrink_2k={("S3", 5)})
    report_omit_s3r5 = analyze_shrink_s.format_report(root_omit_s3r5)
    assert "P9 无从判定" in report_omit_s3r5
    assert "P10 成立 | 满足 2/2 格" in report_omit_s3r5

    # 4) 只缺 s_scan.jsonl：P9 无从判定，P10 仍正常判成立
    root_no_scan = _build_fixture_root(tmp_path / "no_scan", write_scan_file=False)
    report_no_scan = analyze_shrink_s.format_report(root_no_scan)
    assert "P9 无从判定" in report_no_scan
    assert "P10 成立 | 满足 2/2 格" in report_no_scan

    # 5) 只缺 redundant_shrink.jsonl：P9 正常判成立，P10 无从判定
    root_no_k_shrink = _build_fixture_root(tmp_path / "no_k_shrink", write_k_shrink_file=False)
    report_no_k_shrink = analyze_shrink_s.format_report(root_no_k_shrink)
    assert "P9 成立 | 满足 3/3 格" in report_no_k_shrink
    assert "P10 无从判定" in report_no_k_shrink

    # 6) 空目录（连 summary.json 和所有结果文件都缺）：不报错退出，全写「缺」、判定「无从判定」
    empty_root = tmp_path / "empty_root"
    empty_root.mkdir()
    report_empty = analyze_shrink_s.format_report(empty_root)
    assert "S2 r2 | 缺 | 缺 | 缺 | 缺 | 缺 | 缺 | 缺 | 缺 | 缺" in report_empty
    assert "P9 无从判定" in report_empty
    assert "P10 无从判定" in report_empty

    # 7) 跑齐 8/8 但 0/8 全失败：不报错、显示 0/8 -、比值 -、不可比算不满足
    root_zero_succ = _build_fixture_root(
        tmp_path / "zero_succ",
        p9_shrink_2k={("S4", 5): ([100000] * 8, [False] * 8)},
    )
    report_zero_succ = analyze_shrink_s.format_report(root_zero_succ)
    assert "S4 r5 | 300 | 50 | 8/8 4000 | 8/8 2000 | 8/8 800 | 0/8 - | 8/8 500 | 8/8 450 | -" in report_zero_succ
    assert "P9 部分成立 | 满足 2/3 格" in report_zero_succ
    assert "P10 部分成立 | 满足 1/2 格" in report_zero_succ


def test_analyze_shrink_s_prereg_sha256_mismatch_and_cli_default_out(
    tmp_path: Path, monkeypatch, capsys,
) -> None:
    """预注册 sha256 不一致或缺失时在开头写明且不报错；CLI 默认写入 runs/blackbox/summary_shrink_s.txt。"""
    root = _build_fixture_root(tmp_path, prereg_content=b"modified prereg content\n")
    monkeypatch.setattr(analyze_shrink_s, "ROOT", root)
    analyze_shrink_s.main([])
    stdout = capsys.readouterr().out
    out_file = root / "runs" / "blackbox" / "summary_shrink_s.txt"
    assert out_file.is_file()
    content = out_file.read_text(encoding="utf-8")
    assert content == stdout
    assert "预注册核对：不一致" in content.splitlines()[1]
    assert analyze_shrink_s.PREREG_SHA256 in content.splitlines()[1]

    # 预注册文件不存在也不报错退出
    (root / "prereg" / "2026-11-28_cpu.md").unlink()
    report_missing_prereg = analyze_shrink_s.format_report(root)
    assert "预注册核对：文件不存在" in report_missing_prereg.splitlines()[1]
