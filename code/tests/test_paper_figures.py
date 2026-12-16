import json
import re
import sys
from pathlib import Path
from statistics import median

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from paper_figures import (
    DEFAULT_OUTDIR, GREEN, GRAY, LIGHT_GRAY, ORANGE, PROJECT, RUNS, STYLE, VERMILION,
    failures_data, feedback_data, ioi_data, overview_data, plot_feedback, plot_trap_example, redundancy_data,
    trap_example_data,
)


@pytest.fixture(scope="module")
def figure_data():
    return {
        "fig_concept": {"schematic": True},
        "fig_feedback": feedback_data(),
        "fig_redundancy": redundancy_data(),
        "fig_failures": failures_data(),
        "fig_overview": overview_data(),
        "fig_ioi": ioi_data(),
        "fig_trap_example": trap_example_data(),
    }


def fraction(row):
    return row["numerator"], row["denominator"]


def test_feedback_numbers(figure_data):
    data = figure_data["fig_feedback"]
    versions = {(row["task_id"], row["version"]) for row in data["binary"]["records"]}
    assert data["n_versions"] == len(versions) == 32
    assert all(not task_id.removeprefix("sweep_S4_L25_d0_").startswith(("12c", "13c", "14c"))
               for task_id, _ in versions)
    assert all(row["k"] == 12 for row in data["binary"]["records"])
    accuracy = data["accuracy"]
    assert accuracy["budget"] == 5000
    assert accuracy["n_censored"] == 26
    assert len(accuracy["successes"]) == 6
    assert min(row["queries"] for row in accuracy["successes"]) == 974
    assert all(row["queries"] <= accuracy["budget"] for row in accuracy["successes"])
    assert data["raw"]["raw_group_decomp"]["median"] == 75.5
    assert data["raw"]["raw_scan"]["median"] == 91
    assert 1.09e13 <= data["binary"]["min"] <= 1.10e13
    assert data["white_box"]["queries"] == 0
    assert fraction(data["white_box"]) == (32, 32)
    tabu = data["curves"]["accuracy_tabu"]
    assert (tabu["algorithm"], tabu["seed"], tabu["budget"]) == ("tabu-medium", 0, 1_000_000)
    assert fraction(tabu) == (31, 32)
    assert {(row["task_id"], row["version"]) for row in tabu["records"]} == versions
    for tier, count in {"rounded": (16, 16), "accuracy": (11, 13)}.items():
        llm = data["midtier_llm"][tier]
        assert fraction(llm) == count
        assert len(llm["points"]) == count[0]
        assert all(row["version"] == 0 and (row["task_id"], 0) in versions for row in llm["sessions"])
    assert [fraction(row) for row in data["llm"]] == [(16, 32), (19, 32), (19, 32), (31, 31)]
    assert [row["outcome"] for row in data["llm"][-1]["sessions"]].count("invalid") == 1


def test_binary_stats_use_only_proven_unique_versions(figure_data):
    # 12-02 Codex 审稿必修：二元精确上限只在已证唯一的 31 个版本上成立，图里的 min/median/max 不许混进超时版本。
    binary = figure_data["fig_feedback"]["binary"]
    unique = [row for row in binary["records"] if row["proven_unique"]]
    assert binary["n_proven_unique"] == len(unique) == 31
    assert [(row["task_id"], row["version"]) for row in binary["records"] if not row["proven_unique"]] == [
        ("sweep_S4_L25_d0_06c1", 1)]
    values = [row["q_half"] for row in unique]
    assert (binary["min"], binary["median"], binary["max"]) == (min(values), median(values), max(values))


def test_feedback_version_alignment(figure_data):
    from matplotlib import pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import to_rgba

    data = figure_data["fig_feedback"]
    versions = data["by_version"]
    keys = [(row["H"], row["task_id"], row["version"]) for row in versions]
    assert keys == sorted((row["H"], row["task_id"], row["version"]) for row in data["binary"]["records"])
    assert median(row["decomposition"]["queries"] for row in versions) == 75.5
    assert median(row["scan"]["queries"] for row in versions) == 91
    blackbox_path = PROJECT / versions[0]["accuracy"]["source"]["path"]
    blackbox_lines = blackbox_path.read_text(encoding="utf-8").splitlines()
    for row in versions:
        assert row["scan"]["queries"] == row["H"] + 2
        for method in ("scan", "decomposition", "accuracy"):
            result = json.loads(blackbox_lines[row[method]["source"]["line"] - 1])
            assert (result["task_id"], result["version_idx"]) == (row["task_id"], row["version"])
            assert (result["n_queries"], result["success"]) == (row[method]["queries"], row[method]["success"])
        for session in row["llm"]:
            assert (session["task_id"], session["version"]) == (row["task_id"], row["version"])

    with plt.rc_context(STYLE):
        fig = plot_feedback(data)
        try:
            canvas = FigureCanvasAgg(fig)
            canvas.draw()
            queries, outcomes = fig.axes
            mesh, = outcomes.collections
            cells = mesh.get_coordinates()
            xs = (cells[0, :-1, 0] + cells[0, 1:, 0]) / 2
            np.testing.assert_array_equal(xs, np.arange(32))
            assert not queries.get_shared_x_axes().joined(queries, outcomes)
            assert queries.get_xscale() == "log"
            assert queries.get_xlim() == (10, 1_000_000)
            assert queries.get_ylim() == (0, 1)
            assert queries.get_ylabel() == "Fraction solved"
            np.testing.assert_array_equal(queries.get_yticks(), [0, 0.25, 0.5, 0.75, 1])
            keys = ("raw_group_decomp", "raw_scan", "rounded", "accuracy_greedy", "accuracy_tabu")
            for key, line in zip(keys, queries.lines[:len(keys)], strict=True):
                points = data["curves"][key]["points"]
                np.testing.assert_array_equal(line.get_xdata(), [point["budget"] for point in points])
                np.testing.assert_array_equal(line.get_ydata(), [point["solved"] / 32 for point in points])
                assert line.get_drawstyle() == "steps-post"
            assert queries.lines[3].get_linestyle() == "--"
            assert queries.lines[4].get_linestyle() == "-"
            greedy = data["curves"]["accuracy"]["algorithms"]["G-acc"]
            np.testing.assert_array_equal(queries.lines[3].get_ydata(), [
                sum(row["first_success"] is not None and row["first_success"] <= budget for row in greedy) / 32
                for budget in queries.lines[3].get_xdata()
            ])
            for tier, step, dots in zip(("rounded", "accuracy"), queries.lines[5:9:2],
                                        queries.lines[6:9:2], strict=True):
                llm = data["midtier_llm"][tier]
                xs = sorted(row["queries"] for row in llm["sessions"] if row["outcome"] == "success")
                ys = [rank / llm["denominator"] for rank in range(1, len(xs) + 1)]
                assert step.get_drawstyle() == "steps-post"
                assert dots.get_marker() == "o"
                np.testing.assert_array_equal(step.get_xdata(), [10, *xs, 1_000_000])
                np.testing.assert_array_equal(step.get_ydata(), [0, *ys, ys[-1]])
                np.testing.assert_array_equal(dots.get_xdata(), xs)
                np.testing.assert_array_equal(dots.get_ydata(), ys)
            assert list(queries.lines[-1].get_ydata()) == [0.5, 0.5]
            assert "50%" in [label.get_text() for label in queries.texts]

            colors = {"success": GREEN, "wrong": VERMILION, "exhausted": ORANGE, "invalid": LIGHT_GRAY, "error": GRAY}
            expected = [[to_rgba(colors[row["llm"][y]["outcome"]]) for row in versions] for y in range(4)]
            facecolors = mesh.get_facecolors().reshape(4, 32, 4)
            np.testing.assert_array_equal(facecolors, expected)
            fractions = [text.get_text() for text in outcomes.texts if re.fullmatch(r"\d+/\d+", text.get_text())]
            passes = (facecolors == to_rgba(GREEN)).all(axis=-1).sum(axis=1)
            assert list(passes) == [int(label.split("/")[0]) for label in fractions] == [16, 19, 19, 31]
            assert fractions == ["16/32", "19/32", "19/32", "31/31"]
        finally:
            plt.close(fig)


def test_feedback_curves_numbers(figure_data):
    curves = figure_data["fig_feedback"]["curves"]
    assert curves["seed"] == 0
    assert curves["readout_budgets"] == [1_000, 2_000, 5_000, 10_000, 20_000, 50_000,
                                        100_000, 200_000, 500_000, 1_000_000]
    assert curves["accuracy"]["readout_counts"] == [1, 3, 6, 8, 13, 16, 22, 25, 28, 29]
    assert curves["accuracy_tabu"]["readout_counts"] == [3, 3, 6, 11, 13, 22, 27, 30, 31, 31]
    # rounded 档含 12-04 预注册的 interval fit（deadzone+uniform）：种子 0 全部在 5,953 次内解出。
    assert curves["rounded"]["readout_counts"] == [5, 16, 32, 32, 32, 32, 32, 32, 32, 32]
    assert set(curves["rounded"]["algorithms"]) == {"G-round", "Reg-round", "LS-round", "deadzone+uniform"}
    for key in ("raw_group_decomp", "raw_scan"):
        assert curves[key]["readout_counts"] == [32] * 10
        assert len(curves[key]["records"]) == 32
        assert all(row["first_success"] == row["queries"] for row in curves[key]["records"])


# 图上的反馈阶梯数字要和正文、附录里写的一致（换图后防止文字和图各说各的）。
def test_feedback_matches_manuscript(figure_data):
    data = figure_data["fig_feedback"]
    sections = DEFAULT_OUTDIR.parent / "sections"
    feedback = (sections / "c1_feedback.tex").read_text(encoding="utf-8")
    algorithms = (sections / "app_algorithms.tex").read_text(encoding="utf-8")
    invalid = (sections / "app_invalid.tex").read_text(encoding="utf-8")
    first_row = invalid.split(r"\label{tab:app_invalid}", 1)[1].split("robustness_summary.txt §1", 1)[0]
    solved = f"{len(data['accuracy']['successes'])}/{data['n_versions']}"
    budget = f"{data['accuracy']['budget']:,}"
    # 正文里 5,000 次预算只修饰 6/32（12-02 Codex 审查：放在句首会连带修饰后面的 29,309 和 10^6）。
    # 12-06 正文按主线重写成「greedy search solves 6/32 within 5,000 queries」，预算仍紧跟计数。
    # 12-06 Codex 审查：计数要紧跟在 greedy search solves 后面，不许 16/32 的尾巴或别的算法的分句冒充。
    assert re.search(rf"greedy (?:accuracy )?search solves {solved}(?: versions)? within (?:a )?{budget}(?:-query budget| queries)", feedback)
    assert re.search(rf"{budget}-query budget[^\n]*greedy accuracy search[^\n]*(?<![\d/]){solved}", algorithms)
    for section in (feedback, algorithms):
        assert str(data["raw"]["raw_group_decomp"]["median"]) in section
        assert "$H+2$" in section
    for row in data["llm"]:
        successes = "{numerator}/{denominator}".format(**row)
        assert successes in feedback and successes in first_row


def test_redundancy_numbers(figure_data):
    data = figure_data["fig_redundancy"]
    assert {label: [row["median"] for row in rows] for label, rows in data["series"].items()} == {
        "k": [84.5, 222.5, 740.5, 1572, 3519.5],
        "2k": [99, 207, 346.5, 516.5, 856.5],
        "4k": [112.5, 226.5, 338.5, 463.5, 566.5],
        "unrestricted": [63.5, 125, 186.5, 248, 309.5],
    }
    test_r5 = data["series"]["k"][-1]["methods"]["raw_group_test"]
    assert test_r5["median"] == 15818.5
    assert all(Path(row["source"]["path"]).name == "redundant_r45_budget100k.jsonl"
               for row in test_r5["records"])
    bounds = data["tight_bounds"]
    assert [row["r"] for row in bounds] == [2, 3, 4, 5]
    # 期望查询数界（定理 L、U），按 lean 的预注册格取中位：r=5 是 8 个规格（和正文、表 1 同口径）。
    assert [f"{row['lower']:.1f}" for row in bounds] == ["6.3", "27.0", "130.6", "670.8"]
    assert [f"{row['upper']:.1f}" for row in bounds] == ["627.7", "969.1", "1809.2", "3892.3"]
    assert [row["lower_tau_half"] for row in bounds] == [6.5, 27, 132, 679]
    lean = data["lean"]
    assert [row["r"] for row in lean] == [1, 2, 3, 4, 5]
    assert [row["median"] for row in lean] == [23, 106.5, 232, 668, 2529.5]
    assert [fraction(row) for row in lean] == [(40, 40)] * 4 + [(80, 80)]
    for bound, measured in zip(bounds, lean[1:], strict=True):
        r = bound["r"]
        assert bound["lower"] < measured["median"] < bound["upper"]
        assert all(row["theorem_u_ok"] for row in bound["records"])
        task_ids = {row["task_id"] for row in data["series"]["k"][r - 1]["methods"]["raw_group_test"]["records"]}
        bound_ids = {row["task_id"] for row in bound["records"]}
        assert bound_ids == {row["task_id"] for row in measured["records"]}
        # r≤4 与 s=k 曲线同一批任务；r=5 的预注册格是这 4 个加 redundant_r5new 的 4 个。
        assert task_ids == bound_ids if r < 5 else (task_ids < bound_ids and len(bound_ids) == 8)
        assert bound["upper"] == median(row["ub_total"] for row in bound["records"])
    assert [fraction(row) for row in data["llm"]] == [(76, 76), (48, 48), (16, 16), (2, 2), (2, 2)]


def test_weightfree_llm_numbers(figure_data):
    data = figure_data["fig_redundancy"]["weightfree_llm"]
    assert (data["budget"], data["followup_budget"]) == (2_000, 20_000)
    records = data["records"]
    r45pair = [row for row in records if row["r"] in (4, 5)]
    assert len(r45pair) == 20
    assert sum(row["white_tools"]["success"] for row in r45pair) == 20
    assert sum(row["success"] and row["queries"] <= data["budget"] for row in r45pair) == 14
    s4_r5 = [row for row in r45pair if row["scale"] == "S4" and row["r"] == 5]
    assert len(s4_r5) == 8
    assert sum(row["success"] and row["queries"] <= data["budget"] for row in s4_r5) == 2
    assert all(row["success"] or row["followup"]["success"] for row in s4_r5)
    followups = [row["followup"] for row in records if row["followup"] is not None]
    assert len(followups) == 6 and max(row["queries"] for row in followups) == 4_544
    small = [row for row in records if row["r"] in (2, 3)]
    assert len(small) == 16 and all(row["success"] for row in small)
    assert fraction(data["white_tools"]) == (36, 36) and data["white_tools"]["queries"] == 0


def test_failure_numbers(figure_data):
    data = figure_data["fig_failures"]
    assert {
        row["label"]: [fraction(row["without_tools"][group]) for group in ("trap", "control")]
        for row in data["editors"]
    } == {
        "Neon xhigh": [(0, 16), (0, 16)],
        "Opus max": [(1, 16), (0, 16)],
        "Neon low": [(13, 16), (0, 16)],
        "Flash high": [(13, 14), (2, 16)],
        "Sonnet low": [(15, 16), (2, 16)],
    }
    assert [fraction(row) for row in data["bins"]] == [(0, 15), (0, 14), (5, 16), (7, 15), (12, 14)]
    assert {
        row["label"]: [fraction(row["with_tools"][group]) for group in ("trap", "control")]
        for row in data["editors"] if "with_tools" in row
    } == {"Neon low": [(0, 16), (0, 16)], "Flash high": [(0, 15), (0, 13)]}


def test_overview_numbers(figure_data):
    data = figure_data["fig_overview"]
    assert 1.09e13 <= data["binary"]["min"] <= 1.10e13
    assert data["n_versions"] == 32
    assert data["accuracy"]["n_censored"] == 26
    assert data["accuracy"]["budget"] == 5000
    assert data["raw"]["raw_scan"]["median"] == 91
    assert data["raw"]["raw_group_decomp"]["median"] == 75.5
    assert data["accuracy_tabu"]["median"] == 28_777.5
    assert fraction(data["accuracy_tabu"]) == (31, 32)
    assert data["midtier_llm"]["accuracy"]["median"] == 9_736
    assert fraction(data["midtier_llm"]["accuracy"]) == (11, 13)
    assert data["midtier_llm"]["rounded"]["median"] == 225.5
    assert fraction(data["midtier_llm"]["rounded"]) == (16, 16)
    # 12-09 起 rounded 档的最佳脚本是留出版本 2–3 上的 scanfit（160 个运行合并中位；interval fit 同口径 1,441）。
    assert (data["rounded"]["median"], data["rounded"]["n_unsolved"]) == (145.5, 0)
    assert data["rounded"]["algorithm"] == "scanfit"
    assert (data["rounded"]["versions"], data["rounded"]["seeds"]) == ([2, 3], [0, 1, 2, 3, 4])
    assert len(data["rounded"]["records"]) == 160
    assert data["accuracy_tabu"]["budget"] == 1_000_000
    assert data["rounded"]["budget"] == 20_000

    redundancy = data["redundancy"]
    assert redundancy["s_k"]["r"] == redundancy["unrestricted"]["r"] == redundancy["tight_bounds"]["r"] == 5
    assert redundancy["s_k"]["median"] == 2529.5
    assert redundancy["unrestricted"]["median"] == 309.5
    assert f"{redundancy['tight_bounds']['lower']:.1f}" == "670.8"
    assert f"{redundancy['tight_bounds']['upper']:.1f}" == "3892.3"

    ioi = data["ioi"]
    assert (ioi["algorithm"], ioi["criterion"], ioi["s"]) == ("random", "S2C", 11)
    assert ioi["median"] == 73.5
    assert fraction(ioi) == (30, 30)
    assert "min" not in ioi and "max" not in ioi


def test_trap_example_numbers(figure_data):
    from matplotlib import pyplot as plt

    from analyze_redundant_traps import abs_corr, indicator
    from analyze_trap_batch import load_task

    data = figure_data["fig_trap_example"]
    camouflage, impostor = data["examples"]
    assert [(row["pair"], row["disguised"], row["strong_impostors"]) for row in data["examples"]] == [
        ("disguised_01", 1, 0), ("kept_impostor_02", 0, 1),
    ]
    for row in data["examples"]:
        assert row["sessions"]["low"]["zeroed"] == row["sessions"]["flash"]["zeroed"]
        assert all(session["outcome"] == "wrong" for session in row["sessions"].values())
    assert camouflage["target"] == 1 and 1 not in camouflage["sessions"]["low"]["zeroed"]
    assert impostor["target"] == 3 and 3 not in impostor["sessions"]["low"]["zeroed"]
    assert 7 in impostor["sessions"]["low"]["zeroed"]
    assert [row["unit"] for row in impostor["units"] if row["impostor"]] == [7]

    unit = next(row for row in impostor["units"] if row["unit"] == 7)
    task = load_task(PROJECT / unit["source"]["path"])
    net = task.versions[0]
    activation = np.maximum(task.inputs @ net.weights[0].T + net.biases[0], 0)
    kind, pos = impostor["window"]
    expected = abs_corr(activation, indicator(kind, pos, np.rint(task.inputs).astype(np.int64)))[7]
    assert unit["abs_rho"] == pytest.approx(expected, abs=1e-12)
    with plt.rc_context(STYLE):
        fig = plot_trap_example(data)
        try:
            panel = fig.axes[1]
            index = [label.get_text() for label in panel.get_xticklabels()].index("7")
            assert panel.patches[index].get_height() == pytest.approx(expected, abs=1e-12)
        finally:
            plt.close(fig)


def test_ioi_numbers(figure_data):
    data = figure_data["fig_ioi"]
    reference_set = data["reference_set"]["heads"]
    heads = data["single_heads"]
    assert len(reference_set) == len(set(reference_set)) == 11
    assert set(heads) == {f"{layer}.{head}" for layer in range(12) for head in range(12)}

    partial = json.loads((RUNS / "ioi" / "partial.json").read_text(encoding="utf-8"))
    delta_g = data["delta_g"]["value"]
    assert delta_g == pytest.approx(partial["ld_clean"] - partial["ld_g"], abs=1e-12)
    assert delta_g == pytest.approx(partial["delta_g"], abs=1e-12)
    assert reference_set == partial["reference_set"]
    for row in partial["single_heads"]:
        assert heads[row["head"]]["delta"] == pytest.approx(row["delta"], abs=1e-12)
    best = max(partial["single_heads"], key=lambda row: row["delta"])
    assert data["max_single_ratio"]["head"] == best["head"]
    assert data["max_single_ratio"]["value"] == pytest.approx(best["rho"], abs=1e-12)
    assert data["max_single_ratio"]["value"] == pytest.approx(partial["by_j"]["1"]["rho_max"], abs=1e-12)

    # 原附录表 tab:app_ioi_d1 已原样移进代码仓库，正文图 fig:ioi 对照这份全表。
    tex = (PROJECT / "code" / "docs" / "tables" / "ioi_partial.tex").read_text(encoding="utf-8")
    table_start, table_end = tex.split(r"\label{tab:app_ioi_d1}", 1)
    caption = table_start.rsplit(r"\begin{table}", 1)[-1]
    assert f"{delta_g:.4f}" == re.search(r"\\Delta\(G\)=(\d+\.\d+)", caption)[1]
    table = table_end.split(r"\end{table}", 1)[0]
    number = r"\$?(-?\d+\.\d+)\$?"
    rows = re.findall(r"(\d+)\s*&\s*\d+/\d+\s*&\s*" + r"\s*&\s*".join([number] * 4), table)
    expected = {int(j): (rho_median, rho_min, rho_max, delta_median)
                for j, rho_median, rho_min, rho_max, delta_median in rows}
    assert len(rows) == len(expected) == 11
    assert [row["j"] for row in data["by_j"]] == list(range(12))
    clean = data["by_j"][0]
    assert clean["median"] == clean["min"] == clean["max"] == 0
    # 表中的区间以 rho = Delta / Delta(G) 给出，按表格精度比较。
    assert {row["j"]: (f"{row['median'] / delta_g:.4f}", f"{row['min'] / delta_g:.4f}",
                       f"{row['max'] / delta_g:.4f}", f"{row['median']:.4f}")
            for row in data["by_j"][1:]} == expected


def test_exported_data_matches_getters(figure_data):
    path = DEFAULT_OUTDIR / "figure_data.json"
    if not path.exists():
        pytest.skip("尚未生成 figure_data.json")
    assert b"\r" not in path.read_bytes(), "figure_data.json 里有 CR：出图脚本写 JSON 要用 newline=\"\\n\"（Windows 上会写成 CRLF）"
    exported = json.loads(path.read_text(encoding="utf-8"))
    assert exported == figure_data
    overview = exported["fig_overview"]
    assert overview["accuracy_tabu"] == exported["fig_feedback"]["curves"]["accuracy_tabu"]
    assert overview["midtier_llm"] == exported["fig_feedback"]["midtier_llm"]
    assert overview["redundancy"]["tight_bounds"] == exported["fig_redundancy"]["tight_bounds"][-1]
    assert overview["redundancy"]["s_k"] == exported["fig_redundancy"]["lean"][-1]


def test_redundancy_llm_label_matches_pooled_conditions(figure_data):
    """冗余图 (b) 上方那行计数合并了读权重有工具、无工具两种会话，标签不能写成只有一种（12-02 查出写错过）。"""
    rows = figure_data["fig_redundancy"]["llm"]
    paths = {Path(ref["path"]).name for row in rows for ref in row["summary_checks"] if isinstance(ref, dict)}
    source_text = (Path(__file__).resolve().parents[1] / "scripts" / "paper_figures.py").read_text(encoding="utf-8")
    # r=1–3 的计数来自 white 和 white_tools 两种条件的汇总行，标签必须写明两种都算
    assert sum(row["denominator"] for row in rows if row["r"] <= 3) == 140
    assert "weight-reading sessions, S2–S3 (with or without tools)" in source_text
    assert "weight-reading, no tools" not in source_text
    assert paths
