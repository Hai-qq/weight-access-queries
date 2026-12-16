"""用附录原表的数字守卫绘图，原表换成图后仍可运行。"""

import sys
from pathlib import Path
from statistics import median

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from app_figures_llm import (
    AXIS_EDITORS, PLOTS, TRAP_EDITORS, audit_counts, mechanism_segments,
)
from paper_figures import DEFAULT_OUTDIR, RUNS, read_json


@pytest.fixture(scope="module")
def figure_data():
    return {name: getter() for name, (getter, _) in PLOTS.items()}


def rate_counts(row):
    return row["failed"], row["valid"]


def test_ioi_methods_matches_table(figure_data):
    # 表 tab:app_ioi_methods。Q-composition 的正文旁注给出 G 不相交，表格本身用横线。
    data = figure_data["fig_app_ioi_methods"]
    assert [(row["method"], row["s"], row["successful"], row["runs"], row["passes"], row["g_recall"], row["g_size"])
            for row in data] == [
        ("scan_topk", 11, 1, 1, [146, 146, 146], [3, 3, 3], 11),
        ("scan_greedy", 11, 1, 1, [182, 182, 182], [0, 0, 0], 11),
        ("group_split", 11, 10, 10, [76, 86, 92], [1, 3, 4], 11),
        ("group_split", 22, 10, 10, [79, 86, 103], [0, 2.5, 4], 11),
        ("group_split", 44, 10, 10, [84, 90, 102], [0, 2.5, 3], 11),
        ("weight_score", 11, 1, 1, [180, 180, 180], [4, 4, 4], 11),
        ("qcomp", 11, 1, 1, [2, 2, 2], [0, 0, 0], 11),
    ]


def test_ioi_backup_matches_table(figure_data):
    # 表 tab:app_ioi_d2。每行顺序为 ABBA 的 R、DLA 增量，随后为 BABA。
    expected = [
        (1.1387, 3.3824, 0.9358, 2.6688), (1.1577, 3.5285, 0.9590, 2.6074),
        (1.1289, 3.2775, 0.9415, 2.6657), (1.1328, 3.3317, 0.9367, 2.7008),
        (1.1338, 3.4671, 0.9646, 2.7452), (1.1187, 3.3639, 0.9264, 2.5715),
    ]
    data = figure_data["fig_app_ioi_backup"]
    actual = {(row["seed"], row["order"]): (round(row["ratio"], 4), round(row["backup_gain"], 4))
              for row in data["samples"]}
    assert actual == {(seed, order): row[column:column + 2] for seed, row in enumerate(expected)
                      for order, column in (("ABBA", 0), ("BABA", 2))}
    assert data["threshold"] == 0.2
    assert all(row["positive"] for row in data["samples"])


def test_ioi_pairs_matches_table(figure_data):
    # 表 tab:app_ioi_pairs。按论文排名，降幅和交互取四位小数。
    classes = {"s_inhibition": "S-inh", "induction": "Ind", "duplicate_token": "Dup",
               "backup_name_mover": "BNM", "name_mover": "NM", "other": "Other"}
    data = figure_data["fig_app_ioi_pairs"]
    assert len(data["heads"]) == 144
    assert len(data["pairs"]) == 10_296
    assert round(data["threshold"]["value"], 4) == 1.6932
    assert data["heads"] == sorted(data["heads"], key=lambda head: tuple(map(int, head.split("."))))
    assert [(" ".join(row["heads"]), "/".join(classes[name] for name in row["classes"]),
             round(row["delta"], 4), round(row["interaction"], 4)) for row in data["qualifying"]] == [
        ("8.6 8.10", "S-inh/S-inh", 2.4332, -0.2840), ("5.5 6.9", "Ind/Ind", 2.3046, 0.5712),
        ("7.9 8.6", "S-inh/S-inh", 2.2988, -0.3301), ("7.9 8.10", "S-inh/S-inh", 2.2396, -0.0602),
        ("5.5 8.10", "Ind/S-inh", 2.0940, -0.2628), ("5.5 8.6", "Ind/S-inh", 2.0601, -0.6259),
        ("5.5 7.9", "Ind/S-inh", 2.0295, -0.2390), ("3.0 5.5", "Dup/Ind", 1.9342, 0.1831),
        ("7.3 8.6", "S-inh/S-inh", 1.9191, -0.0899), ("3.0 8.6", "Dup/S-inh", 1.9064, -0.2051),
        ("8.6 9.7", "S-inh/BNM", 1.8166, -0.0483), ("7.3 8.10", "S-inh/S-inh", 1.7922, 0.1124),
        ("5.9 8.6", "Ind/S-inh", 1.7746, -0.1786), ("8.6 10.0", "S-inh/NM", 1.7568, -0.1414),
        ("6.0 8.6", "Other/S-inh", 1.6952, -0.0365),
    ]
    assert all(row["delta"] >= data["threshold"]["value"] for row in data["qualifying"])


def test_coefpairs_matches_table(figure_data):
    # 表 tab:app_coefpairs。每行依次为规格、版本与两种系数的结果和 token 数。
    pass_, wrong, exhausted = "Pass", "Wrong", "Exhausted"
    data = figure_data["fig_app_coefpairs"]
    assert data["token_cap"] == 262_144
    assert [row["batch"] for row in data["pairs"]] == [1] * 12 + [2] * 12
    assert [(r["spec"], r["version"], r["c1"]["outcome"], r["c1"]["tokens"], r["c3"]["outcome"], r["c3"]["tokens"])
            for r in data["pairs"]] == [
        (5, 0, pass_, 81294, pass_, 71780), (5, 1, pass_, 167641, pass_, 73228),
        (6, 0, exhausted, 262144, pass_, 128063), (6, 1, exhausted, 262144, pass_, 201862),
        (8, 0, exhausted, 262144, pass_, 203656), (8, 1, exhausted, 262144, pass_, 144806),
        (9, 0, exhausted, 262144, exhausted, 262144), (9, 1, pass_, 59095, exhausted, 262144),
        (10, 0, wrong, 241256, pass_, 172874), (10, 1, exhausted, 262144, pass_, 191291),
        (11, 0, exhausted, 262144, pass_, 188756), (11, 1, exhausted, 262144, pass_, 105931),
        (12, 0, exhausted, 262144, pass_, 222001), (12, 1, exhausted, 262144, pass_, 220379),
        (13, 0, exhausted, 262144, pass_, 157788), (13, 1, pass_, 105240, pass_, 187665),
        (14, 0, exhausted, 262144, pass_, 185278), (14, 1, exhausted, 262144, pass_, 126737),
        (16, 0, pass_, 254427, exhausted, 262144), (16, 1, exhausted, 262144, pass_, 142273),
        (17, 0, exhausted, 262144, pass_, 121970), (17, 1, exhausted, 262144, pass_, 191960),
        (18, 0, wrong, 251949, pass_, 169169), (18, 1, pass_, 251324, pass_, 228563),
    ]


def test_traps_matches_four_tables(figure_data):
    data = figure_data["fig_app_traps"]
    groups = ("disguised", "kept_impostor", "control_disguised", "control_kept_impostor", "control")
    # 表 tab:app_trapbatch，按两类陷阱、两类对照、汇总对照列对照。
    assert [[rate_counts(data["rates"][editor][group]) for group in groups] for editor in TRAP_EDITORS] == [
        [(0, 8), (0, 8), (0, 8), (0, 8), (0, 16)], [(1, 8), (0, 8), (0, 8), (0, 8), (0, 16)],
        [(7, 8), (6, 8), (0, 8), (0, 8), (0, 16)], [(7, 8), (6, 6), (1, 8), (1, 8), (2, 16)],
        [(8, 8), (7, 8), (0, 8), (2, 8), (2, 16)],
    ]
    assert data["rates"]["xhigh"]["disguised"]["ci95"] == pytest.approx([0, 1 - 0.025**(1/8)])
    assert data["rates"]["sonnetlow"]["disguised"]["ci95"] == pytest.approx([0.025**(1/8), 1])

    # 表 tab:app_trap_mech。把互斥堆叠转回表格的边际计数。
    expected = [(0, 0, 0, 0, 0), (1, 1, 0, 0, 0), (7, 7, 6, 6, 5), (7, 7, 6, 6, 5), (8, 8, 7, 7, 7)]
    for editor, expected_counts in zip(TRAP_EDITORS, expected, strict=True):
        camouflage, impostor = (data["mechanism"][editor][group] for group in groups[:2])
        camo_segments = mechanism_segments(camouflage, camouflage=True)
        imp_segments = mechanism_segments(impostor, camouflage=False)
        overlap = imp_segments["Omit true + zero impostor"]
        assert (sum(camo_segments.values()), camo_segments["Omit camo. copy"], sum(imp_segments.values()),
                imp_segments["Omit true copy only"] + overlap,
                imp_segments["Zero impostor only"] + overlap) == expected_counts

    # 表 tab:app_dose、tab:app_curve。
    assert [[rate_counts(data["dose"][editor][group]) for group in ("single", "multi", "ref_camo", "ref_control")]
            for editor in AXIS_EDITORS[:-1]] == [
        [(0, 8), (0, 3), (0, 8), (0, 8)], [(2, 8), (1, 3), (7, 8), (0, 8)], [(1, 7), (2, 2), (7, 8), (1, 8)],
    ]
    assert [(row["bin"], rate_counts(row["low"]), rate_counts(row["flash"])) for row in data["curve"]] == [
        ("B0", (0, 8), (1, 8)), ("B1", (0, 8), (0, 7)), ("B2", (0, 8), (0, 6)),
        ("B3", (3, 8), (2, 8)), ("B4", (3, 8), (4, 7)), ("B5", (6, 8), (6, 6)),
    ]


def test_editor_axis_matches_table(figure_data):
    # 表 tab:app_editor_axis。四个编辑模型依次为分子、分母、中位千 token。
    data = figure_data["fig_app_editor_axis"]
    assert [row["family"] for row in data] == ["R1", "RT", "D1", "DT", "ALL"]
    for condition, expected in {
        "white": [
            [(24, 24, 26.3), (24, 24, 3.2), (24, 24, 14.4), (6, 24, 3.4)],
            [(16, 16, 90.7), (13, 16, 4.7), (12, 15, 34.0), (1, 16, 1.4)],
            [(16, 16, 32.4), (16, 16, 3.6), (16, 16, 16.3), (0, 16, 4.5)],
            [(14, 14, 73.9), (12, 14, 5.1), (10, 12, 44.5), (0, 14, 3.3)],
            [(70, 70, 36.0), (65, 70, 3.9), (62, 67, 16.8), (7, 70, 3.8)],
        ],
        "white_tools": [
            [(24, 24, 5.5), (24, 24, 1.4), (24, 24, 6.1), (10, 21, 12.2)],
            [(16, 16, 7.8), (16, 16, 2.0), (16, 16, 6.6), (6, 11, 6.5)],
            [(16, 16, 6.0), (16, 16, 1.8), (16, 16, 9.4), (2, 14, 21.1)],
            [(14, 14, 6.7), (14, 14, 2.1), (14, 14, 6.3), (7, 10, 7.7)],
            [(70, 70, 6.1), (70, 70, 1.7), (70, 70, 6.7), (25, 56, 13.0)],
        ],
    }.items():
        rows = [[row[condition][editor] for editor in AXIS_EDITORS] for row in data]
        assert [[(cell["passed"], cell["valid"], cell["tokens"] / 1000) for cell in row] for row in rows] == expected


def test_tools_matches_audit_and_claude_tables(figure_data):
    # 表 tab:app_tool_audit。各结果的计数顺序是 IP、Enum.、Struct.。
    data = figure_data["fig_app_tools"]
    expected = {
        "xhigh": {"Pass": (30, 15, 56), "Invalid": (1, 0, 0)},
        "low": {"Pass": (0, 22, 80)},
        "flash": {"Pass": (0, 60, 38), "Invalid": (0, 4, 0)},
        "oss": {"Pass": (0, 22, 3), "Wrong": (0, 3, 22), "Exhausted": (0, 6, 0),
                "Invalid": (0, 5, 1), "Error": (0, 7, 1)},
        "opusmax": {"Pass": (2, 5, 1)},
        "sonnetlow": {"Pass": (0, 6, 0), "Wrong": (0, 1, 0), "Invalid": (1, 0, 0)},
    }
    assert {editor: {outcome: tuple(cell[strategy] for strategy in ("IP", "Enum.", "Struct."))
                     for outcome, cell in row.items()} for editor, row in data["audit"].items()} == expected
    totals = {key: sum(row.values()) for key, row in audit_counts(data["audit"], by_strategy=True).items()}
    assert totals == {"IP": 34, "Enum.": 156, "Struct.": 202}
    assert sum(totals.values()) == 392
    # 表 tab:app_claude_tools。每位编辑模型依次为不用工具结果、用工具结果、工具调用次数。
    pass_, wrong, invalid, exhausted = "Pass", "Wrong", "Invalid", "Exhausted"
    paired = [(row["version"], *((cell["no_tools"], cell["tools"], cell["calls"])
                                 for cell in (row["sonnetlow"], row["opusmax"]))) for row in data["paired"]]
    assert paired == [
        ("red_S2_RT_r2_03_w2.0_s33", (wrong, pass_, 5), (pass_, pass_, 5)),
        ("red_S2_RT_r2_01_w2.0_s15", (wrong, pass_, 6), (pass_, pass_, 5)),
        ("red_S2_RT_r1_01_w1.0_s77", (wrong, pass_, 1), (pass_, pass_, 3)),
        ("red_S2_RT_r1_03_w1.0_s29", (wrong, pass_, 3), (pass_, pass_, 2)),
        ("red_S2_RT_r2_03_w2.0_s4", (pass_, wrong, 2), (pass_, pass_, 6)),
        ("red_S2_RT_r1_01_w1.0_s8", (pass_, pass_, 2), (pass_, pass_, 3)),
        ("sweep_S4_L25_d0_11c3_v1", (wrong, invalid, 9), (pass_, pass_, 7)),
        ("sweep_S4_L25_d0_08c1_v0", (wrong, pass_, 7), (exhausted, pass_, 5)),
    ]


def test_blacktools_matches_table(figure_data):
    # 按原表的列名和会话标识逐行核对，保留每个比值原本的精度。
    summary = RUNS / "black_tools_summary.txt"
    columns = []
    table = {}
    for number, line in enumerate(summary.read_text(encoding="utf-8").splitlines(), 1):
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if cells[0] == "会话":
            columns = cells
        elif cells[0].endswith("_black_tools_q0"):
            assert cells[0] not in table
            table[cells[0]] = (number, dict(zip(columns, cells, strict=True)))

    groups = figure_data["fig_app_blacktools"]["groups"]
    s4 = groups["S4 L2.5"]
    r1 = groups["R1 r=2,3"]
    assert len(s4) == len(r1) == 16
    assert len(table) == 32
    for rows, prefix, ratio_column in ((s4, "sweep_", "查询数/(H+2)"), (r1, "red_", "查询数/raw_group_test")):
        for row in rows:
            session = f"{row['task']}_v{row['version']}_black_tools_q0"
            assert session.startswith(prefix)
            line, cells = table.pop(session)
            assert row["source"] == {"path": "code/runs/black_tools_summary.txt", "line": line}
            assert row["success"] and cells["成败"] == "成"
            assert row["queries"] == int(cells["计数查询数"])
            baseline = int(cells["H"]) + 2 if rows is s4 else int(cells["raw_group_test 查询数"])
            assert row["table_denominator"] == baseline
            ratio = cells[ratio_column]
            assert row["table_ratio"] == float(ratio)
            assert round(row["queries"] / baseline, len(ratio.partition(".")[2])) == float(ratio)
    assert not table
    assert median(row["table_ratio"] for row in s4) == 1
    r1_ratios = [row["table_ratio"] for row in r1]
    assert f"{median(r1_ratios):.5f}" == "1.10984"
    assert (min(r1_ratios), max(r1_ratios)) == (0.78022, 1.50254)


def test_r5expand_matches_summary(figure_data):
    summary = RUNS / "r5expand" / "summary.txt"
    sessions, curves = [], {}
    references = {method: [] for method in ("raw_group_test", "raw_group_shrink", "lean")}
    for number, line in enumerate(summary.read_text(encoding="utf-8").splitlines(), 1):
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        first = cells[0]
        ref = {"path": "code/runs/r5expand/summary.txt", "line": number}
        if first == "会话":
            session_columns = cells
        elif first.startswith("r5x_"):
            _, spec, _, editor, arm, replicate = first.split("_")
            if arm != "black":
                continue
            row = dict(zip(session_columns, cells, strict=True))
            status = row["成败"]
            success = status.startswith("有效·成功")
            sessions.append({
                "session": first, "spec": f"red_S4_R1_r5_{spec}",
                "editor": {"eg": "E-G", "ec": "E-C"}[editor], "replicate": replicate,
                "status": status, "valid": status.startswith("有效·"), "success": success,
                "queries": int(row["N"]) if success else None, "source": ref,
            })
        elif first == "编辑者":
            budgets = [int(value) for value in cells[1:6]]
        elif first in ("E-G", "E-C"):
            counts = [cell.split("/") for cell in cells[1:6]]
            solved = [int(count) for count, _ in counts]
            denominators = {int(valid) for _, valid in counts}
            (valid,) = denominators
            middle, q1, q3 = map(float, cells[6:])
            curves[first] = {"budgets": budgets, "solved": solved, "valid": valid,
                             "median": middle, "q1": q1, "q3": q3, "source": ref}
        elif first == "规格":
            reference_columns = cells
        elif first.startswith("red_S4_R1_r5_"):
            row = dict(zip(reference_columns, cells, strict=True))
            for method in references:
                references[method].append({"spec": first, "queries": int(row[method]), "source": ref})

    data = figure_data["fig_app_r5expand"]
    assert len(data["sessions"]) == 24
    assert data["sessions"] == sessions
    assert data["curves"] == curves
    assert data["references"] == references
    assert all(len(rows) == 8 for rows in data["references"].values())
    neon, opus = (data["curves"][editor] for editor in ("E-G", "E-C"))
    assert (neon["valid"], opus["valid"]) == (16, 6)
    assert neon["solved"] == [0, 0, 15, 16, 16]
    assert opus["solved"] == [0, 0, 4, 6, 6]
    assert (neon["median"], opus["median"]) == (3927.5, 4566.5)
    assert median(row["queries"] for row in data["references"]["lean"]) == 2672.5


def test_export_matches_figure_data(figure_data):
    assert b"\r" not in (DEFAULT_OUTDIR / "app_llm_data.json").read_bytes(), "app_llm_data.json 里有 CR：出图脚本写 JSON 要用 newline=\"\\n\"（Windows 上会写成 CRLF）"
    assert read_json(DEFAULT_OUTDIR / "app_llm_data.json") == figure_data
    for name in PLOTS:
        assert (DEFAULT_OUTDIR / f"{name}.pdf").is_file()
        assert (DEFAULT_OUTDIR / "preview" / f"{name}.png").is_file()


def test_rendered_marks_use_table_values(figure_data):
    # 检查绘图对象的坐标、长度和标注，防止源数据虽对、标记却用错字段。
    from app_figures_llm import STYLE, plt

    with plt.rc_context(STYLE):
        figures = {name: plot(figure_data[name]) for name, (_, plot) in PLOTS.items()}
    try:
        methods = figures["fig_app_ioi_methods"].axes[0]
        line, _, (whisker,) = methods.containers[2].lines
        assert line.get_xdata().tolist() == [86]
        assert whisker.get_segments()[0][:, 0].tolist() == [76, 92]
        assert "2.5/11" in [label.get_text() for label in methods.texts]

        backup = figures["fig_app_ioi_backup"].axes[0]
        assert [round(bars.patches[0].get_height(), 4) for bars in backup.containers] == [1.1387, 0.9358]

        heat, _, bars = figures["fig_app_ioi_pairs"].axes
        assert heat.collections[0].get_array().count() == 10_296
        assert len(heat.patches) == 15
        assert round(bars.patches[0].get_width(), 4) == 2.4332

        _, tokens = figures["fig_app_coefpairs"].axes
        first_pair = [tokens.containers[index].patches[0] for index in (0, 24)]
        assert [bar.get_y() + bar.get_height() for bar in first_pair] == [81294, 71780]

        rates, _, dose, curve = figures["fig_app_traps"].axes
        assert "6/6" in [label.get_text() for label in rates.texts]
        assert dose.lines[-1].get_ydata().tolist() == [1/7, 1, 7/8, 1/8]
        assert curve.lines[-1].get_ydata().tolist() == [1/8, 1]

        heat, _, tokens = figures["fig_app_editor_axis"].axes
        assert "10/21" in [label.get_text() for label in heat.texts]
        assert tokens.lines[0].get_xdata().tolist() == [26300, 90700, 32400, 73900, 36000]

        editors, strategies, paired = figures["fig_app_tools"].axes
        assert [label.get_text() for label in editors.texts] == ["102", "102", "102", "70", "8", "8"]
        assert [label.get_text() for label in strategies.texts] == ["34", "156", "202"]
        assert "(9)" in [label.get_text() for label in paired.texts]

        (blacktools,) = figures["fig_app_blacktools"].axes
        groups = figure_data["fig_app_blacktools"]["groups"]
        assert blacktools.get_yscale() == "log"
        assert [line.get_ydata().tolist() for line in blacktools.lines[1:]] == [
            [row["table_ratio"] for row in rows] for rows in groups.values()
        ]
        assert [label.get_text() for label in blacktools.texts if "/" in label.get_text()] == ["16/16", "16/16"]

        (r5expand,) = figures["fig_app_r5expand"].axes
        neon, opus, lean, shrink, group_test, primary, cap = r5expand.lines
        assert max(neon.get_ydata()) == 1.0
        assert neon.get_ydata()[list(neon.get_xdata()).index(2000)] == 0
        assert opus.get_ydata()[-1] == 1.0
        # 最后一次跳升之后，阶梯仍延伸到坐标轴右端。
        queries, solved = group_test.get_data()
        jumps = [budget for budget, before, after in zip(queries[1:], solved[:-1], solved[1:], strict=True)
                 if after > before]
        assert max(jumps) == 29852
        assert all(line.get_xdata()[-1] == 32000 for line in (neon, opus, lean, shrink, group_test))
        assert [list(line.get_xdata()) for line in (primary, cap)] == [[2000, 2000], [20000, 20000]]
    finally:
        for figure in figures.values():
            plt.close(figure)
