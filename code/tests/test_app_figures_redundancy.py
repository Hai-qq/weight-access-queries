"""附录冗余族与理论部分 5 张图的对照守卫测试：逐行解析对应 LaTeX 表并断言一致。"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from app_figures_redundancy import (
    baselines_data,
    bound_data,
    build_all_data,
    complement_data,
    sscan_data,
    sweep_data,
)
from paper_figures import DEFAULT_OUTDIR, PROJECT

# 被图替换的附录表原样移进了代码仓库（docs/tables/README.md），测试对照那里的全表。
TABLES = PROJECT / "code" / "docs" / "tables"


def extract_table_rows(tex_path: Path, label: str) -> list[list[str]]:
    """按 \\label{...} 定位表格并提取 \\midrule 与 \\bottomrule 之间的全部数据行。"""
    text = tex_path.read_text(encoding="utf-8")
    pattern = re.compile(
        r"\\begin\{table\}.*?\\label\{" + re.escape(label) + r"\}.*?\\begin\{tabular\}.*?"
        r"\\midrule(.*?)\\bottomrule.*?\\end\{table\}",
        re.S,
    )
    match = pattern.search(text)
    assert match is not None, f"在 {tex_path.name} 中找不到表格 {label}"
    body = match.group(1)

    rows = []
    for raw_line in body.splitlines():
        line = raw_line.split("%", 1)[0].strip()
        if not line or line.startswith(r"\midrule") or line.startswith(r"\multicolumn"):
            continue
        if line.startswith("Total"):
            continue
        if r"\\" not in line:
            continue
        row_text = line.split(r"\\", 1)[0].strip()
        cells = [c.strip() for c in row_text.split("&")]
        rows.append(cells)
    return rows


def clean_num(text: str) -> float:
    """清理 LaTeX 格式（$...$, 逗号, 负号, 脚注上标）并转为浮点数。"""
    cleaned = re.sub(r"\$\^\\dagger\$|\^\\dagger|\$|,|\\,| ", "", text)
    cleaned = cleaned.replace("−", "-")
    return float(cleaned)


def parse_range(text: str) -> tuple[float, float]:
    """解析 'a--b' 或单个数字 'a'。"""
    text = text.strip()
    if "--" in text:
        lo, hi = text.split("--", 1)
        return float(lo), float(hi)
    val = float(text)
    return val, val


def parse_count_med_max(text: str) -> tuple[int, int, float, int | None] | None:
    """解析 '8/8 15,818.5 (29,906)$^\\dagger$' 或 '8/8 101.5' 或 '---'。"""
    cleaned = re.sub(r"\$\^\\dagger\$", "", text).strip()
    if cleaned == "---":
        return None
    m = re.fullmatch(r"(\d+)/(\d+)\s+([\d,.]+)(?:\s*\(([\d,]+)\))?", cleaned)
    assert m is not None, f"无法解析单元格: {text!r}"
    num, den = int(m.group(1)), int(m.group(2))
    med = float(m.group(3).replace(",", ""))
    qmax = int(m.group(4).replace(",", "")) if m.group(4) else None
    return num, den, med, qmax


@pytest.fixture(scope="module")
def all_data():
    return build_all_data()


def test_fig_app_sweep_matches_table(all_data):
    """图 1（fig_app_sweep）与 docs/tables/sweep_l0_l2.tex（原 tab:app_sweep）逐格一致。"""
    rows = extract_table_rows(TABLES / "sweep_l0_l2.tex", "tab:app_sweep")
    assert len(rows) == 21
    data = all_data["fig_app_sweep"]
    by_key = {(c["scale"], c["tier"], c["decoy"]): c for c in data["cells"]}
    assert len(by_key) == len(rows)

    for scale, tier, decoy_tex, d_tex, h_tex, k_tex, logc_tex, frac_tex in rows:
        decoy = 0 if "d_0" in decoy_tex else 1
        cell = by_key[(scale, tier, decoy)]
        assert tuple(cell["d_pairs"]) == tuple(int(x) for x in parse_range(d_tex))
        assert tuple(cell["H_range"]) == tuple(int(x) for x in parse_range(h_tex))
        assert tuple(cell["k_range"]) == tuple(int(x) for x in parse_range(k_tex))
        exp_lo, exp_hi = parse_range(logc_tex)
        assert cell["log10_comb_label"] == f"{exp_lo:.1f}–{exp_hi:.1f}"
        num_s, den_s = [int(x.strip()) for x in frac_tex.split("/")]
        assert (cell["numerator"], cell["denominator"]) == (num_s, den_s)
        assert cell["task_sources"] and cell["summary_checks"]

    assert data["total"] == {"numerator": 168, "denominator": 168}


def test_fig_app_bound_matches_tables(all_data):
    """图 2（fig_app_bound）与 tab:app_lower_bound 和 tab:app_mean_field 逐格一致。"""
    data = all_data["fig_app_bound"]
    by_key = {(c["scale"], c["r"]): c for c in data["cells"]}

    # 1. 对照 tab:app_lower_bound（12 行）
    lb_rows = extract_table_rows(TABLES / "lower_bound.tex", "tab:app_lower_bound")
    assert len(lb_rows) == 12
    assert len(by_key) == 12
    for row in lb_rows:
        m = re.fullmatch(r"(S\d)\s+\$r=(\d+)\$", row[0])
        assert m is not None
        cell = by_key[(m.group(1), int(m.group(2)))]
        assert cell["H"] == clean_num(row[1])
        assert cell["k"] == clean_num(row[2])
        assert cell["U"] == clean_num(row[3])
        assert cell["d"] == clean_num(row[4])
        assert cell["c1"] == clean_num(row[5])
        assert cell["H_prime"] == clean_num(row[6])
        assert float(f"{cell['lower_bound']:.8g}") == clean_num(row[7])
        assert float(f"{cell['mean_field']:.8g}") == clean_num(row[8])
        assert cell["group_test"]["median"] == clean_num(row[9])
        assert cell["improved"]["median"] == clean_num(row[10])
        assert cell["lower_bound_plotted"] == (cell["lower_bound"] > 0)

    # 2. 对照 tab:app_mean_field（3 行高冗余格）
    mf_rows = extract_table_rows(TABLES / "mean_field.tex", "tab:app_mean_field")
    assert len(mf_rows) == 3
    sim_keys = set()
    for row in mf_rows:
        m = re.fullmatch(r"(S\d)\s+\$r=(\d+)\$", row[0])
        assert m is not None
        key = (m.group(1), int(m.group(2)))
        sim_keys.add(key)
        cell = by_key[key]
        sim = cell["simulation"]
        assert sim is not None
        mf_int = int(row[1].split("+")[0].replace(",", "").strip())
        assert round(cell["mean_field"]) == mf_int
        assert sim["target_only"] == int(clean_num(row[2]))
        assert sim["shrink_rule"] == int(clean_num(row[3]))
        assert cell["group_test"]["median"] == clean_num(row[4])
        assert cell["improved"]["median"] == clean_num(row[5])
    assert {k for k, c in by_key.items() if c["simulation"] is not None} == sim_keys


def test_fig_app_sscan_matches_tables(all_data):
    """图 3（fig_app_sscan）与 tab:app_sscan_r1 和 tab:app_sscan_d1_rt 逐格一致。"""
    data = all_data["fig_app_sscan"]

    # 1. 对照 tab:app_sscan_r1（15 行）
    r1_rows = extract_table_rows(TABLES / "sscan_r1.tex", "tab:app_sscan_r1")
    assert len(r1_rows) == 15
    r1_by_key = {(c["scale"], c["r"]): c for c in data["R1"]}
    assert len(r1_by_key) == 15

    for row in r1_rows:
        m = re.fullmatch(r"(S\d)\s+\$r=(\d+)\$", row[0])
        assert m is not None
        cell = r1_by_key[(m.group(1), int(m.group(2)))]
        assert tuple(cell["H_range"]) == tuple(int(x) for x in parse_range(row[1]))
        assert tuple(cell["k_range"]) == tuple(int(x) for x in parse_range(row[2]))

        for idx, s_label in enumerate(("k", "2k", "4k")):
            gt_exp = parse_count_med_max(row[3 + idx])
            gt_act = cell["group_test"][s_label]
            if gt_exp is None:
                assert gt_act is None
            else:
                num, den, med, qmax = gt_exp
                assert (gt_act["numerator"], gt_act["denominator"]) == (num, den)
                assert gt_act["median"] == med
                assert gt_act["max"] == qmax

            imp_exp = parse_count_med_max(row[6 + idx])
            imp_act = cell["improved"][s_label]
            if imp_exp is None:
                assert imp_act is None
            else:
                num, den, med, qmax = imp_exp
                assert (imp_act["numerator"], imp_act["denominator"]) == (num, den)
                assert imp_act["median"] == med
                if qmax is not None:
                    assert imp_act["max"] == qmax

        if row[9] != "---":
            ratio = cell["improved"]["2k"]["median"] / cell["group_test"]["2k"]["median"]
            assert f"{ratio:.4g}" == row[9]

    # 2. 对照 tab:app_sscan_d1_rt（8 行：D1 4 行 + RT 4 行）
    d1rt_rows = extract_table_rows(TABLES / "sscan_d1_rt.tex", "tab:app_sscan_d1_rt")
    assert len(d1rt_rows) == 8
    d1rt_by_key = {
        (c["family"], c["scale"], c["r"]): c
        for fam in ("D1", "RT")
        for c in data[fam]
    }
    assert len(d1rt_by_key) == 8

    for row in d1rt_rows:
        m = re.fullmatch(r"(D1|RT)\s+(S\d)\s+\$r=(\d+)\$", row[0])
        assert m is not None
        cell = d1rt_by_key[(m.group(1), m.group(2), int(m.group(3)))]
        assert tuple(cell["H_range"]) == tuple(int(x) for x in parse_range(row[1]))
        assert tuple(cell["k_range"]) == tuple(int(x) for x in parse_range(row[2]))

        for idx, s_label in enumerate(("k", "2k", "4k")):
            succ_tex, med_max_tex, disc_tex = row[3 + 3 * idx : 6 + 3 * idx]
            act = cell["group_test"][s_label]
            if succ_tex == "---":
                assert act is None
                continue
            num, den = [int(x) for x in succ_tex.split("/")]
            mm = re.fullmatch(r"([\d,.]+)\s*\(([\d,]+)\)", med_max_tex)
            assert mm is not None
            assert (act["numerator"], act["denominator"]) == (num, den)
            assert act["median"] == float(mm.group(1).replace(",", ""))
            assert act["max"] == int(mm.group(2).replace(",", ""))
            assert act["discarded_median"] == clean_num(disc_tex)


def test_fig_app_complement_matches_table(all_data):
    """图 4（fig_app_complement）与 tab:app_sscan_comp 全部 23 行逐格一致。"""
    rows = extract_table_rows(TABLES / "sscan_complement.tex", "tab:app_sscan_comp")
    assert len(rows) == 23
    data = all_data["fig_app_complement"]
    assert len(data["cells"]) == 23
    by_key = {(c["family"], c["scale"], c["r"]): c for c in data["cells"]}

    methods = ("complement_scan", "complement_pair", "complement_pair_v2")
    for row in rows:
        m = re.fullmatch(r"(R1|D1|RT)\s+(S\d)\s+\$r=(\d+)\$", row[0])
        assert m is not None
        cell = by_key[(m.group(1), m.group(2), int(m.group(3)))]
        assert tuple(cell["H_range"]) == tuple(int(x) for x in parse_range(row[1]))
        assert tuple(cell["k_range"]) == tuple(int(x) for x in parse_range(row[2]))

        for idx, mname in enumerate(methods):
            succ_tex, med_max_tex, amb_tex = row[3 + 3 * idx : 6 + 3 * idx]
            act = cell["methods"][mname]
            num, den = [int(x) for x in succ_tex.split("/")]
            mm = re.fullmatch(r"([\d,.]+)\s*\(([\d,]+)\)", med_max_tex)
            assert mm is not None
            assert (act["numerator"], act["denominator"]) == (num, den)
            assert act["median"] == float(mm.group(1).replace(",", ""))
            assert act["max"] == int(mm.group(2).replace(",", ""))
            assert act["ambiguous_median"] == clean_num(amb_tex)
            assert act["median_queries_over_H"] > 1.0


def test_fig_app_baselines_matches_table(all_data):
    """图 5（fig_app_baselines）与 tab:app_sscan_baselines 全部 34 行 × 5 基线逐格一致。"""
    rows = extract_table_rows(TABLES / "sscan_baselines.tex", "tab:app_sscan_baselines")
    assert len(rows) == 34
    data = all_data["fig_app_baselines"]
    assert len(data["cells"]) == 34
    by_key = {(c["scale"], c["family"], c["r"]): c for c in data["cells"]}

    methods = ("raw_scan", "acc_greedy", "raw_group_test", "raw_attrib", "white_sim")
    for row in rows:
        m = re.fullmatch(r"(S\d)\s+(R0|R1|D1|DT|RT)\s+\$r=(\d+)\$", row[0])
        assert m is not None
        cell = by_key[(m.group(1), m.group(2), int(m.group(3)))]
        assert cell["n_tasks"] == int(row[1])
        assert cell["H"] == clean_num(row[2])
        assert cell["k"] == clean_num(row[3])

        for idx, mname in enumerate(methods):
            parts = row[4 + idx].split("/")
            act = cell["methods"][mname]
            assert f"{act['rate']:.2f}" == parts[0]
            assert act["median"] == clean_num(parts[1])
            if mname == "white_sim":
                assert len(parts) == 2 and act["max"] is None
            else:
                assert len(parts) == 3 and act["max"] == int(clean_num(parts[2]))


def test_exported_data_and_pdfs(all_data):
    """验证导出的 JSON 与计算结果一致，且 5 张图 PDF/PNG 均存在且不含 'Prop.'。"""
    json_path = DEFAULT_OUTDIR / "app_redundancy_data.json"
    assert json_path.is_file(), "缺少 app_redundancy_data.json"
    assert b"\r" not in json_path.read_bytes(), "app_redundancy_data.json 里有 CR：出图脚本写 JSON 要用 newline=\"\\n\"（Windows 上会写成 CRLF）"
    assert json.loads(json_path.read_text(encoding="utf-8")) == all_data

    names = (
        "fig_app_sweep",
        "fig_app_bound",
        "fig_app_sscan",
        "fig_app_complement",
        "fig_app_baselines",
    )
    for name in names:
        pdf_path = DEFAULT_OUTDIR / f"{name}.pdf"
        png_path = DEFAULT_OUTDIR / "preview" / f"{name}.png"
        assert pdf_path.is_file() and pdf_path.stat().st_size > 0
        assert png_path.is_file() and png_path.stat().st_size > 0
        text = subprocess.check_output(["pdftotext", str(pdf_path), "-"], text=True)
        assert "Prop." not in text, f"{pdf_path.name} 包含禁止的 'Prop.' 文本"


def test_bound_vacuous_cells_are_marked(all_data):
    """下界 ≤ 0 的格（表里是负数）在图上画成 ≤0 记号，不能留空：12-01 返工时补的守卫。"""
    from app_figures_redundancy import plot_app_bound

    cells = all_data["fig_app_bound"]["cells"]
    vacuous = [c for c in cells if c["lower_bound"] <= 0]
    assert len(vacuous) == 4
    assert all(c["lower_bound_status"] == "vacuous" for c in vacuous)
    assert all(c["lower_bound_status"] == "positive" for c in cells if c["lower_bound"] > 0)
    fig = plot_app_bound(all_data["fig_app_bound"])
    labels = [t.get_text() for ax in fig.axes for t in ax.texts]
    assert labels.count(r"$\leq 0$") == len(vacuous)


def test_complement_figure_prints_all_three_success_columns(all_data):
    """补集图每行三种方法的「成功/版本」都写在图上（不只写失败的），和数据一一对应。"""
    from collections import Counter

    from app_figures_redundancy import plot_app_complement

    cells = all_data["fig_app_complement"]["cells"]
    methods = ("complement_scan", "complement_pair", "complement_pair_v2")
    expected = Counter(f"{c['methods'][m]['numerator']}/{c['methods'][m]['denominator']}"
                       for c in cells for m in methods)
    fig = plot_app_complement(all_data["fig_app_complement"])
    shown = Counter(t.get_text() for ax in fig.axes for t in ax.texts
                    if re.fullmatch(r"\d+/\d+", t.get_text()))
    assert shown == expected
    assert sum(expected.values()) == 3 * 23
