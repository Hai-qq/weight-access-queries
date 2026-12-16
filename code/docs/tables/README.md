# Full appendix tables

The paper's appendix replaces several long result tables with figures or short summaries;
four of them (`prereg_index`, `sscan_r1`, `ioi_methods`, `trap_batch`) are also back in the PDF appendix in condensed form.
This folder keeps each of those tables verbatim (LaTeX `table` environments, including the
`% src` comments that point to the result files they were read from), so readers can check
every number behind a figure.

The figure scripts' guard tests (`tests/test_paper_figures.py`,
`tests/test_app_figures_*.py`) compare the plotted numbers against these tables.

| File | Former label | Shown in the paper as |
|---|---|---|
| `prereg_index.tex` | `tab:app_prereg_index` | condensed table back in the preregistration appendix (12-02), with the 12-01/12-02 verdicts added |
| `algorithm_map.tex` | `tab:app_alg_map` | one-sentence pointer in the algorithms appendix |
| `sweep_l0_l2.tex` | `tab:app_sweep` | Figure `fig:app_sweep` (L0--L2 difficulty sweep) |
| `lower_bound.tex` | `tab:app_lower_bound` | Figure `fig:app_bound` (lower bound vs. measured queries) |
| `mean_field.tex` | `tab:app_mean_field` | Figure `fig:app_bound` (simulation dots) |
| `sscan_r1.tex` | `tab:app_sscan_r1` | Figure `fig:app_sscan` (a)--(c) and a condensed table back in the appendix (12-02) |
| `sscan_d1_rt.tex` | `tab:app_sscan_d1_rt` | Figure `fig:app_sscan` (d)--(e) |
| `sscan_complement.tex` | `tab:app_sscan_comp` | Figure `fig:app_complement` |
| `sscan_baselines.tex` | `tab:app_sscan_baselines` | Figure `fig:app_baselines` |
| `sscan_prereg.tex` | `tab:app_sscan_prereg` | verdict summary sentence (P1--P10) |
| `ioi_methods.tex` | `tab:app_ioi_methods` | Figure `fig:app_ioi_methods` and a condensed table back in the appendix (12-02) |
| `ioi_partial.tex` | `tab:app_ioi_d1` | main-text Figure `fig:ioi` (b) |
| `ioi_backup.tex` | `tab:app_ioi_d2` | Figure `fig:app_ioi_backup` |
| `ioi_pairs.tex` | `tab:app_ioi_pairs` | Figure `fig:app_ioi_pairs` |
| `ioi_verdicts.tex` | `tab:app_ioi_verdicts` | verdict summary sentence (12 IOI checks) |
| `coef_pairs.tex` | `tab:app_coefpairs` | Figure `fig:app_coefpairs` |
| `trap_batch.tex` | `tab:app_trapbatch` | Figure `fig:app_traps` (a) and a condensed table back in the appendix (12-02) |
| `trap_mechanisms.tex` | `tab:app_trap_mech` | Figure `fig:app_traps` (b) |
| `trap_dose.tex` | `tab:app_dose` | Figure `fig:app_traps` (c) |
| `impostor_margin.tex` | `tab:app_curve` | Figure `fig:app_traps` (d) |
| `claude_tools.tex` | `tab:app_claude_tools` | Figure `fig:app_tools` (c) |
| `tool_audit.tex` | `tab:app_tool_audit` | Figure `fig:app_tools` (a)--(b) |
| `editor_axis.tex` | `tab:app_editor_axis` | Figure `fig:app_editor_axis` |
| `nesting.tex` | `tab:app_nesting` | caption of `fig:app_editor_axis` and text in the failure-mode appendix |
| `weightfree_tools.tex` | `tab:app_blacktools` | Figure `fig:app_blacktools` |
| `prereg_early.tex` | `tab:app_prereg_early` | summary sentence in the preregistration appendix (exceptions listed) |
| `ioi_k1k2.tex` | `tab:app_ioi_k1k2` | K1/K2 paragraphs in the IOI appendix |
