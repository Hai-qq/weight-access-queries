# When Does Weight Access Save Queries?

### Pricing Weight Reading by LLM Editors Against Ablation Queries

**Qing Gao**

**Paper:** arXiv link coming soon &nbsp;·&nbsp; [Citation](#citation) &nbsp;·&nbsp; [License](#license)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](code/pyproject.toml)

<p align="center">
  <img src="assets/overview.png" alt="Overview: edit tasks, the two ways to find the units to zero, and the ablation-query price of weight access" width="100%">
</p>

*Figure 1 of the paper.* **(a)** An edit task deletes one rule term by zeroing at most *k* first-layer units; equivalent versions agree after rounding. **(b)** Weight-reading LLM editors patch without queries; weight-free methods zero at most *s* units per ablation query and get feedback. **(c)** Median ablation queries that weight-free methods need, by feedback tier.

## TL;DR

We price the weight access of LLM editors by the fewest ablation queries a weight-free method needs to make the same edit. On small ReLU networks with certified-unique edits, pass/fail feedback at *s* equal to the edit size makes that price exceed 10<sup>13</sup> queries for 50% success; when single units are visible, the cheapest tested weight-free methods need tens to about 10<sup>4</sup> queries. Weight-editing evaluations should therefore report the feedback granularity and the intervention limit.

## Abstract

We price the weight access of LLM editors by the fewest ablation queries a weight-free method needs for a given success probability, where each query zeroes (for attention heads, mean-ablates) at most *s* units and returns feedback.
On equivalent, uniqueness-checked small ReLU networks and two GPT-2 small circuits, the savings are organized by the visible order *v* (the smallest ablation that feedback reveals), qualifying-patch density, and *s*.
When *v* > 1, proven lower bounds show large savings in two settings: pass/fail feedback at *s* equal to the edit size requires more than 10<sup>13</sup> queries for 50% success on each of 31 uniformly permuted networks with certified-unique edits, and on the largest five-fold redundant networks with raw outputs and *s* again equal to the edit size, proven bounds (the upper one given count-of-ones units) place expected costs between per-task medians of 670.8 and 3,892.3 queries; there, weight-reading LLMs edit without queries, whereas tested weight-free LLMs mostly took thousands.
When single units are visible (*v* = 1), the cheapest tested weight-free methods take tens to about 10<sup>4</sup> median queries (tight bounds open); on GPT-2 small at *s* equal to the circuit size, group splitting takes a median of 66 queries (greater-than) and pass/fail-only random search 73.5 (IOI).
Weight-editing evaluations should therefore report feedback granularity and the intervention limit, and test on equivalent or secretly renumbered versions.

## Key results

Median ablation queries for the weight-free methods in Figure 1(c). With the weights, a white-box script solves all 32 single-hidden-layer versions with 0 queries.

| Setting | Feedback per query | Best tested weight-free script | Weight-free LLM editor with tools |
|---|---|---|---|
| Single-hidden-layer nets (S4 L2.5, 32 versions), *s* = *k* = 12 | pass/fail | > 10<sup>13</sup> for 50% success (exact bound, 31 certified-unique versions) | — |
| | accuracy | 28,777.5 (tabu search) | 9,736 (11/13 evaluable sessions) |
| | rounded outputs | 145.5 (*scanfit*, held-out versions) | 225.5 (16/16 sessions) |
| | raw outputs | 75.5 (group decomposition; unit scan: *H*+2 = 91) | — |
| Five-fold redundant nets (S4 R1, *r* = 5), *s* = *k* | raw outputs | 2,529.5 (*lean*, held-out versions); proven expected range 670.8–3,892.3 | — |
| | raw outputs, unrestricted *s* | 309.5 (pairwise complement scan) | — |
| GPT-2 small, IOI circuit, *s* = *k* = 11 | two-region pass/fail | 73.5 (random 11-head search, 30/30) | — |

Every number in the paper carries a pointer to the result file it was read from; the per-figure values are in `figure_data.json` when you regenerate the figures (below).

## Installation

Python 3.11 or later with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/Hai-qq/weight-access-queries.git
cd weight-access-queries/code
uv sync --group dev        # numpy, scipy, torch, transformers, pytest
uv run pytest -q
```

The GPT-2 experiments download `openai-community/gpt2` through `transformers`. Paper figures need the `paper` dependency group (`uv sync --group paper`). Running LLM editor sessions needs the corresponding vendor command-line tools and subscriptions; the remote-execution harness (`docs/remote_harness.md`) is optional. Some scripts use POSIX-only modules (`fcntl`) and some tests read the paper's source directory, which is not included.

## Reproducing the paper

### Main-text figures

```bash
cd code
uv sync --group paper
uv run --group paper python scripts/paper_figures.py --outdir figures
```

This redraws main-text Figures 1–4 (and the trap example in the appendix) from the included results and writes the plotted values, with pointers to their source files, to `figures/figure_data.json`. On this release the regenerated `figure_data.json` is byte-identical to the one behind the paper. Appendix figures come from `scripts/app_figures_llm.py` and `scripts/app_figures_redundancy.py`.

### Where each result lives

Paths are relative to `code/`. Scripts named `run_*` run an experiment, `analyze_*` summarize its outputs; most accept `--help`. Each preregistered experiment has a frozen file in `prereg/`.

| Paper | Main scripts | Results |
|---|---|---|
| §2 Setup: tasks, uniqueness and window certificates | `make_routed_tasks.py`, `make_redundant_tasks.py`, `check_uniqueness.py`, `check_window_assumption.py` | `data/`, `runs/uniqueness/`, `runs/window_cert_summary.txt` |
| §3 Feedback ladder (Figure 2) | `run_feedback_curves.py`, `run_acc_search.py`, `run_round_interval.py`, `run_round_distill.py`, `analyze_l25_midtier.py` | `runs/feedback_curves/`, `runs/acc_search/`, `runs/round_interval/`, `runs/round_distill/`, `runs/l25_midtier/` |
| §4 Intervention size and redundancy (Figure 3, Theorems 4.1–4.2) | `run_blackbox.py`, `run_s_scan.py`, `run_distilled_scored.py`, `run_exact_dp.py`, `analyze_tight_bounds.py`, `analyze_r45_pair.py`, `analyze_r5_expand.py` | `runs/blackbox/`, `runs/distilled_scored/`, `runs/tight_bounds/`, `runs/r45pair_summary.txt`, `runs/r5expand/` |
| §5 Two GPT-2 small circuits (Figure 4) | `run_gt_formal.py`, `run_ioi.py`, `run_ioi_heldout.py`, `run_gpt2_ladder.py`, `analyze_gpt2_heads_llm.py` | `runs/gt_formal/`, `runs/ioi_summary.txt`, `runs/ioi_heldout/`, `runs/gpt2_ladder/`, `runs/gpt2_heads_llm/` |
| §6 Predictable failures and tool correction | `make_trap_batch.py`, `analyze_trap_batch.py`, `analyze_claude_editor.py`, `analyze_robustness.py`, `audit_tool_sessions.py` | `runs/trapbatch_summary.txt`, `runs/claude_editor_summary.txt`, `runs/robustness_summary.txt`, `runs/tool_audit_r45_summary.txt` |
| LLM editor sessions (all sections) | `run_sessions.py` with plans from `make_*_plan.py`; harness in `src/wspb/harness/` | one `result.json` per session under `runs/` |
| Appendix tables moved out of the PDF | — | `docs/tables/*.tex` (see `docs/tables/README.md`) |

## Repository layout

Everything is in `code/`. Paths cited in the paper's appendix (for example `runs/r5expand/summary.txt`, `docs/tables/nesting.tex`, `prereg/2026-12-05_gt_formal.md`, `DESIGN.md`) are relative to `code/`. Keep the directory name `code`: some figure scripts and tests locate files as `<parent>/code/...`.

| Path | Contents |
|---|---|
| `src/wspb/` | Python package: networks, patches and tasks (`nets.py`, `patches.py`, `tasks.py`, `families/`), the blind-editing bound, ablation-query algorithms (`blackbox.py`, `acc_search.py`, `round_interval.py`, `distilled.py`, `round_distill.py`), exact dynamic programming (`exact_dp.py`), uniqueness and window certificates, the editor-session harness (`harness/`), the tool-call audit (`tool_audit/`), and the GPT-2 small circuits (`greater_than/`, `ioi/`, `head_permute.py`). |
| `scripts/` | Entry points that generate tasks, run algorithms and editor sessions, and write the summaries under `runs/`. |
| `tests/` | pytest suite. |
| `data/` | Task files: the trained and constructed networks with their edit targets (`*.pkl`), session plans (`plans/`), and the WikiText-2 test split used as a protection set (`wikitext2/`). |
| `runs/` | Experiment outputs: per-experiment summaries (`summary.txt` and similar), scored `*.jsonl` files, and one `result.json` per editor session. Sessions run with query and compute accounting also have `compute.json` and `run_index.json`. |
| `docs/` | Method notes; `docs/tables/*.tex` holds the appendix tables that the paper moved out of the PDF (see `docs/tables/README.md`). |
| `prereg/` | Preregistration files, frozen before the corresponding runs, with OpenTimestamps receipts (`*.ots`; `*.ots.bak` are the pending receipts that `ots upgrade` keeps). |
| `DESIGN.md` | Interface specification and running design log, including the pre-hash predictions and training schedules cited in the appendix. |

## What is not included

- **LLM session transcripts.** Per-turn prompts, replies, raw event streams, stdout/stderr, and the per-session query traces (`turns/`, `turn_*`, `stdout.txt`, `stderr.txt`, `queries.jsonl`) are withheld. Each `result.json` keeps the session's outcome, submitted patch, token usage, error message and tool calls (tool name and parameters), and all summaries are included.
- **Per-session tool-audit replays** (`runs/tool_audit/`, `runs/tool_audit_r45/`), which store the captured output of replayed commands. The audit results are summarized in `runs/tool_audit_summary.txt` and `docs/tables/tool_audit.tex`.
- Raw event streams dumped when a session stopped on a quota error (`STOPPED_QUOTA*.txt`), and the transcript-excerpt column of `runs/gpt2_heads_llm/audit.tsv` (the session, file, line and pattern of each of the 908 audit-pattern hits are kept).
- Launcher logs (`*.log`, `*.err`), and the inputs and outputs of a pilot that the paper does not use.

`runs/gpt2_heads_llm/leaks.txt`, cited in the appendix, does not exist: it is written only for confirmed leaks, and none was confirmed (`runs/gpt2_heads_llm/audit_review.md`).

Scripts and tests that read the withheld files will not run on this copy.

## Replaced local strings

Machine-specific strings were replaced in this release. Absolute paths inside the code repository are now relative to `code/`; other local paths use `<project>`, `<repo>` and `<user>`, the macOS temporary-directory id is `<tmpid>`, the Windows home directory is `C:\Users\user`, the remote host is `remote-pc`, a command-line login URL is `<oauth-login-url>`, and the name of a local helper tool is `localtool` (including the `LOCALTOOL_WORKER` environment variable that the harness sets). Replacements never add or remove lines. Session ids and other random identifiers are unchanged.

`prereg/` is included byte for byte, because its SHA-256 hashes are reported in the paper and anchored with OpenTimestamps. It still contains a Windows account folder number and a temporary-directory id. Some preregistrations also pin the SHA-256 of source files (for example `src/wspb/harness/remote.py`, `runner.py` and `editors.py`); the released copies of those files differ from the pinned originals by the replacements above, so their hashes will not match.

## Language

Most code comments, `DESIGN.md`, the preregistration files and the plain-text summaries are written in Chinese. Identifiers and all numbers are as cited in the paper; the tables in `docs/tables/` are in English.

## Citation

If you use this code or the tasks, please cite:

```bibtex
@misc{gao2026weightaccess,
  title  = {When Does Weight Access Save Queries? Pricing Weight Reading by LLM Editors Against Ablation Queries},
  author = {Gao, Qing},
  year   = {2026},
  note   = {arXiv identifier to be added}
}
```

## License

Code, task files and experiment outputs are released under the MIT License (`LICENSE`), except `data/wikitext2/test.txt`, the test split of WikiText-2 (Merity et al., 2016), which keeps its Creative Commons Attribution-ShareAlike license. GPT-2 small weights are downloaded from Hugging Face at run time and are not included.
