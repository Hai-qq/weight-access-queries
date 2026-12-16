# When Does Weight Access Save Queries?

Code, tasks and experiment outputs for the paper *When Does Weight Access Save Queries? Pricing Weight Reading by LLM Editors Against Ablation Queries* (Qing Gao, 2026). The arXiv link will be added here once the preprint is posted.

Everything is in `code/`. Paths cited in the paper's appendix (for example `runs/r5expand/summary.txt`, `docs/tables/nesting.tex`, `prereg/2026-12-05_gt_formal.md`, `DESIGN.md`) are relative to `code/`. Keep the directory name `code`: some figure scripts and tests locate files as `<parent>/code/...`.

## Layout of `code/`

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

## Setup

Python 3.11 or later with [uv](https://docs.astral.sh/uv/):

```bash
cd code
uv sync --group dev        # numpy, scipy, torch, transformers, pytest
uv run pytest -q
```

The GPT-2 experiments download `openai-community/gpt2` through `transformers`. Paper figures need the `paper` dependency group (`uv sync --group paper`). Running LLM editor sessions needs the corresponding vendor command-line tools and subscriptions; the remote-execution harness (`docs/remote_harness.md`) is optional. Some scripts use POSIX-only modules (`fcntl`) and some tests read the paper's source directory, which is not included.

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

## Third-party data

`data/wikitext2/test.txt` is the test split of WikiText-2 (Merity et al., 2016), distributed under the Creative Commons Attribution-ShareAlike license. GPT-2 small weights are downloaded from Hugging Face at run time and are not included.

## License

Code, task files and experiment outputs are released under the MIT License (`LICENSE`), except `data/wikitext2/test.txt`, which keeps its CC BY-SA license.
