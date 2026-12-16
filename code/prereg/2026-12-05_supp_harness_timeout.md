# 补充说明：远程 harness 等 PC 回复超时，r=5 正式运行中断（2026-12-05，冻结后写）

适用于两份已冻结的预注册：
- `2026-12-05_r5_pair_expand.md`（sha256 `e02f91a6b5a2cb11823a58aaaed5deb591c1e414f83c9ac21ccdfeb0eb5f18f5`）
- `2026-12-05_l25_midtier_llm.md`（sha256 `fb8a55436861e26372dea586c73473d1c5ff38359fdad91d25e41c419a8d971d`）

两份共用远程 harness。冻结后改了其中 4 个源文件，照预注册开头的规矩另写这份带哈希的补充说明，论文附录 `app_prereg.tex` 列出它的哈希。设计、预测、判定、判定脚本和计划文件都不改。

## 一、出了什么事（事实）

- 12-05 10:45 两份预注册的正式会话开跑（`runs/r5expand/` 48 个、`runs/l25_midtier/` 32 个，各 3 路并发）。
- 会话 `r5x_02_v1_eg_black_b`（agy:gemini-4-neon-xhigh，black_tools，raw，预算 20,000）第 1 轮里，编辑者的脚本 `isolate3.py`（PC 上第 19 次运行）撞到 840 秒的脚本时限。PC 日志 `remote_sessions/r5expand/r5x_02_v1_eg_black_b/log/runs/00019/run.json`：`timed_out: true`，`wall_s` 840.016，`cpu_s` 55.0。
- 脚本被杀以后，PC 还要比对工作目录，再把新产生的答案文件打包传回本机。这时工作目录里约有 1.5 万个答案文件，每个约 23.6 KB。本机等这次回复的上限是脚本时限加 30 秒，共 870 秒，没等到。按 `RemoteWorker.request` 的设计，等不到就关掉连接。
- 编辑者第 2 轮（11:25:33）提交，评测提交时连接已关（`RemoteError: PC worker connection is closed`）。评测提交只接住 `ValueError` 和 `IndexError`，这个异常一路抛到 `run_plan`。`run_plan` 等在途的会话跑完后退出（11:34），后面 36 个会话没有开始。
- 已经跑完的 11 个 r=5 会话都有 `result.json`，没受影响：它们没有走到这条路径（走到了就会同样崩掉）。
- 同一时间 L2.5 正式运行没有出错：11:43 时已完成 7 个，3 个在跑。

## 二、改了什么（4 个源文件，原样 diff 见 `2026-12-05_supp_harness_timeout.diff`）

| 文件 | 改动 | 冻结时 sha256 | 现在 sha256 |
|---|---|---|---|
| `src/wspb/harness/remote.py` | 新增常量 `RUN_REPLY_SLACK_SECONDS = 600`。本机等脚本运行回复的上限从 840 + 30 秒改成 840 + 600 秒。脚本本身的时限仍是 840 秒 | `46e938a73a175410fae3803c26313d930df9692dac3395343198c7d84f2a0152` | `359cf6f20e83596aa97fbcfa8b8615d8d5bd0193584fce78aff33d87cd4fd779` |
| `src/wspb/harness/pcrun_client.py` | 编辑者沙箱里客户端等回复的上限从 900 秒改成 1,500 秒，保持大于本机的 1,440 秒 | `10d8037e94a7693fcdf23c2b574fd2127b47cbb62b8aafff996590810175544c` | `f19638fe23638ea791ed3ed5b323445398f59652b91a8f3d113011a42c0f7de7` |
| `src/wspb/harness/session.py` | 评测试改或提交时遇到 `RemoteError`，会话记 `error = "remote_error: …"` 并结束（未提交，按「报错」归类）。这样的会话收尾时拿不到远程计量，也照常写 `result.json` | `cfe6c111e380a801d7e85b47be712e865820246af8c2bac3ff60b2f4dac6a761` | `4f628be265110e05d4dc5fabf278c229ffd0688c1e377a077cfb034bb8dd51ef` |
| `src/wspb/harness/runner.py` | 新增 `write_crash_result`：会话里出现其他意外异常时，写一份 `error = "harness_error: <类型>: <信息>"`、`submitted_patch = null` 的 `result.json`，计划接着跑。已有 `result.json` 的不覆盖 | `dd86f260f9e7d22b7c6ac3f6f49f96bd3250455c83682de587eb4f3e2f1fbe84` | `5bef8825f9601883dd5d4f16ca89189349b17fc49dffca1d117ac6a6a46a4302` |

两种新的报错在 `scripts/analyze_sweep.py` 的 `classify_result` 里都归为 `error`，因为错误信息不以 `budget_exhausted` 或 `timeout` 开头，又没有提交。这样就走预注册「报错的会话重跑一次，再报错记报错」那一条，判定脚本不用改。

**对编辑者看到的东西有什么影响：** 只在一次 PC 运行连同回传总共超过 870 秒时才不同。以前这时会话整个作废；现在编辑者收到脚本被杀时的结果（退出码、已有输出、回传的文件），会话继续。脚本时限、查询预算、反馈内容和 $N$ 的口径都不变。

**测试：** 新增 3 个回归测试，测试文件现在的 sha256 如下。
- `tests/test_harness_remote.py`：`23238938f8d8f275d28fc9ebcecdfb4599ee3e750f6216d255a728e9fb2dba1a`
  - `test_client_waits_longer_than_pc_run_reply`
  - `test_remote_error_on_submit_is_recorded_not_raised`
- `tests/test_harness_runner.py`：`f05731734d901ea27c6a085d676d010b0d0b48ceea4ffe11b97259bbbfbfc5b0`
  - `test_runner_records_unexpected_session_crash_and_continues`

运行方式：改后的源文件和测试复制到 PC 的独立目录 `C:\Users\12252\wspb_fix2`，用同一个 venv 跑这两个测试文件，25 个通过、1 个失败。失败的 `test_tools_python_read_paths_opens_only_home_interpreter_dirs` 在冻结版代码上同样失败：Windows 上 `Path.home()` 不看 `HOME`。它是只适用于 macOS 的旧测试，和这次改动无关。

## 三、各会话怎么处理

- **`r5x_02_v1_eg_black_b`：** 用新加的 `write_crash_result` 补写报错的 `result.json`（`error = "harness_error: RemoteError: PC worker connection is closed"`，sha256 `83ca5d26a72824e82465b757549046d81bfb0abfcbeb8762df08f38b92d5548f`）。编辑者第 2 轮的提交没有评测过，不计入。按预注册重跑一次，会话名 `r5x_02_v1_eg_black_b_retry1`，由 `scripts/make_r5expand_plan.py --retry` 生成，用修后的代码跑。判定脚本照原样用重跑的结果；重跑再报错就记报错。
- **r=5 已完成的 11 个会话：** 原样保留。
- **r=5 余下的 36 个会话和所有重跑：** 用修后的代码跑。
- **L2.5：** 正在跑的那次正式运行不停。它的本机进程在 10:45 已经载入冻结版的 `remote.py`、`session.py`、`runner.py`，不受文件改动影响。它唯一会碰到的新东西是 shim 里的客户端副本（`/private/tmp/wspb-pcshim/pcrun_client.py`），11:4x 换成了新版。冻结版的本机转发层最多等 870 秒，到时一定给客户端写回一条「PC run failed」的回复。这个时间比旧客户端的 900 秒和新客户端的 1,500 秒都短，所以 L2.5 会话里客户端的行为和换之前完全一样。如果这次 L2.5 运行也撞上同样的崩溃，处理同上：给崩掉的会话补写报错的 `result.json`，余下会话和重跑用修后的代码。
- **PC 一侧：** 这 4 处改动都只在本机执行。PC 上的 worker、护栏、查询 oracle（`pc_worker.py`、`pc_guard.py`、`query_oracle.py`，以及 `remote.py` 里 PC 用到的打包、比对函数）行为不变。按 12-05 定的规矩，计分运行期间不往 PC 运行目录推源码，所以 PC 运行目录 `C:\Users\12252\wspb` 里这 4 个文件等 L2.5 跑完再同步，同步后逐个核对上表的哈希。

## 四、写稿

论文附录列预注册哈希的地方加一行：两份 12-05 预注册冻结后改过远程 harness（等回复的超时和报错处理），见本补充说明及其哈希；有 1 个 r=5 会话因此按报错重跑。
