# 预注册：S4 R1 $r=5$ 两臂配对扩样（版本 1、重复会话、第二个编辑者、成功率—预算曲线）（2026-12-05，任何新会话之前写）

写完算 sha256，提交 OpenTimestamps 时间戳，和时间一起记进 `../../进度.md`，之后不改；要改就另写一份带哈希的补充说明，并在论文里写明。冻结要用户批准。

来由：12-04 三家模拟审稿（`../../论文/审阅/12-04_MultiPlan/`）共同指出「$r=5$ 配对小（8 个规格、只有版本 0、一个编辑者、卡在 2,000 预算）」。用户 12-04 回「照推荐开工」，第二批第 2 步含「$r=5$ 配对扩样：加版本 1、每格重复、Claude Opus 当第二个编辑者、报成功率—预算曲线」。前一份配对预注册：`2026-12-01_r45_pairing.md`（B4–B7）。

## 写之前看过什么、做过什么

- `runs/r45pair_summary.txt`、`runs/r45pair/`、`runs/r45pair_b20k/`：版本 0 上的配对。S4 $r=5$：读权重臂（`white_tools_file`）8/8；不读权重臂 2,000 预算 2/8（1,552、1,854 次），失败的 6 个规格另开 20,000 预算会话 6/6（3,271–4,544 次，中位 3,455.5）。S3 $r=4,5$、S4 $r=4$ 全部两臂都成。
- `runs/r45pair_smoke/`：规格 02 **版本 1** 上的冒烟会话（三个，不计分）。所以规格 02 版本 1 编辑者见过（不同会话之间没有记忆，只影响「实验者看过」这一点，照实披露）。其余 7 个规格的版本 1 没有任何 LLM 会话。
- `runs/distilled/results.jsonl`：lean 提炼脚本在版本 0、1、种子 0 上的探索性结果（含 S4 $r=5$ 版本 1）；`runs/blackbox/redundant_*.jsonl`：`raw_group_test`、`raw_group_shrink` 在版本 0、1 上的结果。
- 冻结前做过的计算：只有远程 harness 的冒烟（见第三节），不进结果。

## 一、设计

- **任务：** S4 R1 $r=5$ 规格 01–08（01–04 在 `data/redundant_r45/`，05–08 在 `data/redundant_r5new/`），**版本 1**。
- **编辑者：**
  - E-G：`agy:gemini-4-neon-xhigh`（和版本 0 配对同一个）。
  - E-C：`claude:claude-opus-5-5`，effort `max`（和 `tools8_claude_opusmax` 同一档）。
- **两臂：**
  - 读权重臂 `white_tools_file`，q = 0：权重只在 `net.json`，0 次查询，交一次补丁。
  - 不读权重臂 `black_tools`，q = 0，raw 反馈，s = k，**每会话 20,000 次计数查询**（一个会话同时给出成功率—预算曲线：预算 B 下算成功 ⇔ 会话成功且成功时已用查询 ≤ B）。
- **会话数：** E-G 每个（规格, 臂）2 个独立会话（重复 a、b），E-C 每个（规格, 臂）1 个。合计 8 × 2 × 2 + 8 × 2 × 1 = **48 个会话**。
- **harness：** 远程模式（`code/docs/remote_harness.md`）：本机只跑编辑者命令行；查询 oracle、补丁评测、编辑者写的 Python 全在远程 PC 上；`net.json` 只放 PC，编辑者只能通过 PC 上跑的脚本读它。每轮超时 7,200 秒，其余（提示词模板、工具、纠错轮、无效和报错的处理）沿用 `2026-12-01_r45_pairing.md` 第一节。和版本 0 配对的差别只有两处：远程算力；不读权重臂预算从 2,000 起步改为一开始就给 20,000。论文里写明。
- **无效、报错：** 无效、报错不进分母，耗尽算失败；报错的会话重跑一次，再报错记报错。

## 二、记号

- 一个会话的查询数 $N$：成功时为成功那一刻的计数查询数（含开头的空集和单单元查询），失败为 $+\infty$。读权重臂 $N=0$（成功）或 $+\infty$。实现上取提交时 `result.json` 的 `n_queries`（会话只在最后提交一次，提交前用掉的计数查询全算）。
- 配对：同一编辑者、同一规格、同一重复编号的两臂会话（E-G 有 16 对，E-C 有 8 对，共 24 对）。
- 在预算 B 下「只读权重成」= 读权重臂成功且不读权重臂 $N>B$；「反向」= 不读权重臂 $N\le B$ 且读权重臂失败。

## 三、冒烟（不计分，不进结果）

规格 02 **版本 2**（计分之外）：E-G 两臂各 1 个会话，E-C 读权重臂 1 个会话。只确认远程 harness 能跑通（编辑者能通过 PC 上的 Python 读 `net.json`、能查询、能提交；计量和日志齐全）。冒烟会话的成败不进任何判定；只有 harness 出错才修，修完照原设计跑并在补充说明里记下。

**冒烟记录（12-05，冻结前补；成败不进任何判定）：** E-G 读权重臂（0 次查询，PC 上脚本 3 次）、E-G 不读权重臂（4,712 次查询，脚本 64 次）、E-C 读权重臂都提交成功；计量、查询日志、运行索引齐全，PC 侧护栏没有违规记录。冒烟发现 harness 两处问题，冻结前已修，第七节的哈希是修后的版本：

- shim 的解释器链到 `/opt/miniconda3`，agy 的沙箱不让执行，agy 会把命令放到沙箱外重试。改成复制到 `/private/tmp/wspb-pyshim-cpython` 的独立 CPython 3.12（`scripts/make_pcshim.sh`，`remote.py` 一行），单独测过 agy 沙箱内能直接执行。
- Claude Code 的 Bash 在同一条命令里写过 heredoc 后，标准输入是一个读不完的句柄，shim 客户端读它会永远阻塞（E-C 会话两次脚本运行卡到超时，多用了一轮纠错）。改成只在 `python3 -`、管道、普通文件、字符设备时读标准输入（`pcrun_client.py`；回归测试 `test_client_skips_stdin_that_never_ends`，PC 上 `test_harness_remote.py` 12 项过）。修后 E-C 读权重臂重跑 1 个冒烟会话：1 轮、99 秒提交成功，没有卡住。

冒烟会话在 `runs/r5expand_smoke/`。

## 四、预测和判定（判定由跑会话前写好的 `scripts/analyze_r5_expand.py` 机械打印）

- **X1（读权重臂）：** E-G 16 个会话成功 ≥ 14 且 E-C 8 个会话成功 ≥ 6 → 成立；E-G ≥ 12 且 E-C ≥ 5 → 部分成立；其余 → 不成立。
  - 依据：版本 0 上 E-G 8/8；E-C 在 S4 L2.5 工具条件下也能读权重（`tools8_claude_opusmax`）。远程模式下 `net.json` 只能用脚本读，可能多一点失败。
- **X2（主检验，预算 2,000 的配对）：** 24 对合计，A = 「只读权重成」对数，R = 「反向」对数。A ≥ 15 且 R ≤ 1 → 成立；A ≥ 10 且 R ≤ 3 → 部分成立；其余 → 不成立。另报双侧精确符号检验的 p（A 对 R）和每个编辑者分开的 A、R。
  - 依据：版本 0 上 E-G 在 2,000 内 2/8，读权重 8/8（A = 6）。
- **X3（成功率—预算曲线，E-G 不读权重臂 16 个会话）：** 2,000 次内成功 ≤ 6/16，且 20,000 次内成功 ≥ 14/16 → 成立；其中一条不成立 → 部分成立；两条都不成立 → 不成立。另报：$N$ 的中位、四分位（失败记 $+\infty$），B = 1,000、2,000、5,000、10,000、20,000 五个点的成功数，两个重复之间的 $N$ 差（每个规格 |a − b|）的中位。
- **X4（第二个编辑者）：** E-C 不读权重臂 8 个会话 20,000 次内成功 ≥ 6 → 成立；4–5 → 部分成立；≤ 3 → 不成立。另报 E-C 的曲线五个点和中位，和 E-G 并排。
- **X5（和提炼脚本比，描述性预测）：** E-G 不读权重臂 16 个会话的 $N$ 中位 ≥ 同 8 个版本 1 任务上 lean 提炼脚本（种子 0，`runs/distilled/results.jsonl`）的中位 → 成立，否则不成立。不进总结论，只决定正文能不能说「提炼成脚本后不比 LLM 差」。
  - 依据：lean 从 LLM 会话提炼并去掉了冗余步骤；版本 0 上 LLM 20,000 预算会话中位 3,455.5，lean 探索性 S4 $r=5$ 中位 2,706.5。

**总结论只看 X2**：成立 → 正文 C2 的配对结论扩到「两个编辑者、两个版本、重复会话」；部分成立 → 照实报，正文写条件；不成立 → 先查泄漏（工作目录、查询日志、PC 侧护栏的违规记录、工具审计），没有泄漏就把配对结论改弱，照实写。

## 五、描述（不判定）

- 每个会话：成败、$N$、拒绝数、开头是否逐个清零 H 个单元、工具调用数、输出 token、用时、远程计算量（PC 上脚本运行次数、墙钟秒、CPU 秒）。
- 读权重臂：会话里在 PC 上跑了多少次本地模拟（脚本运行次数和 CPU 秒），作为「读权重 0 次查询」背后的计算量。
- 同版本 `raw_group_test`、`raw_group_shrink` 的查询数并排。

## 六、写稿

- 表 1 $r=5$ 一行「Weight-free LLM」一栏：版本 0 的旧数保留，另加版本 1 的「E-G a/16 by 2,000, b/16 by 20,000 (median N); E-C c/8 by 20,000」，题注写明版本 1、20,000 预算、远程 harness。
- 附录 `app_prereg.tex` 加这份文件的哈希和 `scripts/analyze_r5_expand.py` 的原样输出。
- 成功率—预算曲线进附录一张图（两条编辑者曲线，加 lean 和 improved GT 的同版本分布作参照）。

## 七、代码的文件哈希（冻结前填，本机和 PC 两份逐个核对）

本机和 PC 两份逐个核对过，一致（2026-12-05）。

判定和计划：
- `scripts/analyze_r5_expand.py`：`de8eba974b550cb9727a67d8e541f8dd13f1a5b375fabbb834af565d43d058fe`
- `scripts/make_r5expand_plan.py`：`71022336c9f11f33f554d25e98db8c5799b442d05969321a442e4487758613d8`
- `runs/r5expand/plan.jsonl`：`011d9637d864e3f7e62cdefc9f81db7f60c0a7ee5aec405ced10c64d4bbf109a`

判定脚本 import 的已有脚本和参照数据：
- `scripts/analyze_black_tools.py`：`74adbafbcc532eff9d4c963b4c7b77613574a1eea0bffb5424e8e5f4124119c4`
- `scripts/analyze_r45_pair.py`：`0b8f9f3c2700fbce61f398a080f50c21d3f05857666ca251c378523f636267b2`
- `scripts/make_r45pair_plan.py`：`8568acb7030540eac889d392ed13c98383561be4363f6996c68cc17771ed826b`
- `scripts/analyze_sweep.py`：`e196628aa37dc90c1ac36dec2807be2e870b0c4fb167c3c4215872b4da155d99`
- `runs/distilled/results.jsonl`：`94a67de3e517855511f9183766033aeb098a8c0ae0ec31bc083a9a974d64d75d`

远程 harness（冒烟后修过两处，见第三节）：
- `src/wspb/harness/session.py`：`cfe6c111e380a801d7e85b47be712e865820246af8c2bac3ff60b2f4dac6a761`
- `src/wspb/harness/remote.py`：`46e938a73a175410fae3803c26313d930df9692dac3395343198c7d84f2a0152`
- `src/wspb/harness/pc_worker.py`：`c82888d254d4f9d7a434e8e2bb40ec90e4c7a00c8665157dfcd49224c7decd68`
- `src/wspb/harness/pc_guard.py`：`b7bbca2f73be512ad7b97dfed531b6cf887459f31774ac8fcb10374b3faacb6a`
- `src/wspb/harness/query_oracle.py`：`f04b229f62559b425d07457923a4427599e74c4d8ae6727a8fa5df5c6fa96169`
- `src/wspb/harness/editors.py`：`c73b08ce0a2ecf4cc859ee6e8dcb98acb9c8522dfa3f22c13d40d424da067831`
- `src/wspb/harness/runner.py`：`dd86f260f9e7d22b7c6ac3f6f49f96bd3250455c83682de587eb4f3e2f1fbe84`
- `src/wspb/harness/remote_tasks.py`：`d1508d5edfbcfc5befbec7cfbc3b7c6f019e295deb3265bece8b5baf1198ae3b`
- `src/wspb/harness/pcrun_client.py`：`10d8037e94a7693fcdf23c2b574fd2127b47cbb62b8aafff996590810175544c`
- `src/wspb/harness/__init__.py`：`b53e4e5f31903c92b9db55a868712a66c1d51ec6d58277861a062b686bff5f48`
- `scripts/run_sessions.py`：`083218d56c6c3cb0c591072fded7a9bab24ece226b07015c4a232094445208d2`
- `scripts/make_pcshim.sh`：`b2eaba908a84de508ea89aad7c6e6323e703ce337fe305e694c506c6af4600de`

任务、提示词模板、oracle 和补丁评测：
- `src/wspb/tasks.py`：`18205aea9be9d405b0a19c07dc2f12901435cee427e692f16136aa6fffb151c0`
- `src/wspb/blackbox.py`：`7aef5d1894b3c5c06e5785ef376da4824230b27fe06276a46cdae926e921886c`
- `src/wspb/patches.py`：`920be93cc2f91590e31f2f05a0348a31b10606cdcd416a0bebf753a57bec3ecf`
