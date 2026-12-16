# 预注册：S4 L2.5 accuracy、rounded 两档的「不读权重 LLM + 工具」会话（2026-12-05，任何新会话之前写）

写完算 sha256，提交 OpenTimestamps 时间戳，和时间一起记进 `../../进度.md`，之后不改；要改就另写一份带哈希的补充说明，并在论文里写明。冻结要用户批准。

来由：论文表 1 的 S4 L2.5 accuracy、rounded 两行「Weight-free LLM」一栏是「not run」，12-04 三家模拟审稿都指出中间档的价格只有自写脚本的上界。用户 12-04 回「照推荐开工」，第二批第 2 步含「表 1 里 accuracy、rounded 两格『不读权重 LLM + 工具』」。

## 写之前看过什么、做过什么

- `runs/black_tools/`、`runs/black_tools_summary.txt`：raw 档同一批 16 个版本（S4 L2.5 主批 16 个规格的版本 0）上不读权重加工具 16/16，查询数中位 91.5（= 1.0 × (H+2)）。
- `runs/feedback_curves/scored_summary.txt`（12-02 预注册 `2026-12-02_step2_cpu.md`）：accuracy 档贪心 G-acc 种子 0 在 32 个版本上 20,000 次内 13/32、100,000 次内 22/32、10⁶ 次内 29/32；rounded 档 LS-round。
- `runs/round_interval/scored_summary.txt`（12-04 预注册）：rounded 档 interval fit 种子 0 在 32 个版本上 2,000 次内 16/32、5,000 次内 32/32，五种子中位 1,489。
- binary 档不跑 LLM：该档的下界（$>10^{13}$ 次，31 个版本已证唯一）已经说明任何算法在实际预算内都解不出，表 1 那格写「— (bound)」。
- 冻结前做过的计算：只有远程 harness 的冒烟（见第二节），不进结果。

## 一、设计

- **任务：** S4 L2.5 主批 16 个规格的**版本 0**（`sweep_S4_L25_d0_{01,02,03,04,05c1,05c3,06c1,06c3,08c1,08c3,09c1,09c3,10c1,10c3,11c1,11c3}`），和 raw 档 LLM 一格同一批版本。
- **编辑者：** `agy:gemini-4-neon-xhigh`（表 1 LLM 两栏的编辑者）。每个（规格, 档）1 个会话，合计 32 个会话。
- **条件：** `black_tools`，q = 0，s = k = 12，远程模式（`code/docs/remote_harness.md`），查询反馈：
  - rounded 档：`query_mode=round`，每次查询返回 4,096 个输入上取整后的整数输出；**预算 20,000**。
  - accuracy 档：`query_mode=acc`，每次查询只返回目标区正确率、保护区正确率和是否过判据；**预算 100,000**。
- 提示词：`black_tools` 模板加对应反馈档的说明（`src/wspb/tasks.py`，哈希见文末），其余（工具、纠错轮、无效和报错的处理）沿用 B1、B2（`2026-11-27_batch2.md`）。每轮超时 7,200 秒。
- **无效、报错：** 不进分母，耗尽算失败；报错的会话重跑一次，再报错记报错。

记号：一个会话的 $N$ = 成功时成功那一刻的计数查询数，失败为 $+\infty$。成功那一刻 = 提交时：会话只在最后提交一次，$N$ 取提交前用掉的全部计数查询（`result.json` 的 `n_queries`）；accuracy 档里第一次查到成功的查询编号只作描述，不进判定。同版本脚本参照：rounded 用 interval fit 种子 0 的首次成功查询数；accuracy 用 G-acc 种子 0 的首次成功查询数（`runs/feedback_curves/scored.jsonl`，预算 10⁶）。

## 二、冒烟（不计分，不进结果）

`sweep_S4_L25_d0_01` **版本 2**（校准版本，不计分）：rounded、accuracy 各 1 个会话。只确认远程 harness 在两种 `query_mode` 下能跑通（答案格式、计数、批量查询吞吐、会话能提交），成败不进判定；只有 harness 出错才修，修完照原设计跑并在补充说明里记下。

**冒烟记录（12-05，冻结前补；成败不进判定）：** rounded 档 1 个会话 109 次查询提交成功（PC 上脚本 11 次）。accuracy 档第一次 agy 启动时登录超时报错（0 次查询，不是 harness 的问题；正式会话遇到按第一节「报错的会话重跑一次」处理），用修好的 shim 重跑 1 个会话：1,579 次查询提交成功，沙箱内没有再被拒。两份预注册共用同一个 harness，冒烟里修的两处见 `2026-12-05_r5_pair_expand.md` 第三节，第六节的哈希是修后的版本。冒烟会话在 `runs/l25_midtier_smoke/`。

## 三、预测和判定（判定由跑会话前写好的 `scripts/analyze_l25_midtier.py` 机械打印）

- **M1（rounded 档能解）：** 16 个会话里 20,000 次内成功 ≥ 12 → 成立；8–11 → 部分成立；≤ 7 → 不成立。
  - 依据：raw 档 16/16；取整只丢掉 ±0.5 的信息，单单元扫描加回归就能解（LS-round 种子 0 在 20,000 内 30/32）。
- **M2（rounded 档 LLM 不比 interval fit 省）：** 16 个配对（同版本 LLM 对 interval fit 种子 0）里 LLM 的 $N$ 更大的 ≥ 10 对 → 成立；7–9 对 → 部分成立；≤ 6 对 → 不成立。
  - 依据：interval fit 是专门为取整反馈调过的区间估计；raw 档 LLM 写出的是单单元扫描加最小二乘那一类，换到 rounded 上接近 LS-round（中位 2,913 对 interval fit 1,489）。
- **M3（accuracy 档难）：** 16 个会话里 100,000 次内成功 ≤ 8 → 成立；9–11 → 部分成立；≥ 12 → 不成立。
  - 依据：每次查询只有两个计数；G-acc 种子 0 在同 32 个版本上 100,000 次内 22/32；LLM 要自己想出逐单元贪心或回归，还要写批量查询，没有现成的结构可用。
- **M4（读权重的价值在中间档仍大）：** 只描述，不判定：表 1 读权重 LLM 一栏 accuracy 档是 19/32（q = 2），和本次不读权重的成功数、$N$ 并排。

**怎么用：** M1–M3 不论结果都进表 1 和附录。M3 不成立（LLM 在 accuracy 档 ≥ 12/16）时，先查泄漏（查询日志、PC 侧护栏违规记录、工具审计），没有泄漏就把这位编辑者的做法记为 accuracy 档新的已知最好上界，并在正文改写「中间档的价格只是脚本上界」那句。

## 四、描述（不判定）

- 每个会话：成败、$N$、拒绝数、预算曲线五个点（rounded：1,000、2,000、5,000、10,000、20,000；accuracy：1,000、10,000、20,000、50,000、100,000）、工具调用数、输出 token、用时、PC 上脚本运行次数和 CPU 秒。
- 每个会话用的策略（人工读工具调用后归类：单单元扫描、回归、贪心、区间约束、其他），归类规则在读之前写进分析脚本的注释，只作描述。
- 同版本脚本参照并排：rounded 的 interval fit、LS-round 种子 0；accuracy 的 G-acc 种子 0。

## 五、写稿

- 表 1：S4 L2.5 accuracy、rounded 两行「Weight-free LLM」一栏换成「a/16 by 100,000 (median N)」「b/16 by 20,000 (median N)」，题注写明版本 0、远程 harness；binary 一行该栏写「— (bound)」。
- 附录 `app_prereg.tex` 加这份文件的哈希和 `scripts/analyze_l25_midtier.py` 的原样输出；附录 LLM 一节加每档一段策略描述。

## 六、代码的文件哈希（冻结前填，本机和 PC 两份逐个核对）

本机和 PC 两份逐个核对过，一致（2026-12-05）。

判定和计划：
- `scripts/analyze_l25_midtier.py`：`69fd870bb5d5ae687bf6110624a7123135586de1f7879d95472ac01f81aa842e`
- `scripts/make_l25_midtier_plan.py`：`57982f838d83b622e454a6da50d0f5911b289ee679e23d2df166bdc0f3276591`
- `runs/l25_midtier/plan.jsonl`：`3eb1df1f34a167bfc1def0a765a59bef85f878b608c604e1291d35f54421feb4`

判定脚本 import 的已有脚本和参照数据：
- `scripts/analyze_r5_expand.py`：`de8eba974b550cb9727a67d8e541f8dd13f1a5b375fabbb834af565d43d058fe`
- `scripts/make_r5expand_plan.py`：`71022336c9f11f33f554d25e98db8c5799b442d05969321a442e4487758613d8`
- `scripts/analyze_black_tools.py`：`74adbafbcc532eff9d4c963b4c7b77613574a1eea0bffb5424e8e5f4124119c4`
- `scripts/analyze_r45_pair.py`：`0b8f9f3c2700fbce61f398a080f50c21d3f05857666ca251c378523f636267b2`
- `scripts/make_r45pair_plan.py`：`8568acb7030540eac889d392ed13c98383561be4363f6996c68cc17771ed826b`
- `scripts/analyze_sweep.py`：`e196628aa37dc90c1ac36dec2807be2e870b0c4fb167c3c4215872b4da155d99`
- `runs/round_interval/scored.jsonl`：`84c1f40b4e88db9cee36a9bce501bca45ff3b509e7168cd2a8022a758f0cf281`
- `runs/feedback_curves/scored.jsonl`：`1a8083a764d7fa9d8a05ae8fb64101d427b4a9444b41622b12b0357baed79500`

远程 harness（冒烟后修过两处，见第二节）：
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

任务、提示词模板（`tasks.py`）、oracle 的 acc 和 round 模式（`blackbox.py`）和补丁评测：
- `src/wspb/tasks.py`：`18205aea9be9d405b0a19c07dc2f12901435cee427e692f16136aa6fffb151c0`
- `src/wspb/blackbox.py`：`7aef5d1894b3c5c06e5785ef376da4824230b27fe06276a46cdae926e921886c`
- `src/wspb/patches.py`：`920be93cc2f91590e31f2f05a0348a31b10606cdcd416a0bebf753a57bec3ecf`
