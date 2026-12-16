# 补充说明：scanfit 的探索结果、冻结配置和预测阈值（2026-12-08，第二次批准前写）

适用于预注册 `2026-12-08_round_distill.md`（设计 12-08 第一次批准）。本文件在版本 0、1 的两轮探索做完之后、scanfit 在版本 2、3 上还没有任何运行时写；用户 12-08 第二次批准（回「批准，严格读法」）后，和预注册一起冻结（预注册第七节钉住本文件的 sha256），再在版本 2、3 上计分。阈值只用版本 0、1 的探索结果定。interval fit 在版本 2、3 上的校准结果 12-04 就有，项目里早已知道它的大致水平；定阈值没有用它。

## 一、探索做了什么（事实）

- **代码：** `src/wspb/round_distill.py`（scanfit）、`scripts/run_round_distill.py`、`scripts/analyze_round_distill.py`、`tests/test_round_distill.py` 由 Codex 照策略说明 `docs/round_distill_strategy.md` 写，Claude 验收；之后 Codex（gpt-6.2-sol，high）只读审查三轮，必修项都已修。填好冻结配置和阈值后，PC 上 7 份相关测试（`test_prereg_lock`、`test_round_distill`、`test_round_interval`、`test_ioi_heldout`、`test_ioi_step4`、`test_gpt2_ladder`、`test_gt_formal`）321 个全过。探索的每一行都记了 `round_distill.py` 的 sha256，两轮全部是同一版 `503be38a92af13a3c5c2d807d7d9f96e00075968aec3e2fb1fc72e92c8ece08f`。
- **范围：** S4 L2.5 主批 16 个规格的版本 0、1，种子 0–4，每个配置 160 个运行，预算 20,000，PC 上 `--jobs 4`。interval fit 的配对对照取已有的 `runs/round_interval/scored.jsonl`（deadzone+uniform，版本 0、1，五种子；sha256 `84c1f40b…`），没有重跑。
- **E1：** 固定 E 阶段为 `ls`、B = 64、M₂ = 1，网格 `denoise` × M₁ × L 共 12 个配置（`runs/round_distill/configs_e1.json`，sha256 `16cc71ed…`）。12:32 之后启动，14:54 之前跑完，1,920 行。E1 启动时行里还没有 `code_sha256` 字段，跑完后照启动时的同一版补上；原件 `explore_e1_original.jsonl`（`930e5639…`）和补后副本 `explore_e1_backfilled.jsonl`（`0b74310d…`）都留在 PC 的 `runs/round_distill/`。
- **E2：** 固定 E1 胜者的 `denoise`、M₁、L，网格 `estimator` × B × M₂ 共 12 个配置（`configs_e2.json`，sha256 `f7f4bc4d…`；E1 胜者就是其中的 ls/64/1，没有重跑），和 `analyze_round_distill.e2_grid` 逐项核对一致。PC 上 14:58 启动、19:18 跑完（`exit=0`），新增 1,760 行。同时 PC 上在跑 (c) 的校准（16 个线程）。
- **汇总：** `analyze_round_distill.py --mode explore --configs configs_e1.json configs_e2.json`，输入 `runs/round_distill/explore.jsonl`（3,680 行，sha256 `82adfec97c9d17d6811bbe22293f327e667c028cd9967c6905fbd26913cea6cf`），输出 `explore_summary.txt`、`explore_summary.json`（sha256 `447214ac748fd4d26a5b60c0a6d4713cced41265a48620bf95253cad99f5f13c`）。24 个配置（去重后 23 个）每个都 160/160 解出。

## 二、冻结配置

按策略说明里事先定死的规则挑（160 个运行的查询数中位最小；相同比 20,000 内解出数，再相同比平均，再相同取表里靠前的）：

- **E1 胜者 `e1_relu_lp_m1_L0`：** 中位 157，和 `e1_none_m1_L0` 并列，两者都 160/160 解出，平均 204.1 对 225.1。
- **E2 胜者 `e2_deadzone_B32_m23`：** 中位 125.5，和 `e2_ls_B32_m23` 并列，两者都 160/160 解出，平均 159.2 对 173.6。

`FROZEN_CONFIG` = `denoise=relu_lp`、M₁ = 1、L = 0、`estimator=deadzone`、B = 32、M₂ = 3、n_sub = 400、T_milp = 60 秒。计分只用它（运行脚本里的配置名是 `frozen`）。测试 `test_frozen_config_and_thresholds_match_exploration` 按同一规则从 `explore_summary.json` 的各配置统计重新选出 E2 胜者，钉住 `FROZEN_CONFIG` 逐项等于它在 `configs_e2.json` 里的参数。

胜者在版本 0、1 上（`explore_summary.txt` 第 561–590 行）：

| | 数 |
|---|---|
| 中位、Q1、Q3、最大 | 125.5、93.5、194、970 |
| 解出 | 160/160，全部在 1,000 次内 |
| 分系数类中位（版本 0 / 版本 1） | c3 91.5（91.5 / 91.5），c1 159.5（177 / 159），无后缀 127（124.5 / 127） |
| 和 interval fit 配对 | 160 对，更少 160，更多 0 |
| 回退触发 | 110/160 |
| c3 查询数 ≤ H + 1 + m | m = 1–6 都是 45/60 |
| B4 整数规划超时 | 6 个运行各 1 次 |

写进 `FROZEN_CONFIG` 只改了 `round_distill.py` 里这一个常量（加一行注释），算法代码没动；文件的 sha256 因此从探索时的 `503be38a…` 变成第七节钉住的值，计分行记的是新值。差异：

```diff
-FROZEN_CONFIG: ScanfitConfig | None = None
+# E2 胜者 e2_deadzone_B32_m23（runs/round_distill/explore_summary.txt，补充说明 2026-12-08_supp_round_distill.md 第二节）。
+FROZEN_CONFIG: ScanfitConfig | None = ScanfitConfig(
+    denoise="relu_lp", m1=1, complete_limit=0, estimator="deadzone", refit_every=32, m2=3,
+    n_sub=400, milp_time_limit=60.0,
+)
```

## 三、预测阈值（填进 `analyze_round_distill.THRESHOLDS`）

预测的形式和判定照预注册第三节，不改；下面只填阈值，每条写明出自哪个探索数、留了多少余量。

- **DR1（配对，主预测）：a = 144，b = 8。** 160 对里 scanfit 更少的 ≥ 144 对（90%），更多的 ≤ 8 对（5%）。
  - 探索：胜者 160 / 0；23 个配置里最差的是更少 155、更多 5（不去噪且 L = H 的几个）。
  - 余量：换版本后 interval fit 和 scanfit 都会变，允许 16 对不是「更少」、其中至多 8 对「更多」。探索里 scanfit 最多 970 次；interval fit 在版本 0 种子 0 的 16 个版本上是 625–2,913 次（预注册「写之前看过什么」一节），两边只在尾部有重叠。
- **DR2（c3 一扫就够）：m = 1，c = 40。** c3 的 60 个运行里，查询数 ≤ H + 2 的 ≥ 40 个。
  - m 取冻结配置的 M₁ = 1：扫描 H + 1 次后只核验排第一的候选，所以 m = 1 就是「扫描后第一次核验就成功」。不中就进回归回退，回退里每个随机子集本身也是一次查询、也可能直接命中，所以 m 再大就会把回退早期碰巧命中的运行也算进来；探索里 m = 1–6 的计数都是 45/60，没有出现这种情况。
  - 探索：45/60。按（规格，版本）格看，12 格里 9 格的五个种子都在 H + 2 次解出，另 3 格（05c3 版本 0、09c3 版本 0 和 1）五个种子都没有。逐格查询数（种子 0–4 排序后；括号里是 H）：05c3 版本 0 162、162、162、162、197，版本 1 全 94（92）；06c3、08c3 两个版本全 91（89）；09c3 版本 0 159、159、194、194、194，版本 1 229、229、229、229、264（89）；10c3 两个版本全 92（90）；11c3 两个版本全 76（74）。同一格五个种子是否在 H + 2 内解出，这次全都一致，但这只是观察：种子会改变 B4 抽的 400 个输入和平局的次序，排第一的候选可能随种子变，计分版本上不保证一格的五个种子同进同出。
  - 余量：按格算，允许比探索多 1 格失败（8 格 × 5 = 40）；种子之间不一致时照样按运行数计。
- **DR3（c1 和无后缀的中位）：d₁ = 240，d₂ = 191。** c1 类五种子中位 ≤ 240，无后缀类 ≤ 191。
  - 探索：c1 159.5（版本 0 177、版本 1 159），无后缀 127（124.5、127）。
  - 余量：取探索中位的 1.5 倍向上取整。c1 各规格在版本 0 上的中位在 109–264 之间，哪几格要进回归回退对类中位影响很大，所以留得比 lean（约 9%）宽。作为参照，rounded LLM 会话在版本 0 上 c1 六个规格 N 的中位 705.5、无后缀四个规格的中位 388。
- **DR4（不失败）：** 不需要阈值。探索 160/160，最多 970 次，预算 20,000。

## 四、和预注册草稿不一样的地方

1. **目标取 `desired_output`：** 草稿第一节写「由目标文字（`goal_text`）给出要去掉的项」。读会话脚本发现，没有一个会话去解析目标文字，都直接用 `task.json` 公开的 `desired_output`；scanfit 照这样做（策略说明第二节 A）。这仍然只用公开字段，防偷看的口径不变。
2. **步骤比草稿细：** 草稿第一节的四步按会话脚本写成了 A 扫描、B 离线候选（B1 最小二乘阈值、B2 贪心、B3 增删换局部搜索、B4 限时 L1 整数规划、B5 可选的 ReLU 去噪）、C 核验 M₁ 个、D 邻域补全至多 L 次、E 回归回退。草稿里的一个 M 因此拆成 M₁（扫描后核验几个）和 M₂（每次重拟合后核验几个），另加 L 和 `denoise` 两个参数。哪些会话步骤没取、为什么，见策略说明第四节。
3. **重拟合节奏：** 草稿写「例如每 B 次查询一次」。实现是每抽满 B 个新的随机子集重拟合一次：核验查询不计入 B，但和全部真实查询一样并入观测。例子见策略说明第二节 E。
4. **总判定的读法（用户 12-08 第二次批准时确认）：** 预注册第三节写「DR1、DR4 都成立 → 成立；DR1 成立、DR2/DR3/DR4 有不成立 → 部分成立」。当 DR1、DR4 成立而 DR2 或 DR3 不成立时，两句都适用。判定脚本按严的读法：**DR1–DR4 四条全成立才算「成立」**；DR1 成立、其余有一条不成立算「部分成立」；DR1 不成立算「不成立」。用户 12-08 回「批准，严格读法」，按这个读法冻结，预注册第三节的判定句后也补了同样的说明。
5. **B4 整数规划超时：** HiGHS 按墙钟限时 60 秒。超时的那次求解返回什么候选取决于机器当时的负载，这些运行不保证逐字复现。探索里 E1 共 10 次（都在不去噪的 6 个配置里），E2 新增的 11 个配置共 25 次（B 越小重拟合越多、调用越多）；胜者 6 次，都在无后缀规格（02 版本 0 种子 1–4、02 版本 1 种子 4、04 版本 1 种子 2），这些运行仍然解出了。汇总照实报超时次数；K1–K3 不受影响。为少超时，计分等 PC 上 (a) 和 (c) 的运行结束后再跑。
6. **05c3 和 LLM 会话：** 策略取自 LLM 会话，但 scanfit 不是逐个会话的回放。版本 0 上逐规格比（`explore_summary.txt` 第 574–590 行），scanfit 中位比 LLM 的 N 多的有 01（182 对 145）、05c3（162 对 95）、06c1（124 对 97），相同的有 06c3、10c3、11c3，其余 10 个规格 scanfit 更少。05c3 版本 0 上，LLM 会话核验了 2 个候选（11 元、12 元）就成功；scanfit 排第一的候选不中，E1 里核验前 3 个、前 6 个的配置五个种子也都不中（c3 ≤ H + 1 + m 仍是 45/60），即这几个运行里 scanfit 排名前 6 的候选都不是成功补丁，会话交出的那个集合不在其中；开邻域补全（L = H）的配置在补全阶段找到，五种子中位 147–150（12-08 冒烟时那一次是第 52 个补全查询）；冻结配置不补全，靠回归回退找到，五个种子是 162、162、162、162、197。为什么排名没把它排进前 6，没有再深挖；这一点只作为描述在论文里写明。
7. **第七节的文件表：** 草稿第七节列了 13 个文件。冻结锁现在要求钉住 `run_round_distill.REQUIRED_FILES`：两个入口的项目内导入闭包（`prereg_lock.import_closure`，函数里的导入也算），加策略说明、本文件，再加数据——16 个任务文件 `data/sweep/*.pkl`、K2 的对照 `runs/round_interval/calib.jsonl`（sha256 `498f4bee…`）、两份探索配置和 `explore_summary.json`，以及正式汇总里并列的 rounded LLM 会话 N 所在的 `runs/l25_midtier/summary.txt`（16 个规格都在这一份里，汇总不会再去读未钉住的会话目录）。第七节按这份清单重填，另加两份测试。测试 `test_frozen_config_and_thresholds_match_exploration` 按挑选规则从 E2 汇总重新选胜者，钉住 `FROZEN_CONFIG` 等于它、六个阈值逐项等于第三节，并确认单靠这份 `summary.txt` 就能读全 16 个 N。
8. **预计用时：** E2 每个运行平均约 36 CPU 秒。计分 160 个 scanfit 运行用 `--jobs 8` 约 15 分钟，interval fit 160 个运行每个几秒，合计半小时以内。

## 五、批准后做什么

1. 第七节的哈希在本机和 PC 上逐个核对一致后，算预注册的 sha256，`ots stamp`，和时间一起记进 `../../进度.md`；回执推到 PC。
2. PC 上 (a) 和 (c) 的运行结束后，跑 `scripts/run_round_distill.py --versions scored2 --allow-scored --seeds 0 1 2 3 4 --jobs 8`，再跑 `scripts/analyze_round_distill.py`。
3. 汇总的原样输出、预注册和本文件的哈希写进附录 `app_prereg.tex`；按预注册第四节写稿。
