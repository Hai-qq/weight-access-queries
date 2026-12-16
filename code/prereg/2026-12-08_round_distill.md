# 预注册：从 rounded 档 LLM 会话提炼的不读权重脚本（scanfit），和 interval fit 在 S4 L2.5 版本 2–3 上配对比较（2026-12-08 起草，提炼脚本任何运行之前写）

**状态：两次批准都已完成，已冻结。第一次（设计）12-08 批准（用户回「三份都批准」）；版本 0、1 的两轮探索做完后，写了补充说明 `2026-12-08_supp_round_distill.md`（冻结配置、阈值、和草稿不一样的地方），第七节哈希 12-08 填好；第二次批准 12-08（用户回「批准，严格读法」），随后冻结，sha256 和 OpenTimestamps 时间记在 `../../进度.md`。冻结时 scanfit 还没在版本 2、3 上跑过。**
- **第一次批准（本稿）：** 定下要提炼什么、怎么防偷看权重、在哪些版本上探索、在哪些版本上计分、预测的形式。批准后才去取会话脚本、写策略说明、交 Codex 写代码、在版本 0–1 上探索。
- **第二次批准：** 探索做完后，另写一份带哈希的补充说明，把第三节每条预测的阈值填上（和 lean 的做法相同：阈值来自探索版本，计分版本没跑过）。用户批准后冻结这份文件和补充说明，算 sha256、提交 OpenTimestamps，再在版本 2–3 上计分。

来由：
- 论文里 rounded 档「最佳实测」是 interval fit（五种子中位 1,489，`runs/round_interval/scored_summary.txt`），但 12-05 的 rounded 档 LLM 会话（不读权重，版本 0）16/16 成功、N 中位 225.5，和同版本种子 0 的 interval fit 配对，LLM 用的查询严格更多的是 0/16 对（mid-M2 不成立，`runs/l25_midtier/summary.txt` L87）。也就是说表 1 rounded 档的脚本数只是我们自己写的算法的上界，LLM 的策略更省。
- R1 上已经这样做过一次（`prereg/2026-12-05_distilled_lean.md`）：把不读权重 LLM 的策略写成确定性脚本，在留出版本上计分，表 1 换成脚本的数。
- 12-08 用户回「先写预注册」，选「三项都写」，本文件是其中的 (b)。

## 写之前看过什么、做过什么

- **rounded 档 LLM 会话**（`runs/l25_midtier/`，16 个，全在版本 0）：
  - 策略标签（`strategy_labels.json`，两个只读子代理按冻结规则判的）：单单元扫描 5（05c3、06c3、08c3、10c3、11c3），回归 8（02、04 和 6 个 c1），贪心 3（01、03、09c3）。
  - N：五个单单元扫描会话 95、91、96、92、76，即 H + 1 次单单元查询之后再核验 1–6 次；c1 的会话 411–991（06c1 是 97）；01–04 是 145、600、182、594；09c3 269。
  - 会话里写的脚本只存在 Antigravity 的会话记录里（`~/.gemini/antigravity-cli/brain/<会话 id>/.system_generated/logs/transcript_full.jsonl`），会话目录里只有 `queries.jsonl`、`run_index.json`、`turns/`。五个单单元扫描会话的 id 已知（见第六节），其余 11 个要按 `run_index.json` 的时间和参数对上。
- **同版本 interval fit（种子 0，版本 0）：** 625、1,489、745、1,409、1,489、1,489、2,881、1,441、2,881、2,881、2,881、1,441、1,457、2,913、2,401、2,401（规格顺序 01、02、03、04、05c1、05c3、06c1、06c3、08c1、08c3、09c1、09c3、10c1、10c3、11c1、11c3）。interval fit 只在 $(H+1)\cdot 2^j$ 次时重拟合，首次成功落在检查点加几次核验上。
- **版本 2–3 用过什么：** interval fit 的校准（`runs/round_interval/calib.jsonl`，deadzone+uniform 五种子 160 行，另有 ls+uniform 160 行和两种 Thompson 各 32 行）、LS-round（`runs/feedback_curves/calib.jsonl` 800 行）、accuracy 档算法（`runs/acc_search/calib.jsonl` 736 行）都在版本 2、3 上跑过，各 2 个版本各占一半。**LLM 会话和任何提炼脚本都没碰过版本 2–3。** interval fit 选估计器（deadzone 还是最小二乘）用的就是版本 2–3，所以在版本 2–3 上比，对 interval fit 有利，对我们要说的「提炼脚本更省」是保守的。
- `src/wspb/round_interval.py` 和 `scripts/run_round_interval.py` 的 sha256 现在仍是 12-04 冻结时的值（`88ad0d84…`、`9482ee93…`），所以版本 2–3 上的 interval fit 可以用同一份代码重跑。
- **冻结前没有做的：** 没取会话脚本，没写提炼脚本，也没在任何版本上跑过它。

## 一、要提炼什么（第一次批准后由 Claude 写成 `docs/round_distill_strategy.md`，再交 Codex 实现）

从 16 个会话的脚本里取共同起作用的步骤，预计是这几步（以读到的脚本为准，写进策略说明，和这里不一样的地方在补充说明里列出）：
1. **单单元扫描：** 查空集和 H 个单单元（H + 1 次），得到每个单元在 4,096 个输入上的取整差 $d_u(x) = y_\emptyset(x) - y_u(x)$。
2. **离线求解：** 由目标文字（`goal_text`）给出要去掉的项 $c\cdot t(x)$，在 $|S| = k$ 的约束下找让 $\sum_{u\in S} d_u(x)$ 最接近 $c\cdot t(x)$ 的集合。候选来源：按单元得分取前 k、贪心加交换的局部搜索（目标是逐输入残差的平方和）、限时的 0/1 整数规划。
3. **逐个核验：** 候选按预测残差从小到大，一次查一个，查到成功即停。
4. **回退：** 核验 M 个候选都失败后，转入回归阶段：均匀随机查新的 k 子集，比 interval fit 更密地重拟合（例如每 B 次查询一次），每次重拟合后核验预测最好的候选。B、M 和重拟合用的估计器在探索时定，写进补充说明。

**只用公开信息：** 和 lean 一样，只拿 `task.json` 的公开字段和提示词里的规则、目标两段文字；预言机包一层，只露出 `query(patch)`（返回取整输出）和已用次数，不露出权重、版本列表、参考解。测试钉住：传进去的任务对象只要访问公开字段以外的属性就报错。

## 二、评测什么

- **算法：** `scanfit`（`src/wspb/round_distill.py`，第一次批准后写）。
- **对照（同版本、同种子）：** interval fit，即 `run_round_interval(..., estimator="deadzone", policy="uniform")`，代码不改，在版本 2–3 上重跑一遍。
- **计分版本：** S4 L2.5 主批 16 个规格的**版本 2、3**，共 32 个版本。
- **探索版本：** 版本 0、1（LLM 会话就在版本 0 上；interval fit 在版本 0、1 上的计分结果已有，不重跑）。
- **查询模型和计数：** 和 interval fit 的预注册相同（`prereg/2026-12-04_rounded_interval.md`）：rounded 反馈（4,096 个输入上的取整输出），s = k = 12，每次调用预言机计 1 次（含空集、单单元和核验查询），首次查到成功补丁即停，返回的补丁再用 `task.evaluate` 复核。预算 20,000 次。
- **种子：** 0–4，`derive_seed(seed, task_id, version_idx, method_key)`，scanfit 的 `method_key` 写作 `round_distill_scanfit`，interval fit 照旧写作 `round_interval_deadzone+uniform`。scanfit 单单元扫描阶段是确定的，种子只影响候选排序的平局和回退阶段。
- **命令（远程 PC，`C:\Users\12252\wspb`）：** `scripts/run_round_distill.py --versions scored2 --allow-scored --seeds 0 1 2 3 4 --jobs 8`，再 `scripts/analyze_round_distill.py`。不带 `--allow-scored` 对版本 2–3 直接报错退出、不写文件。
- **预计用时：** interval fit 每个版本几秒；scanfit 单单元扫描加离线求解，整数规划限时（暂定每版本 60 秒），回退阶段和 interval fit 同量级。两臂合计 320 个运行，8 个进程约 1 小时以内。

## 三、预测（形式先定，阈值第二次批准时填）

记号：一个运行的查询数，没在 20,000 次内解出记为 +∞，两边都是 +∞ 算相同。配对 = 同一规格、同一版本、同一种子号的 scanfit 和 interval fit。按系数类分开：c3（05c3、06c3、08c3、09c3、10c3、11c3，6 个规格 12 个版本 60 个运行）、c1（同样 6 个规格的 c1）、无后缀（01–04，4 个规格 8 个版本 40 个运行）。

- **DR1（配对，主预测）：** 160 对里 scanfit 更少的 ≥ a 对，更多的 ≤ b 对。
- **DR2（c3 一扫就够）：** c3 的 60 个运行里，查询数 ≤ H + 1 + m 的 ≥ c 个（m 是核验次数的上限，探索时定）。依据：五个单单元扫描会话都在 H + 1 之后 1–6 次内交出。
- **DR3（c1 和无后缀的中位）：** c1、无后缀两类各自的五种子中位 ≤ d₁、d₂。
- **DR4（不失败）：** scanfit 全部 160 个运行都在 20,000 次内解出。

**判定（形式）：** DR1、DR4 都成立 → 成立；DR1 成立、DR2/DR3/DR4 有不成立 → 部分成立；DR1 不成立 → 不成立。阈值 a–d 和 m 由版本 0–1 的探索结果给出，补充说明写明每个阈值从哪个探索数来、留了多少余量。前两句在 DR1、DR4 成立而 DR2 或 DR3 不成立时重叠；用户 12-08 第二次批准时定按严的读法：DR1–DR4 四条全成立才算成立，DR1 成立、其余有一条不成立算部分成立（补充说明第四节第 4 条）。

**描述（不判定）：**
- 每类、每规格两臂的五种子中位、四分位、最大值，各在 1,000、2,000、5,000、20,000 次内的解出数；
- scanfit 在哪一步成功（扫描后第几个候选、回退阶段第几次重拟合），回退触发的比例；
- 版本 2–3 上 interval fit 重跑和校准记录是否逐行一致（应一致，见第五节 K2）；
- scanfit 中位和 rounded LLM 会话（版本 0）的 N 并列，标明版本不同；
- 可选：去掉 interval fit 的精确模拟门槛（`simulate_success`）作消融臂，只描述。

## 四、写稿时怎么用

- **成立：** 表 1 rounded 档「最佳实测」换成 scanfit 在留出版本 2–3 上的五种子中位，括号里并列同版本 interval fit；题注写明「distilled from weight-free LLM sessions on version 0, evaluated on held-out versions 2–3, preregistered」。正文一句：rounded 档 LLM 比脚本省，是因为它先做单单元扫描、再离线解，把这一步写成脚本后脚本也一样省；mid-M2 那段的解释随之改写。附录 `app_algorithms.tex` 加 scanfit 的算法说明，`app_prereg.tex` 加文件表一行和原样输出。
- **部分成立：** 照实报各条；表 1 只在 DR1 成立的前提下换数，不成立的类在题注里标明。
- **不成立：** 表 1 不换，附录照实报探索和计分结果的差别。
- 不论结果，`analyze_round_distill.py` 的原样输出和这份文件、补充说明的哈希写进附录 `app_prereg.tex`。

## 五、机械检查（不是预测，过不了就是代码错，修好重跑后再报）

- K1：scanfit 的运行里 `note` 含 `evaluate_failed` 的为 0 条；每次查询清零的单元数不超过 k；查询数不超过预算。
- K2：版本 2–3 上 interval fit 重跑的 160 行，首次成功查询数和 `runs/round_interval/calib.jsonl` 的 deadzone+uniform 行逐行相同。
- K3：防偷看测试通过（第一节「只用公开信息」）。

## 六、第一次批准后要做的（冻结前）

1. **取会话脚本：** 从 16 个 rounded 会话的 Antigravity 会话记录里只取模型写的脚本（工具调用里的代码和命令行），存到 `docs/round_distill/sessions/<会话名>/`；不复制会话里注入的规则、提示词和任何个人信息。已知 id：05c3 `83f073df-bda4-4957-9be0-61805f122782`、06c3 `8b0915e0-e244-4946-8e6a-35e71c1cf088`、08c3 `1a270e20-2640-46a4-85b9-c318a643e9f2`、10c3 `d170c056-9020-418d-a644-c3a06a31db92`、11c3 `6d3d5a2c-5292-448e-b6d2-70a2507540ab`。
2. **写策略说明：** Claude 读脚本，写 `docs/round_distill_strategy.md`（每一步出自哪些会话、哪些步骤不取、为什么）。
3. **实现：** Codex 写 `src/wspb/round_distill.py`、`scripts/run_round_distill.py`、`scripts/analyze_round_distill.py` 和 `tests/test_round_distill.py`（含防偷看测试、版本 2–3 的锁、判定边界）。Claude 验收后请 Codex 只读审查一轮。
4. **探索：** PC 上在版本 0、1 跑 scanfit 五种子，和已有的 interval fit 计分结果配对；结果和阈值写进补充说明，交第二次批准。
5. **冻结锁：** `scripts/run_round_distill.py` 跑版本 2、3（`--versions scored2`）必须带 `--allow-scored`，并在加载任务、写任何文件之前调 `src/wspb/prereg_lock.py` 的 `verify_frozen`：第七节每一行都要填了且只填了一个 64 位 sha256、和当前文件逐字一致，并且本文件旁边要有 `.ots` 回执，否则拒绝运行；`FROZEN_CONFIG` 没填也拒绝。冻结前 scanfit 因此碰不到版本 2、3。

## 七、文件哈希（12-08 填，本机和 PC 逐个核对一致）

清单由 `scripts/run_round_distill.py` 的 `REQUIRED_FILES` 生成：`run_round_distill.py`、`analyze_round_distill.py` 两个入口的项目内导入闭包（`prereg_lock.import_closure`，函数里的导入也算），加策略说明、补充说明 `2026-12-08_supp_round_distill.md`、16 个任务文件、K2 对照 `runs/round_interval/calib.jsonl`、两份探索配置和 `explore_summary.json`、正式汇总读的 `runs/l25_midtier/summary.txt`，再加两份测试。`run_round_distill.py --versions scored2` 启动前由 `verify_frozen` 逐个核对，表里少一个必需文件、哈希不符或回执不完整都拒绝运行。`round_interval.py`、`run_round_interval.py` 仍是 12-04 冻结时的值。和草稿的这一节相比多了哪些文件、为什么，见补充说明第四节第 7 条。

| 文件 | sha256 |
|---|---|
| `scripts/analyze_blackbox.py` | `a93673612b878458f682b12f25607539d60a579b7ccdf7139c94d7cbcb138da5` |
| `scripts/analyze_round_distill.py` | `96f84a37966bb9e1738c43ef15594f329949e0045baad1a6332275225d648d62` |
| `scripts/analyze_sweep.py` | `e196628aa37dc90c1ac36dec2807be2e870b0c4fb167c3c4215872b4da155d99` |
| `scripts/run_blackbox.py` | `de0d94c2aa6bde918013d37fa79c08081735093c902c863001ec633d42159e5d` |
| `scripts/run_feedback_curves.py` | `9637ea4ee77b032882709d0a5bc03124a9bb698664d4f8c5911e258f543a9855` |
| `scripts/run_round_distill.py` | `5ca6609cc8ffcfa86f5480144671043995f165f5d9713a6f13c81bd9e892c679` |
| `scripts/run_round_interval.py` | `9482ee9302a50ab27195abfa6dbc04656a5e7b908ac01e4e8dda81f06633cbac` |
| `src/wspb/__init__.py` | `accbf6338cd74a7c652ae85b70f71723b7b9501324177da5f5efe627bb268fcf` |
| `src/wspb/blackbox.py` | `7aef5d1894b3c5c06e5785ef376da4824230b27fe06276a46cdae926e921886c` |
| `src/wspb/bound.py` | `d60680a938906c1c47658fb0fb077a0480db90d8d4bf91ce253cf3e4065c845c` |
| `src/wspb/families/__init__.py` | `248767f58262af4193ccc388603b3225804c03ba6710dfcb4b7740a5c23ea33c` |
| `src/wspb/families/patterns.py` | `fc2198110f3729e2b7ed61a32dde69af0d38904f8d4759ffd059b75d4dd3810e` |
| `src/wspb/families/redundant.py` | `deb63791d8ad5150188c721b0a44c1e21ca24bd8e7e1e39acbec7c57a86befc5` |
| `src/wspb/families/redundant_decoy.py` | `aaef25078f9329a4329a61639d1db73d5cc9245becbf3c231083127989619aed` |
| `src/wspb/families/redundant_trained.py` | `fe8f6a5d41141e5e2b16e6c1748b82a75c6fc5e51c5fabb0cf283ffba4544860` |
| `src/wspb/families/rules_constructed.py` | `10033fccd159e1a6c6538685a7f4d129da48fa9c3314c4d4226b3f6920605056` |
| `src/wspb/families/rules_modular.py` | `6dfa2aa32301d544e919a660ccf4e57bb4dc0d1ebefdc469c08d457c256289ab` |
| `src/wspb/families/rules_scaled.py` | `97802a2d7f40697b34c107d786a99b1ddb09a405af6279572eb47a62102296f8` |
| `src/wspb/families/rules_trained.py` | `1eaba202346e70f57ab6c2c5fbfef113e3d47524430113d0e5f266cc01c4bac6` |
| `src/wspb/families/sweep.py` | `8b874421c8fb367b92c7153e9ab25eded2eb5770cc75ef900a63657e50a798fa` |
| `src/wspb/families/sweep_routed.py` | `8bbd562547faf51817c64dcce91b3338a6e57ac37201c0ba32ead5646899c520` |
| `src/wspb/families/toy_sum4.py` | `82bfa3a9a54a97e622ec6d3009289dd679a4a50acef0aca82acb9b23b7a5c1c3` |
| `src/wspb/nets.py` | `2b1d08dc2fb63493ed3823a97706edc60635edcdb031d729188a07f1476b77c7` |
| `src/wspb/patches.py` | `920be93cc2f91590e31f2f05a0348a31b10606cdcd416a0bebf753a57bec3ecf` |
| `src/wspb/prereg_lock.py` | `d888b7513d0fc5e66a7604c790a4b0bf61ac40c6b0e6f9fd5f038cf3fb0af6cd` |
| `src/wspb/round_distill.py` | `fac24d59f877f891ae6a9a43e58bb2f5d2be65e334f339306c8a05dc340def64` |
| `src/wspb/round_interval.py` | `88ad0d845595dd587aea764a440718328ca53d8aa4e69c32d38f756c363a691a` |
| `src/wspb/tasks.py` | `18205aea9be9d405b0a19c07dc2f12901435cee427e692f16136aa6fffb151c0` |
| `docs/round_distill_strategy.md` | `002fe40df7314be7eb3d8f555c029cb5f158075bbc091f08623a887e4b667ed5` |
| `prereg/2026-12-08_supp_round_distill.md` | `b950aaa6df9498f304d0873800ba1b6da7c1c45662d3c9874fd358621ea46ae2` |
| `data/sweep/sweep_S4_L25_d0_01.pkl` | `32311f9e08785d87f92e6012b58b1e451438a5cb6f10eff778127188e2439267` |
| `data/sweep/sweep_S4_L25_d0_02.pkl` | `9d1d5fc04fefe2ccd24b9c4df0fa35ce19abf3f68aeb9ba8865b3f6404a802d8` |
| `data/sweep/sweep_S4_L25_d0_03.pkl` | `fd6f0b24d76414380409e93717cbbb4bf0b7624241fa657a607865e45a723e36` |
| `data/sweep/sweep_S4_L25_d0_04.pkl` | `42f52103228dd90f43886a3fb4bec7b192971c7d0cf7ebee44ef6e0ac7f8bb70` |
| `data/sweep/sweep_S4_L25_d0_05c1.pkl` | `7b69247dcada619b761e702a6a3d4a546b6c96c2f1f8b2d612ef281ecbc88ca2` |
| `data/sweep/sweep_S4_L25_d0_05c3.pkl` | `921a0e4ff82f82558d43e26079e61e8e1ce6f5a35c22155bb0491ef4e1f25045` |
| `data/sweep/sweep_S4_L25_d0_06c1.pkl` | `d4a4d644f1d6e53fc0acc04d1dd60aa4309f857467766ce850b4d2df24b121d1` |
| `data/sweep/sweep_S4_L25_d0_06c3.pkl` | `0755ea29d912b629b3ca90f3c0707d876c42ba8f2dfbbf3880bd69730e269277` |
| `data/sweep/sweep_S4_L25_d0_08c1.pkl` | `92b49edd4ad8f258d30b826f976fbead91ee0a01a0a36630efc7a5e2af1f8f22` |
| `data/sweep/sweep_S4_L25_d0_08c3.pkl` | `7e3d1f447e9e7466e5dff0f70d4fc3ec9809703abe3edd61221d06f354d95a55` |
| `data/sweep/sweep_S4_L25_d0_09c1.pkl` | `ecac7f3a618277ceda7a20524c246bb6cb0d30dc1bf724c5530df7e8659ca1c7` |
| `data/sweep/sweep_S4_L25_d0_09c3.pkl` | `e126ad9e3b28c111ee6ddefbe1c82359cf8b1bc24ece32b6ff70853f69e8de22` |
| `data/sweep/sweep_S4_L25_d0_10c1.pkl` | `fe66a371da9d7529476f7ead3fad898d3c5eaa7914dbe14dbae4610e3823807d` |
| `data/sweep/sweep_S4_L25_d0_10c3.pkl` | `90e942076a37f8126119e6aefcdeea37ed74c4ef1dd1167330ac6bbe901a3bc8` |
| `data/sweep/sweep_S4_L25_d0_11c1.pkl` | `f27b024192feb0ea8f71e03b7d4790a60ccc86cdb3fc1755b99fa6dc35caf025` |
| `data/sweep/sweep_S4_L25_d0_11c3.pkl` | `d3b486e05b6582bd5eb10051a05f42ab81d764a5ccabdeb45a126fdb1f48d42c` |
| `runs/round_interval/calib.jsonl` | `498f4beee0fcd4231ff837406d0b57eb33004b445b369535c2639e8710fa033e` |
| `runs/round_distill/configs_e1.json` | `16cc71ed8272f04ebc4dbe6640de2e8b7886b491a99d20d52c018032825479fb` |
| `runs/round_distill/configs_e2.json` | `f7f4bc4d7ffe330903530eede95da89fafde129e3fea83a5cb84f1eaff214cf5` |
| `runs/round_distill/explore_summary.json` | `447214ac748fd4d26a5b60c0a6d4713cced41265a48620bf95253cad99f5f13c` |
| `runs/l25_midtier/summary.txt` | `94b1731c872ff969e9a964c518dc2b651649a2b70d4c173cb2e963ade0a4595c` |
| `tests/test_prereg_lock.py` | `8c56649148659812e308b348b536b0de9c40f94f9d3fa795ecdcbb811d7eca08` |
| `tests/test_round_distill.py` | `70275ed1daa15f2fbe1224a32717ba019992353bf68c262eff7b5173f4e9931e` |
