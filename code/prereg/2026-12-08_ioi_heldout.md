# 预注册（草稿，未冻结）：IOI 两区标准找到的头集在独立留出提示上复评，加真正跑一遍的随机 11 头搜索（2026-12-08 起草，留出份任何前向之前写）

**状态：草稿，设计已批准（12-08 用户回「三份都批准」），代码已定稿、第七节哈希已填（12-08），待用户批准冻结。** 代码由 Codex 照第六节写、Claude 验收，经三轮只读审查后定稿；冒烟只用了合成预言机和已用过的 seed 200 数据，H、H′ 上还没有任何前向。冻结后算 sha256，提交 OpenTimestamps 时间戳，和时间一起记进 `../../进度.md`，之后不改；要改就另写一份带哈希的补充说明，并在论文里写明。

来由：
- C 组改稿后论文里 IOI 还有两处没有冻结证据的说法：
  - `app_gpt2_llm.tex:34`、`limitations.tex:22` 写明「IOI 没有冻结的留出份」：第 4 步第三部分用 S2C 找到的头集，只在找它们的那份提示（seed 200）上判过；
  - `app_ioi.tex:155-158`、`c_circuits.tex:35`、`intro.tex`、`tab_summary.tex:35` 里随机 11 头搜索的「12 次 / 83 次」是按第二部分通过率折算的几何分布中位，不是实际跑出来的。
- 12-08 用户回「先写预注册」，选「三项都写」，本文件是其中的 (a)。
- 本文件的第二部分（真随机搜索）同时是 `2026-12-08_gpt2_ladder.md` 里 IOI 二元反馈那一档的数据，那份文件引用这里的结果，不另跑。

## 写之前看过什么、做过什么

- **第 4 步结果**（`runs/ioi_step4_summary.txt`，`runs/ioi_step4/` 全部文件）：
  - seed 200 份参考量：Δ(G) 1.8127，Δ* 1.6314，r* 0.5494（去掉 11.2 的那个去一子集），ΔCE(G) 0.0882 nats；
  - 随机 11 头集合：O 114/2000 = 5.70%（Wilson [4.77%, 6.80%]），(E)&(F) 和 S2C 都是 17/2000 = 0.85%（[0.53%, 1.36%]），即 (E)(F) 都过的 17 个全部也过 (Pr)；
  - 第三部分 32 个 S2C 成功运行（group_split s ∈ {11, 22, 44} 共 30 个，加 scan_topk、scan_greedy），最终头集里有 20 个不同的集合，其中 scan_topk 那个 11 头集合被 10 个运行找到；最终集合在 seed 200 上的 corr 0.551–0.635，12 个运行低于 0.60（其中 11 个在 0.575–0.60），ΔCE/ΔCE(G) 0.12–0.91；Δ/Δ(G) 除 scan_greedy 的两头集合 {8.6, 10.0} 是 0.917 外，其余 31 个在 1.83–2.35；
  - group_split s = 11 S2C 10/10，合计计费中位 104（80–269），O 首次达标中位 84。
- **K2**（`app_prereg.tex` L149）：33 个方法头集里 32 个在留出名字和模板上达到 0.9 Δ_heldout(G)，只看了 (E)。
- **LLM 会话**：`runs/gpt2_heads_llm/` 的 IOI 会话（`g2h_ioi_*`）在 seed 200 份上评过；greater-than 会话已用 `scripts/heldout_gpt2_heads_llm.py` 在 query 份上复评过（`heldout_gt.jsonl`），IOI 的同类复评还没做。
- **几何分布模拟**（12-08，PC，20 万次重复，每次 30 个运行取中位）：
  - O，p = 5.70%：中位的 2.5 / 5 / 50 / 95 / 97.5 分位 = 7.5 / 8.0 / 12.5 / 18.0 / 19.5；p 取 Wilson 下端时 97.5 分位 23.0，上端时 2.5 分位 6.0；P(中位 ∈ [7, 20]) = 0.973。
  - S2C 加 1 次保护集调用，p = 0.85%：分位 48.5 / 53.0 / 82.5 / 122.5 / 131.5；P(中位 ∈ [52, 132]) = 0.936；p 取 0.53% 时 97.5 分位 210，取 1.36% 时 2.5 分位 31。30 个运行里有一个超过 1,000 次的概率：p = 0.85% 时 0.6%，p = 0.53% 时 13.8%。
- **冻结前没有做的：** 留出份 H、H′ 上没有任何 GPT-2 前向（连参考量都没算）；第二部分的种子键是新的，没有抽过。

## 一、数据

模型、消融口径和第 4 步相同：GPT-2 small（`openai-community/gpt2 @ 607a30d783dfa663caf39e06633721c8d4cfcd7e`），fp32、CPU；注意力头按模板、位置对齐的 ABC 均值替换（各份用自己的 ABC 集算均值）；保护集上用该份保护文本自己的干净均值。

| 份 | 用途 | 提示 | ABC 集 | 保护文本（WikiText-2 测试集，每段 128 token，前加 BOS，0 起计） |
|---|---|---|---|---|
| seed 200（第 4 步 eval） | 第二部分搜索；第一部分对照 | 已有，N = 512 | 种子 1200 | 第 256–511 段 |
| **H**（同分布留出） | 第一部分 | 主集同一生成器（8 个模板、90 个名字、22 个地点和物品，ABBA/BABA 平衡），N = 512，种子 300 | 种子 1300 | 第 1024–1279 段 |
| **H′**（换词表、换模板） | 第一部分 | K2 的留出词表和模板（`src/wspb/ioi/data.py` 的 `HELDOUT_TEMPLATES` 4 个、`HELDOUT_NAMES` 60 个、`HELDOUT_PLACES` 20 个、`HELDOUT_OBJECTS` 20 个），N = 512，种子 400 | 种子 1400（同一留出词表） | 第 1280–1535 段 |

- H 和此前用过的 IOI 提示集（seed 0 主集、seed 100 K2 留出集、seed 200 第 4 步，以及冻结前在代码和 `runs/` 里查到的其他 IOI 提示种子，列进第七节）逐字相同的剔掉重抽；H′ 和 seed 100 逐字相同的剔掉重抽；各记剔掉几条。
- 保护段和已用过的段（K1 第 0–255 段、IOI 第 4 步 256–511、greater-than 512–1023）不重叠。代码启动时核对测试集至少有 1,536 段，不够就报错退出，不改段号。
- 每份用自己的 G 重算参考量：LD(∅)、δ(G)、Δ(G)、Δ* = 0.9 Δ(G)、r* = min_h corr(δ(G∖h), δ(G))、ΔCE(G)。
- G 和 S2C 的定义与第 4 步完全相同（`prereg/2026-12-02_ioi_step4.md` 第二节；|P| ≤ 11）。原标准 O 只看 (E)。

## 二、要跑的两部分

### 第一部分：在 H、H′ 上复评（不搜索、不计费，只记前向次数；同样的对象在 seed 200 上也跑一遍，只用于第五节 K2）

每个对象在 H、H′ 上各算 Δ、Δ/Δ(G)、corr、ΔCE、ΔCE/ΔCE(G) 和 E、F、Pr、O、S2C 的成败。对象：
1. **主对象：** 第 4 步第三部分 32 个 S2C 成功运行的最终头集（按运行计，同一集合被多个运行找到就算多次；另按不同集合计）。
2. 第 4 步第二部分在 seed 200 上 S2C 通过的 17 个随机头集。
3. 参照：G、∅、G 的 11 个去一子集（就是算 r* 用的那些，记下每个的 corr）。
4. 描述：第三部分 S2C 失败的运行（weight_score_ov、weight_score_qcomp）的最终头集；第一部分（第 4 步）里 S2C 不过的 group_split 头集。
5. 描述：`runs/gpt2_heads_llm/` 里 IOI 会话在 seed 200 上 S2C 通过的提交，取评测端记的真实头号（`session.evaluation["real_heads"]`），照 `scripts/heldout_gpt2_heads_llm.py` 的做法复评。

同时在 H、H′ 上额外报告「用 seed 200 的门槛」判出的结果（Δ*、r*、2ΔCE(G) 都取 seed 200 的数），只作敏感性描述，不进判定。

### 第二部分：真正跑一遍的随机 11 头搜索（seed 200 份）

- 30 个运行，种子 0–29，种子键 `ioi_random_search:step4:{seed}`（和第 4 步第二部分 `part2_sets.json` 用的键不同，抽到的集合互不相关）。
- 每个运行：每一步均匀抽一个 11 头集合（各步独立，可能重复，重复的照样计费），在 seed 200 提示上查 1 次（计 1 次）判 (E)(F)；两条都过才查保护集（再计 1 次）判 (Pr)。第一次 S2C 通过即停。
- 预算：每个运行 1,000 次计费调用（提示和保护合计）。到预算没过 S2C 的记为右删失。
- 参考量（Δ*、r*、ΔCE(G)）从 `runs/ioi_step4/fresh_reference.json` 读，属于评测端，不计费。随机搜索不需要查空集，所以不计那次基线查询；论文和 group_split 并列时另报「计费 + 1」，和 group_split 开头的空集查询口径对齐。
- 每个运行记：抽了几次、合计计费、提示和保护各几次、第一次 O 达标是第几次抽、最终集合和它的 Δ/Δ(G)、corr、ΔCE。

### 运行

- PC（`C:\Users\12252\wspb`），第一部分 H、H′ 各 4 个分片，第二部分 8 个分片，每个 `--threads 2`；先第一部分再第二部分；最后跑判定脚本。
- 都带 `--allow-scored`，没有它直接报错退出、不写文件；分片启动时核对参考量（提示 token、ABC 均值、保护段的 sha256，逐提示 LD(∅) 差 ≤ 1e-5）。
- **预计用时：** 第 4 步实测每次计费约 9–14 秒（group_split 一个 101 次计费的运行 1,416 秒、268 次的 2,553 秒），参考量一份 269 秒（13 次提示前向加保护集）。第一部分每份约 60–70 个不同集合，每个一次提示加一次保护前向，4 分片约半小时；第二部分预计约 30 × 85 次提示查询加约 30 次保护查询，约 7 CPU 小时，8 分片约 1–2 小时。合计约 3–6 小时（通过率比预期低时第二部分会更久，最坏 30 × 1,000 次）。

## 三、前提和预测（判定由冻结前写好的 `scripts/analyze_ioi_heldout.py` 照下面的规则机械打印，结果照记）

- **IH0（前提，不是预测）：** 对 H、H′ 各自判：C0 = Δ(G)/LD(∅) ≥ 0.3，ΔCE(G) > 0。某一份不满足，就只报这份的描述，不出它的 IH1 或 IH2 判定。
- **IH1（同分布留出份 H）：** 32 个运行的最终头集在 H 上按 H 自己的门槛 S2C 通过：≥ 24 个 → 成立；16–23 个 → 部分成立；≤ 15 个 → 不成立。
  - 依据：31 个运行 (E) 余量大（Δ/Δ(G) ≥ 1.83），只有 scan_greedy 的两头集合是 0.917，可能掉到 0.9 以下；(Pr) 余量大（ΔCE/ΔCE(G) ≤ 0.91，门槛 2）；风险主要在 (F)。被 10 个运行找到的那个集合 corr 0.633，余量约 0.08；其余 22 个运行里 12 个低于 0.60，余量 0.002–0.05。N = 512 时 r ≈ 0.6 的相关抽样标准差约 0.03，r* 本身也会换一个去一子集、跟着动，而这些集合又是按在 seed 200 上过了 (F) 挑出来的，换提示后会往下回落。估计余量 ≥ 0.05 的大多仍过、余量 < 0.05 的约一半过，合计约 24–27 个，所以 24 在我们的预期中位附近略低处，成立和部分成立都可能。
- **IH2（换词表、换模板的 H′）：** 同样 32 个运行，在 H′ 上 S2C 通过：≥ 16 个 → 成立；8–15 个 → 部分成立；≤ 7 个 → 不成立。
  - 依据：K2 上 33 个方法头集里 32 个在留出词表和模板上仍达到 0.9 Δ(G)，但那只看 (E)；新模板改了句式，G 自己的逐提示效果分布会变，r* 和替代集合的 corr 都可能大动，方向事先说不准，所以门槛比 IH1 低。
- **IR1（随机搜索，原标准 O 首次达标）：** 30 个运行「第一次 O 达标是第几次抽」的中位在 [7, 20] → 成立；在 [6, 23] 但不在 [7, 20] → 部分成立；其余 → 不成立。中位可能是 .5，按数值比。
  - 依据：模拟见上。p = 5.70% 时落在 [7, 20] 的概率 0.973；[6, 23] 覆盖 p 取 Wilson 两端的 95% 范围。
- **IR2（随机搜索，S2C 首次通过的计费）：** 30 个运行合计计费的中位（右删失的按 +∞ 参与排序）在 [48, 132] → 成立；在 [31, 210] 但不在 [48, 132] → 部分成立；其余 → 不成立。
  - 依据：第 4 步第二部分 (E)(F) 都过的全部也过 (Pr)，所以计费 ≈ 抽的次数 + 1。p = 0.85% 时中位的 95% 范围约 [48.5, 131.5]；[31, 210] 覆盖 p 取 Wilson 两端。

**描述（不判定）：**
- 第一部分按不同集合计的通过数；每个对象 E、F、Pr 各自的成败，失败的按哪一条不过分开计；
- 17 个随机 S2C 通过集合、LLM 会话提交在 H、H′ 上的通过数；
- G 的去一子集在 H、H′ 上的 corr，和 r* 取到哪一个；
- 用 seed 200 门槛判的敏感性结果；
- 第二部分：右删失运行数，计费的四分位和最大值，按 30 个运行重新估的 S2C 通过率（抽到 S2C 的次数 ÷ 总抽数，Wilson 区间）；和 group_split s = 11 的 104 次（S2C）、84 次（O 首次达标）并列。

## 四、写稿时怎么用

- **IH1 成立：** 删掉「IOI 没有冻结的留出份」（`app_gpt2_llm.tex:34`、`limitations.tex:22`），改成「S2C 找到的头集在冻结的同分布留出提示上 X/32 仍通过」；IH2 的结果并列写（成立写「换词表和模板后 Y/32」，不成立写明掉在哪一条）。
- **IH1 部分成立或不成立：** Limitations 写明 S2C 找到的是这一份提示上的近邻解，(F) 在新提示上不稳；`c_circuits.tex` 里关于 S2C 定价的句子加这一限定。
- **IR1、IR2：** 不论结果，表 1 IOI 行和 `app_ioi.tex`、`c_circuits.tex`、`intro.tex` 里的「12 / 83（估计）」换成实测中位，去掉「est.」和几何分布的说明；IR 不成立时在附录写明实测和按通过率折算的差别。
- 不论结果，`analyze_ioi_heldout.py` 的原样输出和这份文件的哈希写进附录 `app_prereg.tex`（加文件表一行）。

## 五、机械检查（不是预测，过不了就是代码错，修好重跑后再报）

- K1：第二部分每个运行的合计计费 = 提示次数 + 保护次数，保护次数 = (E)(F) 都过的抽数，都不超过 1,000。唯一例外：最后一抽 (E)(F) 都过时预算正好用完、保护查询被拒，这一抽不查保护（保护次数 = (E)(F) 都过的抽数 − 1），运行记右删失，记录里标 `protect_refused_at_budget`。
- K2：第一部分在 seed 200 上顺带重算的 32 个主对象，S2C 结果和第 4 步记录一致（逐个比 Δ、corr、ΔCE，差 ≤ 1e-4）。这一条用来确认复评代码和第 4 步是同一个口径。K2 的 seed 200 复评和 H、H′ 复评跑在同一个输出目录；K1、K2 任一条不是「通过」（含缺数据），判定脚本都不把结果标为有效，(c) 也读不到 IR2。

## 六、冻结前要写好的代码（交 Codex，Claude 验收）

- `scripts/run_ioi_heldout.py`：子命令 `prepare|reeval|random`，`--split H|Hprime|seed200`，`--shard i/n`，`--allow-scored`；prepare 生成 H、H′ 的提示和 ABC 集并写参考量（只在批准冻结后对 H、H′ 运行）；重用 `src/wspb/ioi/` 的 `criterion.py`（`TwoRegionJudge`、`BilledOracle`、`evaluate_s2c`）和 `data.py`，不另写判据。
- `scripts/analyze_ioi_heldout.py`：按第三、五节打印 IH0–IH2、IR1–IR2、K1–K2 和描述；`tests/test_ioi_heldout.py` 钉住每条阈值的边界（如 24/23/16/15、中位恰为 7、20、6.5、23.5、48、132、右删失按 +∞）。
- 冒烟只用合成预言机和 seed 200 份；H、H′ 冻结前不做前向。
- **冻结锁：** 计分运行（H、H′ 上的 prepare 和 reeval，第二部分的正式随机搜索）必须带 `--allow-scored`，并在加载模型、写任何文件之前调 `src/wspb/prereg_lock.py` 的 `verify_frozen`：第七节每一行都要填了且只填了一个 64 位 sha256、和当前文件逐字一致，并且本文件旁边要有 `.ots` 回执，否则拒绝运行。seed 200 上的复评只用于 K2 比对，不锁。这样冻结前跑不了 H、H′ 和正式随机搜索，冻结后改过一个字节的代码也跑不了。

## 七、文件哈希（12-08 填，本机和 PC 逐个核对一致）

清单由 `scripts/run_ioi_heldout.py` 的 `REQUIRED_FILES` 生成：`run_ioi_heldout.py`、`analyze_ioi_heldout.py` 两个入口的项目内导入闭包（`prereg_lock.import_closure`，函数里的导入也算），加上数据、第 4 步的结果分片和钉住的对象清单，再加两份测试。计分子命令（`prepare`/`reeval` 的 H、H′ 和 `random`）启动前由 `verify_frozen` 逐个核对，表里少一个必需文件、哈希不符或回执不完整都拒绝运行。

| 文件 | sha256 |
|---|---|
| `scripts/analyze_black_tools.py` | `74adbafbcc532eff9d4c963b4c7b77613574a1eea0bffb5424e8e5f4124119c4` |
| `scripts/analyze_blackbox.py` | `a93673612b878458f682b12f25607539d60a579b7ccdf7139c94d7cbcb138da5` |
| `scripts/analyze_gpt2_heads_llm.py` | `ac7e3a31cb7d07f5e8813e59abb827ec15cecbb2f60f99be04768caf653897e4` |
| `scripts/analyze_ioi_heldout.py` | `9f298ddb96650dfc5d40a371014e214ecb4f11a43cf342f27a3a88582e004097` |
| `scripts/analyze_ioi_step4.py` | `d26c6a7c437db8007d4b4aa1faf41c2470dc11e98da91baddc7db0ae2d180dee` |
| `scripts/analyze_r45_pair.py` | `0b8f9f3c2700fbce61f398a080f50c21d3f05857666ca251c378523f636267b2` |
| `scripts/analyze_sweep.py` | `e196628aa37dc90c1ac36dec2807be2e870b0c4fb167c3c4215872b4da155d99` |
| `scripts/feas_greater_than.py` | `4074c3d11e126cdd29c46933b100023be0dc75060b06957a0ef3b429176e86ff` |
| `scripts/make_black_tools_plan.py` | `ed72016e18616f5847b4feae3e09737b18ff7494ce6ae48a76a40a70b348bb01` |
| `scripts/make_gpt2_heads_plan.py` | `1c077029fe39492c6ba10f8bc96a63dd2e96a89e275d9b9af94e9c8ea5cff272` |
| `scripts/make_r45pair_plan.py` | `8568acb7030540eac889d392ed13c98383561be4363f6996c68cc17771ed826b` |
| `scripts/run_blackbox.py` | `de0d94c2aa6bde918013d37fa79c08081735093c902c863001ec633d42159e5d` |
| `scripts/run_ioi.py` | `d315d4793628d418821c152968e566519fe443f18a6f542572d95bb9e20fd6bf` |
| `scripts/run_ioi_heldout.py` | `a70a088eb3fa62dc008240fff13a096d627173edac11a459960896710c15ae0c` |
| `scripts/run_ioi_step4.py` | `e128266e04c22be65807dedfe3e09fb3218b967ab782f87dd85d23ad97e5c3e2` |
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
| `src/wspb/greater_than/__init__.py` | `f6efaac0959bb545100a20c9ab5f363b4935ff412c01fb7fae602a705334c12c` |
| `src/wspb/greater_than/data.py` | `951666192ae1110c8a8e27db7834fe16332a1d41443cce95a650527bd8148f15` |
| `src/wspb/greater_than/runner.py` | `24ab6515c726ce0e32b5f244bd61f889edd1dbcd2ab2f72682908e071939fff7` |
| `src/wspb/head_permute.py` | `1189f8bfb258c1b0394cc0134c1aca5ed04f2d7628b754c4362dfeed4707bd15` |
| `src/wspb/ioi/__init__.py` | `c02c4df94ed85fa2ce8504688650b7c25d219b354c549939db3a0efc8674606d` |
| `src/wspb/ioi/criterion.py` | `df6463bf21cd5577dce160362dbac92953ca7cbfa661dc68fdd0f8a8cde03bc7` |
| `src/wspb/ioi/data.py` | `a608ac19d3109f5f7b362737ebe91826856aacc3cc2ef40e01950300923396a2` |
| `src/wspb/ioi/diagnostics.py` | `becf9b40dbbe4e373368f7c4b4f6c397bf4658b7b72af01966824f17ec344aa5` |
| `src/wspb/ioi/methods.py` | `95d61926856e5af4169107af7413f060bf383da2eb79d61e9074242f5caa4f2b` |
| `src/wspb/ioi/model.py` | `f6deb92c034f9b47baa5f8dbc549b045ccb17a6e09c1bf6b90119f0f1091fad3` |
| `src/wspb/ioi/pairs.py` | `047df73f1fd35d03db4c9f1d2c91ca305745beaca9f9fc924e181333ef888e07` |
| `src/wspb/ioi/protect.py` | `feda0dc2ff8e69de71bf2771acbea22d1d46f86277eed95150518f07156cd798` |
| `src/wspb/ioi/verdicts.py` | `1d6dd6cd507771c74255de1fde4546ea8d1ced2b5560c614b9694f3460ffc6b1` |
| `src/wspb/ioi/weights.py` | `09ee9a76927f1dc44bd332be373671a1a2a250dc400cdb1ebc4ff560ca1010a4` |
| `src/wspb/nets.py` | `2b1d08dc2fb63493ed3823a97706edc60635edcdb031d729188a07f1476b77c7` |
| `src/wspb/patches.py` | `920be93cc2f91590e31f2f05a0348a31b10606cdcd416a0bebf753a57bec3ecf` |
| `src/wspb/prereg_lock.py` | `d888b7513d0fc5e66a7604c790a4b0bf61ac40c6b0e6f9fd5f038cf3fb0af6cd` |
| `src/wspb/tasks.py` | `18205aea9be9d405b0a19c07dc2f12901435cee427e692f16136aa6fffb151c0` |
| `data/wikitext2/test.txt` | `bbf94c53a05abe9ee670d3b6343608095822c85e26de37c70b24fc571964574a` |
| `runs/ioi_step4/fresh_reference.json` | `056ba46b2f0987a8301a3edecdc057b3939f4586f34a9c80bfbbc261e652047f` |
| `runs/ioi_step4/part2_sets.json` | `c68737ed9a184805a988f66bd9a1ee7a25a04839a0146ed37c817ee96844eb53` |
| `runs/ioi_step4/part1.jsonl` | `58c7f6eea188805b938f68a617a2fa7796f82e8651f72acaa67fa80cd0feecbf` |
| `prereg/2026-12-08_ioi_heldout_objects.json` | `bd6192384dcc983eb9e7c38c37e216b9ea97173e2f8889ce295a7779ed339a4c` |
| `runs/ioi_step4/part2_shard_0_of_8.jsonl` | `195a1e6a64f445cf5726edd607bce794d1e4bb7181b92a5c9bdfab3cfa4f5074` |
| `runs/ioi_step4/part2_shard_1_of_8.jsonl` | `815d5f95fa58aadfd50a18e90aeaa0d64a801304e1e8ec5a61dbb7e2bf9f576a` |
| `runs/ioi_step4/part2_shard_2_of_8.jsonl` | `208dd89ae12984983cd7892cf0c7d7bb8b19f5a92041f890bde2b158338d60f0` |
| `runs/ioi_step4/part2_shard_3_of_8.jsonl` | `b8072fed0428189c290fe0d76e8d737712c1a8ffe29bd572be8d9cedfecf5a75` |
| `runs/ioi_step4/part2_shard_4_of_8.jsonl` | `4cb02ef9caaf8f3856a46e4519585c3f934103e61ff82c45c47897c80253cbe3` |
| `runs/ioi_step4/part2_shard_5_of_8.jsonl` | `73e58986139706227fff4940ecbc84003a43cf526af615c0d33fa4abbfe9da72` |
| `runs/ioi_step4/part2_shard_6_of_8.jsonl` | `35d21f7db26f7190104980c9568b4fedc6e276afa89a65a341487414e2ca320e` |
| `runs/ioi_step4/part2_shard_7_of_8.jsonl` | `efa82cd70f3c54dbe399af03792dc750961cbf9e997ff683b1a4eead48f6a55e` |
| `runs/ioi_step4/part3_shard_0_of_8.jsonl` | `96d960a1cd4cc3184dbf55815e21142a662a343c6b25f476127be1652e4c2c5a` |
| `runs/ioi_step4/part3_shard_1_of_8.jsonl` | `becbbc4587665c7744db8c2b60a3acd636db826be846441309f89f80d6d09246` |
| `runs/ioi_step4/part3_shard_2_of_8.jsonl` | `942a959b5d9f0499151bfcba8dfff36860f9a261ecc6a4546f6403b8c5fff5bf` |
| `runs/ioi_step4/part3_shard_3_of_8.jsonl` | `0a0265e76548a9b4873487972a807d51b2e7ca3b1f1772a0cc12ee4f829ac5ea` |
| `runs/ioi_step4/part3_shard_4_of_8.jsonl` | `62ed42df9281b298775631050de5f0027895a390bd0d1fcbca9e010c7828595d` |
| `runs/ioi_step4/part3_shard_5_of_8.jsonl` | `1b9d5e9a824926a98ffe6eeaa37f49e20274d1bc5bec3f4d57439c7648d92b40` |
| `runs/ioi_step4/part3_shard_6_of_8.jsonl` | `37938456e2941d53ec7fe147458b049f169c5259d026421691a788befee70794` |
| `runs/ioi_step4/part3_shard_7_of_8.jsonl` | `eaaa032d2961de9a167bd6952a0865ebc7ac3de192a2ab48c3e162a0529cddcc` |
| `tests/test_prereg_lock.py` | `8c56649148659812e308b348b536b0de9c40f94f9d3fa795ecdcbb811d7eca08` |
| `tests/test_ioi_heldout.py` | `6ddde35579ae7cd8aa3005ba41c734ca5b9e74f0cf126d2e02b7d7deba852a09` |
