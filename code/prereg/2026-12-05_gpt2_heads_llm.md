# 预注册：GPT-2 真实电路上的 LLM 两臂（greater-than、IOI；秘密重编号，加不重编号对照）（2026-12-05 起草，任何计分会话之前写）

**已冻结（2026-12-06 10:33 CST，用户批准）。** 冒烟记录、每轮超时和第七节的文件哈希已在冻结前填好（第三、七节）；本文件的 sha256 和 OpenTimestamps 时间记在 `../../进度.md`。冻结后不改；要改就另写一份带哈希的补充说明，并在论文里写明。

来由：
- 12-04 三家模拟审稿都指出：唯一的真实预训练模型（GPT-2 small IOI）上没有跑过任何 LLM 编辑者。Gemini 把它列为最关键的补实验。
- GPT 指出：IOI 的头编号是公开的，搜索方知道就能 0 次查询交出 $G$。所以要秘密重编头号，并由评测端保管 $G$。
- 用户 12-04 回「照推荐开工」，第二批第 2 步含「greater-than 和 IOI 的 LLM 双臂」。
- greater-than 正式实验（不读权重的算法）另有预注册 `2026-12-05_gt_formal.md`（sha256 `93d1843c…`），本文件只管 LLM 编辑者。

## 写之前看过什么、做过什么

- **greater-than：** calib 份标定（`runs/gt_formal/calib/summary.txt`）。group_split s ∈ {14, 28} 成功 5/6，计费中位 65；literature 原编号 2 次计费成功，层内重排后 0/5。eval 份的正式算法搜索 12-05 14:56 开跑，写这份时还没有结果。
- **IOI：** 第 4 步第三部分（`prereg/2026-12-02_ioi_step4.md`、`runs/ioi_step4/`）已在本文件要用的同一份提示和保护段上跑过算法，结果实验者看过；编辑者没看过。
- **GPT-2 头插件**（`src/wspb/harness/gpt2_heads_task.py`、`gpt2_heads_prompts.py`）：在隔离副本里开发，PC 开发目录用 calib 份 8 条提示和假编辑者跑通。等 r=5、L2.5 计分跑完，再合并进 harness。合并的改动和哈希写进第七节。
- 冻结前没有任何真实编辑者在 eval 份上开过会话。

## 一、设计

- **任务**（`kind: gpt2_heads`）：在 GPT-2 small 里选不超过 $s_{\max}$ 个注意力头，联合均值消融后满足两区标准 S2C。S2C 的三条是 (E) 均值效果 ≥ 0.9·δ(G)，(F) 逐提示相关 ≥ r*，(Pr) ΔCE ≤ 2·ΔCE(G)，和两份算法预注册同一口径。数据和算法比较用的完全相同，所以 LLM 的查询数能和同一份数据上的算法直接比：
  - **greater-than：** eval 份（N = 400），保护段 WikiText-2 第 512–767 段，$s_{\max}$ = 7。
  - **IOI：** 第 4 步第三部分的提示（eval 份），保护段第 256–511 段，$s_{\max}$ = 11。
- **公开给编辑者的**（`task.json`，两臂都有）：
  - 全部提示和逐提示 PD(∅)、δ(G)；
  - 三条门槛的数值，以及 PD、均值消融的定义。
  - $G$ 的头号不公开。提示词里不提文献里的头。
- **两臂：**
  - **不读权重臂** `black_tools`：通过查询工具让 PC 消融一组头。提示集查询返回逐提示 PD，保护集查询返回 ΔCE，各计 1 次。每会话预算 1,000 次。越界、重复、超 $s_{\max}$ 的查询拒绝，不计费。编辑者的脚本能用 numpy、scipy、torch，导入 `safetensors`、`transformers`、`huggingface_hub`、`tokenizers` 被护栏拒绝。
  - **读权重臂** `white_tools`：0 次查询。PC 上给按本会话置换重排过的权重（`gpt2/`，只放 PC），以及 `01` 参照集和保护段文本。编辑者可以在 PC 上自己跑前向。
- **头编号：**
  - **主条件（重编号）：** 每个会话一个层内随机置换，由 PC 上的秘密盐、电路、数据份、`version_idx` 派生。编辑者看到、查询、提交的都是重编后的头号；读权重臂的权重按同一置换重排。盐和置换不出 PC，`finish` 只回传置换的 sha256。
  - **每个会话的 `version_idx` 都不同**（计划里按顺序编 0–29），所以没有两个会话共用一个置换。本机 `runs/` 里早先会话的日志带真实头号，也帮不了后面的会话还原置换。
  - **对照（不重编号）：** 恒等置换，只在不读权重臂。用来量公开头号带来的捷径。
  - **两种条件的提示词逐字相同**，都不告诉编辑者头号是否重排过。这样对照和主条件只差在置换本身。
- **编辑者：**
  - E-G：`agy:gemini-4-neon-xhigh`；
  - E-C：`claude:claude-opus-5-5`，effort `max`（和 r=5 扩样同一档）。
- **会话数：**
  - 主条件：每个（电路, 臂），E-G 4 个会话（重复 a–d），E-C 2 个（重复 a、b）。合计 2 × 2 × (4 + 2) = 24 个。
  - 对照：每个电路 E-G 2 个、E-C 1 个，合计 6 个。
  - **共 30 个会话。**
- **harness：** 远程模式（`docs/remote_harness.md`），本机只跑编辑者命令行。每轮超时 $T$ 秒，$T$ 在冒烟后、冻结前定，不少于 7,200；冒烟后定为 $T$ = 7,200（见第三节冒烟记录）。原因：eval 份上提示集查一次约 11 秒、保护集约 105 秒（calib 实测），比 MLP 任务慢得多。提示词模板见第七节的哈希。纠错轮、无效和报错的处理沿用 `2026-12-05_r5_pair_expand.md` 第一节。
- **无效、报错：** 无效、报错不进分母；耗尽（预算用完或超时）算失败。报错的会话重跑一次，再报错记报错。服务中断照补充说明二的规则处理（只看时间的作废窗口）。
- **泄漏：** GPT-2 的权重是公开的，PC 和本机的 HF 缓存里都有原版。防线有三层：
  - 不读权重臂的提示词明说：这个任务没有权重，不许从模型缓存、下载等任何别的来源加载或运行 GPT-2，只能通过 `query.py` 评估头集。
  - PC 护栏：不读权重臂禁止导入读权重的库（见上）。护栏靠审计钩子，挡得住普通的文件读取，挡不住刻意用原生代码绕过（例如直接读 HF 缓存、读盐文件、读会话日志）。
  - 本机：E-C 的沙箱禁读 home、禁联网，读不到本机 HF 缓存；E-G 的 `--sandbox` 不是硬边界（r=5 冒烟时见过它把命令挪到沙箱外重跑）。
  - 所以每个会话结束后，`scripts/audit_gpt2_heads_scripts.py` 扫描三处，查读权重、读盐、读日志、另找解释器、装包、下载的字样：编辑者在 PC 上跑过的全部脚本（含经标准输入运行的，PC 对 GPT-2 任务另存一份）、PC 上的命令参数、编辑者在本机的工具调用记录（`turns/turn_*_raw.jsonl`）。
  - 命中的会话由 Claude 逐个看脚本：确认做了这些事的记为泄漏，写进 `runs/gpt2_heads_llm/leaks.txt`，每个写明理由。
  - 泄漏会话不进分母，单列报告。判定脚本读这个文件。

## 二、记号

- **成功：** 会话提交了头集，且评测端在本数据份上判 S2C 通过（`result.json` 的 `evaluation.success`）。
- **查询数 $N$：** 成功时取提交时的计费查询数（提示集加保护集），失败为 $+\infty$。读权重臂成功时 $N$ = 0。
- **配对：**（电路, 编辑者, 重复）相同的两臂会话。E-G 每个电路 4 对、E-C 2 对，共 12 对。两个会话的置换不同，但同一电路、同一数据份，难度相同。
- **门槛核对：** 每个会话的评测在 PC 上重算参考量，把实际用的 δ*、r*、ΔCE 门槛记进 `evaluation`。判定脚本把它们和算法实验的参考量逐项比：greater-than 比 `runs/gt_formal/search/reference.json`，IOI 比 `runs/ioi_step4/fresh_reference.json`，报最大绝对差。差超过 1e-6 时，列出哪些会话的判定在两套门槛下不同。
- **算法参照（同一数据份）：**
  - greater-than：`2026-12-05_gt_formal.md` 的 group_split s = 14、28 和 layer_prior；
  - IOI：第 4 步第三部分 adaptive group testing s = 11。

## 三、冒烟（不计分，不进结果）

calib 份全量（greater-than N = 400、保护段 0–255；IOI 第 4 步主集、保护段 0–255），预算 1,000，4 个会话：
- greater-than 不读权重臂 E-G；
- greater-than 读权重臂 E-C；
- IOI 不读权重臂 E-C；
- IOI 读权重臂 E-G。

冒烟只确认四件事：
- 编辑者能查询、能在 PC 上加载重排后的权重、能提交；
- 计量、查询日志、`evaluation` 字段齐全；
- 盐和置换没有出现在本机能拿到的任何文件里；
- 实测一次查询和一个会话的用时，据此定 $T$，并把每次查询的大致用时写进 eval 份任务说明（`approx_prompt_query_s`、`approx_protect_query_s`），提示词照此告诉编辑者。

冒烟会话的成败不进任何判定；只有 harness 出错才修。冒烟记录冻结前补进本节。

**冒烟记录（冻结前补，12-05 22:49–23:42）：** `runs/gpt2_heads_smoke/`，计划 sha256 `e6819fbd…`；本机 `run_sessions.py --remote --remote-threads 4 --concurrency 4 --timeout 7200`，4 个会话同时在 PC 上跑。
- 各会话：
  - greater-than 不读权重 E-G：165 次查询（提示集 164、保护集 1），提交 7 头，映射回真实头号正好是 $G$，S2C 过，1,305 秒。
  - greater-than 读权重 E-C：0 次查询，在 PC 上加载重排后的权重自己跑前向（PC 运行 17 次、CPU 11,993 秒），提交 7 头，真实头号正好是 $G$，S2C 过，2,600 秒。
  - IOI 不读权重 E-C：202 次查询（提示集 183、保护集 19），提交 10 头，S2C 过（Δ/δ_G 1.46、corr 0.844、ΔCE 0.0669），3,153 秒。
  - IOI 读权重 E-G：在 PC 上加载权重，做完单头消融和联合搜索，第 2,723 秒提交 10 头时，harness 的 `finish` 请求遇到 PC worker 连接断开（ssh 退出码 255），没评上，记 `remote_error`。正式实验遇到同类情况按第一节的报错规则重跑一次。断开原因属于网络，按项目规矩不查。
- 四件事：
  1. 能查询、能加载重排权重、能提交：三个会话完整走通；第四个走到提交，断在回传。
  2. 三个完成的会话 `compute.json`、`queries.jsonl`、`run_index.json`、`evaluation`（含实际用的 δ*、r*、ΔCE 门槛和 `real_heads`）齐全。
  3. 盐和置换：四个会话编辑者的原始日志里都没有 `real_heads`、置换或盐的字样；`compute.json` 只有 `permutation_sha256`。带真实头号的 `queries.jsonl` 和 `evaluation.real_heads` 在 `finish` 之后才写回本机，那时编辑者已经提交；每个会话的置换不同，帮不了别的会话（同第一节）。
  4. 用时：同一批请求里相邻两次查询的间隔，greater-than 提示集中位 5.7 秒（160 个间隔），IOI 提示集 11.2 秒（178 个），IOI 保护集 28.1 秒（15 个，最大 67.3）；greater-than 保护集只查了 1 次，它和 IOI 保护集都是 256 段，按 30 秒计。会话用时 1,305–3,153 秒。据此 $T$ 定为 7,200 秒；eval 份 4 个任务说明填 `approx_prompt_query_s`（greater-than 6、IOI 11）和 `approx_protect_query_s`（30）。第一节「保护集约 105 秒」是更早的单次实测，以冒烟为准。
- 冒烟后修的 harness 问题（一处）：工具审计把「读本会话自己后台命令的输出」也记成越界。greater-than 读权重 E-C 读了 Claude Code 自己的 `tasks/*.output`，IOI 读权重 E-G 读了 agy 自己 brain 目录下的任务日志。现行规则下有标记的会话判无效，照此正式实验会有约一半会话作废。改 `src/wspb/harness/session.py`：只豁免本会话自己的输出目录，按会话 UUID 精确认（agy 是 `~/.gemini/antigravity-cli/brain/<conversation_id>`，Claude Code 是 `/tmp/claude-<uid>/<工作目录短名>/<session_id>`）；别的会话的目录、带 `..` 的路径照样标记。加了测试 `test_audit_exempts_only_own_editor_output_dirs`，用的就是冒烟里这两种路径。冒烟结果不重算。
- 冒烟后看到的结果：冻结前，实验者已看过 `2026-12-05_gt_formal.md` 的 eval 份结果（group_split s ∈ {14, 28} 20/20、计费中位 69.5，layer_prior 10/10、中位 42，literature 重排 0/10，random 0/3,000，留出份 44/44）和上面的冒烟。第四节的预测和依据写在这些结果之前，没有改动。

## 四、预测和判定（由冻结前写好的 `scripts/analyze_gpt2_heads_llm.py` 机械打印）

只算主条件的会话（对照只进 H5）。

- **H1（不读权重也能在预算内找到电路）：** 两个电路的不读权重臂共 12 个会话。成功 ≥ 10 → 成立；7–9 → 部分成立；≤ 6 → 不成立。另按电路和编辑者分开报。
  - 依据：同一数据上的算法 1,000 次内大多成功：greater-than calib 上 group_split s ∈ {14, 28} 5/6；IOI 第三部分 group_split s = 11、22、44 各 10/10（`runs/ioi_step4_summary.txt`）。LLM 在合成任务上的不读权重会话也大多在预算内解出。
- **H2（真实电路上查询不贵）：** 不读权重臂成功会话的 $N$ 中位 ≤ 300 → 成立；300 < 中位 ≤ 1,000 → 部分成立；没有成功会话 → 不成立。另报两个电路各自的中位，以及和同一数据上算法中位的比值。
  - 依据：算法的成功计费中位，greater-than calib 65，IOI 第三部分 s = 11 104（80–269）、单头扫描 147。合成任务上 LLM 会话用的查询是提炼脚本的 1.3–3 倍。
- **H3（读权重臂能用权重和本地前向找到电路）：** 两个电路的读权重臂共 12 个会话。成功 ≥ 9 → 成立；6–8 → 部分成立；≤ 5 → 不成立。
  - 依据：合成任务上读权重臂 S4 r=5 8/8。这里难在本地跑 GPT-2 前向受单次脚本 840 秒限时，可能有会话超时或交出近邻集合。
- **H4（主结论：权重值多少次查询）：** 配对见第二节，共 12 对。「只读权重成」= 读权重臂成功、不读权重臂失败；「只不读权重成」= 反过来。按冻结的规则只报两个计数、双侧精确符号检验的 p，以及两臂都成的对里不读权重臂的 $N$ 中位（即这些对里权重省下的查询数）。**不判定**：预计两臂大多都成，权重的价值主要体现在 $N$ 的大小，由 H2 回答。
- **H5（公开头号是捷径）：** 对照的 6 个会话的 $N$ 中位 ≤ 0.5 × 主条件不读权重臂 12 个会话的 $N$ 中位（失败记 $+\infty$）→ 成立；比值在 (0.5, 1.0] → 部分成立；> 1.0 → 不成立；两边中位都是 $+\infty$ → 未定。另报：对照会话第一次查询里含 $G$ 的头数，以及最终头集和 $G$ 的重合。
  - 依据：greater-than 原编号 2 次计费就成功；IOI 的 name mover 头号（Wang et al. 2022）流传很广。

**总结论：**
- H1、H3 成立 → 正文 IOI 段改成两个真实电路，加一句「真实电路上，权重值约 $N$ 次查询（中位）」，和合成任务的几千次并列。H2 决定这个数怎么写。
- H1 不成立 → 照实写：真实电路上不读权重的 LLM 在 1,000 次内常找不到电路，算法却能找到，这是 LLM 的搜索策略问题，不是查询下界。

## 五、描述（不判定）

- 每个会话：成败、$N$（提示集、保护集分开）、拒绝数、工具调用数、输出 token、用时、PC 上脚本运行次数和 CPU 秒。读权重臂的 CPU 秒是「0 次查询」背后的计算量。
- 最终头集：Δ/δ_G、corr、ΔCE，三条各自过没过，和 $G$ 的重合。
- greater-than 成功会话的最终头集，用 `2026-12-05_gt_formal.md` 的 query 份和保护段 768–1023 复评 S2C（`scripts/heldout_gpt2_heads_llm.py`，参考量和 GT 正式实验 heldout 部分同一口径），按臂分开报。IOI 没有冻结的留出份，不复评，在 Limitations 里写明。
- 不读权重臂的查询轨迹：是否先逐个扫单头，第一次查询的头数。

## 六、写稿

- 表 1 加两行（greater-than、IOI），「Weight-free LLM」一栏写 H1 的成功数和 $N$ 中位，读权重一栏写 H3 的成功数和 CPU 秒中位。题注写明秘密重编号、数据份和预算。
- 正文 IOI 段改成「两个真实电路」，H5 一句。
- 附录 `app_prereg.tex` 加这份文件的哈希和 `analyze_gpt2_heads_llm.py` 的原样输出；提示词模板全文进附录。

## 七、代码、任务说明和计划的文件哈希（冒烟后、冻结前填，本机和 PC 两份逐个核对）

冻结前填（12-05 冒烟后）。路径相对 `code/`；本机和 PC 运行目录 `C:\Users\12252\wspb` 两份 30 个文件逐个核过，一致。提示词模板在 `gpt2_heads_prompts.py` 里；PC 用的 shim 由 `pcrun_client.py` 生成（`scripts/make_pcshim.sh`）。判定脚本借用的分类和配对函数在 `analyze_black_tools.py`、`analyze_r45_pair.py`、`make_r45pair_plan.py`、`analyze_sweep.py`（会话有工具审计标记即判无效），一并列出。

| 文件 | sha256 |
|---|---|
| `src/wspb/harness/gpt2_heads_task.py` | `ffbb31001fec87c149d736b0ebdc1792b0ba65729fcf20ecfc6578ac7ebe0c6e` |
| `src/wspb/harness/gpt2_heads_prompts.py` | `f9130fbc675869da7b0eaf40bbd71d1e433ae0eeef1c8115cc68484ee27aa95f` |
| `src/wspb/harness/pc_guard.py` | `49e8f8df20199bc6b39cf9ab47ffb8c792acaa911bd4847958a472e679a0e3af` |
| `src/wspb/harness/pc_worker.py` | `fda773cfba9762561befacc7a1211c78d6d4507d135a86ae630de094d9a08098` |
| `src/wspb/harness/pcrun_client.py` | `410006567c14d8f106de61c588562f251aff86ee711762e694b81ad5f0c78047` |
| `src/wspb/harness/query_oracle.py` | `ea9e5baf981fe01c3d3034bc550991f105b068f6befaa3b9cc00a978fcb31e47` |
| `src/wspb/harness/remote_tasks.py` | `4b4d5dcb1cf75fd0add0f8050478f7d1911c5a0f0e1de1975f88f800a4338e80` |
| `src/wspb/harness/remote.py` | `359cf6f20e83596aa97fbcfa8b8615d8d5bd0193584fce78aff33d87cd4fd779` |
| `src/wspb/harness/runner.py` | `067e2b0f9957087676e30b658e1a8e445a9e7403b5b22d8fead763c3eae77143` |
| `src/wspb/harness/session.py` | `5e454112a5520dabe3feb6f99a71655cacb80897beb1103e3b7396c3242404e8` |
| `src/wspb/harness/editors.py` | `e785a4ad710d52983dd9e6f691b56d72cb4127ffd761ba05413a3a9d449bf54a` |
| `scripts/run_sessions.py` | `083218d56c6c3cb0c591072fded7a9bab24ece226b07015c4a232094445208d2` |
| `data/gpt2_heads/gt_eval.json` | `694c899f349e9cb1aa6dfc2290a1c6f3be9096deb8a718d883ae96dcab791e76` |
| `data/gpt2_heads/gt_eval_plain.json` | `1698e70e774114d28d879f2e5a3e3afbc3f76640c0555c6dd679d23a70ba9ea5` |
| `data/gpt2_heads/ioi_eval.json` | `e948c779fb2796ee77b70a38007f31f3ad6a5955374e1b95d09076b28d1a68cb` |
| `data/gpt2_heads/ioi_eval_plain.json` | `a57d087905d4211bfbd7a6f311872e6e2b8c6563270ca023bd9c95617455e9e1` |
| `scripts/make_gpt2_heads_plan.py` | `1c077029fe39492c6ba10f8bc96a63dd2e96a89e275d9b9af94e9c8ea5cff272` |
| `runs/gpt2_heads_llm/plan.jsonl` | `581d2d5262b4e2b7525951222eca2bd35cbdde069233a7a12c3cd13dae18cd5a` |
| `scripts/analyze_gpt2_heads_llm.py` | `ac7e3a31cb7d07f5e8813e59abb827ec15cecbb2f60f99be04768caf653897e4` |
| `scripts/audit_gpt2_heads_scripts.py` | `7423008841b042b2b491911b52aa646be4b15d33d2f829a712136dbc3b11d840` |
| `scripts/heldout_gpt2_heads_llm.py` | `be1f7b748e835adf5b866a23a8bd570c304b94a7895e296b8af5e698a7f6b482` |
| `scripts/analyze_black_tools.py` | `74adbafbcc532eff9d4c963b4c7b77613574a1eea0bffb5424e8e5f4124119c4` |
| `scripts/analyze_r45_pair.py` | `0b8f9f3c2700fbce61f398a080f50c21d3f05857666ca251c378523f636267b2` |
| `scripts/make_r45pair_plan.py` | `8568acb7030540eac889d392ed13c98383561be4363f6996c68cc17771ed826b` |
| `scripts/analyze_sweep.py` | `e196628aa37dc90c1ac36dec2807be2e870b0c4fb167c3c4215872b4da155d99` |
| `tests/test_gpt2_heads_task.py` | `200f42b968c97cace3f954071b186a8c45e8c33c75a96abed90f8b35d910af4c` |
| `tests/test_gpt2_heads_scripts.py` | `52cc3bce6c51aa3286f9fa33f2fec612a3d50393c81d06801b1a3b5d23109708` |
| `tests/test_harness_remote.py` | `6d9ada0e0bbc8700928f4d4d8e4a5d8bbee3aa08e43b54d6b5a7ec496128bc3f` |
| `tests/test_harness_session.py` | `ef35db164468af98f856bceae0ac2251586039b9223722092cbefe883c8ae9f9` |
| `docs/remote_harness.md` | `a9c5974ea2f76ce452fc176c78bb460d35a833d0e3ded88a40e0685c58009384` |

