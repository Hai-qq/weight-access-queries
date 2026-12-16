# 补充说明 2：rounded 蒸馏计分时 B5 去噪求解失败（2026-12-09，看 (b) 任何判定之前写）

写完算 sha256，提交 OpenTimestamps 时间戳，和时间一起记进 `../../进度.md`，之后不改。冻结后 `scripts/run_round_distill.py --versions scored2` 的冻结锁改核对本文件第七节（它钉住原预注册、补充说明 1 和全部必需文件）。

## 一、涉及的预注册

- `2026-12-08_round_distill.md`（12-08 冻结，sha256 `e6531511b98686573aca1f7371ee36d1033e11afba612e83f767d7e6151f308f`，有自己的 OpenTimestamps 回执）。
- 补充说明 1 `2026-12-08_supp_round_distill.md`（sha256 `b950aaa6df9498f304d0873800ba1b6da7c1c45662d3c9874fd358621ea46ae2`）。

两份都不改。本文件只改 scanfit 在 B5 求解失败时的处理，以及跟着要改的计分入口、汇总和测试。

## 二、发生了什么（事实）

- 计分按补充说明 1 第五节在远程 PC 上跑：`run_round_distill.py --versions scored2 --allow-scored --seeds 0 1 2 3 4 --jobs 8`。2026-12-09 00:00:06 启动，00:01:12 进程以退出码 1 结束，编排随即停下，`analyze_round_distill.py` 没有运行。
- 报错：冻结配置开了 B5（`denoise=relu_lp`），`_denoise_relu` 里 SciPy `linprog`（HiGHS）对「单元 0」返回未成功，信息是 `(HiGHS Status 0: Not Set)`；12-08 冻结版遇到未成功直接抛 `RuntimeError`，进程池随之终止。
- 出错的运行：进程池按提交顺序交回结果，前 8 个都写进了 `scored2.jsonl`，异常在第 9 个上抛出。按提交顺序（种子 → 规格 → 版本 → 臂），第 9 个是 `sweep_S4_L25_d0_03` 版本 2、scanfit、种子 0。
- 已写的 8 行是 `sweep_S4_L25_d0_01`、`sweep_S4_L25_d0_02` 的版本 2、3，种子 0，scanfit 和 interval fit 各 1 行。它们的查询数打印在运行日志里，写本文件前已经看到。其余 312 个运行没有结果，没有任何判定。
- 没有在计分数据上做任何诊断：没有检查这一格的扫描差值，也没有用别的求解器选项试。
- 探索（版本 0、1，E1、E2 共 3,680 行）没出过这个错：按 12-08 进度记录，探索版（`503be38a…`）和冻结版（`fac24d59…`）只差 `FROZEN_CONFIG` 的取值，B5 的代码相同，求解失败同样会抛错，而两轮探索都正常跑完（退出码 0）。

## 三、改了什么（用户 12-09 批准：回「选 1：跳过 B5 重跑」）

- **规则：** 一次 scanfit 运行里，B5 对任一单元的线性规划没有求解成功（`linprog` 返回 `success=False`），这次运行整个跳过 B5：不把去噪后的候选并进候选池，其余步骤照旧。这条规则在看到出错原因之前定，只按「是否求解成功」判断，不看计分数据。
- **实现**（Claude 写，完整差异见 `2026-12-09_supp2_round_distill.diff`）：
  - `src/wspb/round_distill.py`：`_denoise_relu` 在任一单元未成功时返回 `None`（原来抛错）；`run_scanfit` 收到 `None` 就跳过去噪候选，已经解出的单元的去噪结果一并丢弃，统计里记 `b5_failed = 1`（其余运行为 0）。B5 本身不用随机数，跳过后也不再调用一次候选生成，所以跳过 B5 本身不额外消耗随机数；在各次 B4 整数规划返回相同的前提下（B4 超时时返回什么取决于墙钟，见补充说明 1 第四节第 5 条），这次运行的候选池、随机数流、查询历史和结果都与 `denoise="none"` 相同。
  - `scripts/analyze_round_distill.py`：汇总多报一行「B5 去噪求解失败、整次跳过 B5 的运行 N 个」，JSON 的阶段统计多一个 `b5_failed`。判定、阈值和 K1–K3 的代码没改。
  - `scripts/run_round_distill.py`：冻结锁核对的文件从原预注册改为本文件；`REQUIRED_FILES` 加钉原预注册和本文件的差异文件。运行逻辑没改。
  - `tests/test_round_distill.py`：新测试钉住两点：B5 求解失败时不抛错、记 `b5_failed = 1`；结果、查询历史、最终随机数状态和其余统计与 `denoise="none"` 逐项相同（第一个单元就失败、第一个成功第二个失败；扫描后直接核验成功、多次重拟合后用完预算）。另有测试核对汇总里的计数行；冻结锁测试改核本文件路径和新增的必需文件，并核对本文件第七节的路径集合恰好是必需清单加两份测试。
- **审查：** Codex（gpt-6.2-sol，high）只读审查一轮，报必修 5 条、建议 2 条。采纳 6 条：本文件 4 处措辞（和 `denoise="none"` 等价要以各次 B4 返回相同为前提；8 行复现要两次都没有 B4 超时；探索记录沿用，重跑才会多字段；第七节是必需清单加两份测试），测试补「第一个单元成功、第二个失败」的情形和最终随机数状态，并加第七节路径集合的守卫测试，第六节一处推断改成以逐行统计为准。驳回 1 条：冻结锁的回执解析会放过载荷为空的比特币证明。这是 `prereg_lock.py` 原有的问题，不在本次改动里；该文件同时钉在 (a)(c) 两份预注册的第七节，改它会让那两份的冻结失效。本文件的回执改用 `ots info` 完整解析核对，结果记进进度。修完对改过的部分复审第二轮：必修 2 条（随机数流相同也要以 B4 返回相同为前提；重跑探索时 `b5_failed` 按实际求解记，不一定是 0），建议 4 条（都是加强测试），全部采纳。

## 四、为什么这样改、哪些不变

- 预注册第五节写明机械检查过不了「就是代码错，修好重跑后再报」。这次是代码在一种探索里没遇到的求解器返回上崩溃，同样按代码错处理。
- 探索里没有出现过求解失败，所以新规则不会改变版本 0、1 上任何一个运行的候选、查询和结果。已有的探索记录（`explore.jsonl`、`explore_summary.{txt,json}`）、`FROZEN_CONFIG` 的挑选（E2 胜者 `e2_deadzone_B32_m23`）和六个阈值（a 144、b 8、c 40、m 1、d₁ 240、d₂ 191）照旧沿用，不重跑、不重定。（若用新代码重跑探索，每行会多出 `stats.b5_failed` 字段，值按那次实际的求解结果记，`code_sha256` 也换成新版；这次不重跑。）
- 跳过 B5 的运行等同于不去噪的候选池。探索里不去噪的配置也解得出：E1 的 `e1_none_m1_L0` 中位 157，和开去噪的 E1 胜者并列，160/160 解出（补充说明 1 第一节）。
- 不变的：DR1–DR4 和严读总判定（四条全成立才算成立）、K1–K3、版本 2–3、种子 0–4、预算 20,000、interval fit 对照（代码仍是 12-04 冻结版）、计分命令。

## 五、重跑和汇报

- 第一次计分的 `runs/round_distill/scored2.jsonl`（8 行）改名为 `scored2_attempt1.jsonl`，两份运行日志加同样的前缀，留档，不并入、不汇总。原文件里每行记的是冻结版的算法哈希 `fac24d59…`，计分入口本来就拒绝把两版算法的行混在一起。
- 等 PC 上 (c) GPT-2 反馈阶梯的计分跑完（减少 B4 整数规划超时，理由同补充说明 1 第四节第 5 条），用第二节的同一条命令在空的 `scored2.jsonl` 上重跑全部 320 个运行，再跑 `analyze_round_distill.py`。
- 汇总照实报跳过 B5 的运行数和 B4 超时次数。另作描述（不判定）：那 8 个运行里，第一次和重跑都没有 B4 超时、重跑也没跳过 B5 的，查询数应和第一次相同。写稿时，本文件和差异文件的哈希跟原预注册一起列进附录。

## 六、局限

- 求解失败的原因没有诊断。HiGHS 返回「Not Set」一般表示它没给出模型状态就返回了（推断，没有核实）。如果失败和机器负载等因素有关，同一运行重跑时可能不再失败。所以跳过与否以每行的 `b5_failed` 为准，汇总照实报。
- 新规则只处理 `linprog` 返回「未成功」这一种情况。若重跑中再出现别的异常（直接抛错），编排仍会停下；届时照实报告，不再改代码，除非用户另行批准。
- 对第二节推断出的那一格（`d0_03` 版本 2），扫描阶段不用随机数，五个种子的 B5 输入相同；实际有几个运行跳过 B5，以逐行的 `b5_failed` 和汇总计数为准。

## 七、文件哈希（12-09 填）

表里是原预注册第七节的 53 行（其中 `round_distill.py`、`run_round_distill.py`、`analyze_round_distill.py`、`test_round_distill.py` 四个换成改后的哈希，其余 49 个和 12-08 冻结值逐个相同），加原预注册本身和本文件的差异文件，共 55 行，即改后 `scripts/run_round_distill.py` 的 `REQUIRED_FILES`（53 项）再加两份测试 `tests/test_prereg_lock.py`、`tests/test_round_distill.py`；测试 `test_supp2_table_is_required_files_plus_two_tests` 钉住这个路径集合。`run_round_distill.py --versions scored2` 启动前由 `verify_frozen` 逐个核对，表里少一个必需文件、哈希不符或本文件的回执不完整都拒绝运行。

| 文件 | sha256 |
|---|---|
| `scripts/analyze_blackbox.py` | `a93673612b878458f682b12f25607539d60a579b7ccdf7139c94d7cbcb138da5` |
| `scripts/analyze_round_distill.py` | `2868fbb2939ee5242b25e8bcf56c8b582918bb3fa990e42750f820a3e3cae312` |
| `scripts/analyze_sweep.py` | `e196628aa37dc90c1ac36dec2807be2e870b0c4fb167c3c4215872b4da155d99` |
| `scripts/run_blackbox.py` | `de0d94c2aa6bde918013d37fa79c08081735093c902c863001ec633d42159e5d` |
| `scripts/run_feedback_curves.py` | `9637ea4ee77b032882709d0a5bc03124a9bb698664d4f8c5911e258f543a9855` |
| `scripts/run_round_distill.py` | `696467e1b1458975c50e2757bfc9939dc7b4b8b8cfc415970a33c4a7b5263022` |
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
| `src/wspb/round_distill.py` | `106baf0e6d208758bbd1b656dd2bb9bce7122d5d76ed1fa3bdd016d662daad7d` |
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
| `tests/test_round_distill.py` | `3ec32ba8db5f5db4683651a1dee80b14ce1fa5b0dd5d688dc28c92684d22b492` |
| `prereg/2026-12-08_round_distill.md` | `e6531511b98686573aca1f7371ee36d1033e11afba612e83f767d7e6151f308f` |
| `prereg/2026-12-09_supp2_round_distill.diff` | `3cdb5fa99ad7d518d51bb1c102249673be6c0c8e88f6219a744c77a770953e5b` |
