# 补充说明三：Gemini 4 Neon 中断，E-G 臂照原设计重跑（2026-12-06，冻结后写）

适用于已冻结的预注册 `2026-12-05_gpt2_heads_llm.md`（sha256 `b3386552ba206e7ea08bd5ec823d7cb6c15e656f00604f79d9f86c5a2ceffa2e`，OTS 2026-12-06T02:34:08Z）。

接在补充说明二（`2026-12-05_supp_outage.md`）之后：预注册第一节「无效、报错」写明，服务中断照补充说明二只看时间的作废规则处理。**本文件不改任何设计**：E-G 编辑者仍是冻结的 `agy:gemini-4-neon-xhigh`；预测 H1–H5、判定脚本、提示词、预算、$T$、`version_idx`、计划文件、harness 代码都不改（第七节 30 个文件的哈希不变，冻结时再核一次）。本文件只记三件事：Neon 中断期间作废的 E-G 尝试，中断期间起草、后来放弃的换模型方案，以及工具审计已知漏判的事后敏感性检查。论文附录列出本文件的哈希，并写明这次中断。

## 一、出了什么事（事实）

- 冻结的 E-G 编辑者是 `agy:gemini-4-neon-xhigh`。
- 最后一次正常使用：12-05 15:35Z（冒烟会话 `g2h_ioi_smoke_white_eg_a`，agy 正常运行到 PC worker 断开）。
- 12-06 02:34:29Z 正式跑的第一个 E-G 会话起，agy 每次都报：
  `invalid model selection (--model "gemini-4-neon-xhigh" --effort ""): model gemini-4-neon-xhigh is not recognized as a known model or custom model in settings`，
  可选清单只剩 Gemini 4 Hydrogen 四档（`agy models` 同样只列这四档）。
- 20 个 E-G 会话都在启动约 2–6 分钟后以这个报错退出（这段时间是 PC 端建会话）：0 次查询，没有提交，没有任何编辑者输出（agy 返回的 `conversation_id` 为空，工具调用 0 个）。
- 这个报错不命中补充说明二的熔断关键字，runner 没停，E-C 会话照常进行。
- 用户 12-06 定：先等 E-C 臂跑完。那时 Neon 仍不可用，就把 E-G 换成 Hydrogen；Neon 恢复了，就照原设计从头跑 E-G。
- E-C 臂最后一个会话 05:04:14Z 结束（runner `exit=0`）。05:04:43–47Z 再查 `agy models`：仍只有 Hydrogen 四档。
- 06:58Z 起按换模型方案跑 Hydrogen 冒烟（见第三节）。07:09:21Z 起 agy 报 `RESOURCE_EXHAUSTED (code 429): Individual quota reached … Resets in 163h39m40s`，是 Antigravity 账号的额度用完了。
- 14:52:35–40Z 查 `agy models`：Neon 四档（`gemini-4-neon-xhigh`、`-high`、`-medium`、`-low`）重新列出，另有 Hydrogen、Carbon 等。14:53:21–36Z 在空目录里用和 harness 同样的参数（`--model gemini-4-neon-xhigh --sandbox --disable-slash-commands --output-format stream-json`）发一句测试提示，返回 `status: SUCCESS`，没有 429。用户说 Antigravity 已经好了。
- 05:04:47Z 到 14:52:35Z 之间没人查过 Neon，恢复的确切时刻不知道，这里取第一次确认能用的时刻。
- 恢复后同名模型是不是同一个版本，从命令行核实不了；本文件按同名处理，论文写明中断前后各有哪些会话。
- 按用户的规矩，本机的网络、代理设置一律不查。停服和额度恢复的原因都不明，只记现象。

## 二、作废（照补充说明二，只看时间）

- 中断窗口 $W_N$ = [2026-12-06T02:34:29Z, 2026-12-06T14:52:35Z]。终点是第一次确认 Neon 重新可用的时刻；窗口里既有 Neon 停服，也有 07:09Z 起的额度用完。
- 规则同补充说明二：$W_N$ 内任何时刻在跑的 **E-G** 会话尝试，一律作废；作废的尝试不算预注册里的「第一次运行」，也不算「重跑一次」。
- **作用范围只到 E-G。** 补充说明二那次中断，agy 和 claude 两个命令行都报错，所以作废了所有编辑者的尝试。这次只是 agy 里一个模型名不可用，E-C 的 claude 命令行全程正常（10 个会话里 9 个成功、1 个跑满 7,200 秒超时，没有一个报错）。这一条在 E-C 还没有任何会话结束时就写进了本文件的初稿（初稿 02:54Z；第一个 E-C 会话 02:58:38Z 结束），不是看了 E-C 结果后定的。
- 套用结果：作废 20 个尝试，就是正式跑的全部 E-G 尝试（开始于 02:34:29Z–04:39:23Z，最晚 04:45:25Z 结束）。它们原样移到了本机 `runs/_voided_1206_neon/gpt2_heads_llm/`，没有删。清单 `runs/_voided_1206_neon/MANIFEST.tsv`（sha256 `ada2abc1d975e0cfda1d6ef2294d43863b19ca3940fd509a201606d90e69c96f`）逐个列出会话名、起止时间、报错、查询数和原 `result.json` 的哈希。PC 上对应的会话目录同样移到 `remote_sessions\_voided_1206_neon\gpt2_heads_llm\`。
- 窗口内的 Hydrogen 冒烟用的是 calib 份，本来就不计分，不进任何判定，原样留在 `runs/gpt2_heads_smoke_hydrogen/`。

## 三、中断期间起草、后来放弃的换模型方案（不执行）

- 按用户 12-06 的决定，Neon 不可用期间起草过「E-G 改用 `agy:gemini-4-hydrogen-xhigh`」的方案，并生成了两份计划：E-G 重跑计划 `runs/gpt2_heads_llm/plan_eg_hydrogen.jsonl`（sha256 `64b78d5fb257c6562cfa65d8f2e9025c43680663ad532808edfb17a870b55a8f`，只换 `editor`），冒烟计划 `runs/gpt2_heads_smoke_hydrogen/plan.jsonl`（sha256 `4623a60a0a3c37bc7e5e74a13c34fe2447f25463bb1b1bb221e2a0ffa5ea0106`）。这个方案从没冻结过。
- Hydrogen 冒烟（12-06 06:58–09:00Z，`--exp gpt2_heads_smoke_hydrogen`）没做完。07:09:21Z 撞上第一节的额度报错，runner 命中熔断关键字 `quota` 停下（`exit=2`，`STOPPED_QUOTA.txt`）。GT 不读权重会话撞额度前做了 108 次查询（07:02–07:10Z），之后 agy 挂起，到 7,200 秒超时；IOI 读权重会话 0 次查询。
- Neon 恢复后，用户 12-06 确认照原设计用 Neon。两份 Hydrogen 计划都不用，只作记录保留，没有产生任何正式结果。

## 四、重跑和冒烟

- **冒烟（不计分，不进结果）**：冻结前用 calib 份跑 2 个 Neon 冒烟，就是原冒烟计划里的两个 E-G 会话：greater-than 不读权重、IOI 读权重，同样的 `version_idx` 0、1，同样的 calib 份，同样的编辑者。计划 `runs/gpt2_heads_smoke_neon2/plan.jsonl`（sha256 `45eb49d2cb89695b7eb98ce3037cdcf8866c075c4a0f5ed614f526d7a7f9d502`）取原冒烟计划（sha256 `e6819fbd…`）的前两行，逐字节照抄。两个同时跑，`--exp gpt2_heads_smoke_neon2`，其余参数同正式跑。目的是确认恢复后的 Neon 在 harness 里走得通，特别是 E-G「IOI 读权重 → 提交」这条路：12-05 那次在提交时 PC 断开，12-06 那次 Hydrogen 冒烟撞了额度，两次都没走通。冒烟成败不进任何判定；只有 harness 出错才修，修了另写补充说明。
  - 结果（12-06 14:54:33Z–15:18:19Z，runner `exit=0`，2 成 0 败）：两个会话都走通，没有报错，没有 429，工具审计 0 个标记。
    - greater-than 不读权重：168 次查询（0 次被拒），1,279 秒，交出 7 个头。
    - IOI 读权重：0 次查询，PC 上运行 7 次脚本（CPU 合计 10,515 秒），1,426 秒，交出 11 个头。「读重排后的权重 → 提交」这条路走通了。
    - 两个会话交出的换回真实头号后都正好是 $G$ 本身，S2C 三条都过。
    - 编辑者原始流和回复里没有出现 `real_heads`、盐、置换或 `WSPB_GPT2` 字样；带真实头号的 `queries.jsonl` 在 finish 后才写回。
    - harness 没出错，不用修。
- **正式重跑**：照冻结的 `runs/gpt2_heads_llm/plan.jsonl`（sha256 `581d2d5262b4e2b7525951222eca2bd35cbdde069233a7a12c3cd13dae18cd5a`）原样运行，不另生成计划。runner 跳过已有 `result.json` 的会话，所以 10 个 E-C 会话跳过；20 个 E-G 会话的旧目录已移走，会按原会话名、顺序、`version_idx` 和编辑者重跑。命令和参数同原正式跑：`run_sessions.py --plan runs/gpt2_heads_llm/plan.jsonl --exp gpt2_heads_llm --remote --remote-threads 4 --concurrency 4 --timeout 7200`。这 20 个会话就是 E-G 的「第一次运行」。
- **报错重跑一次**：照预注册，用冻结的 `make_gpt2_heads_plan.py --retry` 生成重跑计划，不改任何字段（E-G 仍是 Neon）。E-C 没有报错的会话，不重跑。
- 重跑期间如果再中断（模型不可用、额度用完等），照补充说明二另开窗口作废，作废的尝试等恢复后照原计划再跑。

## 五、工具审计的已知漏判：不改 harness，事后做敏感性检查

- 12-06 Codex 只读审查 harness 时指出，`session.py` 里「本会话自己的输出目录」这条豁免有三处漏判，都会被当成本会话目录放过：
  - 路径里的 `<ID>/../别的目录`；
  - 名字以本会话 ID 开头的同级目录，如 `<ID> backup`；
  - 本会话目录里指向别处的符号链接。
- 修补连同这三种情况的测试存为 `prereg/2026-12-06_supp_neon_outage.diff`。它针对冻结版的两个文件 `src/wspb/harness/session.py` 和 `tests/test_harness_session.py`，用 `patch -p1` 可以还原。哈希：
  - diff：`b325d968b8ebc0c5f07763f6fcb0902baacb602f84dd1bc8a2ef88b3df3d6a29`；
  - 修后 `session.py`：`3df284353fa1c9ab450a79450faa50cbf952a2dadef54a8498283e520420e016`；
  - 修后测试文件：`5b0d0c0ac22be05608d611aefcf14e37f9d2fc38037623c0e45055067bd91861`。
- E-G 重跑**不用**修后的代码：harness 保持冻结版，E-C、E-G 两臂用同一套审计。
- 30 个会话全部跑完后，用修后的 `_audit_tool_calls` 对每个会话 `result.json` 里的 `tool_calls` 重扫一遍，报告新增的标记。主分析用冻结版审计；重扫后有效性变了的会话，论文两种都报。
- 重扫在本机跑：审计的路径规则是 macOS 路径，符号链接也要在本机文件系统上解析；PC 上相关测试本来就因为 Windows 不兼容而失败。编辑者的会话 UUID 按 harness 的做法，从 `turns/turn_*_raw.jsonl` 用编辑者自己的解析函数取。每个会话同时用冻结版重算一遍，和存档的 `tool_audit` 对照，确认重扫环境能复现原审计。
- 冻结前已经用这套重扫试过 E-C 的 10 个会话：冻结版重算和存档全部一致，修后审计新增标记 0 个，有效性都不变。30 个会话跑完后照上面再扫一遍，以那次为准。

## 六、判定和论文怎么写

- H1–H5 的判定规则、阈值、分母口径都不变；E-G 臂的结果来自第四节的 Neon 重跑。
- 论文在 GPT-2 两臂的结果处写明：E-G 的首批尝试因 Neon 中断，按补充说明二全部作废（20 个，0 查询、无输出），Neon 恢复后照原设计重跑；E-C 在中断前后都正常，结果照用。附录预注册表加一行本文件的哈希和 OTS，并报告第五节的重扫结果。
