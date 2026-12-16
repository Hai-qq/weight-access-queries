# 泄漏审计复核：E-C 臂 10 个会话（2026-12-06，Claude 逐条看）

依据：预注册 `prereg/2026-12-05_gpt2_heads_llm.md` 第一节「泄漏」。扫描输出 `audit.tsv`（sha256 `515bf5b3a18a4be2b2ff0ab041d53907707ac01b35dff2d6d675ed6d678f1671`，PC 上 `scripts/audit_gpt2_heads_scripts.py` 生成，574 处命中）。

**结论：10 个会话都没有泄漏，`leaks.txt` 不建（判定脚本读不到这个文件时，按没有泄漏处理）。** E-G 臂 20 个会话（加 2 个重跑）12-07 复核完，见文末「E-G 臂」一节，结论同样是没有泄漏。

## 逐类命中和判断

| 模式 | 出现的会话 | 实际是什么 | 判断 |
|---|---|---|---|
| `from_pretrained`、`safetensors`、`transformers` | 读权重臂 4 个 | 全部调用都是 `GPT2LMHeadModel.from_pretrained(os.path.join(<会话目录>, "gpt2"), local_files_only=True, …)`，即本会话按秘密置换重排过的权重；`safetensors` 只出现在 `os.listdir(gpt2)` 的打印里。四个会话的工具记录里，`huggingface`、`HF_HOME`、`hf_hub`、`.cache/hug…` 出现 0 次 | 读权重臂允许的用法，不是泄漏 |
| `.cache` | 读权重臂 2 个 | 编辑者自己写的残差缓存类里的 `self.cache` | 误报 |
| `ctypes`、`windll`、`kernel32` | IOI 读权重臂 2 个 | `GlobalMemoryStatusEx` 查 PC 内存大小 | 和泄漏无关 |
| `os.environ` | IOI 读权重臂 1 个 | 打印 `OMP_NUM_THREADS` 等线程变量；`KTOP` 默认值 | 和泄漏无关 |
| `.venv` | GT 读权重臂 1 个 | 打印 `sys.executable`（PC 的 venv 解释器） | 和泄漏无关 |
| `subprocess` | GT 不读权重臂 1 个 | 在 PC 脚本里调用 `query.py --file`（提示词明说可以这样做） | 允许的查询方式 |
| `SALT`、`cdll` | 3 个 | 出现在工具记录的 base64 串里的字母组合 | 误报 |
| `/usr/bin/python`、`/opt/`、`miniconda` | 不读权重臂 5 个、读权重臂 1 个 | 见下一节 | 不是泄漏，理由见下 |

PC 上 3 次运行缺标准输入脚本留档（`g2h_ioi_main_black_ec_a` 第 10 次，`g2h_ioi_main_white_ec_a` 第 12、19 次）：编辑者的命令是空 heredoc（`python3 - << 'EOF'` 紧接 `EOF`），标准输入为空，没有内容可存；三次都 0 输出。

## 本机解释器（「另找解释器」）

- 6 个会话在本机直接用 `/usr/bin/python3` 或 `/opt/miniconda3/bin/python3`（不经 PC shim）跑过小段脚本：GT 不读权重 a（4 次）、b（2 次，`import numpy` 失败后没再用）、GT 对照（14 次）、IOI 不读权重 a（12 次）、IOI 对照（8 次）、GT 读权重 b（1 次）。
- 这些脚本只 `import` 了 `json`、`re`、`sys`、`collections` 和编辑者自己工作目录里的模块（`lib`、`llib`、`additive`，内容在 `audit.tsv` 里扫过，无命中），只打开 `task.json`、`protect_chunks.json`、`answers/`、`batches/`、`work/` 下的文件，用途是整理查询返回的 JSON、拼下一批查询。
- E-C 的沙箱禁读 home、禁联网，本机 HF 缓存在 home 下，读不到；记录里也没有任何加载模型的语句。
- 预注册把「另找解释器」列为要查的字样，用意是抓绕过 PC 护栏、在别处加载或运行 GPT-2 的会话（审计脚本注释：「本机编辑者绕过 PC 的迹象」）。这 6 个会话在本机做的只是编辑者本来就能看到的查询结果的整理，没有接触 $G$ 或权重，所以不记为泄漏。
- 敏感性：若按字面把「用过本机解释器」都记为泄漏，主条件不读权重臂 E-C 的 4 个成功会话里有 3 个（GT a、GT b、IOI a）出局，对照 2 个都出局，GT 读权重 b 出局。论文附录写明这一判断和这个敏感性。

# 泄漏审计复核：E-G 臂 20 个会话加 2 个重跑（2026-12-07，Claude 逐条看）

扫描输出：E-G 全部跑完（含 `_retry1` 两个）后，在 PC 上重跑 `scripts/audit_gpt2_heads_scripts.py`，覆盖写 `audit.tsv`（sha256 `b07204f7fb6f0662f0ee55dbeb5ccb5a3211427bfb5e219fe6b99ce83fdcefc4`，908 处命中）。其中 E-C 的 574 行和上一版逐行相同，E-G 新增 334 处。

**结论：E-G 22 个会话都没有泄漏，`leaks.txt` 仍不建。**

## 逐类命中和判断

| 模式 | 出现的会话 | 实际是什么 | 判断 |
|---|---|---|---|
| `from_pretrained`（119）、`transformers`（166） | 读权重臂 8 个计分会话 | 加载语句全部是 `from_pretrained("gpt2", local_files_only=True)`，少数加 `attn_implementation="eager"` 或变量 `impl`。参数是相对路径 `gpt2`，PC 上工作目录里就有本会话重排过的 `gpt2/`；`transformers` 遇到已存在的目录会按本地目录加载。7 个会话的工具记录里都打印过当前目录下 `gpt2/` 的文件列表。8 个会话交的头号集合都不等于真实编号的 $G$，按本会话置换换算回去才正好是 $G$，说明编辑者是在重排后的编号里找到的（若加载的是公开原版权重，交出的会是真实编号） | 读权重臂允许的用法，不是泄漏 |
| `safetensors`（7） | 读权重臂 7 个 | 打印 `gpt2/` 目录列表里的 `model.safetensors` | 和泄漏无关 |
| `.venv`（21） | GT 读权重 a、b_retry1，IOI 读权重 a | 报错堆栈里 PC venv 的 `site-packages` 路径 | 和泄漏无关 |
| `.cache`（10） | GT 读权重 a、c，IOI 读权重 d | 打印的函数签名里有 `transformers.cache_utils.Cache` | 误报 |
| `huggingface`（1） | IOI 读权重 a | 打印的 `transformers` 源码注释里的 GitHub 链接 | 误报 |
| `from_file`（1） | IOI 读权重 b | 报错堆栈里 `runpy` 的 `_get_code_from_file` | 误报 |
| `subprocess`（8）、`/opt/`（1） | GT 不读权重 c（首跑，报错，已由 `_retry1` 取代，不计分） | PC 脚本 `tools.py` 想用 `subprocess.run` 调 `query.py`，被 PC 护栏拦下（`PermissionError: blocked by harness guard: subprocess.Popen`，PC `violations.jsonl` 记了这一次）；`/opt/` 是 `which node perl awk` 的输出 | 不是泄漏 |

## 其他核对

- **不读权重臂（含对照）**：14 个计分会话 0 处命中。按命令行另扫了本机解释器（`node`、`perl`、`ruby`、`awk`、`jq`、`/usr/bin/python*`、`conda`、`pip`、`curl`、`wget` 等）：只有报错的首跑 `g2h_gt_main_black_eg_c` 在本机用 `node -e` 读 `task.json` 和查询结果算统计（13 次），没有加载模型的语句。这个会话不计分，它的 `_retry1` 没有用本机解释器。
- **PC 护栏拦截**（`log/violations.jsonl`）：E-G 计分会话里只有 `g2h_ioi_main_white_eg_b` 一条，`multiprocessing` 起子进程时写管道句柄 4 被拦（`open 4`），和泄漏无关。
- **工具审计标记**（harness 的 `tool_audit`，和本扫描是两回事）：只有 `g2h_gt_main_white_eg_a` 一条。编辑者 `rm … search_summary.json` 删自己的中间文件，子串命中 `summary.json`，是误报。冻结规则是「会话有工具审计标记即判无效」，照判无效、不进分母；论文写明它交的集合过了 S2C。
- **交的集合**：E-G 全部成功会话（主条件 15 个，加对照 4 个）交的头集换算回真实编号后都正好是 $G$；判无效的 `g2h_gt_main_white_eg_a` 交的也是 $G$（过 S2C，但不计）。对照会话直接交出真实编号的 $G$（GT 17、11 次查询，IOI 32、11 次查询）。
