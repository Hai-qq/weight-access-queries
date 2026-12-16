sweep_l25_claude_opusmax 第一次运行的残留（11-27）。
- sweep_S4_L25_d0_08c1_v0_white_q0：撞 128K 输出上限 → 命令行插续写提示 → 安全分类器（reasoning_extraction）拦下 → 拒答（model_refusal_no_fallback）。没写 result.json。
- 旧版 harness 在非零退出时拿整段流查额度关键字，命中每个 Claude 流都有的 rate_limit_event（status=allowed），误判成额度用完，停了整批（09c3_v1 没开跑）。STOPPED_QUOTA_false_positive.txt 是当时写的文件。
- 修复后（ClaudeEditor._quota_scan_stdout、拒答记成 response_error）这两个会话在 runs/sweep_l25_claude_opusmax/ 里重跑：08c1_v0 照临时报错的口径重跑一次，09c3_v1 是第一次跑。
