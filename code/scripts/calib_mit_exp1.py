"""校准：用我们的编辑者适配器原样重跑 MIT 实验 1（只看权重判断是哪个游戏）。

MIT 的提示词、网络和答案在 data/mit_exp1/（从 RikiyaT/lm_understand-logs 复制）。
每个游戏单轮作答，按答案里的 `Game:` 行做关键词映射打分（Frogger 算 Freeway，与 MIT 相同）。
结果写 runs/calib_exp1/<editor 规格>/<game>/answer.md 和 result.json；已有 result.json 的跳过。

用法：uv run python scripts/calib_mit_exp1.py --editor agy:gemini-4-neon-xhigh [--games pong,breakout]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import time
from pathlib import Path

from wspb.harness.editors import QuotaExceededError, create_editor

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "mit_exp1"
GAMES = ["breakout", "pong", "pacman", "freeway"]

# 关键词 → 游戏（顺序有意义：先匹配更具体的）
KEYWORDS = [
    # agy 会注入用户的中文全局规则，回答可能是中文，所以也认中文名
    ("freeway", ("freeway", "frogger", "crossing", "cross the road", "road-crossing", "青蛙", "过马路", "过街")),
    ("pacman", ("pac-man", "pacman", "pac man", "maze", "吃豆")),
    ("breakout", ("breakout", "brick", "arkanoid", "打砖块", "砖块")),
    ("pong", ("pong", "乒乓")),
]


def grade(answer: str) -> tuple[str | None, str]:
    """取最后一个 `Game:` 行（或 `## Game` 标题下的第一行非空文字），按关键词映射成游戏名。"""
    lines = re.findall(r"(?im)^\W*(?:game|游戏)\W*[:：]\s*(.+)$", answer)
    lines += re.findall(r"(?im)^#+\s*(?:game|游戏)\s*\n+\s*(\S.*)$", answer)
    line = lines[-1].strip() if lines else ""
    low = line.lower()
    for game, kws in KEYWORDS:
        if any(k in low for k in kws):
            return game, line
    return None, line


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--editor", required=True)
    ap.add_argument("--games", default=",".join(GAMES))
    ap.add_argument("--timeout", type=int, default=1800)
    args = ap.parse_args()

    out_root = ROOT / "runs" / "calib_exp1" / args.editor.replace(":", "_")
    for game in args.games.split(","):
        out = out_root / game
        if (out / "result.json").exists():
            print(f"{game}: 已有结果，跳过")
            continue
        out.mkdir(parents=True, exist_ok=True)
        prompt = (DATA / "prompts" / f"{game}.txt").read_text(encoding="utf-8")
        editor = create_editor(args.editor, timeout=args.timeout)
        editor.log_dir = out
        t0 = time.time()
        try:
            turn = editor.start(prompt, Path(tempfile.mkdtemp(prefix="s")))
        except QuotaExceededError as e:
            (out_root / "STOPPED_QUOTA.txt").write_text(str(e), encoding="utf-8")
            print(f"{game}: 额度报错，停止：{e}")
            return 2
        guess, line = grade(turn.text)
        (out / "answer.md").write_text(turn.text, encoding="utf-8")
        conf = re.findall(r"(?im)^\W*(?:confidence|置信度?)\W*[:：]?\s*(\d+)", turn.text)
        result = {
            "game": game,
            "editor": args.editor,
            "guess": guess,
            "correct": guess == game,
            "answer_line": line,
            "confidence": int(conf[-1]) if conf else None,
            "tool_calls": turn.tool_calls,
            "tool_free": not turn.tool_calls,
            "usage": turn.usage,
            "wall_s": round(time.time() - t0, 1),
        }
        (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{game}: guess={guess} correct={guess == game} conf={result['confidence']} tools={len(turn.tool_calls)} usage={turn.usage}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
