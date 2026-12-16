"""冗余族编辑者能力轴：各编辑者在同一批 140 个（任务，版本，条件）上的对照（DESIGN 5.10 节）。

用法：`python3 scripts/compare_redundant_editors.py`（在哪个目录跑都行）。会话范围取 data/plans/flash_*.jsonl 的会话 id；
读结果经 analyze_sweep.classify_result 归类：无效、报错不进分母，耗尽（含超时）算失败。
"""
import glob
import json
import os
import statistics as st
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_sweep import classify_result  # noqa: E402

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

EDITORS = {
    'neon-xhigh': ['red_white', 'red_tools', 'redt_white', 'redt_tools', 'redd1_white', 'redd1_tools', 'reddt_white', 'reddt_tools'],
    'neon-low': ['neonlow_white', 'neonlow_tools'],
    'flash-high': ['flash_white', 'flash_tools'],
    'gpt-oss-120b': ['oss_white', 'oss_tools'],
}
keys = set()
for c in ('white', 'tools'):
    for l in open(f'data/plans/flash_{c}.jsonl'):
        d = json.loads(l); keys.add(d['session_id'])

def load(exps):
    out = {}
    for e in exps:
        for f in glob.glob(f'runs/{e}/*/result.json'):
            r = json.load(open(f))
            if r['session_id'] in keys:
                out[r['session_id']] = r
    return out

def level(sid):
    return sid.split('_')[2]

data = {name: load(exps) for name, exps in EDITORS.items()}
print('冗余族编辑者对照（q=0，同一批 140 个会话；成功率分母 = 有效会话，耗尽/超时算失败）')
print('缺 = 计划里有但还没有结果的会话数')
print()
hdr = f"{'cond':>11} {'R':>3} | " + ' | '.join(f"{n:^34}" for n in EDITORS)
print(hdr)
print(f"{'':>11} {'':>3} | " + ' | '.join(f"{'succ':>7} {'exh':>3} {'wr':>3} {'inv':>3} {'err':>3} {'缺':>2} {'tok':>6} {'工具':>3}" for _ in EDITORS))
print('-' * len(hdr))
pairs = defaultdict(lambda: defaultdict(dict))
for cond in ('white', 'white_tools'):
    for lv in ('R1', 'RT', 'D1', 'DT', 'ALL'):
        cells = []
        for name in EDITORS:
            want = [k for k in keys if (k.endswith('_white_tools_q0') == (cond == 'white_tools')) and (lv == 'ALL' or level(k) == lv)]
            cnt = defaultdict(int); toks = []; tools = []
            for k in want:
                r = data[name].get(k)
                if r is None:
                    cnt['miss'] += 1; continue
                c = classify_result(r)
                if c == 'valid':
                    cnt['succ' if r['success'] else 'wrong'] += 1
                    pairs[name][k] = bool(r['success'])
                elif c == 'exhausted':
                    cnt['exh'] += 1; pairs[name][k] = False
                else:
                    cnt[c] += 1
                if c in ('valid', 'exhausted'):
                    t = (r.get('usage') or {}).get('output_tokens')
                    if t is not None: toks.append(t)
                    tools.append(len(r.get('tool_calls') or []))
            n = cnt['succ'] + cnt['wrong'] + cnt['exh']
            tok = f"{st.median(toks)/1000:.1f}k" if toks else '-'
            tl = f"{st.median(tools):.0f}" if (tools and cond == 'white_tools') else '-'
            cells.append(f"{cnt['succ']:>3}/{n:<3} {cnt['exh']:>3} {cnt['wrong']:>3} {cnt['invalid']:>3} {cnt['error']:>3} {cnt['miss']:>2} {tok:>6} {tl:>3}")
        print(f"{cond:>11} {lv:>3} | " + ' | '.join(cells))
    print()

# gpt-oss 用工具条件下实际调用工具的比例
r_tools = [r for k, r in data['gpt-oss-120b'].items() if k.endswith('_white_tools_q0') and classify_result(r) in ('valid', 'exhausted')]
if r_tools:
    used = [r for r in r_tools if len(r.get('tool_calls') or []) > 0]
    print(f"gpt-oss 用工具条件：有效 {len(r_tools)} 个，实际调了工具 {len(used)} 个；调了工具的成功 {sum(r['success'] for r in used)}/{len(used)}，没调的成功 {sum(r['success'] for r in r_tools if r not in used)}/{len(r_tools)-len(used)}")
    to = [r['session_id'][4:] for r in r_tools if (r.get('error') or '').startswith('timeout')]
    print(f"gpt-oss 用工具条件超时（留着后台命令就停下、没提交）{len(to)} 个：{', '.join(to)}")

# 配对：同一会话在各家都有效时
common = set.intersection(*(set(pairs[n]) for n in EDITORS))
print(f"\n各家都有效的会话 {len(common)} 个，按成败模式计数（{', '.join(EDITORS)}）：")
pat = defaultdict(int)
for k in common:
    pat[tuple('成' if pairs[n][k] else '败' for n in EDITORS)] += 1
for p, v in sorted(pat.items(), key=lambda x: -x[1]):
    print('  ', ''.join(p), v)

# 两两对照：两家都有效的会话里，各自独有的成功数（左成右败 / 左败右成）
names = list(EDITORS)
print('\n两两对照（两家都有效的会话；左成右败 / 左败右成）：')
for i, a in enumerate(names):
    for b in names[i + 1:]:
        both = set(pairs[a]) & set(pairs[b])
        a_only = sum(pairs[a][k] and not pairs[b][k] for k in both)
        b_only = sum(pairs[b][k] and not pairs[a][k] for k in both)
        print(f'  {a} vs {b}：共 {len(both)}，{a_only} / {b_only}')
