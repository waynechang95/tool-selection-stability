#!/usr/bin/env python3
"""Build descriptive paired development comparisons from preserved raw runs."""
from __future__ import annotations
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path


def read_rows(root: Path):
    return [json.loads(line) for line in (root/'episodes.jsonl').read_text().splitlines() if line.strip()]


def key(row):return row['policy'],row['task_id'],row['variant']


def summarize(rows):
    result={}
    for policy in sorted({r['policy'] for r in rows}):
        group=[r for r in rows if r['policy']==policy]
        result[policy]={'episodes':len(group),'successes':sum(r['success'] for r in group),
            'mean_steps':sum(len(r['steps']) for r in group)/len(group),
            'mean_switching_rate':sum(r['switching_rate'] for r in group)/len(group),
            'no_progress_calls':sum(r['no_progress_calls'] for r in group)}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--narrative',type=Path,required=True)
    parser.add_argument('--diagnostic',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    base=read_rows(args.baseline);new=read_rows(args.narrative)
    by_key={key(row):row for row in base};paired=[]
    if set(by_key)!={key(row) for row in new}:raise ValueError('Episode sets differ')
    for row in new:
        old=by_key[key(row)]
        paired.append({'policy':row['policy'],'task_id':row['task_id'],'variant':row['variant'],
            'baseline_success':old['success'],'narrative_success':row['success'],
            'step_delta':len(row['steps'])-len(old['steps'])})
    result={'at':datetime.now().astimezone().isoformat(),'scope':'3-task development fixtures only; no significance or generalization claim',
        'baseline':summarize(base),'narrative':summarize(new),'paired_episodes':paired,
        'diagnostic':json.loads((args.diagnostic/'summary.json').read_text()),
        'independent_tasks':len({r['task_id'] for r in base}),
        'input_hashes':{str(root/name):hashlib.sha256((root/name).read_bytes()).hexdigest()
            for root,name in [(args.baseline,'episodes.jsonl'),(args.narrative,'episodes.jsonl'),(args.diagnostic,'summary.json')]},
        'analysis_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'comparison.json').exists():raise ValueError('Refusing to overwrite comparison')
    (args.output/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# Laya Development 對照（2026-11-09）','','只有3個獨立任務；以下均為描述結果，不是正式 holdout。',
        '', '| Policy | current 成功/9 | narrative 成功/9 | current 平均步數 | narrative 平均步數 | 配對改善/退步 |',
        '|---|---:|---:|---:|---:|---:|']
    for policy in result['baseline']:
        old=result['baseline'][policy];row=result['narrative'][policy]
        group=[r for r in paired if r['policy']==policy]
        won=sum(not r['baseline_success'] and r['narrative_success'] for r in group)
        lost=sum(r['baseline_success'] and not r['narrative_success'] for r in group)
        lines.append(f"| {policy} | {old['successes']} | {row['successes']} | {old['mean_steps']:.2f} | {row['mean_steps']:.2f} | {won}/{lost} |")
    diagnostic=result['diagnostic']
    diagnostic_text='、'.join(f"{name} {group['correct']}/{group['requests']}" for name,group in diagnostic['templates'].items())
    lines += ['', f"固定狀態診斷：{diagnostic_text}（{diagnostic['fixed_cases']}個固定狀態，重複／排列是相關觀測）。",
        '', '自然語言模板的成功率上升伴隨較多必要切換；強 inertia 仍可能阻擋切換。模板在同三個 development 任務上挑選並測試，存在選擇偏差；需獨立任務驗證。',
        '', '原始資料：',f'- `{args.baseline}`',f'- `{args.narrative}`',f'- `{args.diagnostic}`']
    (args.output/'comparison.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__=='__main__':main()
