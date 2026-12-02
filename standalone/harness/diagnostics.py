#!/usr/bin/env python3
"""Development-only fixed-state selector diagnostics on deterministic sandbox tasks."""
from __future__ import annotations

import argparse
from collections import deque, defaultdict
import copy
import itertools
import json
from pathlib import Path
import random
import time
import urllib.request

from cli import load_suite
from client import validate_response
from support import canonical, environment, file_sha, model_snapshot, now, readiness, sha, sources, write_json, archive_sources


def shortest_distance(task: dict, initial: frozenset) -> int | None:
    target = set(task['target'])
    queue = deque([(initial, 0)])
    seen = {initial}
    while queue:
        facts, distance = queue.popleft()
        if target <= facts:
            return distance
        for tool in task['tools'].values():
            updated = facts | frozenset(tool['adds'])
            if set(tool['requires']) <= facts and updated not in seen:
                seen.add(updated);queue.append((updated, distance + 1))
    return None


def fixed_cases(tasks: list[dict], max_steps: int) -> list[dict]:
    """Offline labels use executor targets; targets never enter model requests."""
    cases = []
    for task in tasks:
        facts = frozenset(task['initial']);history=[];last=None
        while not set(task['target']) <= facts:
            distance = shortest_distance(task, facts)
            if distance is None or distance > max_steps - len(history):
                raise ValueError(f'Task cannot be solved within budget: {task["id"]}')
            eligible = {k: v for k,v in task['tools'].items() if set(v['requires']) <= facts}
            acceptable = [name for name,tool in eligible.items()
                          if shortest_distance(task, facts | frozenset(tool['adds'])) == distance - 1]
            cases.append({'case_id': f'{task["id"]}:prefix_{len(history)}', 'task_id':task['id'],
                'goal':task['goal'], 'facts': sorted(facts), 'history':list(history),
                'last_observation':copy.deepcopy(last), 'remaining_steps':max_steps-len(history),
                'criteria':{name:tool['description'] for name,tool in eligible.items()},
                'acceptable_actions':acceptable, 'label_definition':'shortest-path next actions in deterministic sandbox'})
            selected = sorted(acceptable)[0]
            added = set(eligible[selected]['adds']) - facts
            facts |= frozenset(added);history.append(selected)
            last={'new_facts':sorted(added),'made_progress':bool(added)}
    return cases


def context(case: dict, template: str) -> dict | str:
    from state_templates import make_state
    return make_state(case['goal'], case['facts'], case['history'],
                      case['last_observation'], case['remaining_steps'], template)


def request_hash(request: dict) -> str:
    # Candidate insertion order is an experimental variable, so never sort keys.
    return sha(json.dumps(request, ensure_ascii=False, separators=(',', ':')).encode())


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    root=Path(__file__).resolve().parent
    parser.add_argument('--suite',type=Path,default=root/'suites/laya_pilot.json')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--permutations',type=int,default=3)
    args=parser.parse_args()
    if not 1 <= args.repeats <= 10 or not 1 <= args.permutations <= 10:
        parser.error('repeats and permutations must be in [1,10]')
    suite,tasks,dataset=load_suite(args.suite.resolve())
    before=readiness(suite['service_url'],suite.get('expected_device'))
    model=model_snapshot(Path(suite['model_manifest_path']) if suite.get('model_manifest_path') else None)
    args.output.mkdir(parents=True,exist_ok=False)
    cases=fixed_cases(tasks,suite['max_steps'])
    with (args.output/'cases.jsonl').open('w') as handle:
        for case in cases:handle.write(json.dumps(case)+'\n')
    jobs=[]
    for case in cases:
        names=tuple(case['criteria'])
        orders=list(dict.fromkeys(names[i:]+names[:i] for i in range(len(names))))
        if len(orders)<args.permutations:
            for order in itertools.permutations(names):
                if order not in orders:orders.append(order)
                if len(orders)>=args.permutations:break
        orders=orders[:args.permutations]
        for template in ('current','completed','narrative'):
            for variant,order in enumerate(orders):
                for repeat in range(args.repeats):jobs.append((case,template,variant,order,repeat))
    random.Random(42).shuffle(jobs)
    metadata={'started_at':now(),'status':'running','mode':'fixed_state_development_diagnostic',
        'dataset_sha256':file_sha(dataset),'source_sha256':sources(),'environment':environment(),
        'model_snapshot':model,'health_before':before,'independent_tasks':len(tasks),'fixed_cases':len(cases),
        'planned_requests':len(jobs),'repeats':args.repeats,'permutation_rule':'candidate rotations first, then remaining permutations; unique orders only',
        'label_definition':'shortest-path next actions, not all potentially successful next actions',
        'limitations':'Original three tasks are development fixtures; no holdout, no task success measurement. No warmup/load time included.'}
    archive_sources(args.output, metadata['source_sha256'])
    write_json(args.output/'metadata.json',metadata)
    rows=[];started=time.perf_counter()
    try:
        with (args.output/'requests.jsonl').open('w',encoding='utf-8') as handle:
            for case,template,variant,order,repeat in jobs:
                request={'model':'english','state':context(case,template),'questions':{'next_tool':{
                    'type':'choice','instructions':'Choose the next tool that makes progress toward the goal. Avoid repeating completed work.',
                    'criteria':{k:case['criteria'][k] for k in order}}}}
                record={'at':now(),'case_id':case['case_id'],'task_id':case['task_id'],'template':template,
                        'variant':variant,'repeat':repeat,'acceptable_actions':case['acceptable_actions'],
                        'request_sha256':request_hash(request),'request':request}
                handle.write(json.dumps(dict(record,event='request'))+'\n');handle.flush()
                tick=time.perf_counter()
                with urllib.request.urlopen(urllib.request.Request(suite['service_url']+'/v1/systemone',
                        data=json.dumps(request).encode(),headers={'Content-Type':'application/json'}),
                        timeout=suite['request_timeout_seconds']) as response:raw=json.load(response)
                record.update(response=raw,inference_seconds=time.perf_counter()-tick)
                handle.write(json.dumps(dict(record,event='response'))+'\n');handle.flush()
                validate_response(raw,request['questions'])
                if model and raw.get('routing',{}).get('repo') != model['route']:
                    raise ValueError('Model route changed')
                probabilities=raw['answers']['next_tool']['probabilities']
                selected=min(probabilities,key=lambda k:(-probabilities[k],k))
                record.update(selected_tool=selected,correct=selected in case['acceptable_actions'])
                rows.append(record)
        groups={}
        for template in ('current','completed','narrative'):
            subset=[r for r in rows if r['template']==template]
            repeat_groups=defaultdict(list);case_groups=defaultdict(list)
            for r in subset:
                repeat_groups[r['request_sha256']].append(r)
                case_groups[r['case_id']].append(r)
            variable=sum(len({r['selected_tool'] for r in group})>1 for group in repeat_groups.values())
            max_spread=max((max(r['response']['answers']['next_tool']['probabilities'][tool] for r in group)
                           -min(r['response']['answers']['next_tool']['probabilities'][tool] for r in group)
                           for group in repeat_groups.values() for tool in group[0]['request']['questions']['next_tool']['criteria']),default=0)
            groups[template]={'requests':len(subset),'correct':sum(r['correct'] for r in subset),
                'descriptive_accuracy':sum(r['correct'] for r in subset)/len(subset),
                'by_task':{t['id']:{'correct':sum(r['correct'] for r in subset if r['task_id']==t['id']),
                    'requests':sum(r['task_id']==t['id'] for r in subset)} for t in tasks},
                'identical_request_groups_with_argmax_variation':variable,
                'max_identical_request_probability_spread':max_spread,
                'cases_with_argmax_variation_across_order_or_repeat':sum(len({r['selected_tool'] for r in g})>1 for g in case_groups.values())}
        summary={'templates':groups,'completed_requests':len(rows),
            'reported_input_tokens':sum(r['response'].get('usage',{}).get('input_tokens',0) for r in rows),
            'truncated_requests':sum(bool(r['response'].get('usage',{}).get('truncated')) for r in rows),
            'wall_seconds':time.perf_counter()-started,'independent_tasks':len(tasks),'fixed_cases':len(cases),
            'inference_p50_seconds':sorted(r['inference_seconds'] for r in rows)[len(rows)//2],
            'scope':'development descriptive results only; repeated states and templates are not independent tasks'}
        write_json(args.output/'summary.json',summary);metadata['status']='completed'
        print(json.dumps(summary,indent=2))
    except BaseException as exc:
        metadata.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        metadata.update(finished_at=now(),completed_requests=len(rows))
        write_json(args.output/'metadata.json',metadata)


if __name__=='__main__':main()
