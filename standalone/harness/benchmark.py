#!/usr/bin/env python3
"""Local Laya first-hop ranking on real ToolBench and BFCL inputs (not execution)."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time
from typing import TypedDict
import urllib.request

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
sys.path.insert(0, str(REPO / 'standalone/laya'))
os.environ['LANGSMITH_TRACING'] = 'false'
from langgraph.graph import END, START, StateGraph
from client import validate_response
from benchmark_data import BM25Index, load_inputs, load_labels, metrics
from support import (archive_sources, canonical, environment, file_sha, model_snapshot,
                     now, readiness, run_lock, sha, sources, write_json)


class RankingState(TypedDict, total=False):
    task: dict
    mode: str
    baseline: list[str]
    candidates: dict
    result: dict


def make_request(query: str, candidates: dict, description_chars: int) -> tuple[dict, dict]:
    """Opaque labels avoid punctuation-dependent API labels; order is alphabetical.

    No gold labels, schema answers, target facts, or future turns enter the request.
    Tool descriptions are explicitly capped, with original sizes recorded separately.
    """
    mapping = {f't{i:03d}': name for i, name in enumerate(sorted(candidates))}
    criteria = {label: name + ': ' + candidates[name]['description'][:description_chars]
                for label, name in mapping.items()}
    request = {'model': 'english',
               'state': f'User request: {query}\nNo tools have been executed yet. Select a tool relevant to fulfilling this request.',
               'questions': {'tool': {'type': 'choice',
                                      'instructions': 'Choose the most relevant tool for this request.',
                                      'criteria': criteria}}}
    return request, mapping


def append(path: Path, row: dict) -> None:
    with path.open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        handle.flush()


def build_graph(pools: dict, indexes: dict, args, model: dict):
    def retrieve(state: RankingState) -> dict:
        task = state['task']
        if state['mode'] == 'given':
            candidates = task['given']
            ranking = indexes[task['pool']].rank(task['query'], list(candidates))
        else:
            ranking = indexes[task['pool']].rank(task['query'])[:args.candidate_k]
            candidates = {name: pools[task['pool']][name] for name in ranking}
        if not candidates:
            raise ValueError('No candidates')
        return {'baseline': ranking, 'candidates': candidates}

    def select(state: RankingState) -> dict:
        task = state['task']
        request, mapping = make_request(task['query'], state['candidates'], args.description_chars)
        key = task['id'] + '/' + state['mode']
        append(args.output / 'events.jsonl', {'at': now(), 'event': 'request', 'key': key,
               'request': request, 'label_mapping': mapping})
        start = time.perf_counter()
        with urllib.request.urlopen(urllib.request.Request(args.service_url.rstrip('/') + '/v1/systemone',
                data=json.dumps(request).encode(), headers={'Content-Type': 'application/json'}),
                timeout=args.timeout) as response:
            raw = json.load(response)
        elapsed = time.perf_counter() - start
        append(args.output / 'events.jsonl', {'at': now(), 'event': 'response', 'key': key,
               'response': raw, 'latency_seconds': elapsed})
        validate_response(raw, request['questions'])
        if raw.get('routing', {}).get('repo') != model['route']:
            raise ValueError('Model route mismatch')
        probabilities = raw['answers']['tool']['probabilities']
        ranking = [mapping[label] for label in sorted(probabilities, key=lambda label: (-probabilities[label], mapping[label]))]
        return {'result': {'ranking': ranking, 'baseline': state['baseline'],
                          'scores': {mapping[label]: score for label, score in probabilities.items()},
                          'usage': raw.get('usage', {}), 'latency_seconds': elapsed,
                          'candidate_count': len(mapping),
                          'descriptions_clipped': sum(len(t['description']) > args.description_chars for t in state['candidates'].values())}}

    graph = StateGraph(RankingState)
    graph.add_node('retrieve', retrieve)
    graph.add_node('laya_select', select)
    graph.add_edge(START, 'retrieve')
    graph.add_edge('retrieve', 'laya_select')
    graph.add_edge('laya_select', END)
    return graph.compile()


def evaluate(rows: list[dict], labels: dict, planned: list[dict], output: Path) -> dict:
    """Score saved predictions; failures count as zero in planned-task denominators."""
    grouped = defaultdict(list)
    scored = []
    for job in planned:
        row = next((r for r in rows if r['key'] == job['key']), None)
        gold = labels.get(job['task_id'])
        if not gold:
            raise ValueError(f'Missing/empty gold label: {job["task_id"]}')
        for method in ('bm25', 'laya'):
            # BM25 remains measurable even if Laya failed, using a saved precomputed ranking.
            ranking = job['baseline'] if method == 'bm25' else (row or {}).get('ranking', [])
            values = metrics(ranking, gold)
            item = {'key': job['key'], 'group': job['group'], 'method': method,
                    'mode': job['mode'], 'gold_count': len(gold), **values}
            scored.append(item)
            grouped[(job['group'], job['mode'], method)].append(item)
    with (output / 'metrics.jsonl').open('w') as handle:
        for row in scored:
            handle.write(json.dumps(row) + '\n')
    summaries = []
    metric_names = metrics([], {'example'}).keys()
    for (group, mode, method), group_rows in sorted(grouped.items()):
        summaries.append({'group': group, 'mode': mode, 'method': method, 'tasks': len(group_rows),
                          **{name: statistics.mean(r[name] for r in group_rows) for name in metric_names}})
    events = [json.loads(line) for line in (output / 'events.jsonl').read_text().splitlines()] if (output / 'events.jsonl').exists() else []
    requests = [e for e in events if e['event'] == 'request']
    responses = [e for e in events if e['event'] == 'response']
    usages = [e['response'].get('usage', {}) if isinstance(e['response'], dict) else {} for e in responses]
    good = [r for r in rows if r.get('status') == 'completed']
    result = {'scope': 'Tool-name relevance only; not BFCL official accuracy, ToolBench pass rate, or task success.',
              'summary': summaries, 'planned_jobs': len(planned), 'completed_jobs': len(good),
              'failed_jobs': sum(r.get('status') == 'failed' for r in rows),
              'unfinished_jobs': len(planned) - len(rows), 'requests': len(requests), 'responses': len(responses),
              'unanswered_requests': len(requests) - len(responses),
              'reported_input_tokens': sum(u.get('input_tokens', 0) for u in usages),
              'responses_missing_input_usage': sum('input_tokens' not in u for u in usages),
              'truncated_responses': sum(bool(u.get('truncated')) for u in usages),
              'response_latency_p50_seconds': statistics.median(e['latency_seconds'] for e in responses) if responses else None,
              'paid_api_calls': 0, 'energy_and_total_monetary_cost': None}
    write_json(output / 'summary.json', result)
    lines = ['# LAYA benchmark 工具選擇實驗', '',
             '本表是工具名稱相關性，不是 BFCL 官方正確率或 ToolBench 任務成功率。沒有產生參數或執行工具。', '',
             '| Dataset | Candidates | Method | n | Hit@1 | Recall@3 | Recall@5 | Recall@15 |',
             '|---|---|---|---:|---:|---:|---:|---:|']
    for row in summaries:
        lines.append(f'| {row["group"]} | {row["mode"]} | {row["method"]} | {row["tasks"]} | ' +
                     ' | '.join(f'{100 * row[k]:.1f}%' for k in ('hit_at_1', 'recall_at_3', 'recall_at_5', 'recall_at_15')) + ' |')
    lines += ['', f'模型請求 {len(requests)}；已完成 {len(good)}/{len(planned)}；輸入 tokens {result["reported_input_tokens"]}；模型截斷 {result["truncated_responses"]}。', '',
              'given 使用每題公開候選；retrieved 使用公開工具描述聯集的 BM25 top-k。相同候選只重排，不能補回未召回工具。',
              '工具池以 ID 首次出現的描述為準，衝突數見 manifest。描述有明確長度上限；API 截斷與文字裁切另行記錄。',
              '標籤只在所有推論結束後讀取。多工具 Hit@1 只表示選中任一相關工具，不表示先後順序正確或工具全部選齊。',
              '本輪為 development；不使用歷史答案圖，不測 inertia，不主張 holdout 泛化。']
    (output / 'report.md').write_text('\n'.join(lines) + '\n')
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--toolbench', type=Path, default=REPO.parent / 'ToolBench/data/test_instruction')
    parser.add_argument('--bfcl', type=Path, default=REPO.parent / 'Agent/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data')
    parser.add_argument('--dataset', choices=['all', 'toolbench', 'bfcl'], default='all')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit-per-group', type=int, default=20, help='0 uses all tasks')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--candidate-k', type=int, default=15)
    parser.add_argument('--description-chars', type=int, default=240)
    parser.add_argument('--timeout', type=int, default=30)
    parser.add_argument('--service-url', default='http://127.0.0.1:8000')
    parser.add_argument('--device', choices=['mps', 'cpu', 'cuda'], default='mps')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.limit_per_group < 0 or not 1 <= args.candidate_k <= 30 or not 32 <= args.description_chars <= 2000 or not 1 <= args.timeout <= 300:
        parser.error('Invalid limits')
    tasks, pools, files, conflicts = load_inputs(args.toolbench, args.bfcl, args.dataset)
    chosen = []
    for group in sorted({t['group'] for t in tasks}):
        subset = sorted((t for t in tasks if t['group'] == group), key=lambda t: sha(f'{args.seed}:{t["id"]}'.encode()))
        chosen.extend(subset[:args.limit_per_group] if args.limit_per_group else subset)
    indexes = {name: BM25Index(pool) for name, pool in pools.items()}
    jobs = []
    for task in chosen:
        for mode in ('given', 'retrieved'):
            ranking = indexes[task['pool']].rank(task['query'], list(task['given']) if mode == 'given' else None)
            if mode == 'retrieved':
                ranking = ranking[:args.candidate_k]
            jobs.append({'key': task['id'] + '/' + mode, 'task_id': task['id'],
                         'group': task['group'], 'mode': mode, 'baseline': ranking})
    random.Random(args.seed).shuffle(jobs)
    health = readiness(args.service_url, args.device)
    model = model_snapshot(REPO / 'standalone/laya/models/c517d8f70fb63a87.json')
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k not in {'resume', 'output'}}
    identity = {'config': config, 'inputs': {str(p.resolve()): file_sha(p) for p in files},
                'source_sha256': sources(), 'model': model, 'environment': environment(), 'jobs': jobs}
    digest = sha(canonical(identity).encode())
    args.output.mkdir(parents=True, exist_ok=args.resume)
    with run_lock(args.output):
        if args.resume:
            manifest = json.loads((args.output / 'manifest.json').read_text())
            if manifest['identity_sha256'] != digest:
                raise ValueError('Resume refused: inputs/config/source/model/environment changed')
        else:
            manifest = {'started_at': now(), 'identity_sha256': digest, **identity, 'health_before': health,
                        'status': 'running', 'pool_sizes': {k: len(v) for k, v in pools.items()},
                        'public_description_conflicts': conflicts, 'task_ids': [t['id'] for t in chosen],
                        'scope': 'development first-hop selection and retrieval; no execution or inertia',
                        'candidate_order': 'alphabetical names mapped to opaque labels',
                        'bm25': {'k1': 1.5, 'b': 0.75, 'idf': 'log(1+(N-df+0.5)/(df+0.5))', 'text': 'name + full description'}}
            archive_sources(args.output, identity['source_sha256'])
            write_json(args.output / 'manifest.json', manifest)
        path = args.output / 'predictions.jsonl'
        rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        completed = {row['key'] for row in rows}
        if len(completed) != len(rows):
            raise ValueError('Duplicate prediction IDs')
        graph = build_graph(pools, indexes, args, model)
        lookup = {t['id']: t for t in chosen}
        start = time.perf_counter()
        try:
            for i, job in enumerate(jobs):
                if job['key'] in completed:
                    continue
                row = {'key': job['key'], 'task_id': job['task_id'], 'mode': job['mode'], 'at': now()}
                try:
                    state = graph.invoke({'task': lookup[job['task_id']], 'mode': job['mode']})
                    row.update(status='completed', **state['result'])
                    if row['baseline'] != job['baseline']:
                        raise ValueError('Candidate construction drift')
                except Exception as exc:
                    row = {**row, 'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'}
                    row.pop('ranking', None)
                    append(args.output / 'events.jsonl', {'event': 'failure', **row})
                append(path, row)
                rows.append(row)
                if (i + 1) % 20 == 0:
                    print(f'{i + 1}/{len(jobs)} jobs recorded', flush=True)
            labels, label_files = load_labels(args.toolbench, args.bfcl, args.dataset)
            manifest['label_sha256'] = {str(p.resolve()): file_sha(p) for p in label_files}
            result = evaluate(rows, labels, jobs, args.output)
            manifest['status'] = 'completed' if not result['failed_jobs'] else 'completed_with_failures'
            print(json.dumps({k: v for k, v in result.items() if k != 'summary'}, indent=2))
        except BaseException:
            manifest['status'] = 'interrupted_or_failed'
            raise
        finally:
            manifest.update(finished_at=now(), latest_invocation_seconds=time.perf_counter() - start)
            write_json(args.output / 'manifest.json', manifest)
        if result['failed_jobs']:
            raise SystemExit(1)


if __name__ == '__main__':
    main()
