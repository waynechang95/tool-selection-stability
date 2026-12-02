#!/usr/bin/env python3
"""No-retrieval Laya tournament over the complete public ToolBench tool pool."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import time
import urllib.error
import urllib.request

from benchmark import (REPO, append, make_request, validate_response)
from benchmark_data import load_inputs, load_labels
from support import archive_sources, environment, file_sha, model_snapshot, now, readiness, sources, write_json


def partition(names: list[str], size: int = 16) -> list[list[str]]:
    """Balanced contiguous groups, matching the installed Laya tournament recipe."""
    if size < 2 or not names or len(set(names)) != len(names):
        raise ValueError('Require unique nonempty names and group size >= 2')
    parts = (len(names) + size - 1) // size
    return [names[i * len(names) // parts:(i + 1) * len(names) // parts] for i in range(parts)]


def tournament(task: dict, pool: dict, predict, batch_groups: int = 16) -> dict:
    """Each group advances its local argmax; never compare scores across groups."""
    names = sorted(pool)
    rounds = []
    while True:
        groups = partition(names)
        winners = []
        final = None
        for offset in range(0, len(groups), batch_groups):
            requests, mappings = {}, {}
            for i, group in enumerate(groups[offset:offset + batch_groups], offset):
                request, mapping = make_request(task['query'], {n: pool[n] for n in group}, 240)
                requests[str(i)] = request['questions']['tool']
                mappings[str(i)] = mapping
            body = {'model': 'english', 'state': request['state'], 'questions': requests}
            response = predict(body, len(rounds), offset)
            validate_response(response, requests)
            for key in requests:
                probabilities = response['answers'][key]['probabilities']
                ordered = sorted(probabilities, key=lambda label: (-probabilities[label], mappings[key][label]))
                # Same argmax/tie contract as the earlier benchmark; group scores are conditional.
                winners.append(mappings[key][ordered[0]])
                if len(groups) == 1:
                    final = [mappings[key][label] for label in ordered]
        rounds.append({'input_count': len(names), 'group_count': len(groups), 'winners': winners})
        if final is not None:
            return {'selected': final[0], 'finalists_ranking': final, 'rounds': rounds}
        names = winners


def summarize(output: Path, tasks: list, labels: dict) -> dict:
    rows = [json.loads(s) for s in (output/'predictions.jsonl').read_text().splitlines()]
    groups = {}
    for group in sorted({t['group'] for t in tasks}):
        subset = [r for r in rows if r['group'] == group]
        denominator = sum(t['group'] == group for t in tasks)
        good = [r for r in subset if r['status'] == 'completed']
        correct = sum(r['selected'] in labels[r['id']] for r in good)
        groups[group] = {'planned': denominator, 'completed': len(good), 'correct': correct,
                         'hit_at_1': correct / denominator,
                         'finalist_gold_recall': sum(len(set(r['finalists_ranking']) & labels[r['id']]) / len(labels[r['id']]) for r in good) / denominator,
                         'all_gold_survive_to_final': sum(labels[r['id']] <= set(r['finalists_ranking']) for r in good) / denominator}
    # Events may be large; stream them rather than loading the full experiment into memory.
    calls = responses = tokens = truncation = unknown = questions = 0
    latency = []
    with (output/'events.jsonl').open() as handle:
        for line in handle:
            e = json.loads(line)
            if e['event'] == 'request':
                calls += 1
                questions += len(e['request']['questions'])
            elif e['event'] == 'response':
                responses += 1
                usage = e['response'].get('usage', {})
                tokens += usage.get('input_tokens', 0)
                unknown += 'input_tokens' not in usage
                truncation += bool(usage.get('truncated'))
                latency.append(e['seconds'])
    result = {'scope': 'Full-pool Laya-only tournament, NOT single-pass choice or task execution success',
              'groups': groups, 'http_requests': calls, 'http_responses': responses,
              'choice_questions': questions, 'input_tokens_reported': tokens,
              'responses_missing_usage': unknown, 'truncated_responses': truncation,
              'http_latency_p50_seconds': statistics.median(latency) if latency else None,
              'paid_api_calls': 0, 'energy_or_monetary_cost': None}
    write_json(output/'summary.json', result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit-per-group', type=int, default=0)
    args = parser.parse_args()
    if args.limit_per_group < 0:
        parser.error('limit must be >= 0')
    data = REPO.parent/'ToolBench/data/test_instruction'
    tasks, pools, files, _ = load_inputs(data, Path('/unused'), 'toolbench')
    pool = pools['toolbench']
    chosen = []
    for group in sorted({t['group'] for t in tasks}):
        subset = sorted((t for t in tasks if t['group'] == group), key=lambda t: t['id'])
        chosen.extend(subset[:args.limit_per_group] if args.limit_per_group else subset)
    url = 'http://127.0.0.1:8000'
    health = readiness(url, 'mps')
    model = model_snapshot(REPO/'standalone/laya/models/c517d8f70fb63a87.json')
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {'started_at': now(), 'status': 'running', 'task_ids': [t['id'] for t in chosen],
                'pool_size': len(pool), 'group_size': 16, 'max_questions_per_http': 16,
                'description_chars': 240, 'order': 'alphabetical, balanced contiguous groups',
                'tie_break': 'score descending then tool name ascending',
                'source_sha256': sources(), 'model': model, 'health_before': health,
                'environment': environment(), 'inputs': {str(p.resolve()): file_sha(p) for p in files},
                'limitations': 'No BM25 or embedding prefilter. All public tools enter round one. Tournament elimination is not a full ranking; finalists only. No arguments/execution/judge. Development, not holdout.'}
    archive_sources(args.output, manifest['source_sha256'])
    write_json(args.output/'manifest.json', manifest)
    started = time.perf_counter()
    completed = 0
    try:
        for task in chosen:
            def predict(body, round_index, offset):
                meta = {'task_id': task['id'], 'round': round_index, 'offset': offset}
                append(args.output/'events.jsonl', {'at': now(), 'event': 'request', **meta, 'request': body})
                tick = time.perf_counter()
                with urllib.request.urlopen(urllib.request.Request(url+'/v1/systemone', data=json.dumps(body).encode(),
                        headers={'Content-Type': 'application/json'}), timeout=120) as reply:
                    raw = json.load(reply)
                append(args.output/'events.jsonl', {'at': now(), 'event': 'response', **meta,
                                                  'response': raw, 'seconds': time.perf_counter()-tick})
                if raw.get('routing', {}).get('repo') != model['route']:
                    raise ValueError('Model routing changed')
                return raw
            tick = time.perf_counter()
            row = {'id': task['id'], 'group': task['group'], 'at': now()}
            try:
                row.update(tournament(task, pool, predict), status='completed')
            except Exception as exc:
                row.update(status='failed', error=f'{type(exc).__name__}: {exc}')
                append(args.output/'events.jsonl', {'event': 'failure', **row})
            row['seconds'] = time.perf_counter()-tick
            append(args.output/'predictions.jsonl', row)
            completed += 1
            if completed % 10 == 0 or completed == len(chosen):
                print(f'{completed}/{len(chosen)} tasks; {time.perf_counter()-started:.1f}s', flush=True)
        # Read relevance labels only after all decisions have been saved.
        labels, _ = load_labels(data, Path('/unused'), 'toolbench')
        summary = summarize(args.output, chosen, labels)
        manifest['status'] = 'completed' if all(g['planned']==g['completed'] for g in summary['groups'].values()) else 'completed_with_failures'
        print(json.dumps(summary, indent=2))
    except BaseException:
        manifest['status'] = 'interrupted_or_failed'
        raise
    finally:
        manifest.update(finished_at=now(), wall_seconds=time.perf_counter()-started, recorded_tasks=completed)
        write_json(args.output/'manifest.json', manifest)
    if manifest['status'] != 'completed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
