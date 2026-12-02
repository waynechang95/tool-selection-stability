#!/usr/bin/env python3
"""Resumable development-only ToolBench A0–A4 experiment; never substitutes models."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import re
import sys
import time
import unicodedata
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from standalone.harness.benchmark_data import load_inputs, load_labels


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def append(path: Path, value: dict) -> None:
    with path.open('a') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def normalize(text: str) -> str:
    return ' '.join(unicodedata.normalize('NFKC', text).split())


def tokenize(text: str) -> list[str]:
    return re.findall(r'[a-z0-9]+', normalize(text).casefold())


class BM25:
    """Positive Robertson IDF with deterministic ID tie breaking."""
    def __init__(self, docs: dict[str, str]):
        self.docs = {key: Counter(tokenize(value)) for key, value in docs.items()}
        self.lengths = {key: sum(value.values()) for key, value in self.docs.items()}
        self.average = sum(self.lengths.values()) / len(docs) or 1
        df = Counter(term for doc in self.docs.values() for term in doc)
        self.idf = {term: math.log1p((len(docs) - n + .5) / (n + .5)) for term, n in df.items()}

    def scores(self, query: str) -> dict[str, float]:
        terms = Counter(tokenize(query))
        return {key: sum(count * self.idf.get(term, 0) * doc[term] * 2.5 /
                         (doc[term] + 1.5 * (.25 + .75 * self.lengths[key] / self.average))
                         for term, count in terms.items() if doc[term])
                for key, doc in self.docs.items()}


def ranking(scores: dict[str, float], limit: int = 50) -> list[str]:
    if not all(math.isfinite(float(v)) for v in scores.values()):
        raise ValueError('Nonfinite scores')
    return sorted(scores, key=lambda key: (-scores[key], key))[:limit]


def rrf(left: list[str], right: list[str]) -> dict[str, float]:
    scores = Counter()
    for items in (left, right):
        if len(items) != len(set(items)):
            raise ValueError('Duplicate input candidates')
        for rank, key in enumerate(items[:50], 1):
            scores[key] += 1 / (60 + rank)
    return dict(scores)


def metrics(items: list[str], gold: set[str]) -> dict[str, float]:
    if not gold or len(items) != len(set(items)):
        raise ValueError('Missing gold or duplicate predictions')
    result = {'hit_at_1': float(bool(items) and items[0] in gold)}
    for k in (5, 10, 15, 30):
        hits = set(items[:k]) & gold
        dcg = sum(1 / math.log2(i + 2) for i, key in enumerate(items[:k]) if key in gold)
        ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(gold))))
        result.update({f'recall_at_{k}': len(hits) / len(gold),
                       f'all_relevant_at_{k}': float(gold <= hits), f'ndcg_at_{k}': dcg / ideal})
    return result


def request(url: str, payload: dict | None = None) -> dict:
    req = urllib.request.Request(url, data=None if payload is None else json.dumps(payload).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=180) as response:
        return json.load(response)


def evaluate(out: Path, tasks: list[dict], docs: dict, source: Path) -> dict:
    """Load gold only after ranking; report missing stages as missing, not fabricated zeros."""
    import numpy as np
    labels, _ = load_labels(source, Path('.'), 'toolbench')
    summary = {}
    per_query = []
    for method in ('A0', 'A1', 'A2', 'A3', 'A4'):
        rows = read_rows(out / f'{method}.jsonl')
        lookup = {r['query_id']: r for r in rows}
        if len(lookup) != len(rows):
            raise ValueError('Duplicate saved queries')
        for group in ('ALL', 'toolbench/G1', 'toolbench/G2', 'toolbench/G3'):
            subset = [t for t in tasks if group == 'ALL' or t['group'] == group]
            values, timings = [], []
            for task in subset:
                gold = labels[task['id']]
                if not gold:
                    raise ValueError('Empty gold')
                row = lookup.get(task['id'])
                value = metrics(row['final_ids'] if row else [], gold)
                value['corpus_coverage'] = len(gold & set(docs)) / len(gold)
                values.append(value)
                if row:
                    timings.extend(row.get('stage_ms', []))
                if group == 'ALL':
                    per_query.append(dict(method=method, query_id=task['id'],
                                          completed=row is not None, metrics=value))
            complete = sum(t['id'] in lookup for t in subset)
            summary[method + '/' + group] = dict(
                planned=len(subset), completed=complete, missing=len(subset)-complete,
                status='complete' if complete == len(subset) else 'incomplete',
                metrics={k: sum(v[k] for v in values) / len(values) for k in values[0]} if complete else None,
                latency_scope='stage only; A3/A4 exclude retrieval; A2 excludes A0/A1',
                stage_p50_ms=float(np.percentile(timings, 50)) if timings else None,
                stage_p95_ms=float(np.percentile(timings, 95)) if timings else None)
    save(out / 'summary.json', summary)
    save(out / 'per_query_metrics.json', per_query)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['a0', 'dense', 'a3', 'a4', 'evaluate', 'all'], default='all')
    parser.add_argument('--source', type=Path, default=ROOT.parent / 'ToolBench/data/test_instruction')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/strong_baseline_20261116')
    parser.add_argument('--ollama', default='http://127.0.0.1:11434')
    parser.add_argument('--device', choices=['cpu', 'mps'], default='cpu')
    parser.add_argument('--reranker-revision', default=None)
    args = parser.parse_args()
    import numpy as np
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    tasks, pools, sources, conflicts = load_inputs(args.source, Path('.'), 'toolbench')
    tasks.sort(key=lambda t: t['id'])
    pool = pools['toolbench']
    # Preserve the historical pool identity, but normalize all full documents identically.
    docs = {name: normalize(name + ': ' + pool[name]['description']) for name in sorted(pool)}
    config = dict(split='development', tasks=len(tasks), pool_size=len(docs), seed=42,
                  source_sha256={str(p): sha(p) for p in sources}, conflicts=conflicts,
                  script_sha256=sha(Path(__file__)), canonical='NFKC whitespace normalized name: full description',
                  schema_parameters='not included; historical public name/description pool',
                  dense='bge-m3:latest', dense_prefix=None, dense_truncate=False,
                  rrf=60, source_top_n=50, rerank_top_n=30, repeats=3,
                  rerank_document='same full canonical text; model-specific token budgets logged',
                  tokenizer='NFKC casefold [a-z0-9]+', bm25_k1=1.5, bm25_b=.75,
                  tie_break='stable tool ID', family_status='unadjudicated; no family bootstrap',
                  python=sys.version, platform=platform.platform())
    path = out / 'run_config.json'
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError('Frozen config/source/script changed; choose a new output directory')
    save(path, config)
    save(out / 'queries.json', [{k: t[k] for k in ('id', 'group', 'query')} for t in tasks])
    save(out / 'documents.json', docs)
    stages = ['a0', 'dense', 'a3', 'a4'] if args.stage == 'all' else [args.stage]
    names = list(docs)
    for stage in stages:
        started = time.perf_counter()
        try:
            if stage == 'evaluate':
                continue
            method = {'a0': 'A0', 'dense': 'A1', 'a3': 'A3', 'a4': 'A4'}[stage]
            done = {r['query_id'] for r in read_rows(out / f'{method}.jsonl')}
            if len(done) == len(tasks) and (stage != 'dense' or
                    len(read_rows(out / 'A2.jsonl')) == len(tasks)):
                continue
            if stage == 'a0':
                index = BM25(docs)
                for task in tasks[:20]:
                    index.scores(task['query'])
            elif stage == 'dense':
                tags = request(args.ollama + '/api/tags')
                model = next(m for m in tags['models'] if m['name'] == 'bge-m3:latest')
                identity = {'model': model, 'version': request(args.ollama + '/api/version')}
                identity_path = out / 'ollama_identity.json'
                if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
                    raise ValueError('Ollama model/server identity changed')
                save(identity_path, identity)
                def embed(texts):
                    response = request(args.ollama + '/api/embed',
                                       {'model': 'bge-m3:latest', 'input': texts, 'truncate': False})
                    vec = np.asarray(response['embeddings'], dtype=np.float32)
                    if vec.ndim != 2 or len(vec) != len(texts) or not np.isfinite(vec).all():
                        raise ValueError('Invalid embedding response')
                    lengths = np.linalg.norm(vec, axis=1, keepdims=True)
                    if (lengths == 0).any():
                        raise ValueError('Zero embedding')
                    append(out / 'embedding_requests.jsonl', dict(count=len(texts),
                           **{k: v for k, v in response.items() if k != 'embeddings'}))
                    return vec / lengths
                vec_path = out / 'document_vectors.npy'
                if vec_path.exists():
                    matrix = np.load(vec_path)
                else:
                    matrix = np.concatenate([embed([docs[n] for n in names[i:i+16]])
                                             for i in range(0, len(names), 16)])
                    np.save(vec_path, matrix)
                if len(matrix) != len(names):
                    raise ValueError('Vector count mismatch')
                a0 = {r['query_id']: r for r in read_rows(out / 'A0.jsonl')}
                if len(a0) != len(tasks):
                    raise ValueError('Complete A0 first')
                for task in tasks[:20]:
                    embed([task['query']])
            else:
                a2 = {r['query_id']: r for r in read_rows(out / 'A2.jsonl')}
                if len(a2) != len(tasks):
                    raise ValueError('A2 top30 required; no substitute candidates allowed')
                import torch
                torch.manual_seed(42)
                torch.set_num_threads(4)
                if args.device == 'mps' and not torch.backends.mps.is_available():
                    raise ValueError('MPS unavailable')
                if stage == 'a3':
                    if not args.reranker_revision or not re.fullmatch('[a-f0-9]{40}', args.reranker_revision):
                        raise ValueError('Specify --reranker-revision with an immutable HF commit')
                    from transformers import AutoTokenizer, AutoModelForSequenceClassification
                    model_id = 'BAAI/bge-reranker-base'
                    cache = ROOT / '.cache/strong_baseline'
                    tok = AutoTokenizer.from_pretrained(model_id, revision=args.reranker_revision, cache_dir=cache)
                    model = AutoModelForSequenceClassification.from_pretrained(
                        model_id, revision=args.reranker_revision, cache_dir=cache).to(args.device).eval()
                    model_identity = dict(repo=model_id, revision=args.reranker_revision, device=args.device)
                else:
                    from standalone.laya.client import LayaClient
                    meta = json.loads((ROOT / 'standalone/laya/models/c517d8f70fb63a87.json').read_text())
                    model = LayaClient(meta['path'], args.device, 42)
                    model_identity = dict(repo=meta['repo'], revision=meta['resolved_revision'], device=args.device)
                identity_path = out / f'{method}_model.json'
                if identity_path.exists() and json.loads(identity_path.read_text()) != model_identity:
                    raise ValueError('Model identity changed')
                save(identity_path, model_identity)
            append(out / 'events.jsonl', dict(stage=stage, event='setup_complete', seconds=time.perf_counter()-started))
            for task in tasks:
                if task['id'] in done:
                    continue
                times = []
                extra = {}
                initial = a2[task['id']]['final_ids'][:30] if stage in ('a3', 'a4') else []
                for repeat in range(3):
                    if stage in ('a3', 'a4') and args.device == 'mps':
                        torch.mps.synchronize()
                    begin = time.perf_counter()
                    if stage == 'a0':
                        scores = index.scores(task['query'])
                    elif stage == 'dense':
                        query = embed([task['query']])[0]
                        scores = dict(zip(names, map(float, matrix @ query)))
                    elif stage == 'a3':
                        values = []
                        lengths = [len(tok(task['query'], docs[n])['input_ids']) for n in initial]
                        for offset in range(0, len(initial), 16):
                            batch = initial[offset:offset+16]
                            encoded = tok([task['query']] * len(batch), [docs[n] for n in batch],
                                          padding=True, truncation='only_second', max_length=512,
                                          return_tensors='pt').to(args.device)
                            with torch.inference_mode():
                                values.extend(model(**encoded).logits.flatten().float().cpu().tolist())
                        scores = dict(zip(initial, values))
                        extra = dict(input_lengths=lengths, truncated_pairs=sum(n > 512 for n in lengths))
                    else:
                        mapping = {f't{i:03d}': name for i, name in enumerate(initial)}
                        questions = {'tool': {'type': 'choice',
                                     'instructions': 'Choose the most relevant tool for this request.',
                                     'criteria': {label: docs[name] for label, name in mapping.items()}}}
                        state = f'User request: {task["query"]}\nNo tools have been executed yet. Select a tool relevant to fulfilling this request.'
                        raw = model.predict(state, questions)
                        scores = {mapping[k]: v for k, v in raw['answers']['tool']['probabilities'].items()}
                        append(out / 'laya_raw.jsonl', dict(query_id=task['id'], repeat=repeat,
                               mapping=mapping, state=state, questions=questions, response=raw))
                        extra = dict(usage=raw.get('usage', {}))
                    final = ranking(scores, 50 if stage in ('a0', 'dense') else 30)
                    if stage in ('a3', 'a4'):
                        assert set(final) == set(initial) and len(final) == 30
                        if args.device == 'mps':
                            torch.mps.synchronize()
                    times.append((time.perf_counter()-begin)*1000)
                    if repeat == 0:
                        first = final
                    elif first != final:
                        raise ValueError('Ranking differs across timing repeats')
                append(out / f'{method}.jsonl', dict(query_id=task['id'], split='development',
                       method_id=method, initial_ids=initial, final_ids=final,
                       scores=[float(scores[n]) for n in final], stage_ms=times, error_code=None, **extra))
                print(method, task['id'], flush=True)
            if stage == 'dense':
                a1 = read_rows(out / 'A1.jsonl')
                existing = {r['query_id'] for r in read_rows(out / 'A2.jsonl')}
                for row in a1:
                    if row['query_id'] in existing:
                        continue
                    begin = time.perf_counter()
                    left, right = a0[row['query_id']]['final_ids'], row['final_ids']
                    scores = rrf(left, right)
                    final = ranking(scores, 30)
                    append(out / 'A2.jsonl', dict(query_id=row['query_id'], method_id='A2', split='development',
                           initial_ids={'A0': left, 'A1': right}, final_ids=final,
                           scores=[scores[n] for n in final], stage_ms=[(time.perf_counter()-begin)*1000], error_code=None))
            append(out / 'events.jsonl', dict(stage=stage, event='completed', seconds=time.perf_counter()-started))
        except Exception as exc:
            append(out / 'events.jsonl', dict(stage=stage, event='blocked', at=datetime.now().astimezone().isoformat(),
                   error=type(exc).__name__ + ': ' + str(exc)))
            print(stage, 'BLOCKED:', repr(exc), flush=True)
    summary = evaluate(out, tasks, docs, args.source)
    print(json.dumps({k: v for k, v in summary.items() if k.endswith('/ALL')}, indent=2))
    if any(summary[m+'/ALL']['status'] != 'complete' for m in ('A0', 'A1', 'A2', 'A3', 'A4')):
        sys.exit(2)


if __name__ == '__main__':
    main()
