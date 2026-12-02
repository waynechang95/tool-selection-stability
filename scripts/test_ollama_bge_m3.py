#!/usr/bin/env python3
"""Dependency-free Ollama embedding health check; no downloads or model substitution."""
from __future__ import annotations
import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def validate_embeddings(vectors, count):
    """Reject missing, inconsistent, nonfinite, or zero vectors before cosine search."""
    if not isinstance(vectors, list) or len(vectors) != count:
        raise ValueError('Embedding count differs from input count')
    dimension = len(vectors[0]) if vectors and isinstance(vectors[0], list) else 0
    if dimension == 0:
        raise ValueError('Empty embedding')
    normalized, norms = [], []
    for vector in vectors:
        if not isinstance(vector, list) or len(vector) != dimension:
            raise ValueError('Inconsistent embedding dimensions')
        if any(isinstance(v, bool) or not isinstance(v, (int,float)) or not math.isfinite(v) for v in vector):
            raise ValueError('Nonfinite or nonnumeric embedding value')
        norm = math.sqrt(sum(float(v)*v for v in vector))
        if not math.isfinite(norm) or norm == 0:
            raise ValueError('Zero or invalid embedding norm')
        norms.append(norm)
        normalized.append([v/norm for v in vector])
    return normalized, norms, dimension


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:11434', help='Ollama origin, WITHOUT /v1 or /api')
    parser.add_argument('--model', default='bge-m3:latest')
    parser.add_argument('--timeout', type=float, default=120, help='Seconds per HTTP request; includes cold model loading')
    parser.add_argument('--output', type=Path, default=ROOT/'results/ollama_bge_m3_test.json')
    args = parser.parse_args()
    base = args.base_url.rstrip('/')
    parsed = urllib.parse.urlsplit(base)
    if parsed.scheme not in ('http','https') or not parsed.hostname or parsed.path or parsed.query or parsed.fragment:
        parser.error('--base-url must be an origin, e.g. http://127.0.0.1:11434')
    if args.timeout <= 0:
        parser.error('--timeout must be positive')
    result = dict(at=datetime.now().astimezone().isoformat(), base_url=base,
                  requested_model=args.model, status='pending', checks=[])
    stage = 'service_version'

    def call(path, payload=None):
        req = urllib.request.Request(base+path,
              data=None if payload is None else json.dumps(payload).encode(),
              headers={'Content-Type':'application/json'})
        begin = time.perf_counter()
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=args.timeout) as r:
            response = json.load(r)
        result['checks'].append(dict(endpoint=path, wall_ms=(time.perf_counter()-begin)*1000))
        return response

    try:
        print('1/4 Checking Ollama service...',flush=True)
        result['version'] = call('/api/version')
        stage = 'installed_model'
        print('2/4 Checking installed model...',flush=True)
        tags = call('/api/tags')
        result['available_models'] = [m.get('name',m.get('model')) for m in tags.get('models',[])]
        match = next((m for m in tags.get('models',[]) if args.model in (m.get('name'),m.get('model'))),None)
        if match is None:
            raise ValueError(f'Requested model {args.model!r} is not installed; no fallback selected')
        result['model_metadata'] = match
        result['model_details'] = call('/api/show', {'model':args.model})
        stage = 'embedding'
        print('3/4 Encoding one query and three tool documents...',flush=True)
        query = 'Find a tool to get the weather forecast for Taipei tomorrow.'
        docs = [dict(id='weather', text='weather_forecast: Get the weather forecast for a city and date.'),
                dict(id='stocks', text='stock_price: Retrieve the current stock price for a ticker symbol.'),
                dict(id='files', text='delete_file: Delete a file from a local folder.')]
        response = call('/api/embed', {'model':args.model,'input':[query]+[d['text'] for d in docs],
                                      'truncate':False,'keep_alive':'5m'})
        vectors, norms, dimension = validate_embeddings(response.get('embeddings'),4)
        result.update(dimension=dimension, embedding_count=len(vectors),norms=norms,
                      embedding_response_metadata={k:v for k,v in response.items() if k!='embeddings'})
        stage = 'cosine_search'
        print('4/4 Computing exact cosine ranking...',flush=True)
        scores = [dict(**d,cosine=sum(a*b for a,b in zip(vectors[0],vectors[i+1]))) for i,d in enumerate(docs)]
        scores.sort(key=lambda r:(-r['cosine'],r['id']))
        result.update(status='passed',query=query,ranking=scores,
                      semantic_smoke_expected_top1='weather',semantic_smoke_passed=scores[0]['id']=='weather',
                      note='passed means API produced valid embeddings; one toy ranking is not benchmark quality evidence')
        print('PASS:',len(vectors),'vectors;',dimension,'dimensions;',
              'top1:',scores[0]['id'],flush=True)
        for row in scores:
            print(f"  {row['id']}: {row['cosine']:.6f}")
    except Exception as exc:
        result.update(status='blocked',failed_stage=stage,error=type(exc).__name__+': '+str(exc))
        if isinstance(exc,urllib.error.HTTPError):
            result['http_status']=exc.code
            result['server_error']=exc.read(4096).decode('utf-8',errors='replace')
        print('BLOCKED at',stage+':',result['error'],flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print('Report:',args.output)
    if result['status']!='passed':
        raise SystemExit(2)


if __name__=='__main__':
    main()
