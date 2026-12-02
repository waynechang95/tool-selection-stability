"""A0–A4 staged development experiment. Reuse only validated matching artifacts."""
from __future__ import annotations
import argparse
from datetime import datetime
import importlib.metadata
import json
import math
from pathlib import Path
import sys
import time
import urllib.request

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.run_strong_baseline import BM25, normalize, ranking, rrf, evaluate, read_rows, sha
from standalone.harness.benchmark_data import load_inputs
from scripts.test_ollama_bge_m3 import validate_embeddings


def save(path, value):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def append(path,value):
    with path.open('a') as f:
        f.write(json.dumps(value,ensure_ascii=False,allow_nan=False)+'\n');f.flush()


def resolve(value):
    p=Path(value)
    return p if p.is_absolute() else ROOT/p


def rows_by_id(path):
    rows=read_rows(path)
    lookup={r['query_id']:r for r in rows}
    if len(rows)!=len(lookup):raise ValueError('Duplicate query IDs in '+str(path))
    return lookup


def call(base,path,payload=None):
    req=urllib.request.Request(base.rstrip('/')+path,
        data=None if payload is None else json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=180) as response:
        return json.load(response)


def validate_row(row,docs,candidates=None):
    ids=row['final_ids']
    if not ids or len(ids)!=len(set(ids)) or set(ids)-set(docs):raise ValueError('Invalid ranking IDs')
    values=row['scores']
    if len(ids)!=len(values) or ranking(dict(zip(ids,values)),len(ids))!=ids:
        raise ValueError('Ranking scores/tie breaking mismatch')
    if candidates is not None and (row['initial_ids']!=candidates or set(ids)!=set(candidates)):
        raise ValueError('Reranker candidates differ from A2')


def prepare(args,c):
    tasks,pools,sources,conflicts=load_inputs(resolve(c['source']),Path('.'),'toolbench')
    tasks.sort(key=lambda t:t['id'])
    tasks=[{k:t[k] for k in ('id','group','query')} for t in tasks]
    docs={n:normalize(n+': '+v['description']) for n,v in sorted(pools['toolbench'].items())}
    if len(tasks)!=c['expected_tasks'] or len(docs)!=c['expected_tools']:
        raise ValueError('Unexpected dataset/pool size')
    manifest=dict(config=c,source_sha256={str(p.resolve()):sha(p) for p in sources},conflicts=conflicts,
        code_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'scripts/run_strong_baseline.py',ROOT/'standalone/harness/benchmark_data.py',ROOT/'scripts/test_ollama_bge_m3.py']},
        python=sys.version,packages={n:importlib.metadata.version(n) for n in ['numpy','torch','transformers']})
    frozen=args.output/'manifest.json'
    if frozen.exists() and json.loads(frozen.read_text())!=manifest:
        raise ValueError('Frozen config/source/code/environment changed; use a new BASELINE_OUTPUT')
    save(frozen,manifest);save(args.output/'queries.json',tasks);save(args.output/'documents.json',docs)
    saved={m:rows_by_id(args.output/(m+'.jsonl')) for m in ['A0','A1','A2','A3','A4']}
    for method,rows in saved.items():
        for qid,row in rows.items():
            if qid not in {t['id'] for t in tasks}:raise ValueError('Unknown saved query')
            validate_row(row,docs)
            if len(row['final_ids'])!=(50 if method in ['A0','A1'] else 30):
                raise ValueError('Saved ranking has wrong length')
            if method=='A2':
                expected={m:saved[m][qid]['final_ids'] for m in ['A0','A1']}
                if row['initial_ids']!=expected:raise ValueError('Saved fusion sources changed')
                if ranking(rrf(expected['A0'],expected['A1']),30)!=row['final_ids']:
                    raise ValueError('Saved fusion ranking differs from source lists')
            if method in ['A3','A4']:
                validate_row(row,docs,saved['A2'][qid]['final_ids'])
    return tasks,docs


def a0(args,c,tasks,docs):
    path=args.output/'A0.jsonl';done=rows_by_id(path)
    origin=resolve(c['reuse_a0']) if c.get('reuse_a0') else None
    if not done and origin and (origin/'A0.jsonl').exists():
        if json.loads((origin/'documents.json').read_text())!=docs:
            raise ValueError('Cannot reuse A0: different documents')
        if json.loads((origin/'queries.json').read_text())!=tasks:
            raise ValueError('Cannot reuse A0: different queries/order')
        cfg=json.loads((origin/'run_config.json').read_text())
        if cfg['tokenizer']!='NFKC casefold [a-z0-9]+' or cfg['bm25_k1']!=1.5 or cfg['bm25_b']!=.75:
            raise ValueError('Cannot reuse different BM25 contract')
        previous=rows_by_id(origin/'A0.jsonl')
        if len(previous)!=len(tasks):raise ValueError('Incomplete imported A0')
        for row in previous.values():
            validate_row(row,docs)
            if len(row['final_ids'])!=50:raise ValueError('Need A0 top50')
        path.write_bytes((origin/'A0.jsonl').read_bytes())
        save(args.output/'A0_import.json',dict(source=str(origin),sha256=sha(path),queries=len(previous),
             note='historical A0 timing reused; not new inference'))
        done=previous
    if len(done)==len(tasks):print('A0 complete; reused/skipped',len(done));return
    index=BM25(docs)
    for task in tasks:
        if task['id'] in done:continue
        start=time.perf_counter();scores=index.scores(task['query']);ids=ranking(scores,50)
        append(path,dict(query_id=task['id'],method_id='A0',final_ids=ids,scores=[scores[n] for n in ids],
                        initial_ids=[],stage_ms=[(time.perf_counter()-start)*1000],split='development'))


def dense(args,c,tasks,docs,preflight=False):
    import numpy as np
    settings=c['dense'];base=settings['base_url'];model=settings['model']
    tags=call(base,'/api/tags')
    found=next((m for m in tags.get('models',[]) if m.get('name')==model),None)
    if not found or found.get('digest')!=settings['digest']:
        raise ValueError('Ollama bge-m3 model absent or digest changed; no fallback')
    identity=dict(model=model,digest=found['digest'],version=call(base,'/api/version'),details=call(base,'/api/show',{'model':model}))
    ipath=args.output/'dense_identity.json'
    if ipath.exists() and json.loads(ipath.read_text())!=identity:raise ValueError('Ollama deployment identity changed')
    save(ipath,identity)
    def embed(texts):
        start=time.perf_counter()
        response=call(base,'/api/embed',{'model':model,'input':texts,'truncate':False,'keep_alive':'5m'})
        values,norms,dimension=validate_embeddings(response.get('embeddings'),len(texts))
        if dimension!=settings['dimension']:raise ValueError('Unexpected embedding dimension')
        append(args.output/'embedding_requests.jsonl',dict(count=len(texts),wall_ms=(time.perf_counter()-start)*1000,
            metadata={k:v for k,v in response.items() if k!='embeddings'}))
        return np.asarray(values,dtype=np.float32)
    if preflight:
        embed(['Find a weather forecast.','weather_forecast: get weather by city.'])
        print('Ollama bge-m3:latest embedding preflight passed');return
    names=list(docs);batch=settings['batch_size'];cache=args.output/'vectors';cache.mkdir(exist_ok=True)
    chunks=[]
    for start in range(0,len(names),batch):
        path=cache/f'documents_{start:06d}.npy';subset=names[start:start+batch]
        if path.exists():vec=np.load(path,allow_pickle=False)
        else:
            vec=embed([docs[n] for n in subset]);tmp=path.with_suffix('.tmp')
            with tmp.open('wb') as f:np.save(f,vec)
            tmp.replace(path)
        if vec.shape!=(len(subset),settings['dimension']) or not np.isfinite(vec).all() or not np.allclose(np.linalg.norm(vec,axis=1),1,atol=1e-5):
            raise ValueError('Invalid cached document embeddings')
        chunks.append(vec)
    matrix=np.concatenate(chunks)
    done=rows_by_id(args.output/'A1.jsonl')
    for task in tasks:
        if task['id'] in done:continue
        start=time.perf_counter();query=embed([task['query']])[0];scores=dict(zip(names,map(float,matrix@query)))
        ids=ranking(scores,50)
        append(args.output/'A1.jsonl',dict(query_id=task['id'],method_id='A1',final_ids=ids,
            scores=[scores[n] for n in ids],initial_ids=[],stage_ms=[(time.perf_counter()-start)*1000],split='development'))
        print('A1',task['id'],flush=True)


def hybrid(args,c,tasks,docs):
    left=rows_by_id(args.output/'A0.jsonl');right=rows_by_id(args.output/'A1.jsonl')
    done=rows_by_id(args.output/'A2.jsonl')
    for task in tasks:
        q=task['id']
        if q in done:continue
        if q not in left or q not in right:raise ValueError('Complete A0 and A1 first')
        start=time.perf_counter();scores=rrf(left[q]['final_ids'],right[q]['final_ids']);ids=ranking(scores,30)
        append(args.output/'A2.jsonl',dict(query_id=q,method_id='A2',final_ids=ids,scores=[scores[n] for n in ids],
            initial_ids={'A0':left[q]['final_ids'],'A1':right[q]['final_ids']},
            stage_ms=[(time.perf_counter()-start)*1000],split='development'))


def freeze_model(path,identity):
    if path.exists() and json.loads(path.read_text())!=identity:raise ValueError('Reranker checkpoint/config changed')
    save(path,identity)


def rerank(args,c,tasks,docs,method):
    a2=rows_by_id(args.output/'A2.jsonl');done=rows_by_id(args.output/(method+'.jsonl'))
    if len(a2)!=len(tasks):raise ValueError('Complete A2 before reranking')
    for row in done.values():validate_row(row,docs,a2[row['query_id']]['final_ids'])
    if len(done)==len(tasks):print(method,'complete; skipped',len(done));return
    import torch
    torch.manual_seed(c['seed']);torch.set_num_threads(4)
    if method=='A3':
        from transformers import AutoTokenizer,AutoModelForSequenceClassification
        settings=c['reranker'];path=resolve(settings['local_path'])
        freeze_model(args.output/'A3_model.json',dict(settings=settings,files_sha256={f.name:sha(f) for f in path.iterdir() if f.is_file()}))
        tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
        model=AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True,attn_implementation='eager').double().eval()
    else:
        from standalone.laya.client import LayaClient
        from laya.common import build_head,build_sequence
        meta=json.loads(resolve(c['laya']['metadata_path']).read_text());path=Path(meta['path'])
        if meta['resolved_revision']!=c['laya']['revision']:raise ValueError('LAYA revision mismatch')
        freeze_model(args.output/'A4_model.json',dict(settings=c['laya'],
            files_sha256={str(f.relative_to(path)):sha(f) for f in path.rglob('*') if f.is_file()}))
        model=LayaClient(str(path),'cpu',c['seed'])
        questions={'relevance':{'type':'choice','instructions':'Is this tool relevant to fulfilling the user request?',
                   'criteria':{'yes':'The tool is relevant.','no':'The tool is not relevant.'}}}
        q=questions['relevance'];internal=dict(t='choice',ins=q['instructions'],crit=q['criteria'])
        head,markers,stats=build_head(model.agent.tok,internal,model.agent.cfg.get('head_max_len',192))
        if stats['tokens_per_option'] is not None:raise ValueError('LAYA binary options compressed')
        pairs=read_rows(args.output/'A4_pairs.jsonl');pair_cache={}
        for row in pairs:
            key=(row['query_id'],row['tool_id'])
            if key in pair_cache:raise ValueError('Duplicate saved LAYA pair')
            pair_cache[key]=row
    for task in tasks:
        qid=task['id']
        if qid in done:continue
        initial=a2[qid]['final_ids'];start=time.perf_counter();scores={};audit={}
        if method=='A3':
            lengths=[];used=[]
            for offset in range(0,len(initial),c['reranker']['batch_size']):
                names=initial[offset:offset+c['reranker']['batch_size']]
                lengths.extend(len(tok(task['query'],docs[n],verbose=False)['input_ids']) for n in names)
                batch=tok([task['query']]*len(names),[docs[n] for n in names],padding=True,
                          truncation='only_second',max_length=512,return_tensors='pt')
                used.extend(batch['attention_mask'].sum(dim=1).tolist())
                with torch.inference_mode():values=model(**batch).logits.flatten().tolist()
                scores.update(zip(names,values))
            audit=dict(pair_original_tokens=lengths,pair_used_tokens=used,truncated_pairs=sum(n>512 for n in lengths))
        else:
            pair_rows=[]
            for name in initial:
                state='User request: '+task['query']+'\nTool document: '+docs[name]
                key=(qid,name)
                if key in pair_cache:
                    row=pair_cache[key]
                    if row['state']!=state:raise ValueError('Cached pair input changed')
                else:
                    _,_,option_stats,truncation=build_sequence(model.agent.tok,state,internal,
                        model.agent.cfg.get('max_len',512),model.agent.cfg.get('head_max_len',192),
                        return_stats=True,return_truncation_stats=True)
                    begin=time.perf_counter();raw=model.predict(state,questions)
                    score=raw['answers']['relevance']['probabilities']['yes']
                    row=dict(query_id=qid,tool_id=name,state=state,questions=questions,response=raw,
                        score=score,stage_ms=(time.perf_counter()-begin)*1000,option_stats=option_stats,truncation=truncation)
                    append(args.output/'A4_pairs.jsonl',row);pair_cache[key]=row
                scores[name]=row['score'];pair_rows.append(row)
            audit=dict(variant=c['laya']['variant'],pair_count=len(initial),
                truncated_pairs=sum(bool(r['truncation']['truncated']) for r in pair_rows),
                reported_input_tokens=(sum(r['response']['usage']['input_tokens'] for r in pair_rows)
                    if all('input_tokens' in r['response'].get('usage',{}) for r in pair_rows) else None),
                responses_missing_usage=sum('input_tokens' not in r['response'].get('usage',{}) for r in pair_rows),
                inference_ms=sum(r['stage_ms'] for r in pair_rows))
        ids=ranking(scores,30)
        if set(ids)!=set(initial):raise ValueError('Reranker candidate mutation')
        append(args.output/(method+'.jsonl'),dict(query_id=qid,method_id=method,initial_ids=initial,
            final_ids=ids,scores=[scores[n] for n in ids],stage_ms=[(time.perf_counter()-start)*1000],
            split='development',**audit))
        print(method,qid,flush=True)


def report(args,c,tasks,docs):
    summary=evaluate(args.output,tasks,docs,resolve(c['source']))
    for method in ['A3','A4']:
        a2=rows_by_id(args.output/'A2.jsonl')
        for qid,row in rows_by_id(args.output/(method+'.jsonl')).items():
            validate_row(row,docs,a2[qid]['final_ids'])
    lines=['# ToolBench strong baseline：BGE-M3 development run','',
        'G1=200／G2=200／G3=100，2,024工具；資料全部維持development。',
        'Dense固定Ollama bge-m3:latest與digest；A3為MiniLM替代，A4為pairwise choice2新變體。',
        '舊BM25-only A3/A4不填入新A2候選實驗。A0沿用舊排名，計時不構成公平端到端成本比較。','',
        '| 組別 | 方法 | 完成/計畫 | Recall@10 | nDCG@10 | All@10 |','|---|---|---:|---:|---:|---:|']
    for group in ['toolbench/G1','toolbench/G2','toolbench/G3','ALL']:
        for method in ['A0','A1','A2','A3','A4']:
            r=summary[method+'/'+group];m=r['metrics']
            values=' | '.join(f'{100*m[k]:.2f}%' for k in ['recall_at_10','ndcg_at_10','all_relevant_at_10']) if m else '— | — | —'
            lines.append(f'| {group} | {method} | {r["completed"]}/{r["planned"]} | {values} |')
    lines += ['', 'A3/A4共用A2 top30，逐題候選一致性已檢查。LAYA工具文件移至state，二選項head不壓縮；state仍可能截斷，逐對記錄。',
              '此報告無task-family bootstrap或正式泛化結論；模型特有截斷與計時邊界需一同解讀。']
    (args.output/'report.md').write_text('\n'.join(lines)+'\n')
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare','preflight','a0','dense','hybrid','a3','a4','report','status'])
    parser.add_argument('--config',type=Path,default=ROOT/'configs/strong_baseline.json')
    parser.add_argument('--output',type=Path,default=ROOT/'results/strong_baseline_bge_m3')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    c=json.loads(args.config.read_text())
    if c['dense']['model']!='bge-m3:latest':raise SystemExit('This experiment fixes dense=bge-m3:latest')
    if c['hybrid']!={'source_top_n':50,'rrf_constant':60,'candidate_count':30}:
        raise SystemExit('Runner requires fixed top50/RRF60/top30 settings')
    if c['laya']['variant']!='pairwise_relevance_choice2':raise SystemExit('Unsupported LAYA variant')
    import fcntl
    with (args.output/'.lock').open('w') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('Another baseline process is using this output')
        try:
            tasks,docs=prepare(args,c)
            stage=args.stage
            if stage=='a0':a0(args,c,tasks,docs)
            elif stage in ['preflight','dense']:
                if stage=='dense' and len(rows_by_id(args.output/'A1.jsonl'))==len(tasks):print('A1 complete; skip model requests')
                else:dense(args,c,tasks,docs,stage=='preflight')
            elif stage=='hybrid':hybrid(args,c,tasks,docs)
            elif stage in ['a3','a4']:rerank(args,c,tasks,docs,stage.upper())
            elif stage in ['status','report']:
                summary=report(args,c,tasks,docs)
                print(json.dumps({m:dict(completed=summary[m+'/ALL']['completed'],missing=summary[m+'/ALL']['missing'])
                                  for m in ['A0','A1','A2','A3','A4']},indent=2))
            if stage=='prepare':print('Prepared',len(tasks),'development tasks;',len(docs),'tools')
        except Exception as exc:
            append(args.output/'events.jsonl',dict(at=datetime.now().astimezone().isoformat(),stage=args.stage,
                   status='blocked',error=type(exc).__name__+': '+str(exc)))
            print(type(exc).__name__+': '+str(exc),file=sys.stderr);raise SystemExit(2)


if __name__=='__main__':main()
