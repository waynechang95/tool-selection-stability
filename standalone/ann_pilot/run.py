"""BGE-M3 pilot: synthetic validation and 15-query ToolBench Dense/Hybrid comparison."""
from __future__ import annotations
import argparse
from datetime import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import time
import urllib.request

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.run_strong_baseline import BM25, metrics, ranking, rrf
import numpy as np


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def save(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def append(path,value):
    with path.open('a') as f:f.write(json.dumps(value,ensure_ascii=False,allow_nan=False)+'\n')


def normalize_vectors(values):
    """Validate then normalize a nonempty FP32 matrix; never admit NaN/zero rows."""
    x=np.asarray(values,dtype=np.float32)
    if x.ndim!=2 or not x.shape[0] or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError('Invalid vector matrix')
    norms=np.linalg.norm(x,axis=1)
    if not np.isfinite(norms).all() or (norms<=0).any():raise ValueError('Invalid vector norms')
    return np.ascontiguousarray(x/norms[:,None]),norms


def exact_search(matrix,query,ids,k=50):
    values=matrix@query
    order=sorted(range(len(ids)),key=lambda i:(-float(values[i]),ids[i]))[:min(k,len(ids))]
    return [ids[i] for i in order],[float(values[i]) for i in order]


def ann_search(index,query,ids,k=50):
    labels,distances=index.knn_query(query,k=min(k,len(ids)),num_threads=1)
    pairs=sorted(zip(labels[0].tolist(),distances[0].tolist()),key=lambda x:(x[1],ids[x[0]]))
    if len({i for i,d in pairs})!=len(pairs) or any(not 0<=i<len(ids) or not np.isfinite(d) for i,d in pairs):
        raise ValueError('Invalid ANN result')
    return [ids[i] for i,d in pairs],[float(1-d) for i,d in pairs]


def make_index(x,seed=42):
    import hnswlib
    index=hnswlib.Index(space='cosine',dim=x.shape[1])
    index.init_index(max_elements=len(x),M=16,ef_construction=200,random_seed=seed)
    index.set_num_threads(1)
    index.add_items(x,np.arange(len(x)),num_threads=1)
    return index


def smoke(output):
    """N<50, exact ties, invalid inputs, ID mapping and index reload."""
    import hnswlib
    rng=np.random.default_rng(42)
    x,_=normalize_vectors(rng.normal(size=(20,32)))
    x[1]=x[0]
    ids=[f'tool_{i:03d}' for i in range(20)]
    q=x[0]
    expected,_=exact_search(x,q,ids)
    assert expected[:2]==ids[:2] and len(expected)==20
    index=make_index(x);index.set_ef(20)
    actual,_=ann_search(index,q,ids)
    assert set(actual)==set(ids) and len(actual)==20
    assert actual[:2]==ids[:2]
    with tempfile.TemporaryDirectory() as tmp:
        file=Path(tmp)/'index.bin';index.save_index(str(file))
        loaded=hnswlib.Index(space='cosine',dim=32);loaded.load_index(str(file));loaded.set_ef(20)
        assert ann_search(loaded,q,ids)[0]==actual
    for bad in [np.zeros((1,3)),[[1,float('nan')]],[[float('inf'),1]],np.ones(3)]:
        try:normalize_vectors(bad)
        except ValueError:pass
        else:raise AssertionError('Invalid vector accepted')
    result=dict(status='passed',scope='synthetic engineering test, not model quality',N=20,dimension=32,
                checks=['N<50','identical-vector ties','invalid vectors','ID mapping','reload and set_ef'])
    save(output/'smoke.json',result);print('Synthetic exact/HNSW smoke passed')


def select_queries(tasks,per_group,seed):
    chosen=[]
    for group in ['toolbench/G1','toolbench/G2','toolbench/G3']:
        subset=[t for t in tasks if t['group']==group]
        if len(subset)<per_group:raise ValueError('Too few tasks in '+group)
        subset.sort(key=lambda t:hashlib.sha256(f'{seed}:{t["id"]}'.encode()).hexdigest())
        chosen+=subset[:per_group]
    return chosen


def call(base,path,payload=None):
    req=urllib.request.Request(base.rstrip('/')+path,
        data=None if payload is None else json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=180) as r:return json.load(r)


def load_input(args):
    source=args.baseline
    manifest=json.loads((source/'manifest.json').read_text())
    dense=manifest['config']['dense']
    if dense['model']!='bge-m3:latest':raise ValueError('This pilot fixes BGE-M3, not Qwen selection')
    if any(sha(Path(p))!=h for p,h in manifest['source_sha256'].items()):raise ValueError('Original dataset changed')
    docs=json.loads((source/'documents.json').read_text());ids=list(docs)
    if ids!=sorted(ids):raise ValueError('Tool row IDs must be sorted')
    tasks=select_queries(json.loads((source/'queries.json').read_text()),args.per_group,42)
    vectors=[];files={}
    batch=dense['batch_size']
    for start in range(0,len(ids),batch):
        path=source/'vectors'/f'documents_{start:06d}.npy'
        value=np.load(path,allow_pickle=False)
        if value.shape!=(min(batch,len(ids)-start),dense['dimension']):raise ValueError('Wrong document chunk shape')
        vectors.append(value);files[str(path.resolve())]=sha(path)
    x=np.concatenate(vectors)
    if not np.isfinite(x).all() or not np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-5):
        raise ValueError('Cached corpus is not valid normalized FP32')
    x=np.ascontiguousarray(x,dtype=np.float32)
    identity=json.loads((source/'dense_identity.json').read_text())
    if identity['digest']!=dense['digest']:raise ValueError('Baseline dense identity mismatch')
    frozen=dict(scope='15-query development pilot; no model selection or formal holdout',
        baseline=str(source.resolve()),model=dense,document_chunks=files,
        documents_sha256=sha(source/'documents.json'),queries=tasks,per_group=args.per_group,
        seed=42,M=16,ef_construction=200,ef_grid=sorted({max(min(50,len(ids)),min(n,len(ids))) for n in [64,100,200]}),
        repeats=args.repeats,online=args.online,warmup=min(5,len(tasks)),
        python=sys.version,platform=platform.platform(),
        packages={n:importlib.metadata.version(n) for n in ['numpy','hnswlib','threadpoolctl']},
        code_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'scripts/run_strong_baseline.py']})
    path=args.output/'run_manifest.json'
    if path.exists() and json.loads(path.read_text())!=frozen:raise ValueError('Frozen inputs changed; choose new ANN_OUTPUT')
    save(path,frozen);save(args.output/'query_rows.json',tasks);save(args.output/'tool_rows.json',ids)
    target=args.output/'tool_vectors.npy'
    if target.exists():
        if not np.array_equal(np.load(target,allow_pickle=False),x):raise ValueError('Frozen tool matrix changed')
    else:np.save(target,x)
    return tasks,docs,ids,x,dense,frozen


def embeddings(args,tasks,dense):
    # Fully cached queries need no Ollama connection for a repeated offline index comparison.
    folder=args.output/'query_cache';folder.mkdir(exist_ok=True)
    missing=[t for t in tasks if not (folder/(t['id'].replace(':','_')+'.npy')).exists()]
    if missing or args.online:
        tags=call(dense['base_url'],'/api/tags')
        model=next((m for m in tags.get('models',[]) if m['name']==dense['model']),None)
        if not model or model['digest']!=dense['digest']:raise ValueError('Ollama digest changed or model missing')
        save(args.output/'ollama_identity.json',dict(model=model,version=call(dense['base_url'],'/api/version')))
    result=[]
    for task in tasks:
        path=folder/(task['id'].replace(':','_')+'.npy')
        if path.exists():v=np.load(path,allow_pickle=False)
        else:
            response=call(dense['base_url'],'/api/embed',dict(model=dense['model'],input=[task['query']],truncate=False,keep_alive='10m'))
            matrix,norm=normalize_vectors(response['embeddings'])
            if matrix.shape!=(1,dense['dimension']):raise ValueError('Invalid query shape')
            v=matrix[0];tmp=path.with_suffix('.tmp')
            with tmp.open('wb') as f:np.save(f,v)
            tmp.replace(path)
            append(args.output/'embedding_requests.jsonl',dict(query_id=task['id'],original_norm=float(norm[0]),
                metadata={k:r for k,r in response.items() if k!='embeddings'}))
        if v.shape!=(dense['dimension'],) or not np.isfinite(v).all() or not np.isclose(np.linalg.norm(v),1,atol=1e-5):
            raise ValueError('Invalid query vector cache')
        result.append(v)
    matrix=np.ascontiguousarray(result,dtype=np.float32);np.save(args.output/'query_vectors.npy',matrix)
    save(args.output/'embedding_manifest.json',dict(model=dense['model'],digest=dense['digest'],dimension=dense['dimension'],
        dtype='float32',normalize=True,truncate=False,tool_vectors_sha256=sha(args.output/'tool_vectors.npy'),
        query_vectors_sha256=sha(args.output/'query_vectors.npy'),query_rows_sha256=sha(args.output/'query_rows.json'),
        tool_rows_sha256=sha(args.output/'tool_rows.json')))
    return matrix


def compare(args,tasks,docs,ids,x,q,dense,frozen):
    import hnswlib
    start=time.perf_counter();index=make_index(x);build_ms=(time.perf_counter()-start)*1000
    path=args.output/'hnsw.bin';start=time.perf_counter();index.save_index(str(path));save_ms=(time.perf_counter()-start)*1000
    restored=hnswlib.Index(space='cosine',dim=x.shape[1]);start=time.perf_counter();restored.load_index(str(path))
    load_ms=(time.perf_counter()-start)*1000
    exact=lambda v:exact_search(x,v,ids)
    backends=['exact']+[f'hnsw_{ef}' for ef in frozen['ef_grid']]
    for ef in frozen['ef_grid']:
        index.set_ef(ef);restored.set_ef(ef)
        for vec in q[:min(5,len(q))]:
            assert ann_search(index,vec,ids)[0]==ann_search(restored,vec,ids)[0]
    save(args.output/'index_manifest.json',dict(M=16,ef_construction=200,seed=42,insert_order='stable tool row',
        N=len(x),dimension=x.shape[1],build_threads=1,query_threads=1,build_ms=build_ms,save_ms=save_ms,
        load_ms=load_ms,ef_after_each_load=True,hnsw_sha256=sha(path),index_bytes=path.stat().st_size,
        matrix_bytes=(args.output/'tool_vectors.npy').stat().st_size,
        memory_scope='both exact matrix and HNSW remain loaded; no isolated RSS comparison'))
    bm25=BM25(docs)
    # Warm the actual retrieval routes; these queries are not quality samples repeated anew.
    for vec in q[:frozen['warmup']]:
        exact(vec)
        for ef in frozen['ef_grid']:index.set_ef(ef);ann_search(index,vec,ids)
    all_rows=[];quality=[];online=[]
    for repeat in range(args.repeats):
        for i,task in enumerate(tasks):
            order=backends[(i+repeat)%len(backends):]+backends[:(i+repeat)%len(backends)]
            for position,name in enumerate(order):
                pipeline_start=time.perf_counter()
                start=time.perf_counter();dense_ids,scores=exact(q[i]) if name=='exact' else search_ef(index,q[i],ids,int(name.split('_')[1]))
                dense_ms=(time.perf_counter()-start)*1000
                start=time.perf_counter();bm_scores=bm25.scores(task['query']);bm_ids=ranking(bm_scores,50)
                bm25_ms=(time.perf_counter()-start)*1000
                start=time.perf_counter();fused=rrf(bm_ids,dense_ids);hybrid=ranking(fused,30)
                fuse_ms=(time.perf_counter()-start)*1000
                row=dict(query_id=task['id'],group=task['group'],backend=name,repeat=repeat,position=position,
                    dense_ms=dense_ms,bm25_ms=bm25_ms,fuse_ms=fuse_ms,
                    cached_hybrid_ms=(time.perf_counter()-pipeline_start)*1000,scope='cached query, not online',status='completed')
                all_rows.append(row)
                if repeat==0:
                    boundary=float((x@q[i])[ids.index(dense_ids[-1])]) if name=='exact' else None
                    quality.append(dict(query_id=task['id'],group=task['group'],backend=name,
                        dense_ids=dense_ids,dense_scores=scores,bm25_ids=bm_ids,hybrid_ids=hybrid,
                        hybrid_scores=[fused[a] for a in hybrid],effective_k=len(dense_ids),cutoff_score=boundary,
                        cutoff_ties=(int(np.count_nonzero(np.isclose(x@q[i],boundary,atol=1e-7,rtol=0)))-1 if name=='exact' else None)))
                if args.online:
                    begin=time.perf_counter()
                    try:
                        response=call(dense['base_url'],'/api/embed',dict(model=dense['model'],input=[task['query']],truncate=False,keep_alive='10m'))
                        v,_=normalize_vectors(response['embeddings']);encode_ms=(time.perf_counter()-begin)*1000
                        start=time.perf_counter();di,ds=exact(v[0]) if name=='exact' else search_ef(index,v[0],ids,int(name.split('_')[1]));dm=(time.perf_counter()-start)*1000
                        start=time.perf_counter();bi=ranking(bm25.scores(task['query']),50);bm=(time.perf_counter()-start)*1000
                        start=time.perf_counter();hi=ranking(rrf(bi,di),30);fm=(time.perf_counter()-start)*1000
                        online.append(dict(query_id=task['id'],backend=name,repeat=repeat,status='completed',
                            encode_ms=encode_ms,dense_ms=dm,bm25_ms=bm,fuse_ms=fm,online_ms=(time.perf_counter()-begin)*1000,
                            vector_max_abs_difference=float(np.max(np.abs(v[0]-q[i]))),
                            same_exact_top50_as_cache=exact(v[0])[0]==exact(q[i])[0],
                            dense_ids=di,hybrid_ids=hi,usage={k:r for k,r in response.items() if k!='embeddings'}))
                    except Exception as exc:
                        online.append(dict(query_id=task['id'],backend=name,repeat=repeat,status='failed',
                            elapsed_ms=(time.perf_counter()-begin)*1000,error=type(exc).__name__+': '+str(exc)))
    for file,rows in [('timings.jsonl',all_rows),('rankings.jsonl',quality),('online_timings.jsonl',online)]:
        tmp=args.output/(file+'.tmp');tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows));tmp.replace(args.output/file)
    return quality,all_rows,online


def search_ef(index,q,ids,ef):
    index.set_ef(ef)
    return ann_search(index,q,ids)


def summarize(args,tasks,ids,quality,timings,online):
    from standalone.harness.benchmark_data import load_labels
    baseline=json.loads((args.baseline/'manifest.json').read_text())
    source=Path(baseline['config']['source']);source=source if source.is_absolute() else ROOT/source
    labels,_=load_labels(source,Path('.'),'toolbench')  # only after all search is finished
    exacts={r['query_id']:r for r in quality if r['backend']=='exact'}
    per=[]
    for row in quality:
        gold=labels[row['query_id']]
        if not gold:raise ValueError('No positive gold')
        reference=exacts[row['query_id']]
        per.append(dict(query_id=row['query_id'],group=row['group'],backend=row['backend'],
            ann_recall_at_50=len(set(row['dense_ids'])&set(reference['dense_ids']))/len(reference['dense_ids']),
            coverage=len(gold&set(ids))/len(gold),dense=metrics(row['dense_ids'],gold),hybrid=metrics(row['hybrid_ids'],gold)))
    summary=[]
    backends=sorted({r['backend'] for r in per})
    for group in ['ALL','toolbench/G1','toolbench/G2','toolbench/G3']:
        for backend in backends:
            rows=[r for r in per if r['backend']==backend and (group=='ALL' or r['group']==group)]
            times=[r for r in timings if r['backend']==backend and (group=='ALL' or r['group']==group)]
            result=dict(group=group,backend=backend,queries=len(rows),timing_samples=len(times),
                ann_recall_at_50=float(np.mean([r['ann_recall_at_50'] for r in rows])),
                coverage=float(np.mean([r['coverage'] for r in rows])))
            for mode in ['dense','hybrid']:
                result[mode]={k:float(np.mean([r[mode][k] for r in rows])) for k in rows[0][mode]}
            for field in ['dense_ms','cached_hybrid_ms']:
                result[field]=dict(p50=float(np.percentile([r[field] for r in times],50)),p95=float(np.percentile([r[field] for r in times],95)))
            reference=[r for r in per if r['backend']=='exact' and (group=='ALL' or r['group']==group)]
            result['hybrid_delta_recall10_pp']=100*(result['hybrid']['recall_at_10']-float(np.mean([r['hybrid']['recall_at_10'] for r in reference])))
            result['hybrid_delta_all10_pp']=100*(result['hybrid']['all_relevant_at_10']-float(np.mean([r['hybrid']['all_relevant_at_10'] for r in reference])))
            result['exploratory_threshold_pass']=result['ann_recall_at_50']>=.98 and result['hybrid_delta_recall10_pp']>=-1
            summary.append(result)
    save(args.output/'per_query_metrics.json',per)
    online_summary=[]
    for backend in sorted({r['backend'] for r in online}):
        attempted=[r for r in online if r['backend']==backend]
        done=[r for r in attempted if r['status']=='completed']
        online_summary.append(dict(backend=backend,attempted=len(attempted),completed=len(done),
            failed=len(attempted)-len(done),
            online_p50_ms=float(np.percentile([r['online_ms'] for r in done],50)) if done else None,
            online_p95_ms=float(np.percentile([r['online_ms'] for r in done],95)) if done else None,
            changed_exact_top50=sum(not r['same_exact_top50_as_cache'] for r in done),
            note='actual encoding requests; reload/cold-start time retained, not a certified warmed benchmark'))
    save(args.output/'summary.json',dict(scope='small development pilot, no formal significance or ANN adoption claim',
        groups=summary,online_summary=online_summary,online_attempts=len(online),online_failures=sum(r['status']=='failed' for r in online),
        quantile_method='numpy percentile linear',failure_note='offline search fails closed; no partial quality table is presented'))
    lines=['# Exact cosine vs HNSW 小型development試驗','',
        f'同一BGE-M3文件／query向量；工具N={len(ids)}，獨立query={len(tasks)}，每組{args.repeats}輪交錯計時。',
        '模型固定bge-m3:latest，不進行原提案Qwen選型。A3/A4不在本次範圍。', '',
        '| 組別 | 後端 | ANN R@50 | Dense R@10 | Hybrid R@10 | Hybrid Δ pp | Hybrid All@10 | 索引p50 ms | 索引p95 ms |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        lines.append(f'| {r["group"]} | {r["backend"]} | {100*r["ann_recall_at_50"]:.2f}% | {100*r["dense"]["recall_at_10"]:.2f}% | {100*r["hybrid"]["recall_at_10"]:.2f}% | {r["hybrid_delta_recall10_pp"]:+.2f} | {100*r["hybrid"]["all_relevant_at_10"]:.2f}% | {r["dense_ms"]["p50"]:.4f} | {r["dense_ms"]["p95"]:.4f} |')
    lines += ['', '完整Recall@5/15/30、nDCG、coverage與cached Hybrid時間見summary.json；所有原始排名與計時已保存。',
        '這是小樣本探索，不因ef掃描或三輪計時增加獨立樣本數；不產生正式採用結論或family CI。',
        '預設時間使用快取query向量，只比較純索引及cached pipeline，不含Ollama編碼，不能當成線上加速比。',
        '兩個後端同時載入完整矩陣及索引，未做隔離RSS；hnsw.bin／matrix大小與build/load時間見index_manifest.json。',
        '若指定--online，另存實際重編碼的online_timings.jsonl（含向量漂移與失敗）；不與cache品質混算。',
        '精確邊界同分用ID決定；HNSW只能排序返回集合，cutoff同分造成的鄰居差異另存rankings。']
    (args.output/'report.md').write_text('\n'.join(lines)+'\n')
    print('Report:',args.output/'report.md')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['smoke','pilot','all'],nargs='?',default='all')
    parser.add_argument('--baseline',type=Path,default=ROOT/'results/strong_baseline_bge_m3')
    parser.add_argument('--output',type=Path,default=ROOT/'results/ann_pilot_bge_m3')
    parser.add_argument('--per-group',type=int,default=5)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--online',action='store_true',help='Also re-embed each method/query/repeat; default 180 extra requests')
    args=parser.parse_args()
    if args.per_group<1 or args.repeats<1:parser.error('per-group and repeats must be positive')
    args.output.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (args.output/'.lock').open('w') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('Output is locked by another pilot')
        try:
            from threadpoolctl import threadpool_limits,threadpool_info
            import hnswlib
            with threadpool_limits(limits=1):
                save(args.output/'environment.json',dict(python=sys.version,platform=platform.platform(),blas=threadpool_info()))
                if args.stage in ['all','smoke']:smoke(args.output)
                if args.stage in ['all','pilot']:
                    tasks,docs,ids,x,dense,frozen=load_input(args)
                    q=embeddings(args,tasks,dense)
                    quality,timings,online=compare(args,tasks,docs,ids,x,q,dense,frozen)
                    summarize(args,tasks,ids,quality,timings,online)
        except Exception as exc:
            save(args.output/'blocked.json',dict(at=datetime.now().astimezone().isoformat(),status='blocked',
                 error=type(exc).__name__+': '+str(exc),note='No synthetic fallback replaces hnswlib or Ollama'))
            print(type(exc).__name__+': '+str(exc),file=sys.stderr);raise SystemExit(2)


if __name__=='__main__':main()
