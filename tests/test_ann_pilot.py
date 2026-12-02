"""Pure numeric contracts run without hnswlib; actual index validation is the smoke stage."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from standalone.ann_pilot.run import normalize_vectors,exact_search,select_queries
x,norm=normalize_vectors([[1,0],[1,0],[0,1]])
ids=['a','b','c']
order,scores=exact_search(x,x[0],ids,50)
assert order==ids and scores==[1.,1.,0.]
assert np.allclose(np.linalg.norm(x,axis=1),1)
assert exact_search(x,x[2],ids,1)[0]==['c']
for value in [np.zeros((2,3)),[[1,float('nan')]],[[float('inf'),1]],[],[1,2]]:
    try:normalize_vectors(value)
    except ValueError:pass
    else:raise AssertionError('Invalid vector accepted')
tasks=[dict(id=f'{g}:{i}',group='toolbench/'+g,query='text') for g in ['G1','G2','G3'] for i in range(8)]
selected=select_queries(tasks,2,42)
assert len(selected)==6
assert selected==select_queries(list(reversed(tasks)),2,42)
assert len({t['id'] for t in selected})==6
print('Numeric tie/N<50/invalid-vector and deterministic sampling contracts passed')

# Aggregation fixture verifies Dense/Hybrid pairing; no fabricated ANN result leaves temp dir.
import json,tempfile
from types import SimpleNamespace
from unittest.mock import patch
from standalone.ann_pilot.run import summarize
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp);baseline=p/'baseline';baseline.mkdir()
    (baseline/'manifest.json').write_text(json.dumps({'config':{'source':'unused_fixture'}}))
    tasks=[{'id':g,'group':'toolbench/'+g,'query':'fixture'} for g in ['G1','G2','G3']]
    quality=[];timings=[]
    for t in tasks:
        for backend in ['exact','hnsw_64']:
            quality.append(dict(query_id=t['id'],group=t['group'],backend=backend,
                                dense_ids=['a','b','c'],hybrid_ids=['a','b','c']))
            timings.append(dict(query_id=t['id'],group=t['group'],backend=backend,
                                dense_ms=1.,cached_hybrid_ms=2.))
    args=SimpleNamespace(output=p,baseline=baseline,repeats=1)
    with patch('standalone.harness.benchmark_data.load_labels',return_value=({t['id']:{'a'} for t in tasks},[])):
        summarize(args,tasks,['a','b','c'],quality,timings,[])
    result=json.loads((p/'summary.json').read_text())
    assert len(result['groups'])==8
    assert all(r['ann_recall_at_50']==1 and r['hybrid_delta_recall10_pp']==0 for r in result['groups'])
print('Dense/Hybrid paired-report aggregation fixture passed')
