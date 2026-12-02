"""Synthetic network fixture: durable embedding chunks, missing-only resume, RRF inputs."""
from pathlib import Path
import json
import sys
import tempfile
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from standalone.strong_baseline import run as b
from types import SimpleNamespace

tasks=[dict(id='q1',query='weather'),dict(id='q2',query='stocks')]
docs={'weather':'weather','stocks':'stocks','files':'files'}
c={'dense':dict(model='bge-m3:latest',base_url='http://fixture',digest='digest',dimension=2,batch_size=2)}
requests=[]
fail=True

def fixture(base,path,payload=None):
    if path=='/api/tags':return {'models':[{'name':'bge-m3:latest','digest':'digest'}]}
    if path=='/api/version':return {'version':'fixture'}
    if path=='/api/show':return {'details':{'family':'bert'}}
    assert path=='/api/embed' and payload['truncate'] is False
    texts=payload['input'];requests.append(texts)
    if fail and texts==['stocks']:raise ConnectionError('fixture interruption')
    return {'embeddings':[[1.,0.] if t=='weather' else [0.,1.] for t in texts]}

with tempfile.TemporaryDirectory() as tmp:
    a=SimpleNamespace(output=Path(tmp))
    with patch.object(b,'call',fixture):
        try:b.dense(a,c,tasks,docs)
        except ConnectionError:pass
        else:raise AssertionError('Expected interruption')
    assert len(b.rows_by_id(Path(tmp)/'A1.jsonl'))==1
    previous=len(requests);fail=False
    with patch.object(b,'call',fixture):b.dense(a,c,tasks,docs)
    assert requests[previous:]==[['stocks']],requests[previous:]
    assert len(b.rows_by_id(Path(tmp)/'A1.jsonl'))==2
    for q in ['q1','q2']:
        scores={'weather':2.,'stocks':1.,'files':0.}
        ids=b.ranking(scores,50)
        b.append(Path(tmp)/'A0.jsonl',dict(query_id=q,final_ids=ids,scores=[scores[n] for n in ids]))
    b.hybrid(a,c,tasks,docs)
    before=(Path(tmp)/'A2.jsonl').read_bytes()
    b.hybrid(a,c,tasks,docs)
    assert (Path(tmp)/'A2.jsonl').read_bytes()==before
    for q,row in b.rows_by_id(Path(tmp)/'A2.jsonl').items():
        assert set(row['initial_ids'])=={'A0','A1'}
        b.validate_row(row,docs)
    bad=dict(row,initial_ids=['weather'],final_ids=['stocks'],scores=[1.])
    try:b.validate_row(bad,docs,['weather'])
    except ValueError:pass
    else:raise AssertionError('Candidate mismatch accepted')
print('Embedding interruption/resume and hybrid candidate contracts passed (synthetic fixture)')
