"""Literal execution safety, pool nesting, reset, exclusions, and checker replay."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from standalone.bfcl_expanded.core import Backend, load_rows, parse_calls
from standalone.bfcl_expanded.run import reference_trajectory

parser=argparse.ArgumentParser()
parser.add_argument('--bfcl',type=Path,default=Path('../Agent/gorilla/berkeley-function-call-leaderboard'))
args=parser.parse_args()
assert parse_calls('[]')==[]
assert parse_calls('[f(a=2, b=[3])]')[0]['kwargs']=={'a':2,'b':[3]}
for text in ["[__import__('os').system('pwd')]",'[f(x=g())]','[f(**{})]','[f(x=1,x=2)]','[x for x in []]']:
    try: parse_calls(text)
    except (ValueError,SyntaxError): pass
    else: raise AssertionError('Unsafe expression accepted: '+text)
b=Backend(args.bfcl)
tasks=load_rows(args.bfcl/'bfcl_eval/data/BFCL_v4_multi_turn_base.json')
refs={r['id']:r['ground_truth'] for r in load_rows(args.bfcl/'bfcl_eval/data/possible_answer/BFCL_v4_multi_turn_base.json')}
task=tasks[0]
pools,audit=b.pools(task,[32,64],42)
assert pools==b.pools(task,[32,64],42)[0]
if '32' in pools and '64' in pools: assert set(pools['32'])<=set(pools['64'])
assert all(b.registry[a]['method'] not in task['excluded_function'] for p in pools.values() for a in p)
for t in [tasks[0],next(t for t in tasks if 'TradingBot' in t['involved_classes'])]:
    trajectory=reference_trajectory(t,refs[t['id']],b)
    result=b.check_trajectory(t,refs[t['id']],trajectory,42)
    assert result['task_success'],(t['id'],result)
    assert b.check_trajectory(t,refs[t['id']],trajectory,42)['task_success']
print('BFCL contracts passed: literal-only dispatch, pools, exclusions, two-backend replay/reset')

# Exercise the entire episode loop with scripted responses in a temporary directory.
# This is an engineering fixture, never a model capability result.
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
from standalone.bfcl_expanded import run as harness
config=json.loads((Path(__file__).resolve().parents[1]/'configs/bfcl_expanded_pool.json').read_text())
t=tasks[0]
trajectory=reference_trajectory(t,refs[t['id']],b)
script=[]
from standalone.bfcl_expanded.core import render_call
for turn in trajectory:
    script.append('['+', '.join(render_call(c) for c in turn['steps'][0]['calls'])+']')
    script.append('[]')
# Transport marker on a real call and prose at final termination must survive the full loop.
script[0] += '<tool_call|>'
script[-1] = 'The requested file operations are complete.'
class FixtureService:
    def __init__(self, config): self.index=0
    def generate(self,messages):
        content=script[self.index];self.index+=1
        return {'choices':[{'message':{'content':content},'finish_reason':'stop'}],
                'usage':{'prompt_tokens':10,'completion_tokens':3}},10,1.0
with tempfile.TemporaryDirectory() as tmp:
    a=SimpleNamespace(output=Path(tmp),bfcl=args.bfcl)
    pool=b.pools(t,[64],42)[0]['original']
    selector=harness.Selector(config,b,Path(tmp))
    with patch.object(harness,'Service',FixtureService):
        row=harness.episode(a,config,b,selector,t,'B0',pool,'fixture')
    assert row['check']['task_success'],row['check']
    assert row['status']=='completed'
    assert len(load_rows(Path(tmp)/'requests.jsonl'))==len(script)
    assert row['generation_input_tokens']==10*len(script)
print('Full episode fixture passed: multi-turn dispatch, logs, usage and checker')

# Regression: actual Gemma marker and final prose found in failed production jobs.
from standalone.bfcl_expanded.core import decode_model_response
calls, info = decode_model_response('[GorillaFileSystem__ls()]<tool_call|>')
assert calls == [{'name':'GorillaFileSystem__ls','args':[],'kwargs':{}}]
assert info['removed_terminal_markers'] == ['<tool_call|>']
assert decode_model_response('[]<tool_call|>')[1]['kind']=='end_turn'
assert decode_model_response('The search identified the requested budget analysis.')[1]['kind']=='final_text'
assert decode_model_response('Microsoft (MSFT) is currently trading.')[0]==[]
assert decode_model_response('Microsoft (MSFT) is currently trading.')[1]['kind']=='final_text'
assert decode_model_response('[f(text="<tool_call|>")]')[0][0]['kwargs']['text']=='<tool_call|>'
for bad in ['[f()] trailing prose', '[f(', '[f()]<tool_call|><tool_call|>',
            '[f(x=__import__("os"))]<tool_call|>', 'f()', 'os.system("pwd")',
            'Microsoft (MSFT)', 'Microsoft (MSFT) says Class__tool(x=1)',
            '```python\n[f()]\n```', 'Use Class__tool(x=1) now', '[]; print(1)', '']:
    try: decode_model_response(bad)
    except (ValueError,SyntaxError): pass
    else: raise AssertionError('Malformed invocation accepted: '+bad)
assert decode_model_response('[unknown()]')[0][0]['name']=='unknown'  # dispatcher must still reject
print('Gemma marker/final-text regression tests passed; malformed calls still rejected')

raw = "[GorillaFileSystem__mv(source='final_report.pdf', destination='temp')]<tool_call|>\n<|tool_call>call:GorillaFileSystem__mv(source='final_report.pdf', destination='temp')<tool_call|>"
calls, info = decode_model_response(raw)
assert len(calls)==1 and calls[0]['name']=='GorillaFileSystem__mv'
assert info['duplicate_native_block_ignored'] is True
assert info['normalized_content'].endswith(']')
assert decode_model_response('[f(x="bracket ] and <tool_call|>")]')[0][0]['kwargs']['x']=='bracket ] and <tool_call|>'
for bad in ['[f(x=1)]<tool_call|><|tool_call>call:f(x=2)<tool_call|>',
            '[f()]<tool_call|><|tool_call>call:f(); g()<tool_call|>',
            '[f()]<tool_call|><|tool_call>call:__import__("os")<tool_call|>']:
    try: decode_model_response(bad)
    except (ValueError,SyntaxError): pass
    else: raise AssertionError('Conflicting/injected duplicate accepted')
print('Gemma dual-format duplicate regression passed: exactly one call, conflicts rejected')

assert parse_calls('[f(a=true,b=false,c=null,d="true",e=[true,{"k":false}])]')[0]['kwargs']==dict(a=True,b=False,c=None,d='true',e=[True,{'k':False}])
for bad in ['[f(a=undefined)]','[f(a=eval("1"))]','[f(a=true.x)]']:
    try:parse_calls(bad)
    except (ValueError,SyntaxError):pass
    else:raise AssertionError('Nonliteral accepted')
from standalone.bfcl_expanded.run import effective_rows, terminal_result
rows=[dict(job_id='a',status='failed'),dict(job_id='a',status='completed',check={'task_success':False}),
      dict(job_id='a',status='failed'),dict(job_id='b',status='failed')]
effective={r['job_id']:r for r in effective_rows(rows)}
assert len(effective)==2 and effective['a']['status']=='completed'
terminal=terminal_result(dict(job_id='a',status='failed',error='output_truncated'),[
    dict(job_id='a',response={'usage':{'prompt_tokens':100,'completion_tokens':2048}})])
assert terminal['status']=='completed' and terminal['check']['task_success'] is False
assert terminal['generation_output_tokens']==2048
print('JSON literal compatibility and terminal/resume accounting tests passed')

# End-to-end resume: truncated generation is a scored failure, never retried to success.
class TruncatedService:
    generated=0
    def __init__(self,config):self.base='http://fixture/v1';self.model='fixture'
    def generate(self,messages):
        type(self).generated+=1
        return {'choices':[{'message':{'content':''},'finish_reason':'length'}],
                'usage':{'prompt_tokens':10,'completion_tokens':2048}},10,1.0
with tempfile.TemporaryDirectory() as tmp:
    from copy import deepcopy
    cfg=deepcopy(config);cfg['runner']['methods']=['B0'];cfg['runner']['smoke_tasks']=1
    cfg['pool']['sizes']=[32]
    p=Path(tmp)
    harness.save(p/'offline_checks.json',[dict(task_id=t['id'],valid=True)])
    harness.save(p/'preflight.json',dict(status='passed',transport=harness.transport_parameters(cfg)))
    harness.save(p/'manifest.json',dict(hash='fixture-revision'))
    a=SimpleNamespace(output=p,bfcl=args.bfcl)
    choices=b.pools(t,[32],42)[0]
    pools={t['id']:dict(pools=choices,audit={})}
    with patch.object(harness,'Service',TruncatedService), patch.object(harness,'request',return_value={'data':[{'id':'fixture'}]}):
        harness.execute(a,cfg,b,[t],pools,True)
        harness.execute(a,cfg,b,[t],pools,True)
    records=load_rows(p/'episodes.jsonl')
    assert len(records)==1 and records[0]['status']=='completed'
    assert records[0]['check']['task_success'] is False
    assert records[0]['generation_output_tokens']==2048
    assert TruncatedService.generated==1
    assert json.loads((p/'smoke_gate.json').read_text())['passed']
print('Resume integration passed: terminal model failures counted once, no repeated inference')

# Actual tokenizer regression for long histories: only_second cannot trim an oversized first sequence.
from standalone.bfcl_expanded.run import prepare_reranker_query
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(config['reranker']['local_path'],local_files_only=True)
short='Find the next tool for the current user request.'
effective,audit=prepare_reranker_query(tok,short)
assert effective==short and audit['query_truncated'] is False
long='Recent tool result with many repeated observations. '*300
effective,audit=prepare_reranker_query(tok,long)
assert audit['query_original_tokens']>512 and audit['query_truncated']
assert audit['query_used_tokens']<=508
batch=tok([effective,effective],['Tool description.','Tool description. '*300],
          padding=True,truncation='only_second',max_length=512,return_tensors='pt')
assert batch['input_ids'].shape[1]<=512
assert prepare_reranker_query(tok,long)[0]==effective
print('Actual-tokenizer overflow regression passed; short inputs unchanged and long pairs fit 512')

# A native opening marker is a start signal, not a stop signal.
from standalone.bfcl_expanded.run import transport_parameters
from standalone.bfcl_expanded.core import decode_assistant_message,EmptyAssistantResponse
assert transport_parameters(config)['stop']==['<tool_call|>']
with patch.object(harness.Service,'count_tokens',return_value=10):
    captured=[]
    def wire_fixture(url,payload,config,timeout=120):
        captured.append(payload)
        # Reproduce the bad transport's reason-only response if the opening is stopped.
        content='' if '<|tool_call>' in payload.get('stop',[]) else '<|tool_call>call:VehicleControlAPI__displayCarStatus{option:<|"|>doors<|"|>}'
        return {'choices':[{'message':{'content':content,'reasoning_content':'Need to inspect doors.'},'finish_reason':'stop'}]}
    with patch.object(harness,'request',wire_fixture):
        raw,_,_=harness.Service(config).generate([{'role':'user','content':'Check doors'}])
    calls,info=decode_assistant_message(raw['choices'][0]['message'])
    assert calls==[dict(name='VehicleControlAPI__displayCarStatus',args=[],kwargs={'option':'doors'})]
    assert '<|tool_call>' not in captured[0]['stop']

calls,audit=decode_assistant_message({'content':None,'tool_calls':[{
    'type':'function','function':{'name':'VehicleControlAPI__displayCarStatus','arguments':'{"option":"fuel"}'}}]})
assert calls[0]['kwargs']=={'option':'fuel'} and audit['source']=='native_api'
for value in [{'content':'','reasoning_content':'I plan to call f().'},
              {'content':None,'reasoning_content':'<|tool_call>call:f()'}]:
    try:decode_assistant_message(value)
    except EmptyAssistantResponse:pass
    else:raise AssertionError('Reasoning-only message must not execute or end successfully')

native='<|tool_call>call:f{a:true,b:null,c:[1,{nested:<|"|>a string<|"|>}]}<tool_call|>'
calls,info=decode_model_response(native)
assert calls[0]['kwargs']==dict(a=True,b=None,c=[1,{'nested':'a string'}])
for bad in ['<|tool_call>call:f{x:__import__("os")}<tool_call|>',
            '<|tool_call>call:f{x:1,x:2}<tool_call|>',
            '<|tool_call>call:f{x:1e999}<tool_call|>',
            '<|tool_call>call:f{x:<|"|>unclosed}<tool_call|>',
            '<|tool_call>call:f() extra text<tool_call|>']:
    try:decode_model_response(bad)
    except (ValueError,SyntaxError):pass
    else:raise AssertionError('Invalid native call accepted')
print('Native-call transport/API/Gemma syntax tests passed; reasoning-only output remains a protocol failure')

# Migration only permits the specific opening-stop removal, not arbitrary experimental changes.
from copy import deepcopy
import sys
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp);a=SimpleNamespace(output=p)
    oldconfig=deepcopy(config);oldconfig['executor']['stop_sequences']=['<tool_call|>','<|tool_call>']
    old=dict(config=oldconfig,python=sys.version,packages={},sources={},model_files={},harness={},hash='old-fixture')
    harness.save(p/'manifest.json',old)
    harness.append(p/'episodes.jsonl',dict(job_id='done',status='completed',check={'task_success':True}))
    harness.append(p/'episodes.jsonl',dict(job_id='pending',status='failed',error='ValueError: Empty or non-text model response'))
    harness.migrate_results(a,config)
    assert json.loads((p/'manifest.json').read_text())['config']['executor']['stop_sequences']==['<tool_call|>']
    assert len(load_rows(p/'episodes.jsonl'))==2
    altered=deepcopy(config);altered['executor']['temperature']=1
    try:harness.migrate_results(a,altered)
    except ValueError:pass
    else:raise AssertionError('Arbitrary config change accepted')
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp);harness.save(p/'offline_checks.json',[]);harness.save(p/'preflight.json',dict(status='passed'))
    try:harness.execute(SimpleNamespace(output=p),config,b,[],{},True)
    except ValueError as exc:assert 'transport is stale' in str(exc)
    else:raise AssertionError('Old preflight must not authorize new transport')
print('Stop-fix migration retains completed results and stale-preflight gate rejects old checks')
