"""Offline contract and real HTTP fault-injection tests for the harness."""
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cli
from support import run_lock
from worker import build_episode_graph, run_episode
from langgraph.checkpoint.sqlite import SqliteSaver

TASK = {'id':'chain', 'goal':'Complete a two-step workflow.', 'initial':[], 'target':['done'],
        'tools':{'a':{'description':'Get id','requires':[],'adds':['id']},
                 'b':{'description':'Finish','requires':['id'],'adds':['done']}}}


class Handler(BaseHTTPRequestHandler):
    fail_second = False
    malformed = False
    slow = False
    calls = 0
    ready = True
    block_second = False
    blocked = threading.Event()
    release = threading.Event()

    def log_message(self, *_):
        pass

    def do_GET(self):
        self.send_response(200); self.end_headers()
        self.wfile.write(json.dumps({'status':'ok' if Handler.ready else 'loading',
            'loaded':['english'] if Handler.ready else [], 'device':'cpu'}).encode())

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        Handler.calls += 1
        if Handler.block_second and Handler.calls == 2:
            Handler.blocked.set()
            Handler.release.wait(10)
        if Handler.fail_second and Handler.calls == 2:
            self.send_error(503); return
        if Handler.slow:Handler.release.wait(3)
        options = request['questions']['next_tool']['criteria']
        chosen = 'b' if 'id' in request['state']['observed_facts'] else 'a'
        result = {'answers':{'next_tool':{'choice':chosen,'probabilities':{
            k: float(k == chosen) for k in options}}}, 'usage':{'input_tokens':10},
            'routing':{'repo':'fixture'}}
        if Handler.malformed:result=[]
        self.send_response(200); self.end_headers()
        try:self.wfile.write(json.dumps(result).encode())
        except BrokenPipeError:pass


class HarnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True);cls.thread.start()
        cls.url=f'http://127.0.0.1:{cls.server.server_port}'

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown();cls.server.server_close();cls.thread.join()

    def setUp(self):
        Handler.calls=0;Handler.fail_second=False;Handler.ready=True
        Handler.malformed=False;Handler.slow=False
        Handler.block_second=False;Handler.blocked.clear();Handler.release.clear()

    def suite(self):
        return {'name':'fixture','dataset':'tasks.jsonl','service_url':self.url,'max_steps':4,
                'variants':1,'seed':42,'request_timeout_seconds':2,'policies':[{'id':'none','name':'none'}]}

    def test_rejects_bad_suite_and_paths(self):
        for field,value in [('max_steps',True),('variants',1.5),('request_timeout_seconds',0),
                            ('name','../outside'),('service_url','https://example.com')]:
            suite=self.suite();suite[field]=value
            with self.subTest(field=field), self.assertRaises(ValueError):
                cli.validate_suite(suite,[TASK])
        bad=self.suite();bad['policies'][0]['id']='../escape'
        with self.assertRaises(ValueError):cli.validate_suite(bad,[TASK])
        bad=self.suite();bad['policies']=[{'id':'bad','name':'fixed','strength':True}]
        with self.assertRaises(ValueError):cli.validate_suite(bad,[TASK])

    def test_preflight_exits_nonzero_when_service_not_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'tasks.jsonl').write_text(json.dumps(TASK)+'\n')
            (root/'suite.json').write_text(json.dumps(self.suite()));Handler.ready=False
            process=subprocess.run([sys.executable,str(ROOT/'cli.py'),'preflight','--suite',str(root/'suite.json')],capture_output=True)
            self.assertNotEqual(process.returncode,0)

    def test_checkpoint_resume_does_not_repeat_committed_step(self):
        with tempfile.TemporaryDirectory() as tmp, SqliteSaver.from_conn_string(':memory:') as saver:
            graph=build_episode_graph(saver);Handler.fail_second=True
            args=(graph,TASK,{'id':'none','name':'none'},4,self.url,2,str(Path(tmp)/'events.jsonl'),'thread')
            with self.assertRaises(Exception):run_episode(*args,1)
            self.assertEqual(graph.get_state({'configurable':{'thread_id':'thread'}}).values['history'],['a'])
            result=run_episode(*args,2)
            self.assertEqual(result['trajectory'],['a','b']);self.assertTrue(result['success'])
            self.assertEqual(Handler.calls,3)
            recovered=run_episode(*args,3)
            self.assertEqual(recovered['trajectory'],['a','b']);self.assertEqual(Handler.calls,3)

    def test_initially_complete_and_no_eligible_never_call_model(self):
        with tempfile.TemporaryDirectory() as tmp, SqliteSaver.from_conn_string(':memory:') as saver:
            graph=build_episode_graph(saver)
            for kind in ('complete','blocked'):
                task=copy.deepcopy(TASK)
                if kind=='complete':task['initial']=['done']
                else:task['tools']['a']['requires']=['missing']
                result=run_episode(graph,task,{'id':'none','name':'none'},4,self.url,2,str(Path(tmp)/'events'),kind,1)
                self.assertEqual(result['trajectory'],[])
                self.assertEqual(result['success'],kind=='complete')
            self.assertEqual(Handler.calls,0)

    def test_lock_and_report_denominators(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with run_lock(root), self.assertRaises(RuntimeError):
                with run_lock(root):pass
            db=cli.init_db(root/'harness.sqlite')
            for index,status in enumerate(('completed','failed_infra','invalid_output','timed_out','pending')):
                result={'success':True,'steps':[],'switching_rate':0} if status=='completed' else None
                db.execute('INSERT INTO episodes VALUES(?,?,?,?,?,?,?,?,?,?,?)',
                    (str(index),'job','task',0,'none',status,1,json.dumps(result) if result else None,None,'now',index))
            db.commit();result=cli.report(root,db)['policies']['none']
            self.assertEqual(result['overall_pass_rate'],.2)
            self.assertEqual(result['conditional_task_success_rate'],1)
            for key in ('infrastructure_failures','invalid_outputs','timed_out','unfinished_episodes'):
                self.assertEqual(result[key],1)
            db.close()

    def test_disk_checkpoint_survives_process_kill(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'tasks.jsonl').write_text(json.dumps(TASK)+'\n')
            (root/'suite.json').write_text(json.dumps(self.suite()))
            run=root/'run';Handler.block_second=True
            process=subprocess.Popen([sys.executable,str(ROOT/'cli.py'),'run','--suite',str(root/'suite.json'),
                '--output',str(run)],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
            try:
                self.assertTrue(Handler.blocked.wait(8),'worker did not reach second request')
                process.kill();process.wait(timeout=5)
            finally:
                if process.poll() is None:process.kill();process.wait()
                Handler.release.set()
                process.stderr.close()
            resumed=subprocess.run([sys.executable,str(ROOT/'cli.py'),'resume',str(run)],capture_output=True,text=True)
            self.assertEqual(resumed.returncode,0,resumed.stderr)
            result=json.loads((run/'episodes.jsonl').read_text())
            self.assertEqual(result['trajectory'],['a','b'])
            self.assertEqual(result['attempt'],2)
            self.assertEqual(Handler.calls,3)
            events=[json.loads(line) for line in (run/'episodes/none/variant_0/chain/events.jsonl').read_text().splitlines()]
            self.assertEqual([e['selected_tool'] for e in events if e['type']=='step'],['a','b'])

    def test_cli_malformed_response_and_http_timeout_classification(self):
        for mode in ('malformed','slow'):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);(root/'tasks.jsonl').write_text(json.dumps(TASK)+'\n')
                suite=self.suite();suite['request_timeout_seconds']=1
                (root/'suite.json').write_text(json.dumps(suite))
                Handler.malformed=mode=='malformed';Handler.slow=mode=='slow'
                Handler.release.clear()
                process=subprocess.run([sys.executable,str(ROOT/'cli.py'),'run','--suite',str(root/'suite.json'),
                    '--output',str(root/'run')],capture_output=True,text=True)
                Handler.release.set()
                self.assertEqual(process.returncode,0,process.stderr)
                report=json.loads((root/'run/report.json').read_text())
                group=report['policies']['none']
                self.assertEqual(group['overall_pass_rate'],0)
                self.assertEqual(group['completed_episodes'],0)
                self.assertEqual(group['invalid_outputs'] if mode=='malformed' else group['timed_out'],1)
                self.assertEqual(report['all_attempts_usage']['requests'],1)
                self.assertEqual(report['all_attempts_usage']['responses'],1 if mode=='malformed' else 0)
                self.assertTrue((root/'run/source_snapshot/standalone/harness/cli.py').is_file())
                time.sleep(.05)

    def test_fixed_state_labels_and_order_sensitive_hash(self):
        from diagnostics import fixed_cases, context, request_hash
        cases=fixed_cases([TASK],4)
        self.assertEqual([c['acceptable_actions'] for c in cases],[['a'],['b']])
        for case in cases:
            self.assertNotIn('target',context(case,'current'))
        self.assertNotEqual(request_hash({'criteria':{'a':'A','b':'B'}}),
                            request_hash({'criteria':{'b':'B','a':'A'}}))

    def test_cli_run_resume_and_snapshot_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'tasks.jsonl').write_text(json.dumps(TASK)+'\n')
            (root/'suite.json').write_text(json.dumps(self.suite()))
            run=root/'run'
            def command(*args):
                return subprocess.run([sys.executable,str(ROOT/'cli.py'),*map(str,args)],capture_output=True,text=True)
            first=command('run','--suite',root/'suite.json','--output',run)
            self.assertEqual(first.returncode,0,first.stderr)
            self.assertEqual(Handler.calls,2)
            self.assertEqual(command('resume',run).returncode,0)
            self.assertEqual(Handler.calls,2)
            self.assertEqual(len((run/'episodes.jsonl').read_text().splitlines()),1)
            suite=json.loads((run/'suite.resolved.json').read_text());suite['max_steps']=99
            (run/'suite.resolved.json').write_text(json.dumps(suite))
            self.assertNotEqual(command('resume',run).returncode,0)
            self.assertNotEqual(command('report',root/'nonexistent').returncode,0)


if __name__=='__main__':unittest.main()
