"""Offline checks for relevance metrics, label isolation, and real adapter shapes."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import evaluate, make_request
from benchmark_data import BM25Index, load_inputs, load_labels, metrics


class BenchmarkTests(unittest.TestCase):
    def test_metrics_multi_tool_and_missing_candidate(self):
        values = metrics(['wrong', 'a', 'other'], {'a', 'b'})
        self.assertEqual(values['hit_at_1'], 0)
        self.assertEqual(values['mrr'], 0.5)
        self.assertEqual(values['recall_at_15'], 0.5)
        self.assertEqual(values['all_gold_at_15'], 0)
        self.assertEqual(metrics([], {'a'})['recall_at_1'], 0)
        with self.assertRaises(ValueError):
            metrics(['a', 'a'], {'a'})

    def test_bm25_deterministic_and_restricted(self):
        index = BM25Index({'b': {'description': 'weather sunshine'}, 'a': {'description': 'refund order'}})
        self.assertEqual(index.rank('refund'), ['a', 'b'])
        self.assertEqual(index.rank('no_match'), ['a', 'b'])
        self.assertEqual(index.rank('refund', ['b']), ['b'])

    def test_loaders_do_not_expose_labels_or_arguments(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'possible_answer').mkdir()
            for split in ('G1', 'G2', 'G3'):
                (root / f'{split}_instruction.json').write_text(json.dumps([{'query_id': 1, 'query': 'public query',
                    'api_list': [{'tool_name': 'T', 'api_name': 'a', 'api_description': 'public description'}],
                    'relevant APIs': [['SECRET_GOLD', 'label']]}]))
            for category in ('multiple', 'parallel_multiple'):
                name = f'BFCL_v4_{category}.json'
                (root / name).write_text(json.dumps({'id': category + '_0',
                    'question': [[{'role': 'user', 'content': 'public query'}]],
                    'function': [{'name': 'public.fn', 'description': 'public description'}],
                    'path': ['SECRET_GOLD']}))
                (root / 'possible_answer' / name).write_text(json.dumps({'id': category + '_0',
                    'ground_truth': [{'SECRET_GOLD': {'secret_argument': ['secret_value']}}]}))
            tasks, pools, _, _ = load_inputs(root, root)
            self.assertNotIn('SECRET_GOLD', json.dumps([tasks, pools]))
            labels, _ = load_labels(root, root)
            self.assertEqual(labels['bfcl:multiple_0'], {'SECRET_GOLD'})
            self.assertEqual(len(tasks), 5)
            # Selecting a dataset must not depend on the other checkout existing.
            tb_tasks, tb_pool, tb_files, _ = load_inputs(root, root / 'absent', 'toolbench')
            tb_labels, _ = load_labels(root, root / 'absent', 'toolbench')
            self.assertEqual(len(tb_tasks), 3)
            self.assertEqual(set(tb_pool), {'toolbench'})
            self.assertEqual(len(tb_files), 3)
            self.assertEqual(set(tb_labels), {t['id'] for t in tb_tasks})
            bf_tasks, bf_pool, _, _ = load_inputs(root / 'absent', root, 'bfcl')
            bf_labels, _ = load_labels(root / 'absent', root, 'bfcl')
            self.assertEqual(len(bf_tasks), 2)
            self.assertEqual(set(bf_pool), {'bfcl'})
            self.assertEqual(set(bf_labels), {t['id'] for t in bf_tasks})
            with self.assertRaises(ValueError):
                load_inputs(root, root, 'typo')

    def test_request_mapping_and_clipping(self):
        request, mapping = make_request('query', {'b': {'description': '123456'}, 'a': {'description': 'xyz'}}, 3)
        self.assertEqual(mapping, {'t000': 'a', 't001': 'b'})
        self.assertEqual(request['questions']['tool']['criteria']['t001'], 'b: 123')
        self.assertNotIn('gold', request)

    def test_failure_denominator_and_baseline_independence(self):
        with tempfile.TemporaryDirectory() as directory:
            jobs = [{'key': 'a/given', 'task_id': 'a', 'group': 'test', 'mode': 'given', 'baseline': ['correct']},
                    {'key': 'b/given', 'task_id': 'b', 'group': 'test', 'mode': 'given', 'baseline': ['correct']}]
            rows = [{'key': 'a/given', 'status': 'completed', 'ranking': ['correct']},
                    {'key': 'b/given', 'status': 'failed'}]
            result = evaluate(rows, {'a': {'correct'}, 'b': {'correct'}}, jobs, Path(directory))
            scores = {r['method']: r['hit_at_1'] for r in result['summary']}
            self.assertEqual(scores, {'bm25': 1, 'laya': 0.5})
            self.assertEqual(result['failed_jobs'], 1)


if __name__ == '__main__':
    unittest.main()
