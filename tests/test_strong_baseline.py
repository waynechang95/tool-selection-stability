"""Offline contracts: metrics, normalization, ties, and hybrid fusion."""
from pathlib import Path
import math
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_strong_baseline import BM25, metrics, ranking, rrf, tokenize

assert tokenize('Ｆｏｏ_BAR-baz 12') == ['foo', 'bar', 'baz', '12']
assert ranking({'b': 1, 'a': 1}) == ['a', 'b']
scores = BM25({'a': 'foo', 'b': 'bar'}).scores('foo')
assert scores['a'] > scores['b'] == 0
fused = rrf(['a', 'b'], ['b', 'c'])
assert ranking(fused) == ['b', 'a', 'c']
assert math.isclose(fused['b'], 1/62 + 1/61)
result = metrics(['a', 'c', 'd'], {'a', 'b'})
assert result['recall_at_10'] == .5
assert result['all_relevant_at_10'] == 0
assert result['hit_at_1'] == 1
assert math.isclose(result['ndcg_at_10'], 1/(1+1/math.log2(3)))
assert metrics([], {'a'})['recall_at_10'] == 0
assert metrics(['b', 'a'], {'a', 'b'})['all_relevant_at_10'] == 1
try:
    metrics(['a', 'a'], {'a'})
except ValueError:
    pass
else:
    raise AssertionError('Duplicate rankings must fail')
print('strong baseline contracts passed')
