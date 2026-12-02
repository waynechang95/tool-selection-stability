"""Public benchmark inputs and isolated tool-relevance labels; no gold-derived graph."""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import re


def documents(path: Path) -> list[dict]:
    text = path.read_text(encoding='utf-8')
    try:
        value = json.loads(text)
        return value if isinstance(value, list) else [value]
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def load_inputs(toolbench: Path, bfcl: Path, dataset: str = 'all') -> tuple[list, dict, list, dict]:
    """Return public tasks, pools, source files and public schema conflict counts.

    Labels are deliberately absent from task dictionaries. Pools use only public
    tool names/descriptions, with deterministic first occurrence on conflicts.
    """
    if dataset not in {'all', 'toolbench', 'bfcl'}:
        raise ValueError('Unknown dataset')
    tasks, pools, files, conflicts = [], {}, [], {}

    def add(pool_name: str, name: str, description: str) -> None:
        pool = pools.setdefault(pool_name, {})
        tool = {'name': name, 'description': description or ''}
        if name in pool and pool[name] != tool:
            conflicts[pool_name] = conflicts.get(pool_name, 0) + 1
        pool.setdefault(name, tool)

    for split in (('G1', 'G2', 'G3') if dataset in {'all', 'toolbench'} else ()):
        path = toolbench / f'{split}_instruction.json'
        files.append(path)
        for row in documents(path):
            candidates = {}
            for tool in row['api_list']:
                name = f'{tool["tool_name"]}::{tool["api_name"]}'
                description = tool.get('api_description', '') or ''
                add('toolbench', name, description)
                candidates.setdefault(name, {'name': name, 'description': description})
            tasks.append({'id': f'toolbench:{split}:{row["query_id"]}',
                          'group': f'toolbench/{split}', 'pool': 'toolbench',
                          'query': row['query'], 'given': candidates})
    for category in (('multiple', 'parallel_multiple') if dataset in {'all', 'bfcl'} else ()):
        path = bfcl / f'BFCL_v4_{category}.json'
        files.append(path)
        for row in documents(path):
            candidates = {}
            for tool in row['function']:
                add('bfcl', tool['name'], tool.get('description', ''))
                candidates.setdefault(tool['name'], {'name': tool['name'],
                                                      'description': tool.get('description', '')})
            # Single-turn categories only: no future user turns or annotated path.
            query = '\n'.join(m['content'] for m in row['question'][0] if m['role'] == 'user')
            tasks.append({'id': f'bfcl:{row["id"]}', 'group': f'bfcl/{category}',
                          'pool': 'bfcl', 'query': query, 'given': candidates})
    if len({t['id'] for t in tasks}) != len(tasks):
        raise ValueError('Duplicate task IDs')
    return tasks, pools, files, conflicts


def load_labels(toolbench: Path, bfcl: Path, dataset: str = 'all') -> tuple[dict[str, set[str]], list[Path]]:
    """Read relevance labels only after inference; never generate arguments from gold."""
    if dataset not in {'all', 'toolbench', 'bfcl'}:
        raise ValueError('Unknown dataset')
    labels, files = {}, []
    for split in (('G1', 'G2', 'G3') if dataset in {'all', 'toolbench'} else ()):
        path = toolbench / f'{split}_instruction.json'
        files.append(path)
        for row in documents(path):
            pairs = row.get('relevant APIs', row.get('relevant_APIs', []))
            labels[f'toolbench:{split}:{row["query_id"]}'] = {f'{a}::{b}' for a, b in pairs}
    for category in (('multiple', 'parallel_multiple') if dataset in {'all', 'bfcl'} else ()):
        path = bfcl / 'possible_answer' / f'BFCL_v4_{category}.json'
        files.append(path)
        for row in documents(path):
            labels[f'bfcl:{row["id"]}'] = {name for call in row['ground_truth'] for name in call}
    return labels, files


def tokenize(text: str) -> list[str]:
    return re.findall(r'\w+', text.lower())


class BM25Index:
    """Dependency-free BM25, positive Robertson IDF, k1=1.5, b=0.75.

    This explicit baseline is not asserted identical to historical rank_bm25.
    """

    def __init__(self, pool: dict):
        self.names = sorted(pool)
        self.docs = [Counter(tokenize(name + ' ' + pool[name]['description'])) for name in self.names]
        self.lengths = [sum(doc.values()) for doc in self.docs]
        self.avg_length = sum(self.lengths) / max(1, len(self.lengths)) or 1
        df = Counter(term for doc in self.docs for term in doc)
        self.idf = {term: math.log(1 + (len(self.docs) - n + 0.5) / (n + 0.5)) for term, n in df.items()}

    def rank(self, query: str, candidates: list[str] | None = None) -> list[str]:
        allowed = set(candidates) if candidates is not None else set(self.names)
        terms = Counter(tokenize(query))
        scores = {}
        for name, doc, length in zip(self.names, self.docs, self.lengths):
            if name not in allowed:
                continue
            scores[name] = sum(count * self.idf.get(term, 0) * doc[term] * 2.5 /
                               (doc[term] + 1.5 * (0.25 + 0.75 * length / self.avg_length))
                               for term, count in terms.items() if doc[term])
        return sorted(scores, key=lambda name: (-scores[name], name))


def metrics(ranking: list[str], gold: set[str]) -> dict:
    """Tool-name relevance only: neither argument accuracy nor execution success."""
    if not gold or len(ranking) != len(set(ranking)):
        raise ValueError('Require nonempty labels and unique ranking')
    result = {'hit_at_1': float(bool(ranking) and ranking[0] in gold),
              'mrr': next((1 / (i + 1) for i, name in enumerate(ranking) if name in gold), 0.0)}
    for k in (1, 3, 5, 15):
        chosen = set(ranking[:k])
        dcg = sum(1 / math.log2(i + 2) for i, name in enumerate(ranking[:k]) if name in gold)
        ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(gold))))
        result.update({f'recall_at_{k}': len(chosen & gold) / len(gold),
                       f'all_gold_at_{k}': float(gold <= chosen), f'ndcg_at_{k}': dcg / ideal})
    return result
