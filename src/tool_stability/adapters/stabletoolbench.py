"""src/tool_stability/adapters/stabletoolbench.py — StableToolBench / ToolBench adapter.

STATUS: DONE (retrieval+graph layer, fully offline) / execution PENDING (external)
StableToolBench = ToolBench data + a stabilized virtual API server (cached LLM-simulated
responses) + a GPT-judged "solvable pass rate".

This adapter connects the OFFLINE layers our framework needs (RQ1/RQ3) with ZERO external
dependencies, straight from ToolBench's `data/test_instruction/G{1,2,3}_instruction.json`:
  * tasks     : query + gold `relevant APIs`
  * tool_pool : union of every task's `api_list` (api_description = BM25 doc)
  * graph     : CO_OCCURS from gold APIs that co-occur in a query
                (CHAIN_TO available from DFS answer trees — see `chain_edges_from_answers`)

The END-TO-END agentic run (execution + solvable pass rate) additionally needs the
StableToolBench caching server (`BuildYourOwnRapidAPIServer/`, `my_tools_cache.tar`) and a
judge model (point it at NCHC gpt-oss-120b). That layer is intentionally NOT wired here.

Tool identity = "<tool_name>::<api_name>" (ToolBench tools are (tool, api) pairs).
"""
from __future__ import annotations

import json
import os
from collections import defaultdict

from .base import BenchmarkAdapter

SPLITS = ("G1", "G2", "G3")


def api_id(tool_name: str, api_name: str) -> str:
    return f"{tool_name}::{api_name}"


def _gold_ids(entry: dict) -> set[str]:
    out = set()
    for pair in (entry.get("relevant APIs") or entry.get("relevant_APIs") or []):
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            out.add(api_id(pair[0], pair[1]))
    return out


class StableToolBenchAdapter(BenchmarkAdapter):
    name = "stabletoolbench"

    def __init__(self, data_dir: str, splits=SPLITS):
        # data_dir = ToolBench/data  (expects test_instruction/G*_instruction.json)
        self.data_dir = data_dir
        self.splits = [s for s in splits
                       if os.path.exists(self._instr(s))]
        self._tasks: list[dict] | None = None

    def _instr(self, split: str) -> str:
        return os.path.join(self.data_dir, "test_instruction", f"{split}_instruction.json")

    def load_tasks(self) -> list[dict]:
        if self._tasks is not None:
            return self._tasks
        tasks = []
        for split in self.splits:
            for e in json.load(open(self._instr(split))):
                cands = [api_id(a.get("tool_name", ""), a.get("api_name", ""))
                         for a in e.get("api_list", [])]
                tasks.append({
                    "id": f"{split}_{e.get('query_id')}",
                    "split": split,
                    "query": e.get("query", ""),
                    "gold": _gold_ids(e),
                    "candidates": cands,
                })
        self._tasks = tasks
        return tasks

    def tool_pool(self) -> dict[str, dict]:
        pool: dict[str, dict] = {}
        for split in self.splits:
            for e in json.load(open(self._instr(split))):
                for a in e.get("api_list", []):
                    tid = api_id(a.get("tool_name", ""), a.get("api_name", ""))
                    if tid not in pool:
                        pool[tid] = {
                            "name": tid,
                            "description": a.get("api_description", "") or "",
                            "tool": a.get("tool_name", ""),
                            "api": a.get("api_name", ""),
                            "category": a.get("category_name", ""),
                        }
        return pool

    def graph_edges(self) -> dict:
        """CO_OCCURS from gold APIs co-occurring within the same query (undirected)."""
        co: dict[tuple[str, str], float] = defaultdict(float)
        for t in self.load_tasks():
            gold = sorted(t["gold"])
            for i in range(len(gold)):
                for j in range(i + 1, len(gold)):
                    co[(gold[i], gold[j])] += 1.0
        return {"co_occurs": dict(co), "chain_to": {}}

    def summary(self) -> dict:
        tasks = self.load_tasks()
        pool = self.tool_pool()
        co = self.graph_edges()["co_occurs"]
        per = defaultdict(int)
        for t in tasks:
            per[t["split"]] += 1
        return {
            "splits": dict(per),
            "n_tasks": len(tasks),
            "n_tools": len(pool),
            "n_co_occurs": len(co),
            "avg_gold": round(sum(len(t["gold"]) for t in tasks) / max(1, len(tasks)), 2),
        }


def chain_edges_from_answers(answer_dir: str) -> dict[tuple[str, str], float]:
    """CHAIN_TO from DFS answer trees (sequential tool calls). Parses
    ToolBench/data/answer/G*_answer/*.json `answer_generation.train_messages`
    assistant tool-call order. Returns {(a,b): support}. (Optional; large.)"""
    import glob
    chain: dict[tuple[str, str], float] = defaultdict(float)
    for f in glob.glob(os.path.join(answer_dir, "*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        calls: list[str] = []
        msgs = (((d.get("answer_generation") or {}).get("train_messages") or []))
        for turn in msgs:
            for m in (turn if isinstance(turn, list) else [turn]):
                if isinstance(m, dict) and m.get("role") == "assistant":
                    fc = m.get("function_call")
                    if isinstance(fc, dict) and fc.get("name"):
                        calls.append(fc["name"])
        for a, b in zip(calls, calls[1:]):
            if a != b:
                chain[(a, b)] += 1.0
    return dict(chain)


if __name__ == "__main__":
    import sys
    dd = sys.argv[1] if len(sys.argv) > 1 else "../ToolBench/data"
    a = StableToolBenchAdapter(dd)
    print(json.dumps(a.summary(), indent=2))
