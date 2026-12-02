"""src/tool_stability/adapters/base.py — Benchmark adapter interface.

STATUS: DONE
A benchmark adapter exposes any benchmark to the framework as three things:

    load_tasks()  -> [{"id", "query", "gold": set[str], "candidates": list[str]}]
    tool_pool()   -> {tool_id: {"name", "description", ...}}
    graph_edges() -> {"co_occurs": {(a,b): w}, "chain_to": {(a,b): w}}

With these, the shared retrieval / graph / metrics / inertia stack runs unchanged
across benchmarks (BFCL, StableToolBench, ...).
"""
from __future__ import annotations


class BenchmarkAdapter:
    name = "base"

    def load_tasks(self) -> list[dict]:
        raise NotImplementedError

    def tool_pool(self) -> dict[str, dict]:
        raise NotImplementedError

    def graph_edges(self) -> dict:
        return {"co_occurs": {}, "chain_to": {}}
