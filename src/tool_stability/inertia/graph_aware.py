"""src/tool_stability/inertia/graph_aware.py — Graph-aware invocation inertia (RQ4).

STATUS: DONE (logic) / graph source pluggable
Generalizes inertia from "repeat the SAME tool" to "prefer the tool the dependency
graph says comes NEXT". Candidates reachable from the last tool via CHAIN_TO get a
bonus proportional to the (normalized) transition weight:

    bonus(c) = strength * transition(last, c)          c != last
    bonus(last) = strength * self_weight                (optional self-inertia)

The transition weights come from a `transition_fn(src, dst) -> [0,1]` callable so the
controller is unit-testable without a live DB. `chain_transition_provider()` builds
one from CHAIN_TO support; `neo4j_transition_provider()` pulls it from Aura.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Callable

from .base import InertiaController, normalize


class GraphAwareInertia(InertiaController):
    name = "graph_aware"

    def __init__(self, strength: float = 0.3, self_weight: float = 0.5,
                 transition_fn: Callable[[str, str], float] | None = None):
        self.strength = strength
        self.self_weight = self_weight
        self.transition_fn = transition_fn or (lambda s, d: 0.0)

    def adjust(self, scores: dict[str, float], history: list[str], **ctx) -> dict[str, float]:
        adj = normalize(scores)
        if not history:
            return adj
        last = history[-1]
        fn = ctx.get("transition_fn", self.transition_fn)
        for c in adj:
            if c == last:
                adj[c] += self.strength * self.self_weight
            else:
                w = max(0.0, min(1.0, fn(last, c)))
                if w > 0:
                    adj[c] += self.strength * w
        return adj


def chain_transition_provider(edges: dict[tuple[str, str], float]) -> Callable[[str, str], float]:
    """Build a transition_fn from CHAIN_TO edges {(src,dst): support}.
    Support is normalized per source so weights land in [0,1]."""
    out_max: dict[str, float] = defaultdict(float)
    for (s, _d), w in edges.items():
        out_max[s] = max(out_max[s], w)

    def fn(src: str, dst: str) -> float:
        w = edges.get((src, dst), 0.0)
        m = out_max.get(src, 0.0)
        return (w / m) if m > 0 else 0.0

    return fn


def neo4j_transition_provider(uri: str, auth: tuple[str, str]):
    """Pull CHAIN_TO support from Neo4j Aura and return a transition_fn.
    (Mirrors graph source used by bfcl_graphrag/build_bfcl_graph.py.)"""
    from neo4j import GraphDatabase  # local import: optional dependency

    edges: dict[tuple[str, str], float] = {}
    driver = GraphDatabase.driver(uri, auth=auth)
    try:
        with driver.session() as s:
            q = "MATCH (a:Tool)-[e:CHAIN_TO]->(b:Tool) RETURN a.name AS s, b.name AS d, e.support AS w"
            for r in s.run(q):
                if r["s"] and r["d"]:
                    edges[(r["s"], r["d"])] = float(r["w"] or 0.0)
    finally:
        driver.close()
    return chain_transition_provider(edges)
