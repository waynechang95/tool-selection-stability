"""src/tool_stability/graph/constraints.py — Dependency-constraint strategies.

STATUS: DONE (score / backend / hard) ; G3 expansion = helper
Constraints filter the retrieved candidate set to FEASIBLE tools before selection.

Strategies (README §10 G1/G2/G3)
--------------------------------
- ScoreGate(tau)              : G2 soft — drop graph-expanded neighbors below
                                tau*max graph score (reproduces BFCL_RETRIEVAL_GATE).
- BackendRelevanceGate(...)   : the corrective gate from progress.md §6 — drop tools
                                whose owning class is not in the task's involved_classes
                                (removes cross-backend "name X is not defined" calls)
                                WITHOUT touching same-backend low-weight gold.
- HardConstraintGate(pred)    : G1 hard — drop tools whose precondition(state) is False.
- dependency_expand(...)      : G3 — add graph dependencies of kept tools.

Common interface: `.filter(candidates, **ctx) -> list[str]` (order preserved).
"""
from __future__ import annotations

from typing import Callable, Iterable


class Constraint:
    name = "constraint"

    def filter(self, candidates: list[str], **ctx) -> list[str]:
        return list(candidates)


class ScoreGate(Constraint):
    """G2 soft gate. ctx: seeds (set), graph_scores ({tool: graph_score})."""
    name = "score_gate"

    def __init__(self, tau: float = 0.15):
        self.tau = tau

    def filter(self, candidates: list[str], **ctx) -> list[str]:
        seeds = set(ctx.get("seeds", ()))
        gsc = ctx.get("graph_scores", {}) or {}
        if not gsc:
            return list(candidates)
        gmax = max(gsc.values())
        thr = self.tau * gmax
        return [c for c in candidates
                if c in seeds or gsc.get(c, 0.0) >= thr or c not in gsc]


class BackendRelevanceGate(Constraint):
    """Keep a tool only if it belongs to (at least one of) the task's involved_classes.
    Tools with unknown class are KEPT (don't over-filter). ctx: involved_classes."""
    name = "backend_gate"

    def __init__(self, tool_classes: dict[str, set[str]]):
        # tool name -> set of owning class names
        self.tool_classes = {k: set(v) for k, v in tool_classes.items()}

    def filter(self, candidates: list[str], **ctx) -> list[str]:
        involved = set(ctx.get("involved_classes", ()) or ())
        if not involved:
            return list(candidates)
        out = []
        for c in candidates:
            owners = self.tool_classes.get(c)
            if not owners or (owners & involved):
                out.append(c)
        return out


class HardConstraintGate(Constraint):
    """G1 hard precondition. pred(tool, state) -> bool; False drops the tool.
    ctx: state (any object passed to pred)."""
    name = "hard_gate"

    def __init__(self, pred: Callable[[str, object], bool]):
        self.pred = pred

    def filter(self, candidates: list[str], **ctx) -> list[str]:
        state = ctx.get("state")
        return [c for c in candidates if self.pred(c, state)]


def dependency_expand(kept: list[str], neighbors_fn: Callable[[str], Iterable[str]],
                      pool: Iterable[str] | None = None, limit: int | None = None) -> list[str]:
    """G3 expansion: append graph dependencies of kept tools (dedup, order-stable).
    neighbors_fn(tool) -> iterable of dependency tool names."""
    poolset = set(pool) if pool is not None else None
    seen = set(kept)
    out = list(kept)
    for t in kept:
        for nb in neighbors_fn(t):
            if nb in seen:
                continue
            if poolset is not None and nb not in poolset:
                continue
            out.append(nb)
            seen.add(nb)
            if limit is not None and len(out) >= limit:
                return out
    return out


def chain(*constraints: Constraint) -> Constraint:
    """Compose constraints left-to-right into one."""
    class _Chain(Constraint):
        name = "+".join(c.name for c in constraints)

        def filter(self, candidates, **ctx):
            for c in constraints:
                candidates = c.filter(candidates, **ctx)
            return candidates
    return _Chain()
