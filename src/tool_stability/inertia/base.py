"""src/tool_stability/inertia/base.py — Inertia controller interface.

STATUS: DONE
Re-weights candidate tool scores using invocation history (and optionally a graph
transition function) BEFORE the final argmax, to trade local optimality for
trajectory stability. See ARCHITECTURE.md (RQ2/RQ4) for the research framing.

Contract
--------
    adjust(scores, history, **ctx) -> dict   # re-weighted scores (does not mutate input)
    select(scores, history, **ctx) -> str    # argmax of adjusted scores

`scores`  : {tool_name: raw_score}  (any real scale; normalized internally)
`history` : [tool_name, ...]        most-recent-LAST
`ctx`     : extra signals (e.g. transition_fn for graph_aware)
"""
from __future__ import annotations


def normalize(scores: dict[str, float]) -> dict[str, float]:
    """Scale scores by the top score so an inertia `strength` is query-independent
    and means "a fraction of the top score". Preserves RELATIVE gaps (unlike min-max,
    which would stretch any close call to a full [0,1] gap and defeat inertia).

    Shift to non-negative first (handles negative logits), then divide by max.
    Top score -> 1.0; all-equal -> all 1.0; all-zero -> all 0.0."""
    if not scores:
        return {}
    vals = list(scores.values())
    lo = min(vals)
    shifted = {k: (v - lo) for k, v in scores.items()} if lo < 0 else dict(scores)
    hi = max(shifted.values())
    if hi < 1e-12:
        return {k: 0.0 for k in scores}
    return {k: v / hi for k, v in shifted.items()}


class InertiaController:
    """Base controller = NO inertia (identity re-weighting)."""

    name = "base"

    def adjust(self, scores: dict[str, float], history: list[str], **ctx) -> dict[str, float]:
        return dict(scores)

    def select(self, scores: dict[str, float], history: list[str], **ctx) -> str | None:
        if not scores:
            return None
        adjusted = self.adjust(scores, history, **ctx)
        # deterministic tie-break: higher score, then lexically smaller name
        return max(adjusted, key=lambda k: (adjusted[k], _neg(k)))


def _neg(s: str):
    """Lexical tie-break helper (smaller name wins)."""
    return tuple(-ord(c) for c in s)
