"""src/tool_stability/inertia/adaptive.py — Adaptive invocation inertia.

STATUS: DONE
Inertia strength scales with the model's UNCERTAINTY. When the top-1/top-2 score
gap is small (model unsure), apply strong inertia (prefer sticking); when the gap
is large (model confident), apply little inertia (let it switch).

    effective_strength = base_strength * (1 - gap)
    gap = (top1 - top2) / top1   on normalized scores, in [0, 1]
"""
from __future__ import annotations

from .base import InertiaController, normalize


class AdaptiveInertia(InertiaController):
    name = "adaptive"

    def __init__(self, base_strength: float = 0.4):
        self.base_strength = base_strength

    def _confidence_gap(self, adj: dict[str, float]) -> float:
        if len(adj) < 2:
            return 1.0
        top1, top2 = sorted(adj.values(), reverse=True)[:2]
        if top1 <= 1e-12:
            return 0.0
        return max(0.0, min(1.0, (top1 - top2) / top1))

    def adjust(self, scores: dict[str, float], history: list[str], **ctx) -> dict[str, float]:
        adj = normalize(scores)
        if not history:
            return adj
        last = history[-1]
        if last not in adj:
            return adj
        eff = self.base_strength * (1.0 - self._confidence_gap(adj))
        adj[last] += eff
        return adj
