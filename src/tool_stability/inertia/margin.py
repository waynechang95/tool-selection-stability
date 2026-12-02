"""src/tool_stability/inertia/margin.py — Switching-margin inertia.

STATUS: DONE
Keep using the last tool unless some other candidate beats it by more than `margin`
(on normalized [0,1] scores). Implemented by boosting the last tool's score by
`margin`: then a plain argmax switches only when the gap is large enough.
"""
from __future__ import annotations

from .base import InertiaController, normalize


class SwitchingMargin(InertiaController):
    name = "margin"

    def __init__(self, margin: float = 0.2):
        self.margin = margin

    def adjust(self, scores: dict[str, float], history: list[str], **ctx) -> dict[str, float]:
        adj = normalize(scores)
        if history:
            last = history[-1]
            if last in adj:
                adj[last] += self.margin
        return adj
