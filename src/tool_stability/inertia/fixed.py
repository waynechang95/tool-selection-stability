"""src/tool_stability/inertia/fixed.py — Fixed invocation inertia.

STATUS: DONE
Adds a constant bonus to tools already used, so the agent resists switching unless
a new tool is clearly better. The most-recent tool gets the full `strength`;
earlier tools decay by `decay` per step of age (set decay=0 for last-tool-only).
"""
from __future__ import annotations

from .base import InertiaController, normalize


class FixedInertia(InertiaController):
    name = "fixed"

    def __init__(self, strength: float = 0.3, decay: float = 0.0):
        self.strength = strength
        self.decay = decay

    def adjust(self, scores: dict[str, float], history: list[str], **ctx) -> dict[str, float]:
        adj = normalize(scores)
        if not history:
            return adj
        # walk history most-recent-first, apply decaying bonus (keep max per tool)
        bonus: dict[str, float] = {}
        for age, tool in enumerate(reversed(history)):
            b = self.strength * (self.decay ** age if self.decay else (1.0 if age == 0 else 0.0))
            if b <= 0:
                continue
            if b > bonus.get(tool, 0.0):
                bonus[tool] = b
        for tool, b in bonus.items():
            if tool in adj:
                adj[tool] += b
        return adj
