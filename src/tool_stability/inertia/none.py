"""src/tool_stability/inertia/none.py — No-inertia baseline.

STATUS: DONE
Explicit no-op controller: pick the locally optimal tool each step (argmax of raw
scores). This is the control condition for every inertia experiment.
"""
from __future__ import annotations

from .base import InertiaController


class NoInertia(InertiaController):
    name = "none"

    def adjust(self, scores: dict[str, float], history: list[str], **ctx) -> dict[str, float]:
        return dict(scores)
