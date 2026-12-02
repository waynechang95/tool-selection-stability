"""src/tool_stability/selection/laya.py — Laya System-1 Tool Selector.

Uses Laya (Convai Innovations) to score candidate tools in a single forward pass (~33ms)
and optionally applies an InertiaController before returning the selected tool.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from ..inertia import InertiaController, make_inertia
from ..models.laya_client import LayaClient


class LayaToolSelector:
    """System-1 tool selector powered by Laya."""

    name = "laya_selector"

    def __init__(
        self,
        client: Optional[LayaClient] = None,
        inertia_cfg: Any = "none",
        checkpoint: str = "convaiinnovations/laya",
        backend: str = "auto",
        device: str = "cpu",
    ):
        self.client = client or LayaClient(checkpoint=checkpoint, backend=backend, device=device)
        self.inertia: InertiaController = make_inertia(inertia_cfg)

    def score(
        self,
        task_query: str,
        candidates: Dict[str, str] | List[str],
        history: Optional[List[str]] = None,
    ) -> Dict[str, float]:
        """Compute raw candidate tool scores using Laya."""
        if not candidates:
            return {}

        hist = history or []
        state = f"Task: {task_query}\nCurrent Step: {len(hist) + 1}."
        if hist:
            state += f"\nExecuted action history: {' -> '.join(hist)}."

        return self.client.score_candidates(state, candidates)

    def select(
        self,
        task_query: str,
        candidates: Dict[str, str] | List[str],
        history: Optional[List[str]] = None,
        transition_fn: Optional[Callable[[str, str], float]] = None,
    ) -> Dict[str, Any]:
        """Score candidates, adjust scores with inertia, and select the final tool."""
        hist = history or []
        raw_scores = self.score(task_query, candidates, hist)
        if not raw_scores:
            return {"selected_tool": None, "raw_scores": {}, "adjusted_scores": {}}

        kw = {"transition_fn": transition_fn} if transition_fn else {}
        adjusted_scores = self.inertia.adjust(raw_scores, hist, **kw)
        chosen = self.inertia.select(raw_scores, hist, **kw)

        return {
            "selected_tool": chosen,
            "raw_scores": raw_scores,
            "adjusted_scores": adjusted_scores,
            "policy": self.inertia.name,
        }
