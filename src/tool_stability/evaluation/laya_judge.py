"""src/tool_stability/evaluation/laya_judge.py — Laya System-1 Semantic Trajectory Judge.

Implements Level 3 semantic evaluation using Laya (Convai Innovations).
Evaluates whether tool switches were semantically justified or represented thrashing,
and produces a trajectory efficiency score.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from ..models.laya_client import LayaClient


class LayaTrajectoryJudge:
    """Semantic trajectory judge powered by Laya System-1 model."""

    name = "laya_judge"

    def __init__(
        self,
        client: Optional[LayaClient] = None,
        checkpoint: str = "convaiinnovations/laya",
        backend: str = "auto",
        device: str = "cpu",
    ):
        self.client = client or LayaClient(checkpoint=checkpoint, backend=backend, device=device)

    def evaluate_transitions(
        self,
        task_query: str,
        trajectory: List[str],
    ) -> List[Dict[str, Any]]:
        """Evaluate each adjacent step transition (T_{t-1} -> T_t)."""
        if len(trajectory) < 2:
            return []

        results = []
        for i in range(len(trajectory) - 1):
            prev_t = trajectory[i]
            next_t = trajectory[i + 1]
            p_justified = self.client.evaluate_transition(task_query, prev_t, next_t)
            results.append({
                "step": i + 1,
                "from_tool": prev_t,
                "to_tool": next_t,
                "is_switch": prev_t != next_t,
                "justification_score": round(p_justified, 4),
            })
        return results

    def evaluate_trajectory(
        self,
        task_query: str,
        trajectory: List[str],
    ) -> Dict[str, Any]:
        """Comprehensive evaluation of a full trajectory."""
        if not trajectory:
            return {
                "trajectory_length": 0,
                "unique_tools": 0,
                "mean_transition_justification": 1.0,
                "trajectory_efficiency_score": 0.0,
                "thrashing_probability": 0.0,
                "step_transitions": [],
            }

        step_evals = self.evaluate_transitions(task_query, trajectory)
        switches = [s for s in step_evals if s["is_switch"]]
        mean_justification = (
            sum(s["justification_score"] for s in switches) / len(switches)
            if switches else 1.0
        )

        overall = self.client.evaluate_trajectory(task_query, trajectory)

        return {
            "trajectory_length": len(trajectory),
            "unique_tools": len(set(trajectory)),
            "num_switches": len(switches),
            "mean_transition_justification": round(mean_justification, 4),
            "trajectory_efficiency_score": overall.get("trajectory_score", 3.0),
            "thrashing_probability": overall.get("thrashing_probability", 0.0),
            "judge_confidence": overall.get("confidence", 1.0),
            "step_transitions": step_evals,
        }
