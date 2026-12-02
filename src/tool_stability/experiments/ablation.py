"""src/tool_stability/experiments/ablation.py — Inertia ablation harness.

STATUS: DONE (simulation) / PARTIAL (live BFCL per-step scores pending)
Ties inertia (Step 1) + stability metrics (Step 2) into a runnable RQ2 experiment:
given a stream of per-step candidate scores (the selector's preference at each step),
simulate tool selection under each inertia policy and report the resulting trajectory
and tool-switching rate.

`step_scores` is a list of {tool: score} — one dict per decision step. These can be
synthetic, or later sourced from real BFCL per-step model scores. `transition_fn` (for
graph_aware) comes from inertia.chain_transition_provider / neo4j_transition_provider.
"""
from __future__ import annotations

from typing import Callable

from ..inertia import make_inertia
from ..evaluation.stability import tool_switching_rate, cross_run_stability


def simulate(step_scores: list[dict[str, float]], inertia_cfg,
             transition_fn: Callable[[str, str], float] | None = None) -> dict:
    """Run one policy over the score stream. Returns trajectory + switching rate."""
    ctrl = make_inertia(inertia_cfg)
    history: list[str] = []
    traj: list[str] = []
    for scores in step_scores:
        kw = {"transition_fn": transition_fn} if transition_fn else {}
        choice = ctrl.select(scores, history, **kw)
        if choice is None:
            continue
        traj.append(choice)
        history.append(choice)
    return {"policy": ctrl.name, "trajectory": traj,
            "switching_rate": round(tool_switching_rate(traj), 4)}


def run_inertia_ablation(step_scores: list[dict[str, float]], inertia_cfgs: list,
                         transition_fn: Callable[[str, str], float] | None = None) -> list[dict]:
    """Run every inertia config over the same score stream (RQ2 ablation)."""
    return [simulate(step_scores, cfg, transition_fn) for cfg in inertia_cfgs]


def repeated_run_stability(step_scores_runs: list[list[dict[str, float]]], inertia_cfg,
                           transition_fn: Callable[[str, str], float] | None = None) -> dict:
    """Run a policy across repeated score streams of the SAME task (RQ5) and report
    cross-run stability of the resulting trajectories."""
    trajs = [simulate(r, inertia_cfg, transition_fn)["trajectory"] for r in step_scores_runs]
    return cross_run_stability(trajs)
