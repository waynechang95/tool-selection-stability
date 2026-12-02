"""src/tool_stability/evaluation/stability.py — Trajectory stability metrics (RQ2/RQ5).

STATUS: DONE
Operates on tool-call *trajectories* (ordered lists of tool names) produced by the
agent runner, or extracted from a BFCL result entry's `inference_log`.

Metrics
-------
- tool_switching_rate(traj)           : fraction of adjacent steps that change tool (RQ2)
- sequence_similarity(a, b)           : order-aware (normalized LCS) in [0,1]
- set_similarity(a, b)                : order-agnostic Jaccard on tool sets
- cross_run_stability(runs)           : variance across repeated runs (RQ5)
- trajectory_from_bfcl_log(entry)     : bridge to the completed BFCL work
"""
from __future__ import annotations

import re
from statistics import mean, pstdev


def tool_switching_rate(traj: list[str]) -> float:
    """Fraction of step-to-step transitions where the tool changes. Lower = more stable."""
    if len(traj) < 2:
        return 0.0
    switches = sum(1 for a, b in zip(traj, traj[1:]) if a != b)
    return switches / (len(traj) - 1)


def _lcs_len(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def sequence_similarity(a: list[str], b: list[str]) -> float:
    """Order-aware similarity = LCS length / longer length. 1.0 = identical order."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return _lcs_len(a, b) / max(len(a), len(b))


def set_similarity(a: list[str], b: list[str]) -> float:
    """Order-agnostic Jaccard over the set of tools used."""
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def cross_run_stability(runs: list[list[str]]) -> dict:
    """Stability across repeated runs of the SAME task (RQ5).
    High mean_pairwise_similarity + few unique_trajectories = stable/reproducible."""
    runs = [r for r in runs if r is not None]
    if not runs:
        return {"n_runs": 0}
    pairs = [sequence_similarity(x, y)
             for i, x in enumerate(runs) for y in runs[i + 1:]]
    switch = [tool_switching_rate(r) for r in runs]
    return {
        "n_runs": len(runs),
        "mean_pairwise_similarity": round(mean(pairs), 4) if pairs else 1.0,
        "similarity_stdev": round(pstdev(pairs), 4) if len(pairs) > 1 else 0.0,
        "unique_trajectories": len({tuple(r) for r in runs}),
        "mean_switching_rate": round(mean(switch), 4) if switch else 0.0,
    }


_CALL = re.compile(r"\s*([A-Za-z_][\w.]*)\s*\(")


def _fname(call: str) -> str | None:
    m = _CALL.match(str(call))
    return m.group(1).split(".")[-1] if m else None


def trajectory_from_bfcl_log(entry: dict) -> list[str]:
    """Extract the ordered tool-call trajectory from a BFCL result entry's
    `inference_log` (per turn -> per step -> model_response_decoded)."""
    traj: list[str] = []
    for turn in entry.get("inference_log", []) or []:
        if not isinstance(turn, dict):
            continue
        for k, steps in turn.items():
            if not k.startswith("step_"):
                continue
            for item in steps:
                if isinstance(item, dict) and item.get("model_response_decoded") is not None:
                    for call in (item["model_response_decoded"] or []):
                        nm = _fname(call)
                        if nm:
                            traj.append(nm)
    return traj
