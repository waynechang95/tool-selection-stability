"""Offline deterministic sandbox. It never executes shell commands or remote APIs."""
from __future__ import annotations

import math
import time


def validate_tasks(tasks: list[dict]) -> None:
    if not tasks:
        raise ValueError("Dataset is empty")
    ids = set()
    for task in tasks:
        if not isinstance(task.get("id"), str) or task["id"] in ids:
            raise ValueError("Task IDs must be unique strings")
        ids.add(task["id"])
        if not isinstance(task.get("goal"), str) or not task["goal"].strip():
            raise ValueError("Each task needs a goal")
        for field in ("initial", "target"):
            if not isinstance(task.get(field), list) or not all(isinstance(x, str) for x in task[field]):
                raise ValueError(f"{field} must be a list of fact names")
        if not task["target"] or not isinstance(task.get("tools"), dict) or not task["tools"]:
            raise ValueError("Task needs targets and tools")
        for name, tool in task["tools"].items():
            if not name or not isinstance(tool.get("description"), str):
                raise ValueError("Tool needs a name and description")
            for field in ("requires", "adds"):
                if not isinstance(tool.get(field), list) or not all(isinstance(x, str) for x in tool[field]):
                    raise ValueError(f"Tool {field} must be a list of fact names")


def validate_policies(policies: list[dict]) -> None:
    names = set()
    if not policies:
        raise ValueError("At least one policy is required")
    for policy in policies:
        name = policy.get("name")
        if name not in {"none", "fixed", "margin"} or name in names:
            raise ValueError("Policy names must be unique: none, fixed, margin")
        names.add(name)
        field = {"fixed": "strength", "margin": "margin"}.get(name)
        if field:
            value = policy.get(field)
            if (isinstance(value, bool) or not isinstance(value, (float, int))
                    or not math.isfinite(value) or not 0 <= value <= 1):
                raise ValueError(f"{name}.{field} must be between zero and one")


def choose(scores: dict[str, float], previous: str | None, policy: dict) -> tuple[str, dict]:
    adjusted = dict(scores)
    if previous in scores and policy["name"] == "fixed":
        adjusted[previous] += policy["strength"]
    best = min(adjusted, key=lambda key: (-adjusted[key], key))
    if previous in scores and policy["name"] == "margin":
        if scores[best] - scores[previous] <= policy["margin"]:
            best = previous
    return best, adjusted


def run_task(client, task: dict, policy: dict, max_steps: int) -> dict:
    facts = set(task["initial"])
    target = set(task["target"])
    history = []
    steps = []
    started = time.perf_counter()
    while not target <= facts and len(steps) < max_steps:
        # All policies share prerequisite masking. Completed tools remain eligible:
        # repeated calls can therefore be measured rather than hidden by masking.
        eligible = {name: tool for name, tool in task["tools"].items()
                    if set(tool["requires"]) <= facts}
        if not eligible:
            break
        state = {"goal": task["goal"], "observed_facts": sorted(facts),
                 "history": list(history), "last_observation": steps[-1]["observation"] if steps else None,
                 "remaining_steps": max_steps - len(steps)}
        questions = {"next_tool": {"type": "choice",
                     "instructions": "Choose the next tool that makes progress toward the goal. Avoid repeating completed work.",
                     "criteria": {name: tool["description"] for name, tool in eligible.items()}}}
        inference_started = time.perf_counter()
        raw = client.predict(state, questions)
        inference_seconds = time.perf_counter() - inference_started
        scores = raw["answers"]["next_tool"]["probabilities"]
        selected, adjusted = choose(scores, history[-1] if history else None, policy)
        new_facts = set(eligible[selected]["adds"]) - facts
        facts.update(new_facts)
        history.append(selected)
        steps.append({"step": len(steps) + 1, "state": state, "questions": questions,
                      "raw_response": raw, "adjusted_scores": adjusted,
                      "selected_tool": selected,
                      "observation": {"new_facts": sorted(new_facts), "made_progress": bool(new_facts)},
                      "inference_seconds": inference_seconds})
    success = target <= facts
    switches = sum(a != b for a, b in zip(history, history[1:]))
    return {"task_id": task["id"], "policy": policy["name"], "success": success,
            "stop_reason": "completed" if success else ("max_steps" if len(steps) >= max_steps else "no_eligible_tools"),
            "trajectory": history, "steps": steps, "final_facts": sorted(facts),
            "switching_rate": switches / max(1, len(history) - 1),
            "no_progress_calls": sum(not step["observation"]["made_progress"] for step in steps),
            "oscillations": sum(a == c and a != b for a, b, c in zip(history, history[1:], history[2:])),
            "elapsed_seconds": time.perf_counter() - started}


def summarize(rows: list[dict]) -> dict:
    summary = {}
    for name in sorted({row["policy"] for row in rows}):
        group = [row for row in rows if row["policy"] == name]
        latencies = sorted(step["inference_seconds"] for row in group for step in row["steps"])
        summary[name] = {
            "tasks": len(group), "success_rate": sum(row["success"] for row in group) / len(group),
            "mean_steps": sum(len(row["steps"]) for row in group) / len(group),
            "mean_switching_rate": sum(row["switching_rate"] for row in group) / len(group),
            "no_progress_calls": sum(row["no_progress_calls"] for row in group),
            "oscillations": sum(row["oscillations"] for row in group),
            "inference_p50_seconds": latencies[math.ceil(0.5 * len(latencies)) - 1] if latencies else None,
            "inference_p95_seconds": latencies[math.ceil(0.95 * len(latencies)) - 1] if latencies else None,
        }
    return summary
