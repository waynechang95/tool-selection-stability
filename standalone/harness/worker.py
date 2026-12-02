"""LangGraph closed-loop episode runner for the isolated Laya sandbox."""
from __future__ import annotations

from typing import Any, TypedDict
import json
import os
import time
import urllib.request

os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")

from langgraph.graph import END, START, StateGraph

from experiment import choose
from client import validate_response
from state_templates import make_state


class EpisodeState(TypedDict, total=False):
    task: dict
    policy: dict
    max_steps: int
    facts: list[str]
    history: list[str]
    steps: list[dict]
    status: str
    stop_reason: str
    event_path: str
    service_url: str
    timeout: int
    expected_route: str | None
    state_template: str


def _append_event(path: str, event: dict) -> None:
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False) + "\n")
        handle.flush()


def build_episode_graph(checkpointer=None):
    def decide(state: EpisodeState) -> dict:
        task = state["task"]
        facts = set(state["facts"])
        if set(task["target"]) <= facts:
            return {"status": "done", "stop_reason": "completed"}
        eligible = {name: tool for name, tool in task["tools"].items()
                    if set(tool["requires"]) <= facts}
        if not eligible:
            return {"status": "done", "stop_reason": "no_eligible_tools"}
        history = state["history"]
        context = make_state(task['goal'], sorted(facts), history,
            state['steps'][-1]['observation'] if state['steps'] else None,
            state['max_steps'] - len(history), state.get('state_template', 'current'))
        questions = {"next_tool": {"type": "choice",
                     "instructions": "Choose the next tool that makes progress toward the goal. Avoid repeating completed work.",
                     "criteria": {name: tool["description"] for name, tool in eligible.items()}}}
        body = json.dumps({"model": "english", "state": context, "questions": questions}).encode()
        request = urllib.request.Request(state["service_url"].rstrip("/") + "/v1/systemone",
                                         data=body, headers={"Content-Type": "application/json"})
        _append_event(state['event_path'], {'type': 'model_request', 'step': len(history) + 1,
            'at_unix': time.time(), 'request': {'model': 'english', 'state': context, 'questions': questions}})
        started = time.perf_counter()
        with urllib.request.urlopen(request, timeout=state["timeout"]) as response:
            raw = json.load(response)
        latency = time.perf_counter() - started
        _append_event(state['event_path'], {'type': 'model_response', 'step': len(history) + 1,
            'at_unix': time.time(), 'inference_seconds': latency, 'response': raw})
        validate_response(raw, questions)
        route = raw.get('routing', {}).get('repo')
        if state.get('expected_route') and route != state['expected_route']:
            raise ValueError(f'Model routing drift: expected {state["expected_route"]}, got {route}')
        scores = raw["answers"]["next_tool"]["probabilities"]
        selected, adjusted = choose(scores, history[-1] if history else None, state["policy"])
        new_facts = set(eligible[selected]["adds"]) - facts
        facts.update(new_facts)
        step = {"step": len(history) + 1, "state": context, "questions": questions,
                "raw_response": raw, "adjusted_scores": adjusted, "selected_tool": selected,
                "observation": {"new_facts": sorted(new_facts), "made_progress": bool(new_facts)},
                "inference_seconds": latency}
        _append_event(state["event_path"], {"type": "step", "task_id": task["id"], **step})
        history = [*history, selected]
        steps = [*state["steps"], step]
        target_met = set(task["target"]) <= facts
        exhausted = len(history) >= state["max_steps"]
        return {"facts": sorted(facts), "history": history, "steps": steps,
                "status": "done" if target_met or exhausted else "running",
                "stop_reason": "completed" if target_met else ("max_steps" if exhausted else "")}

    graph = StateGraph(EpisodeState)
    graph.add_node("decide_and_execute", decide)
    graph.add_edge(START, "decide_and_execute")
    graph.add_conditional_edges("decide_and_execute",
        lambda state: END if state.get("status") == "done" else "decide_and_execute")
    return graph.compile(checkpointer=checkpointer)


def run_episode(graph: Any, task: dict, policy: dict, max_steps: int,
                service_url: str, timeout: int, event_path: str,
                thread_id: str, attempt: int, expected_route: str | None = None,
                state_template: str = "current") -> dict:
    started = time.perf_counter()
    _append_event(event_path, {"type": "attempt_started", "attempt": attempt,
                               "thread_id": thread_id, "at_unix": time.time()})
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": max_steps + 5}
    snapshot = graph.get_state(config)
    if snapshot and snapshot.values:
        if snapshot.values.get("status") == "done":
            result = snapshot.values
        else:
            result = graph.invoke(None, config)
    else:
        result = graph.invoke({"task": task, "policy": policy, "max_steps": max_steps,
                               "facts": list(task["initial"]), "history": [], "steps": [],
                               "status": "running", "service_url": service_url,
                               "timeout": timeout, "event_path": event_path,
                               "expected_route": expected_route, "state_template": state_template}, config)
    trajectory = result["history"]
    switches = sum(a != b for a, b in zip(trajectory, trajectory[1:]))
    return {"task_id": task["id"], "policy": policy["id"], "policy_config": policy, "state_template": state_template,
            "success": set(task["target"]) <= set(result["facts"]),
            "stop_reason": result.get("stop_reason", "no_eligible_tools"),
            "trajectory": trajectory, "steps": result["steps"],
            "final_facts": result["facts"],
            "switching_rate": switches / max(1, len(trajectory) - 1),
            "no_progress_calls": sum(not step["observation"]["made_progress"] for step in result["steps"]),
            "oscillations": sum(a == c and a != b for a, b, c in zip(trajectory, trajectory[1:], trajectory[2:])),
            "elapsed_seconds": time.perf_counter() - started,
            "elapsed_scope": "current invocation only; full attempt timings in events"}
