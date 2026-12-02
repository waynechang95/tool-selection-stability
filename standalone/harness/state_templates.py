"""Observable state encodings; no target facts or oracle labels are accepted."""
from __future__ import annotations
import json

TEMPLATES = ('current', 'completed', 'narrative')


def make_state(goal: str, facts: list[str], history: list[str], last_observation: dict | None,
               remaining_steps: int, template: str = 'current') -> dict | str:
    current = {'goal':goal, 'observed_facts':list(facts), 'history':list(history),
               'last_observation':last_observation, 'remaining_steps':remaining_steps}
    if template == 'current':
        return current
    if template == 'completed':
        return dict(current, completed_actions=list(dict.fromkeys(history)),
                    decision_instruction='Use the observed outcome to choose the next action. Completed actions are listed; do not repeat them unless the state requires a retry.')
    if template == 'narrative':
        return (f"Goal: {goal}\nObserved facts: {', '.join(facts) or 'none'}.\n"
                f"Actions already executed: {', '.join(history) or 'none'}.\n"
                f"Last observation: {json.dumps(last_observation)}.\n"
                f"Remaining action budget: {remaining_steps}.\nChoose the next tool using the observed state.")
    raise ValueError(f'Unknown state template: {template}')
