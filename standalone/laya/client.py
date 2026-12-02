"""Strict adapter for official Laya; no heuristic fallback or parent imports."""
from __future__ import annotations

import math
from numbers import Real
from typing import Any


def probability(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"Expected numeric probability, got {value!r}")
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Invalid probability: {value}")
    return value


def validate_response(response: dict, questions: dict) -> dict:
    """Fail closed when an official answer is missing or malformed."""
    if not isinstance(response, dict) or not isinstance(response.get("answers"), dict):
        raise ValueError("Laya response must contain an answers object")
    answers = response["answers"]
    for name, question in questions.items():
        answer = answers.get(name)
        if not isinstance(answer, dict):
            raise ValueError(f"Missing answer: {name}")
        kind = question["type"]
        if kind == "noul":
            probability(answer.get("noul"))
            continue
        probs = answer.get("probabilities")
        if not isinstance(probs, dict) or not probs:
            raise ValueError(f"Missing probability distribution: {name}")
        if not math.isclose(sum(probability(p) for p in probs.values()), 1, abs_tol=0.005):
            raise ValueError(f"Distribution does not sum to one: {name}")
        if kind == "choice":
            if set(probs) != set(question["criteria"]) or answer.get("choice") not in probs:
                raise ValueError(f"Choice labels differ from requested criteria: {name}")
        elif kind == "score":
            score = answer.get("score")
            if (isinstance(score, bool) or not isinstance(score, Real)
                    or not math.isfinite(score)
                    or not 0 <= score <= len(question["criteria"]) - 1):
                raise ValueError(f"Invalid ordinal score: {name}")
        else:
            raise ValueError(f"Unsupported question type: {kind}")
    return answers


class LayaClient:
    def __init__(self, model_path: str, device: str, seed: int):
        import laya
        import torch

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        if device == "mps" and not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
            raise RuntimeError("MPS requested but unavailable")
        torch.manual_seed(seed)
        self.agent = laya.load(model_path, device=device)
        self.device = str(self.agent.device) if hasattr(self.agent, "device") else device
        if self.device != device:
            raise RuntimeError(f"Requested {device}, but Laya loaded on {self.device}")

    def predict(self, state: dict, questions: dict) -> dict:
        # A local checkpoint path prevents implicit Router checkpoint selection.
        result = self.agent.predict(state, questions)
        validate_response(result, questions)
        return result
