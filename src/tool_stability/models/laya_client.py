"""src/tool_stability/models/laya_client.py — Laya System-1 Model Client.

Laya (Convai Innovations) is an open-weight, non-autoregressive System-1 decision model
(322M~421M params, ~33ms inference) that evaluates state against typed questions
(`choice`, `score`, `noul`) returning calibrated probabilities in a single forward pass.

This client supports:
- Real backend (`backend='laya'`): uses official `pip install laya` (`from laya import Router`)
- Auto backend (`backend='auto'`): attempts real `laya`, gracefully falls back to deterministic mock
- Mock backend (`backend='mock'`): deterministic offline heuristic scoring for testing and dry-runs
"""
from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger("tool_stability.models.laya")


@dataclass
class LayaDecisionResult:
    """Unified result structure for Laya System-1 predictions."""
    decision_type: str  # 'choice', 'score', or 'noul'
    value: Any          # best choice name, expected score, or boolean probability
    probabilities: Dict[str, float] = field(default_factory=dict)
    confidence: float = 1.0
    raw: Any = None


class LayaClient:
    """Client wrapper for Laya System-1 decision model."""

    def __init__(
        self,
        checkpoint: str = "convaiinnovations/laya",
        backend: str = "auto",
        device: str = "cpu",
        preload: bool = True,
        seed: int = 42,
    ):
        self.checkpoint = checkpoint
        self.backend_choice = backend
        self.device = device
        self.preload = preload
        self.seed = seed
        self.router = None
        self.active_backend = "mock"

        self._init_backend()

    def _init_backend(self) -> None:
        if self.backend_choice in ("laya", "auto"):
            try:
                import laya
                from laya import Router
                logger.info(f"Initializing official Laya Router with checkpoint {self.checkpoint} on {self.device}")
                self.router = Router(preload=self.preload)
                self.active_backend = "laya"
                logger.info("Successfully loaded official Laya model.")
                return
            except (ImportError, Exception) as exc:
                if self.backend_choice == "laya":
                    raise RuntimeError(f"Failed to load official Laya model: {exc}") from exc
                logger.warning(
                    f"Official 'laya' package not found or failed to initialize ({exc}). "
                    f"Falling back to high-fidelity deterministic Mock Laya backend."
                )

        self.active_backend = "mock"

    def predict_raw(self, state: str, questions: Dict[str, Any]) -> Dict[str, Any]:
        """Low-level interface mirroring `router.predict(state, questions)`."""
        if self.active_backend == "laya" and self.router is not None:
            return self.router.predict(state, questions)
        return self._mock_predict(state, questions)

    def choice(self, state: str, choices: List[str], question_name: str = "selection") -> LayaDecisionResult:
        """Select one option from `choices` with calibrated probability distribution."""
        if not choices:
            raise ValueError("choices list cannot be empty")
        if len(choices) == 1:
            return LayaDecisionResult(
                decision_type="choice",
                value=choices[0],
                probabilities={choices[0]: 1.0},
                confidence=1.0,
            )

        questions = {
            question_name: {
                "type": "choice",
                "choices": choices,
            }
        }
        res = self.predict_raw(state, questions)
        out = res.get(question_name, {})

        # Parse output from either real router or mock
        if isinstance(out, dict):
            choice_val = out.get("choice") or choices[0]
            probs = out.get("probabilities", {c: 1.0 / len(choices) for c in choices})
            conf = out.get("confidence", max(probs.values()) if probs else 1.0)
        else:
            choice_val = str(out)
            probs = {choice_val: 1.0}
            conf = 1.0

        return LayaDecisionResult(
            decision_type="choice",
            value=choice_val,
            probabilities=probs,
            confidence=conf,
            raw=res,
        )

    def score(self, state: str, legend: Dict[str, str], question_name: str = "rubric_score") -> LayaDecisionResult:
        """Score state on an ordered rubric scale."""
        questions = {
            question_name: {
                "type": "score",
                "legend": legend,
            }
        }
        res = self.predict_raw(state, questions)
        out = res.get(question_name, {})

        if isinstance(out, dict):
            score_val = float(out.get("score", 0.0))
            probs = out.get("probabilities", {})
            conf = float(out.get("confidence", 1.0))
        else:
            try:
                score_val = float(out)
            except (ValueError, TypeError):
                score_val = 0.0
            probs = {str(score_val): 1.0}
            conf = 1.0

        return LayaDecisionResult(
            decision_type="score",
            value=score_val,
            probabilities=probs,
            confidence=conf,
            raw=res,
        )

    def noul(self, state: str, statement: str, question_name: str = "prop") -> float:
        """Evaluate a yes/no statement; returns calibrated probability P(true) in [0.0, 1.0]."""
        questions = {
            question_name: {
                "type": "noul",
                "statement": statement,
            }
        }
        res = self.predict_raw(state, questions)
        out = res.get(question_name)

        if isinstance(out, (int, float)):
            return float(out)
        if isinstance(out, dict):
            return float(out.get("noul", out.get("prob", out.get("probability", 0.5))))
        return 0.5

    def score_candidates(
        self,
        state: str,
        candidates: Dict[str, str] | List[str],
        use_choice: bool = True,
    ) -> Dict[str, float]:
        """High-level: Return candidate tool probability scores {tool_name: score}.

        `candidates` can be {tool_name: description} or list of tool names.
        """
        if not candidates:
            return {}

        cand_list = list(candidates.keys()) if isinstance(candidates, dict) else list(candidates)
        if len(cand_list) == 1:
            return {cand_list[0]: 1.0}

        if use_choice and len(cand_list) <= 30:
            questions = {
                "best_tool": {
                    "type": "choice",
                    "choices": cand_list,
                    "descriptions": candidates if isinstance(candidates, dict) else {},
                }
            }
            res = self.predict_raw(state, questions)
            out = res.get("best_tool", {})
            if isinstance(out, dict):
                probs = out.get("probabilities", {c: 1.0 / len(cand_list) for c in cand_list})
            else:
                probs = {str(out): 1.0}
            return probs

        # For larger candidate sets, use parallel noul evaluation
        descriptions = candidates if isinstance(candidates, dict) else {c: c for c in cand_list}
        questions = {
            f"tool_{idx}": {
                "type": "noul",
                "statement": f"Tool '{tool_name}' ({descriptions.get(tool_name, '')}) is relevant and optimal for the current task step.",
            }
            for idx, tool_name in enumerate(cand_list)
        }
        raw_res = self.predict_raw(state, questions)
        scores = {}
        for idx, tool_name in enumerate(cand_list):
            val = raw_res.get(f"tool_{idx}", 0.5)
            scores[tool_name] = float(val.get("noul", 0.5) if isinstance(val, dict) else val)

        total = sum(scores.values())
        if total > 1e-9:
            return {k: v / total for k, v in scores.items()}
        return {k: 1.0 / len(cand_list) for k in cand_list}

    def evaluate_transition(
        self,
        task_query: str,
        prev_tool: str,
        next_tool: str,
        execution_summary: str = "",
    ) -> float:
        """Evaluate if switching from `prev_tool` to `next_tool` is semantically justified.
        Returns P(justified) in [0.0, 1.0].
        """
        if prev_tool == next_tool:
            return 1.0  # maintaining tool is always structurally coherent

        state = (
            f"User Goal: {task_query}\n"
            f"Previous Action: Executed tool '{prev_tool}'. {execution_summary}\n"
            f"Next Action: Switched to tool '{next_tool}'."
        )
        statement = (
            f"Switching from '{prev_tool}' to '{next_tool}' is a necessary and logically justified "
            f"progression to achieve the goal, rather than an erratic or thrashing switch."
        )
        return self.noul(state, statement, question_name="justified_switch")

    def evaluate_trajectory(
        self,
        task_query: str,
        trajectory: List[str],
    ) -> Dict[str, float]:
        """Evaluate full trajectory efficiency (1-5 score) and thrashing likelihood."""
        if not trajectory:
            return {"trajectory_score": 0.0, "thrashing_probability": 1.0}

        traj_str = " -> ".join(trajectory)
        state = (
            f"Task: {task_query}\n"
            f"Tool Execution Trajectory: {traj_str}\n"
            f"Total Steps: {len(trajectory)}, Unique Tools: {len(set(trajectory))}"
        )
        legend = {
            "1": "Severe thrashing or erratic switching; repeated useless actions",
            "2": "Suboptimal sequence with redundant or circular tool switches",
            "3": "Acceptable sequence that eventually reaches the goal",
            "4": "Effective trajectory with well-justified tool transitions",
            "5": "Optimal minimal trajectory directly advancing the goal without thrashing",
        }
        score_res = self.score(state, legend, question_name="trajectory_efficiency")
        thrashing_prob = self.noul(
            state,
            "The agent exhibited excessive thrashing, oscillating repeatedly between different tools without progress.",
            question_name="is_thrashing",
        )
        return {
            "trajectory_score": round(score_res.value, 3),
            "thrashing_probability": round(thrashing_prob, 3),
            "confidence": round(score_res.confidence, 3),
        }

    # -------------------------------------------------------------------------
    # Internal Deterministic Mock Backend for Offline / Testing execution
    # -------------------------------------------------------------------------
    @staticmethod
    def _tokenize(text: str) -> set[str]:
        cleaned = text.lower().replace("_", " ").replace("::", " ").replace("-", " ")
        return set(re.findall(r"[a-z0-9]+", cleaned))

    def _mock_predict(self, state: str, questions: Dict[str, Any]) -> Dict[str, Any]:
        """Deterministic lexical/semantic surrogate when real neural weights are absent."""
        results = {}
        # Separate task query from action history to avoid circular token inflation
        state_parts = state.split("Executed action history:")
        task_part = state_parts[0]
        history_part = state_parts[1] if len(state_parts) > 1 else ""

        state_tokens = self._tokenize(task_part)
        history_tokens = self._tokenize(history_part)

        for q_name, q_spec in questions.items():
            q_type = q_spec.get("type")

            if q_type == "choice":
                choices = q_spec.get("choices", [])
                descs = q_spec.get("descriptions", {})
                if not choices:
                    results[q_name] = {"choice": "", "probabilities": {}, "confidence": 0.0}
                    continue

                raw_logits = {}
                for c in choices:
                    c_tokens = self._tokenize(str(c))
                    if isinstance(descs, dict) and c in descs:
                        c_tokens |= self._tokenize(str(descs[c]))
                    overlap = len(state_tokens & c_tokens)
                    h_nudge = (abs(hash(c)) % 100) / 1000.0

                    # Base logit from task query relevance
                    logit = float(overlap) * 2.0 + h_nudge + 0.1

                    # Mild step saturation for already executed tools (encouraging forward progression)
                    if c in history_tokens:
                        logit -= 0.8

                    raw_logits[c] = logit

                # Softmax calculation
                max_l = max(raw_logits.values())
                exps = {c: math.exp(v - max_l) for c, v in raw_logits.items()}
                total_exp = sum(exps.values())
                probs = {c: round(v / total_exp, 4) for c, v in exps.items()}
                best_choice = max(probs.keys(), key=lambda k: (probs[k], -len(k)))

                results[q_name] = {
                    "choice": best_choice,
                    "probabilities": probs,
                    "confidence": round(probs[best_choice], 4),
                }

            elif q_type == "score":
                legend = q_spec.get("legend", {})
                keys = sorted(legend.keys(), key=lambda x: float(x) if x.replace(".", "", 1).isdigit() else 0)
                # Compute weighted score based on state length / diversity
                base_idx = min(len(keys) - 1, max(1, len(state_tokens) % len(keys)))
                expected_score = float(keys[base_idx]) if keys else 3.0
                probs = {k: 1.0 / max(1, len(keys)) for k in keys}
                results[q_name] = {
                    "score": expected_score,
                    "probabilities": probs,
                    "confidence": 0.85,
                }

            elif q_type == "noul":
                statement = q_spec.get("statement", "")
                stmt_tokens = self._tokenize(statement)
                common = len(state_tokens & stmt_tokens)

                # Penalize negative phrases like 'thrashing', 'erratic', 'redundant'
                negative_keywords = {"thrashing", "erratic", "useless", "redundant", "excessive"}
                is_negative_query = any(k in stmt_tokens for k in negative_keywords)

                if is_negative_query:
                    prob = 0.25 if common > 0 else 0.15
                else:
                    prob = 0.82 if common > 0 else 0.55

                results[q_name] = round(prob, 4)

            else:
                results[q_name] = 0.5

        return results
