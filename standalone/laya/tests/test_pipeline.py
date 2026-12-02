"""Dependency-free checks. Test doubles are never available as CLI backends."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from client import validate_response
from experiment import choose, run_task, summarize, validate_policies, validate_tasks
from run_pilot import HttpClient, task_variant
import pipeline


class ScriptedClient:
    def __init__(self, actions):
        self.actions = iter(actions)

    def predict(self, state, questions):
        labels = questions["next_tool"]["criteria"]
        action = next(self.actions)
        return {"answers": {"next_tool": {"choice": action,
                "probabilities": {label: float(label == action) for label in labels}}}}


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tasks = [json.loads(line) for line in (ROOT / "data/tasks.jsonl").read_text().splitlines()]
        validate_tasks(self.tasks)

    def test_completion_and_observations(self):
        row = run_task(ScriptedClient(["search_orders", "get_status", "notify"]),
                       self.tasks[0], {"name": "none"}, 6)
        self.assertTrue(row["success"])
        self.assertEqual(row["stop_reason"], "completed")
        self.assertEqual(row["steps"][1]["state"]["observed_facts"], ["order_id"])
        self.assertEqual(row["steps"][0]["state"]["history"], [])
        self.assertEqual(row["steps"][1]["state"]["history"], ["search_orders"])
        self.assertNotIn("notify", row["steps"][0]["questions"]["next_tool"]["criteria"])
        self.assertEqual(summarize([row])["none"]["success_rate"], 1)

    def test_repeating_tool_is_failure(self):
        row = run_task(ScriptedClient(["search_orders"] * 4), self.tasks[0], {"name": "none"}, 4)
        self.assertFalse(row["success"])
        self.assertEqual(row["stop_reason"], "max_steps")
        self.assertEqual(row["no_progress_calls"], 3)
        self.assertEqual(row["switching_rate"], 0)

    def test_inertia_and_ties(self):
        scores = {"a": 0.45, "b": 0.55}
        self.assertEqual(choose(scores, "a", {"name": "none"})[0], "b")
        self.assertEqual(choose(scores, "a", {"name": "fixed", "strength": 0.2})[0], "a")
        self.assertEqual(choose(scores, "a", {"name": "margin", "margin": 0.15})[0], "a")
        self.assertEqual(choose({"b": 0.5, "a": 0.5}, None, {"name": "none"})[0], "a")

    def test_contract_rejects_silent_defaults(self):
        questions = {"q": {"type": "choice", "criteria": {"a": "A", "b": "B"}}}
        for response in ({}, {"q": {}}, {"answers": {}},
                         {"answers": {"q": {"choice": "a", "probabilities": {"a": 1}}}},
                         {"answers": {"q": {"choice": "a", "probabilities": {"a": float("nan"), "b": 0}}}}):
            with self.assertRaises(ValueError):
                validate_response(response, questions)
        validate_response({"answers": {"q": {"choice": "a", "probabilities": {"a": 0.8, "b": 0.2}}}}, questions)

    def test_score_and_noul_contracts(self):
        questions = {"s": {"type": "score", "criteria": ["low", "high"]}, "n": {"type": "noul"}}
        response = {"answers": {"s": {"score": 0.8, "probabilities": {"0": 0.2, "1": 0.8}}, "n": {"noul": 0.9}}}
        validate_response(response, questions)
        response["answers"]["n"]["noul"] = 1.1
        with self.assertRaises(ValueError):
            validate_response(response, questions)

    def test_invalid_configs(self):
        with self.assertRaises(ValueError):
            validate_policies([{"name": "fixed", "strength": float("nan")}])
        with self.assertRaises(ValueError):
            validate_policies([{"name": "none"}, {"name": "none"}])
        with self.assertRaises(ValueError):
            validate_tasks(self.tasks + self.tasks)

    def test_pilot_order_is_reproducible_without_mutating_tasks(self):
        original = json.loads(json.dumps(self.tasks[0]))
        a = task_variant(self.tasks[0], 1)
        b = task_variant(self.tasks[0], 1)
        self.assertEqual(list(a["tools"]), list(b["tools"]))
        self.assertEqual(self.tasks[0], original)
        self.assertEqual(a["target"], original["target"])
        self.assertEqual(set(a["tools"]), set(original["tools"]))

    def test_pilot_rejects_remote_provider(self):
        with self.assertRaises(ValueError):
            HttpClient("https://example.com")

    def test_cli_exports_and_refuses_overwrite(self):
        class ContractClient:
            device = "cpu"

            def predict(self, state, questions):
                answers = {}
                for name, question in questions.items():
                    if question["type"] == "noul":
                        answers[name] = {"noul": 0.9}
                    elif question["type"] == "score":
                        answers[name] = {"score": 0, "probabilities": {"0": 1}}
                    else:
                        keys = list(question["criteria"])
                        answers[name] = {"choice": keys[0], "probabilities": {key: float(key == keys[0]) for key in keys}}
                result = {"answers": answers}
                validate_response(result, questions)
                return result

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            argv = ["pipeline.py", "run", "--limit", "1", "--output", str(output)]
            with patch.object(sys, "argv", argv), patch.object(pipeline, "load_client", return_value=(ContractClient(), {"resolved_revision": "test-only"})):
                pipeline.main()
                self.assertEqual(json.loads((output / "metadata.json").read_text())["status"], "completed")
                self.assertEqual(len((output / "trajectories.jsonl").read_text().splitlines()), 3)
                self.assertTrue((output / "summary.tsv").is_file())
                with self.assertRaises(ValueError):
                    pipeline.main()

    def test_cli_records_failed_smoke(self):
        class BrokenClient:
            device = "cpu"

            def predict(self, state, questions):
                raise ValueError("Invalid model response")

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            with patch.object(sys, "argv", ["pipeline.py", "smoke", "--output", str(output)]), patch.object(pipeline, "load_client", return_value=(BrokenClient(), {})):
                with self.assertRaises(ValueError):
                    pipeline.main()
            self.assertEqual(json.loads((output / "metadata.json").read_text())["status"], "failed")
            self.assertFalse((output / "summary.json").exists())


if __name__ == "__main__":
    unittest.main()
