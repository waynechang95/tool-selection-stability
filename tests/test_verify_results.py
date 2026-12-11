"""Offline regression tests for the reviewer-facing verification command."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import verify_results as verifier


class ReviewerVerificationTest(unittest.TestCase):
    def test_reviewer_document_links(self):
        pages = [ROOT / "README.md", ROOT / "AGENTS.md", *(ROOT / "docs").rglob("*.md")]
        for page in pages:
            for link in re.findall(r"\]\(([^)\s]+)\)", page.read_text(encoding="utf-8")):
                target = link.split("#", 1)[0]
                if target and "://" not in target:
                    self.assertTrue((page.parent / target).exists(), f"{page.name}: {link}")

    def test_rank_ten_boundary(self):
        ranking = list(range(1, 31))
        reference = {1, 11}
        self.assertEqual(verifier.ranking_metrics(ranking, reference)["recall_at_10"], 0.5)
        self.assertFalse(verifier.ranking_metrics(ranking, reference)["all_relevant_at_10"])
        ranking[9], ranking[10] = ranking[10], ranking[9]
        self.assertTrue(verifier.ranking_metrics(ranking, reference)["all_relevant_at_10"])

    def test_graph_averages_by_task(self):
        methods = ("BM25", "up_to_three", "one_slot", "one_slot_ranks_11_to_15")
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            states = [
                dict(task_id=task, pool_size=size, reference_tools=["target"],
                     rankings={method: [tool] for method in methods})
                for size in (32, 64)
                for task, tools in (("short", ["target"]), ("long", ["miss"] * 3))
                for tool in tools
            ]
            (folder / "states.jsonl").write_text("".join(json.dumps(row) + "\n" for row in states))
            for count in (12, 40):
                (folder / f"closed-loop-{count}.jsonl").touch()
            results = verifier.graph(folder)
            for size in ("32", "64"):
                self.assertEqual(results["pools"][size]["methods"]["BM25"]["all_at_10_task_macro"], 0.5)

    def test_closed_loop_unresolved_denominator(self):
        results = verifier.budget(ROOT / "artifacts/bfcl-candidate-budget")
        pair = results["paired"]["Bfull / B1"]
        self.assertEqual(results["groups"]["Bfull"]["planned"], 200)
        self.assertEqual(pair["common"], 193)
        self.assertEqual(pair["unresolved"], 7)
        self.assertEqual(sum(pair[key] for key in ("both", "left_only", "right_only", "neither")), 193)

    def test_cli_rejects_missing_digest_changed_artifact_and_metric_drift(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "scripts").mkdir()
            shutil.copy2(ROOT / "scripts/verify_results.py", root / "scripts")
            artifacts = root / "artifacts"
            source = ROOT / "artifacts"
            group = "toolbench-retrieval"
            shutil.copytree(source / group, artifacts / group)
            shutil.copy2(source / "expected-results.json", artifacts)
            manifest_path = artifacts / group / "manifest.json"
            artifact_path = artifacts / group / "rankings.jsonl"
            expected_path = artifacts / "expected-results.json"
            command = [sys.executable, "-S", str(root / "scripts/verify_results.py"), group]

            manifest = json.loads(manifest_path.read_text())
            manifest["artifact_sha256"].pop("rankings.jsonl")
            manifest_path.write_text(json.dumps(manifest))
            result = subprocess.run(command, text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Missing artifact digest", result.stderr)

            shutil.copy2(source / group / "manifest.json", manifest_path)
            artifact_path.write_bytes(artifact_path.read_bytes() + b"\n")
            result = subprocess.run(command, text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Artifact changed", result.stderr)

            shutil.copy2(source / group / "rankings.jsonl", artifact_path)
            expected = json.loads(expected_path.read_text())
            expected[group]["metrics"]["methods"]["A6"]["all_at_10_count"] = 321
            expected_path.write_text(json.dumps(expected))
            result = subprocess.run(command, text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("A6/all_at_10_count: expected 321, got 322", result.stderr)


if __name__ == "__main__":
    unittest.main()
