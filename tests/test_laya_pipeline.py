"""tests/test_laya_pipeline.py — Unit and integration tests for Laya Pipeline components.
Run: python3 tests/test_laya_pipeline.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from tool_stability.models.laya_client import LayaClient, LayaDecisionResult
from tool_stability.selection.laya import LayaToolSelector
from tool_stability.evaluation.laya_judge import LayaTrajectoryJudge
from tool_stability.experiments.laya_pipeline import LayaExperimentPipeline

checks = 0


def ok(cond, msg):
    global checks
    assert cond, "FAIL: " + msg
    checks += 1


# 1. Test LayaClient primitives
client = LayaClient(backend="mock")
ok(client.active_backend == "mock", "client initializes mock backend")

# 1a. Choice
c_res = client.choice("Read log file and inspect error", ["cat", "grep", "rm"])
ok(isinstance(c_res, LayaDecisionResult), "choice returns LayaDecisionResult")
ok(c_res.value in ["cat", "grep", "rm"], f"valid choice: {c_res.value}")
ok(0.99 <= sum(c_res.probabilities.values()) <= 1.01, "choice probabilities sum to 1.0")

# 1b. Score
s_res = client.score("Complete customer report workflow", {"1": "poor", "2": "ok", "3": "good"})
ok(isinstance(s_res.value, (int, float)), f"score returns numeric value: {s_res.value}")

# 1c. Noul
p = client.noul("System status check", "The tool invocation was appropriate.")
ok(0.0 <= p <= 1.0, f"noul probability in [0, 1]: {p}")

# 1d. Score candidates
cand_scores = client.score_candidates(
    "Fetch user details and profile",
    {"get_user": "Fetch user profile", "delete_user": "Remove user account"},
)
ok("get_user" in cand_scores and "delete_user" in cand_scores, "candidate scores present")
ok(cand_scores["get_user"] > cand_scores["delete_user"], "relevant tool gets higher score")

# 2. Test LayaToolSelector
selector = LayaToolSelector(client=client, inertia_cfg={"type": "fixed", "strength": 0.5})
sel_res = selector.select(
    task_query="Inspect server logs using tail command",
    candidates=["tail", "rm", "reboot"],
    history=["tail"],
)
ok(sel_res["selected_tool"] == "tail", f"fixed inertia favors sticking with previous tool: {sel_res['selected_tool']}")

# 3. Test LayaTrajectoryJudge
judge = LayaTrajectoryJudge(client=client)
eval_res = judge.evaluate_trajectory("Investigate outage", ["tail", "grep", "grep"])
ok("trajectory_efficiency_score" in eval_res, "judge outputs efficiency score")
ok("mean_transition_justification" in eval_res, "judge outputs transition justification")
ok(eval_res["trajectory_length"] == 3, "correct trajectory length")

# 4. Test LayaExperimentPipeline (Synthetic)
cfg = {
    "experiment": {"name": "test_exp"},
    "model": {"backend": "mock"},
    "dataset": {"source": "synthetic", "limit": 2},
    "retrieval": {"top_k": 5},
    "inertia_policies": [
        {"type": "none"},
        {"type": "fixed", "strength": 0.3},
        {"type": "graph_aware", "strength": 0.4},
    ],
    "output": {"dir": "results"},
}
pipeline = LayaExperimentPipeline(cfg)
tasks = pipeline.load_tasks(limit=2)
ok(len(tasks) == 2, "pipeline loads 2 tasks")

res = pipeline.run_experiment(limit=2)
ok("summary" in res and len(res["summary"]) == 3, "summary has all 3 policies")
ok("none" in res["summary"] and "fixed" in res["summary"] and "graph_aware" in res["summary"], "policies recorded")

# Verify export works
out_path = pipeline.export_results(res, output_path="results/test_laya_run.json")
ok(os.path.exists(out_path), f"results file exported to {out_path}")
ok(os.path.exists("results/test_laya_run.tsv"), "results tsv exported")

# Clean up test output
if os.path.exists("results/test_laya_run.json"):
    os.remove("results/test_laya_run.json")
if os.path.exists("results/test_laya_run.tsv"):
    os.remove("results/test_laya_run.tsv")

print(f"OK: {checks} assertions passed in test_laya_pipeline.py")
