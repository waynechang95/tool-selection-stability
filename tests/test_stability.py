"""Standalone tests for stability metrics. Run: python3 tests/test_stability.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from tool_stability.evaluation.stability import (
    tool_switching_rate, sequence_similarity, set_similarity,
    cross_run_stability, trajectory_from_bfcl_log)

checks = 0


def ok(cond, msg):
    global checks
    assert cond, "FAIL: " + msg
    checks += 1


# switching rate
ok(tool_switching_rate(["a", "a", "a"]) == 0.0, "no switches")
ok(tool_switching_rate(["a", "b", "a"]) == 1.0, "all switch")
ok(tool_switching_rate(["a", "a", "b"]) == 0.5, "half switch")
ok(tool_switching_rate(["a"]) == 0.0, "single step")

# sequence similarity (order-aware LCS)
ok(sequence_similarity(["a", "b", "c"], ["a", "b", "c"]) == 1.0, "identical seq")
ok(sequence_similarity(["a", "b", "c"], ["c", "b", "a"]) < 1.0, "reorder lowers seq sim")
ok(sequence_similarity([], []) == 1.0, "both empty")
ok(sequence_similarity(["a"], []) == 0.0, "one empty")
ok(abs(sequence_similarity(["a", "b", "c", "d"], ["a", "x", "c", "y"]) - 0.5) < 1e-9, "LCS a,c /4")

# set similarity (Jaccard)
ok(set_similarity(["a", "b", "c"], ["c", "b", "a"]) == 1.0, "same set, order ignored")
ok(abs(set_similarity(["a", "b"], ["b", "c"]) - 1 / 3) < 1e-9, "jaccard 1/3")

# cross-run stability
runs_stable = [["a", "b", "c"], ["a", "b", "c"], ["a", "b", "c"]]
s = cross_run_stability(runs_stable)
ok(s["unique_trajectories"] == 1 and s["mean_pairwise_similarity"] == 1.0, "identical runs = stable")
runs_unstable = [["a", "b", "c"], ["c", "a", "b"], ["b", "c", "a"]]
u = cross_run_stability(runs_unstable)
ok(u["unique_trajectories"] == 3 and u["mean_pairwise_similarity"] < 1.0, "varied runs = unstable")
ok(cross_run_stability([])["n_runs"] == 0, "empty runs safe")

# bridge: extract trajectory from a BFCL-shaped inference_log
entry = {"inference_log": [
    {"begin_of_turn_query": [], "step_0": [
        {"role": "assistant", "content": "..."},
        {"role": "handler_log", "model_response_decoded": ["cd(folder='x')", "ls()"]},
    ], "step_1": [
        {"role": "handler_log", "model_response_decoded": ["GorillaFileSystem.cat(f='a')"]},
    ]},
]}
traj = trajectory_from_bfcl_log(entry)
ok(traj == ["cd", "ls", "cat"], f"bridge extracts bare names in order, got {traj}")

print(f"OK: {checks} assertions passed")
