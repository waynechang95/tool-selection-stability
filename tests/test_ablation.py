"""Standalone tests for the inertia ablation harness. Run: python3 tests/test_ablation.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from tool_stability.experiments.ablation import (
    simulate, run_inertia_ablation, repeated_run_stability)
from tool_stability.inertia import chain_transition_provider

checks = 0


def ok(cond, msg):
    global checks
    assert cond, "FAIL: " + msg
    checks += 1


# A score stream where each step the "correct chained" tool is a hair below a
# distractor that keeps flipping -> no-inertia thrashes, inertia stabilizes.
# Steps model a cd -> ls -> cat workflow with a noisy 'rm' distractor.
stream = [
    {"cd": 0.9, "rm": 0.85},
    {"ls": 0.5, "rm": 0.55},   # distractor nudges ahead
    {"cat": 0.5, "rm": 0.55},
]

none = simulate(stream, "none")
ok(none["trajectory"] == ["cd", "rm", "rm"], f"none follows raw argmax, got {none['trajectory']}")

# fixed inertia: once 'rm' chosen it sticks... (shows inertia changes behavior)
fixed = simulate(stream, {"type": "fixed", "strength": 0.3})
ok(fixed["switching_rate"] <= none["switching_rate"], "fixed does not increase switching")

# graph_aware: CHAIN edges cd->ls->cat make the workflow tools win despite being lower
edges = {("cd", "ls"): 10.0, ("ls", "cat"): 10.0}
tf = chain_transition_provider(edges)
ga = simulate(stream, {"type": "graph_aware", "strength": 0.5, "self_weight": 0.0}, transition_fn=tf)
ok(ga["trajectory"] == ["cd", "ls", "cat"], f"graph_aware follows the chain, got {ga['trajectory']}")
ok(ga["switching_rate"] == 1.0, "graph_aware chain switches every step (distinct tools) - expected")

# ablation returns one row per config
rows = run_inertia_ablation(stream, ["none", {"type": "fixed", "strength": 0.3},
                                      {"type": "graph_aware", "strength": 0.5, "self_weight": 0.0}],
                            transition_fn=tf)
ok(len(rows) == 3 and {r["policy"] for r in rows} == {"none", "fixed", "graph_aware"},
   "ablation runs all configs")

# repeated-run stability: identical streams -> perfectly stable
rs = repeated_run_stability([stream, stream, stream], "none")
ok(rs["unique_trajectories"] == 1 and rs["mean_pairwise_similarity"] == 1.0,
   "repeated identical streams = stable")

print(f"OK: {checks} assertions passed")
print("  none      :", none["trajectory"], none["switching_rate"])
print("  graph_aware:", ga["trajectory"], ga["switching_rate"])
