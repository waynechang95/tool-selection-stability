"""Standalone tests for dependency constraints. Run: python3 tests/test_constraints.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from tool_stability.graph.constraints import (
    ScoreGate, BackendRelevanceGate, HardConstraintGate, dependency_expand, chain)

checks = 0


def ok(cond, msg):
    global checks
    assert cond, "FAIL: " + msg
    checks += 1


# ScoreGate: seeds always kept; neighbors below tau*max dropped; non-graph kept
g = ScoreGate(tau=0.5)
cands = ["seed1", "strong_nb", "weak_nb"]
out = g.filter(cands, seeds={"seed1"}, graph_scores={"strong_nb": 1.0, "weak_nb": 0.2})
ok(out == ["seed1", "strong_nb"], f"score gate drops weak neighbor, got {out}")

# BackendRelevanceGate: drops cross-backend tool (the real NameError case)
tc = {"cd": {"GorillaFileSystem"}, "ls": {"GorillaFileSystem"},
      "search_engine_query": {"WebSearchAPI"}, "post_tweet": {"TwitterAPI"}}
bg = BackendRelevanceGate(tc)
out = bg.filter(["cd", "ls", "search_engine_query", "post_tweet"],
                involved_classes=["GorillaFileSystem"])
ok(out == ["cd", "ls"], f"backend gate keeps only in-backend tools, got {out}")
# unknown-class tool kept (don't over-filter)
out2 = bg.filter(["cd", "mystery_tool"], involved_classes=["GorillaFileSystem"])
ok(out2 == ["cd", "mystery_tool"], "backend gate keeps unknown-class tool")
# no involved_classes -> passthrough
ok(bg.filter(["cd", "post_tweet"], involved_classes=[]) == ["cd", "post_tweet"], "no involved = passthrough")

# HardConstraintGate: precondition on state
state = {"logged_in": False}
hg = HardConstraintGate(lambda t, s: not (t == "post_tweet" and not s["logged_in"]))
ok(hg.filter(["cd", "post_tweet"], state=state) == ["cd"], "hard gate drops tool failing precondition")
state["logged_in"] = True
ok(hg.filter(["cd", "post_tweet"], state=state) == ["cd", "post_tweet"], "hard gate allows when precondition met")

# dependency_expand (G3)
deps = {"cd": ["ls", "pwd"], "ls": ["cat"]}
out = dependency_expand(["cd"], lambda t: deps.get(t, []), pool={"ls", "pwd", "cat"})
ok(out == ["cd", "ls", "pwd"], f"expand adds deps order-stable, got {out}")
out_lim = dependency_expand(["cd"], lambda t: deps.get(t, []), limit=2)
ok(out_lim == ["cd", "ls"], "expand respects limit")

# chain: backend gate then score gate
c = chain(bg, ScoreGate(tau=0.5))
out = c.filter(["cd", "search_engine_query", "weak_nb"],
               involved_classes=["GorillaFileSystem"],
               seeds={"cd"}, graph_scores={"weak_nb": 0.1, "cd": 1.0})
ok(out == ["cd"], f"chained constraints compose, got {out}")

print(f"OK: {checks} assertions passed")
