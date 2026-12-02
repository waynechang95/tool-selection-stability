"""Standalone tests for inertia controllers. Run: python3 tests/test_inertia.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from tool_stability.inertia import (make_inertia, NoInertia, FixedInertia,
                                     SwitchingMargin, AdaptiveInertia,
                                     GraphAwareInertia, chain_transition_provider)

checks = 0


def ok(cond, msg):
    global checks
    assert cond, "FAIL: " + msg
    checks += 1


# --- none: pure argmax, ignores history ---
c = NoInertia()
ok(c.select({"a": 0.9, "b": 0.1}, []) == "a", "none picks argmax")
ok(c.select({"a": 0.4, "b": 0.6}, ["a"]) == "b", "none ignores history")

# --- fixed: last tool gets bonus, can flip a close call ---
c = FixedInertia(strength=0.3)
ok(c.select({"a": 0.55, "b": 0.45}, ["b"]) == "b", "fixed keeps last on close call")
ok(c.select({"a": 0.95, "b": 0.05}, ["b"]) == "a", "fixed still switches when gap large")
ok(c.select({"a": 0.5, "b": 0.5}, []) in {"a", "b"}, "fixed no history = no crash")

# --- fixed decay: earlier tools get smaller bonus ---
c = FixedInertia(strength=0.4, decay=0.5)
adj = c.adjust({"a": 0.0, "b": 0.0, "c": 0.0}, ["a", "b"])  # b most recent
ok(adj["b"] > adj["a"] > adj["c"], "fixed decay orders by recency")

# --- margin: only switch when beaten by > margin ---
c = SwitchingMargin(margin=0.2)
# normalized gap = (new-old)/top ; 0.55->old/new=0.909/1.0 gap 0.091 < 0.2 -> stay
ok(c.select({"old": 0.5, "new": 0.55}, ["old"]) == "old", "margin blocks small gain (gap .091<.2)")
# 0.9 -> old/new=0.556/1.0 gap 0.444 > 0.2 -> switch
ok(c.select({"old": 0.5, "new": 0.9}, ["old"]) == "new", "margin allows big gain (gap .444>.2)")

# --- adaptive: strong inertia when uncertain, weak when confident ---
c = AdaptiveInertia(base_strength=0.4)
# uncertain (tiny gap) -> sticks with last even though 'new' nominally higher
ok(c.select({"old": 0.50, "new": 0.52}, ["old"]) == "old", "adaptive sticks when uncertain")
# confident (huge gap) -> switches
ok(c.select({"old": 0.05, "new": 0.95}, ["old"]) == "new", "adaptive switches when confident")

# --- graph_aware: bonus flows along CHAIN_TO transitions ---
edges = {("cd", "ls"): 10.0, ("cd", "pwd"): 2.0}
fn = chain_transition_provider(edges)
ok(abs(fn("cd", "ls") - 1.0) < 1e-9, "transition normalized to 1.0 for max edge")
ok(abs(fn("cd", "pwd") - 0.2) < 1e-9, "transition normalized proportionally")
ok(fn("cd", "unknown") == 0.0, "no edge -> 0")
c = GraphAwareInertia(strength=0.5, self_weight=0.0, transition_fn=fn)
# ls and pwd tie on raw score; graph says cd->ls is the strong next -> ls wins
ok(c.select({"ls": 0.3, "pwd": 0.3, "rm": 0.3}, ["cd"]) == "ls", "graph_aware prefers chained next tool")

# --- factory ---
ok(isinstance(make_inertia({"type": "fixed", "strength": 0.2}), FixedInertia), "factory builds fixed")
ok(isinstance(make_inertia("none"), NoInertia), "factory from string")
ok(isinstance(make_inertia(None), NoInertia), "factory default = none")

print(f"OK: {checks} assertions passed")
