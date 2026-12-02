"""StableToolBench adapter tests (offline, no external deps).
Run: python3 tests/test_stabletoolbench.py   (skips gracefully if ToolBench data absent)"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from tool_stability.adapters.stabletoolbench import StableToolBenchAdapter, api_id

DATA = os.path.join(os.path.dirname(__file__), "..", "..", "ToolBench", "data")
checks = 0


def ok(cond, msg):
    global checks
    assert cond, "FAIL: " + msg
    checks += 1


ok(api_id("Random Word API", "Get Word by Start") == "Random Word API::Get Word by Start",
   "api_id joins tool::api")

if not os.path.exists(os.path.join(DATA, "test_instruction", "G2_instruction.json")):
    print(f"SKIP: ToolBench data not found at {DATA} ({checks} struct assertions passed)")
    sys.exit(0)

a = StableToolBenchAdapter(DATA)
tasks = a.load_tasks()
ok(len(tasks) > 0, "loads tasks")
ok(all({"id", "query", "gold", "candidates"} <= set(t) for t in tasks), "task schema")
ok(all(isinstance(t["gold"], set) for t in tasks), "gold is a set")

pool = a.tool_pool()
ok(len(pool) > 0 and all("description" in v for v in pool.values()), "pool has descriptions")

# every gold id should be a well-formed tool::api string
some_gold = next((g for t in tasks for g in t["gold"]), None)
ok(some_gold is not None and "::" in some_gold, "gold ids are tool::api")

edges = a.graph_edges()
ok("co_occurs" in edges and isinstance(edges["co_occurs"], dict), "graph has co_occurs")

s = a.summary()
ok(s["n_tasks"] == len(tasks) and s["n_tools"] == len(pool), "summary consistent")

print(f"OK: {checks} assertions passed  | {s}")
