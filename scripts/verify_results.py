#!/usr/bin/env python3
"""Verify and re-aggregate the thesis artifacts without a model or dataset checkout."""

import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
from statistics import mean

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"


def read_rows(folder, filename):
    with (folder / filename).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def verify_hashes(folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["artifact_sha256"].items():
        actual = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Artifact changed: {folder.name}/{name}")


def toolbench(folder):
    rows = read_rows(folder, "queries.jsonl")
    cohort = {
        "queries": len(rows),
        "a2_all_at_30": sum(r["a2_hits_at_30"] == r["reference_count"] for r in rows),
        "a2_recall_at_30": mean(r["a2_hits_at_30"] / r["reference_count"] for r in rows),
    }
    metrics = ("recall_at_10", "ndcg_at_10", "all_relevant_at_10")
    methods = {}
    for method in ("A0", "A1", "A2", "A3", "A4", "A5"):
        values = [row["metrics"][method] for row in rows]
        methods[method] = {key: mean(row[key] for row in values) for key in metrics}
        methods[method]["all_at_10_count"] = sum(bool(row["all_relevant_at_10"]) for row in values)
    return {"cohort": cohort, "methods": methods}


def graph(folder):
    states = read_rows(folder, "states.jsonl")
    pools = {}
    for size in (32, 64):
        pool = [row for row in states if row["pool_size"] == size]
        labeled = [row for row in pool if row["reference_tools"]]
        methods = {}
        for method in ("BM25", "up_to_three", "one_slot", "one_slot_ranks_11_to_15"):
            all_by_task = defaultdict(list)
            rescued = displaced = 0
            for row in labeled:
                gold = set(row["reference_tools"])
                baseline_hits = gold.intersection(row["rankings"]["BM25"])
                hits = gold.intersection(row["rankings"][method])
                all_by_task[row["task_id"]].append(hits == gold)
                rescued += len(hits - baseline_hits)
                displaced += len(baseline_hits - hits)
            methods[method] = dict(all_at_10_task_macro=mean(map(mean, all_by_task.values())),
                                   rescued=rescued, displaced=displaced)
        pools[str(size)] = dict(states=len(pool), scored_states=len(labeled), methods=methods)

    closed_loop = {}
    for size in (12, 40):
        outcomes = [row["outcomes"] for row in read_rows(folder, f"closed-loop-{size}.jsonl")]
        complete = [pair for pair in outcomes if all(row["status"] == "completed" for row in pair.values())]
        closed_loop[str(size)] = {
            "planned": len(outcomes),
            "paired_completed": len(complete),
            "bm25_success": sum(pair["B1"]["success"] for pair in complete),
            "graph_success": sum(pair["B1_graph_rank_gate"]["success"] for pair in complete),
            "flipped": sum(pair["B1"]["success"] != pair["B1_graph_rank_gate"]["success"] for pair in complete),
        }
    return {"pools": pools, "closed_loop": closed_loop}


def budget(folder):
    rows = read_rows(folder, "episodes.jsonl")
    methods = ("Bfull", "B1", "B4R_choice2")
    groups = {}
    outcomes = {}
    for method in methods:
        planned = [row for row in rows if row["method"] == method]
        completed = [row for row in planned if row["status"] == "completed"]
        outcomes[method] = {row["task_id"]: row["success"] for row in completed}
        cost_keys = ("requests", "input_tokens", "output_tokens", "missing_usage",
                     "laya_calls", "laya_input_tokens", "laya_missing_usage")
        groups[method] = {
            "planned": len(planned),
            "completed": len(completed),
            "success": sum(outcomes[method].values()),
            **{key: sum(row[key] for row in planned) for key in cost_keys},
            "chat_seconds": sum(row["chat_ms"] for row in planned) / 1000,
            "laya_seconds": sum(row["laya_ms"] for row in planned) / 1000,
        }

    pairs = {}
    for left, right in combinations(methods, 2):
        a, b = outcomes[left], outcomes[right]
        common = a.keys() & b.keys()
        counts = Counter((a[task], b[task]) for task in common)
        pairs[f"{left} / {right}"] = dict(
            common=len(common), both=counts[True, True], left_only=counts[True, False],
            right_only=counts[False, True], neither=counts[False, False],
            unresolved=groups[left]["planned"] - len(common),
        )
    common = set.intersection(*(set(outcomes[method]) for method in methods))
    return {"groups": groups, "paired": pairs,
            "three_way": {"common": len(common),
                          "success": {method: sum(outcomes[method][task] for task in common) for method in methods}}}


def synthetic(folder):
    episodes = read_rows(folder, "episodes.jsonl")
    decisions = read_rows(folder, "fixed-state-decisions.jsonl")
    policies = defaultdict(dict)
    for template, policy in sorted({(row["template"], row["policy"]) for row in episodes}):
        rows = [row for row in episodes if (row["template"], row["policy"]) == (template, policy)]
        policies[template][policy] = dict(
            episodes=len(rows), successes=sum(row["success"] for row in rows),
            mean_steps=mean(row["steps"] for row in rows),
            mean_switching_rate=mean(row["switching_rate"] for row in rows),
            no_progress_calls=sum(row["no_progress_calls"] for row in rows),
        )
    fixed_state = {}
    for template in sorted({row["template"] for row in decisions}):
        rows = [row for row in decisions if row["template"] == template]
        fixed_state[template] = dict(requests=len(rows),
                                     correct=sum(row["selected_tool"] in row["acceptable_actions"] for row in rows))
    return dict(independent_tasks=len({row["task_id"] for row in episodes}),
                fixed_cases=len({row["case_id"] for row in decisions}),
                policies=policies, fixed_state=fixed_state)


CHECKS = {
    "toolbench-retrieval": toolbench,
    "bfcl-graph-fixed-state": graph,
    "bfcl-candidate-budget": budget,
    "synthetic-inertia": synthetic,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", choices=("all", *CHECKS), nargs="?", default="all")
    selection = parser.parse_args().result
    names = CHECKS if selection == "all" else (selection,)
    try:
        output = {}
        for name in names:
            folder = ARTIFACTS / name
            verify_hashes(folder)
            output[name] = CHECKS[name](folder)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
