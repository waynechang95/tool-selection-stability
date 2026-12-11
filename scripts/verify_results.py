#!/usr/bin/env python3
"""Verify and re-aggregate the thesis artifacts without a model or dataset checkout."""

import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
from math import isclose, log2
import json
from pathlib import Path
from statistics import mean

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
EXPECTED = ARTIFACTS / "expected-results.json"


def read_rows(folder, filename):
    with (folder / filename).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_hashes(folder, required):
    manifest = read_json(folder / "manifest.json")
    digests = manifest["artifact_sha256"]
    for name in required:
        if name not in digests:
            raise ValueError(f"Missing artifact digest: {folder.name}/{name}")
        expected = digests[name]
        actual = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Artifact changed: {folder.name}/{name}")


def indexed(rows, key):
    result = {}
    for row in rows:
        identifier = row[key]
        if identifier in result:
            raise ValueError(f"Duplicate {key}: {identifier}")
        result[identifier] = row
    return result


def ranking_metrics(ranking, reference):
    top = ranking[:10]
    hits = len(reference.intersection(top))
    gain = sum(1 / log2(i + 2) for i, tool in enumerate(top) if tool in reference)
    ideal = sum(1 / log2(i + 2) for i in range(min(10, len(reference))))
    return dict(recall_at_10=hits / len(reference), ndcg_at_10=gain / ideal,
                all_relevant_at_10=hits == len(reference))


def toolbench(folder):
    queries = indexed(read_rows(folder, "queries.jsonl"), "query_id")
    rankings = indexed(read_rows(folder, "rankings.jsonl"), "query_id")
    if queries.keys() != rankings.keys():
        raise ValueError("ToolBench ranking and query cohorts differ")
    rows = list(queries.values())
    for qid, row in queries.items():
        evidence = rankings[qid]
        gold = set(evidence["reference_tools"])
        top30 = evidence["a2_top30"]
        a5, a6 = evidence["a5_top10"], evidence["a6_top10"]
        for items, length in ((top30, 30), (a5, 10), (a6, 10)):
            if len(items) != length or len(set(items)) != length:
                raise ValueError(f"{qid}: invalid ranking length or duplicate tool")
        if (not gold or len(evidence["reference_tools"]) != len(gold)
                or len(gold) != row["reference_count"]
                or len(gold.intersection(top30)) != row["a2_hits_at_30"]
                or not set(a5).issubset(top30)):
            raise ValueError(f"{qid}: inconsistent reference, shortlist or reranking")
        for method, ranking in (("A2", top30), ("A5", a5), ("A6", a6)):
            row["metrics"][method] = ranking_metrics(ranking, gold)
    cohort = {
        "queries": len(rows),
        "a2_all_at_30": sum(r["a2_hits_at_30"] == r["reference_count"] for r in rows),
        "a2_recall_at_30": mean(r["a2_hits_at_30"] / r["reference_count"] for r in rows),
    }
    metrics = ("recall_at_10", "ndcg_at_10", "all_relevant_at_10")
    methods = {}
    for method in ("A0", "A1", "A2", "A3", "A4", "A5", "A6"):
        values = [row["metrics"][method] for row in rows]
        methods[method] = {key: mean(row[key] for row in values) for key in metrics}
        methods[method]["all_at_10_count"] = sum(bool(row["all_relevant_at_10"]) for row in values)
    return {"cohort": cohort, "methods": methods,
            "archived_cost": read_json(folder / "full-pool-cost.json")}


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
    narrative = defaultdict(lambda: dict(eligible=0, overrides=0))
    for row in read_rows(folder, "narrative-decisions.jsonl"):
        stats = narrative[row["policy"]]
        scores = row["probabilities"]
        previous = row["previous"]
        if previous in scores:
            stats["eligible"] += 1
            stats["overrides"] += row["selected"] == previous and scores[previous] < max(scores.values())
    successful = {}
    for policy in ("none", "margin_0.05"):
        successful[policy] = {(row["task_id"], row["variant"]): row["steps"] for row in episodes
                              if row["template"] == "narrative" and row["policy"] == policy and row["success"]}
    common = successful["none"].keys() & successful["margin_0.05"].keys()
    paired = dict(common=len(common), mean_steps={policy: mean(steps[key] for key in common)
                                                  for policy, steps in successful.items()})
    return dict(independent_tasks=len({row["task_id"] for row in episodes}),
                fixed_cases=len({row["case_id"] for row in decisions}),
                policies=policies, fixed_state=fixed_state, narrative_overrides=narrative,
                narrative_paired_success=paired)


def history(folder):
    cohort = read_json(folder / "historical-cohort.json")
    pairs = read_rows(folder, "historical-pairs.jsonl")
    same = sum(pair["previous"] == pair["successor"] for pair in pairs)
    observed = dict(planned_tasks=cohort["planned_tasks"],
                    tasks_with_steps=len(set(cohort["tasks_with_steps"])),
                    adjacent_pairs=len(pairs), repeats=same, switches=len(pairs) - same,
                    public_graph_overlap=sum(pair["public_graph_edge"] for pair in pairs),
                    archived_legacy_joint_triggers=cohort["legacy_joint_triggers"])
    states = read_rows(folder, "pilot-states.jsonl")
    archived = read_json(folder / "pilot-summary.json")
    by_task = defaultdict(list)
    for state in states:
        by_task[state["task"]].append(state)
    metrics = {}
    for method in ("graph", "undirected", "directed"):
        ranks = [[row["ranks"][method] or float("inf") for row in task] for task in by_task.values()]
        metrics[method] = dict(
            mrr_at_10=mean(mean(1 / rank if rank <= 10 else 0 for rank in task) for task in ranks),
            hit_at_10=mean(mean(rank <= 10 for rank in task) for task in ranks))
    return dict(historical=observed, pilot=dict(scored_states=len(states), scored_tasks=len(by_task),
                different_target_rank=sum(row["ranks"]["directed"] != row["ranks"]["undirected"]
                                          for row in states), metrics=metrics,
                archived_counts={key: archived[key] for key in (
                    "planned_tasks", "completed_archived_tasks", "training_tasks", "training_directed_edges",
                    "counts", "model_requests")}))


def recent_graph(folder):
    states = read_rows(folder, "fixed-states.jsonl")
    labeled = defaultdict(list)
    for row in states:
        if row["metrics"]["BM25"] is not None:
            labeled[row["task_id"]].append(row)
    all_at_10 = {
        method: mean(mean(row["metrics"][method]["all"] for row in task) for task in labeled.values())
        for method in ("BM25", "B4R_decider", "B4R_graph_decider")
    }
    fixed = dict(tasks=len({row["task_id"] for row in states}), states=len(states),
                 scored_states=sum(map(len, labeled.values())), task_macro_all_at_10=all_at_10,
                 rescued=sum(len(row["rescued"]) for row in states),
                 displaced=sum(len(row["displaced"]) for row in states))
    return dict(fixed=fixed, archived_closed=read_json(folder / "closed-summary.json"),
                archived_progress=read_json(folder / "progress-snapshots.json"))


CHECKS = {
    "toolbench-retrieval": (toolbench, ("queries.jsonl", "rankings.jsonl", "full-pool-cost.json")),
    "bfcl-graph-fixed-state": (graph, ("states.jsonl", "closed-loop-12.jsonl", "closed-loop-40.jsonl")),
    "bfcl-candidate-budget": (budget, ("episodes.jsonl",)),
    "synthetic-inertia": (synthetic, ("episodes.jsonl", "fixed-state-decisions.jsonl", "narrative-decisions.jsonl")),
    "bfcl-history-sequence": (history, ("historical-cohort.json", "historical-pairs.jsonl",
                                        "pilot-states.jsonl", "pilot-summary.json")),
    "bfcl-recent-graph": (recent_graph, ("fixed-states.jsonl", "closed-summary.json", "progress-snapshots.json")),
}


def verify_expected(actual, expected, label):
    for key, value in expected.items():
        field = f"{label}/{key}"
        observed = actual.get(key)
        if isinstance(value, dict):
            if not isinstance(observed, dict):
                raise ValueError(f"{field}: missing result group")
            verify_expected(observed, value, field)
            continue
        if isinstance(value, float):
            matches = type(observed) in (int, float) and isclose(observed, value, rel_tol=0, abs_tol=0.00005)
        else:
            matches = type(observed) is type(value) and observed == value
        if not matches:
            raise ValueError(f"{field}: expected {value}, got {observed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", choices=("all", *CHECKS), nargs="?", default="all")
    selection = parser.parse_args().result
    names = CHECKS if selection == "all" else (selection,)
    try:
        expected = read_json(EXPECTED)
        output = {}
        for name in names:
            folder = ARTIFACTS / name
            aggregate, files = CHECKS[name]
            verify_hashes(folder, files)
            output[name] = aggregate(folder)
            if not expected[name]["metrics"]:
                raise ValueError(f"{name}: missing reference metrics")
            verify_expected(output[name], expected[name]["metrics"], name)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
