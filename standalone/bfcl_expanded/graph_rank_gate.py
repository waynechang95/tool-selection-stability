"""Compare one-slot graph expansion rules on the saved BFCL fixed states."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter_ns

from .core import ROOT, file_hash
from .graph_fixed_state import GRAPH, K, OUTPUT, SEED_COUNT, evaluate, expand, read_json, summarize

MAX_BM25_RANK = 15
GATED = "B1+Graph (one slot, ranks 11–15)"
ONE_SLOT = "B1+Graph (one slot, no gate)"
OLD = "B1+Graph (original v1)"


def one_slot(ordered: list[str], adjacency: dict, rank_limit: int) -> tuple[list[str], dict]:
    """Select at most one graph neighbor outside top10 within the rank limit."""
    positions = {tool: rank for rank, tool in enumerate(ordered, 1)}
    evidence = defaultdict(list)
    for seed in ordered[:SEED_COUNT]:
        for edge in adjacency.get(seed, []):
            candidate = edge["to_tool"]
            if K < positions.get(candidate, len(ordered)+1) <= rank_limit:
                evidence[candidate].append(edge)
    if not evidence:
        return ordered[:K], {}
    chosen = min(evidence, key=lambda t: (-sum(e["weight"] for e in evidence[t]), positions[t], t))
    return ordered[:K-1]+[chosen], {
        "added": chosen, "displaced": ordered[K-1], "bm25_rank": positions[chosen],
        "edges": evidence[chosen],
    }


def score_arm(row: dict, ranked: list[str], elapsed: float) -> dict:
    baseline = set(row["b1"])
    graph = set(ranked)
    target = set(row["reference_tools"])
    added, displaced = graph-baseline, baseline-graph
    return dict(
        task_id=row["task_id"],
        metrics={"B1":row["metrics"]["B1"], "B1+Graph":evaluate(ranked,target)},
        expansion={"graph_selected":bool(added), "added":bool(added)},
        rescued_targets=sorted(added & target), displaced_targets=sorted(displaced & target),
        targets_outside_pool=row["targets_outside_pool"],
        timings_ms={"bm25":row["timings_ms"]["bm25"], "graph_extra":elapsed},
    )


def run(output: Path) -> None:
    graph_path = GRAPH / "schema_graph.json"
    manifest = OUTPUT / "manifest.json"
    input_states = OUTPUT / "states.jsonl"
    graph_hash = file_hash(graph_path)
    if graph_hash != read_json(manifest)["graph_sha256"]:
        raise ValueError("Graph changed since the original fixed-state run")
    adjacency = read_json(graph_path)["adjacency"]
    source = [json.loads(line) for line in input_states.read_text().splitlines()]
    if len(source) != 1334 or len({(r["job_id"],r["turn"]) for r in source}) != 1334:
        raise ValueError("Expected all 1,334 unique original fixed states")
    grouped = defaultdict(list)
    results = []
    for row in source:
        ordered = row["bm25_ranked"]
        assert len(ordered)==row["pool_size"] and len(set(ordered))==len(ordered)
        assert row["b1"]==ordered[:K]
        assert row["b1_graph"]==expand(ordered,adjacency)[0]
        assert row["metrics"]["B1"]==evaluate(ordered[:K],set(row["reference_tools"]))
        grouped[row["pool_size"],OLD].append(row)
        result = {k:row[k] for k in ("task_id","job_id","turn","pool_size","pool_hash","query_hash")}
        for arm, limit in ((ONE_SLOT,len(ordered)), (GATED,MAX_BM25_RANK)):
            begin = perf_counter_ns()
            ranked, audit = one_slot(ordered,adjacency,limit)
            elapsed = (perf_counter_ns()-begin)/1e6
            assert len(set(ranked))==len(ranked)==K and ranked[:K-1]==ordered[:K-1]
            assert set(ranked)<=set(ordered)
            assert (ranked!=ordered[:K])==bool(audit)
            scored = score_arm(row,ranked,elapsed)
            grouped[row["pool_size"],arm].append(scored)
            result[arm] = dict(ranked=ranked, swap=audit, metrics=scored["metrics"]["B1+Graph"],
                               rescued_targets=scored["rescued_targets"],
                               displaced_targets=scored["displaced_targets"], graph_extra_ms=elapsed)
        results.append(result)
    summary = {str(size):{arm:summarize(grouped[size,arm]) for arm in (OLD,ONE_SLOT,GATED)}
               for size in (32,64)}
    provenance = dict(
        scope="development; identical saved reference turn-start states; no model calls",
        source_states_sha256=file_hash(input_states), source_manifest_sha256=file_hash(manifest),
        graph_sha256=graph_hash, code_sha256={"rank_gate":file_hash(Path(__file__)),
                                              "fixed_state":file_hash(Path(__file__).with_name("graph_fixed_state.py"))},
        policy=dict(seed_count=SEED_COUNT, k=K, max_replacements=1, gated_rank_range=[K+1,MAX_BM25_RANK],
                    priority="edge weight sum descending, BM25 rank, tool ID",
                    fallback="unchanged B1", control="one slot, any rank below top10"),
    )
    output.mkdir(parents=True,exist_ok=False)
    for name, value in (("manifest.json",provenance),("summary.json",summary)):
        (output/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n")
    with (output/"states.jsonl").open("w") as stream:
        for row in results:
            stream.write(json.dumps(row,ensure_ascii=False)+"\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"results/bfcl_graph_rank_gate_v1")
    run(parser.parse_args().output)
