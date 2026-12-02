"""Compare B1 and B1+public schema graph on fixed BFCL reference turn starts."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from math import log2
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

from .core import ROOT, Backend, BM25, digest, file_hash, load_rows, ranking, render_call
from .run import Selector, reference_trajectory

BASELINE = ROOT / "results/bfcl_b1_graph_baseline_20261122"
GRAPH = ROOT / "data/tool_graphs/bfcl_public_schema_v1"
OUTPUT = ROOT / "results/bfcl_graph_fixed_state_v1"
BFCL = ROOT.parent / "Agent/gorilla/berkeley-function-call-leaderboard"
SEED_COUNT, PROTECTED, K = 5, 7, 10


def read_json(path: Path):
    return json.loads(path.read_text())


def expand(ordered: list[str], adjacency: dict) -> tuple[list[str], dict]:
    """Use graph evidence to fill up to three slots, then fall back to BM25."""
    prefix = ordered[:PROTECTED]
    positions = {alias: index for index, alias in enumerate(ordered)}
    evidence = defaultdict(list)
    for alias in ordered[:SEED_COUNT]:
        for edge in adjacency.get(alias, []):
            dest = edge["to_tool"]
            if dest in positions and dest not in prefix:
                evidence[dest].append(edge)
    scores = {dest: sum(edge["weight"] for edge in edges)
              for dest, edges in evidence.items()}
    neighbors = sorted(scores, key=lambda t: (-scores[t], positions[t], t))[:K-PROTECTED]
    result = prefix + neighbors
    result.extend(t for t in ordered if t not in result and len(result) < K)
    return result, {
        "seeds": ordered[:SEED_COUNT],
        "graph_selected": neighbors,
        "fallback": result[len(prefix)+len(neighbors):],
        "contributions": {t: evidence[t] for t in neighbors},
        "added": sorted(set(result) - set(ordered[:K])),
        "displaced": sorted(set(ordered[:K]) - set(result)),
    }


def retrieval_query(messages: list[dict], budget: int) -> str:
    """Mirror the existing runner's whole-message, newest-first query."""
    parts = []
    length = 0
    for message in reversed(messages):
        part = str(message["content"])
        if parts and length + len(part) > budget:
            break
        parts.append(part)
        length += len(part)
    return "\n".join(parts)


def evaluate(ids: list[str], target: set[str]) -> dict | None:
    if not target:
        return None
    hits = len(set(ids) & target)
    ideal = sum(1 / log2(i+2) for i in range(min(K, len(target))))
    dcg = sum(1 / log2(i+2) for i, tool in enumerate(ids) if tool in target)
    return dict(recall=hits/len(target), all=hits==len(target), ndcg=dcg/ideal)


def summarize(rows: list[dict]) -> dict:
    labeled = [r for r in rows if r["metrics"]["B1"] is not None]
    groups = defaultdict(list)
    for r in labeled:
        groups[r["task_id"]].append(r)
    values = {}
    for arm in ("B1", "B1+Graph"):
        values[arm] = {
            metric: mean(mean(r["metrics"][arm][metric] for r in group) for group in groups.values())
            for metric in ("recall", "all", "ndcg")
        }
    deltas = [r["metrics"]["B1+Graph"]["recall"] - r["metrics"]["B1"]["recall"]
              for r in labeled]
    return dict(
        tasks=len({r["task_id"] for r in rows}), scored_tasks=len(groups),
        states=len(rows), scored_states=len(labeled), empty_reference_states=len(rows)-len(labeled),
        metrics_task_macro=values,
        delta_task_macro={m: values["B1+Graph"][m]-values["B1"][m] for m in values["B1"]},
        graph_triggered=sum(bool(r["expansion"]["graph_selected"]) for r in rows),
        set_changed=sum(bool(r["expansion"]["added"]) for r in rows),
        improved_states=sum(d>0 for d in deltas), worsened_states=sum(d<0 for d in deltas),
        rescued_target_tools=sum(len(r["rescued_targets"]) for r in labeled),
        displaced_target_tools=sum(len(r["displaced_targets"]) for r in labeled),
        pool_missing_target_states=sum(bool(r["targets_outside_pool"]) for r in labeled),
        timing_median_ms={key:median(r["timings_ms"][key] for r in rows)
                          for key in ("bm25", "graph_extra")},
    )


def run(checkout: Path, output: Path) -> None:
    baseline_manifest = read_json(BASELINE / "baseline_manifest.json")
    for name, expected in baseline_manifest["outputs_sha256"].items():
        if file_hash(BASELINE/name) != expected:
            raise ValueError(f"Frozen baseline artifact changed: {name}")
    config = read_json(BASELINE / "effective_config.json")
    if config["retrieval"]["primary_k"] != K:
        raise ValueError("B1 cutoff differs from fixed-state experiment")
    run_dir = ROOT / baseline_manifest["source_dir"]
    manifest_path = run_dir / "manifest.json"
    if file_hash(manifest_path) != baseline_manifest["source_artifacts_sha256"]["manifest.json"]:
        raise ValueError("Historical manifest changed")
    old_manifest = read_json(manifest_path)
    dataset = checkout / "bfcl_eval/data"
    task_path = dataset / "BFCL_v4_multi_turn_base.json"
    label_path = dataset / "possible_answer" / task_path.name
    backend = Backend(checkout)
    sources = (task_path, label_path, *backend.docs_paths)
    for path in sources:
        rel = path.resolve().relative_to(checkout.resolve())
        hashes = [h for p,h in old_manifest["sources"].items() if Path(p).as_posix().endswith("/"+rel.as_posix())]
        if hashes != [file_hash(path)]:
            raise ValueError(f"Frozen source mismatch: {rel}")
    jobs = read_json(BASELINE / "b1_jobs.json")
    graph_path = GRAPH / "schema_graph.json"
    graph_manifest = read_json(GRAPH / "graph_manifest.json")
    if file_hash(graph_path) != graph_manifest["outputs_sha256"][graph_path.name]:
        raise ValueError("Graph hash mismatch")
    if any(file_hash(p)!=graph_manifest["inputs_sha256"].get(p.name) for p in backend.docs_paths):
        raise ValueError("Graph documentation differs from live registry sources")
    adjacency = read_json(graph_path)["adjacency"]
    if set(adjacency)!=set(backend.registry) or sum(map(len,adjacency.values()))!=33:
        raise ValueError("Expected frozen graph v1 with 128 registered nodes and 33 edges")
    tasks = {r["id"]:r for r in load_rows(task_path)}
    labels = {r["id"]:r["ground_truth"] for r in load_rows(label_path)}
    selector = Selector(config, backend, output)
    rows = []
    for job in jobs:
        task_id = job["task_id"]
        task = tasks[task_id]
        pool = job["pool_ids"]
        if len(pool)!=job["pool_size"] or len(set(pool))!=len(pool) or digest(pool)!=job["pool_hash"]:
            raise ValueError(f"Frozen pool mismatch: {job['job_id']}")
        references = reference_trajectory(task, labels[task_id], backend)
        if len(references)!=len(task["question"]):
            raise ValueError(f"Reference turn count mismatch: {task_id}")
        classes = sorted({backend.registry[a]["backend"] for a in pool} | set(task["involved_classes"]))
        instances = backend.instances(task, classes, config["seed"])
        history = []
        for turn, (messages, reference) in enumerate(zip(task["question"], references)):
            history.extend(messages)
            query = retrieval_query(history, config["runner"]["retrieval_history_char_budget"])
            start = perf_counter_ns()
            ordered = ranking(BM25({a:backend.registry[a]["document"] for a in pool}).scores(query), len(pool))
            bm25_ms = (perf_counter_ns()-start)/1e6
            baseline = ordered[:K]
            assert sorted(baseline)==selector.select("B1",query,pool)[0]
            start = perf_counter_ns()
            expanded, audit = expand(ordered, adjacency)
            graph_ms = (perf_counter_ns()-start)/1e6
            assert len(expanded)==len(set(expanded))==K and set(expanded)<=set(pool)
            assert expanded[:PROTECTED]==baseline[:PROTECTED]
            assert audit["graph_selected"] or expanded==baseline
            # Current-turn labels are accessed for scoring and replay AFTER ranking.
            # Prior replay observations build the next oracle-state prefix.
            calls = reference["steps"][0]["calls"]
            targets = {c["name"] for c in calls}
            rows.append(dict(
                task_id=task_id, job_id=job["job_id"], pool_size=job["pool_size"],
                pool_hash=job["pool_hash"], turn=turn, decision=0,
                state_source="reference_turn_start", history_hash=digest(history), query_hash=digest(query),
                bm25_ranked=ordered, b1=baseline, b1_graph=expanded, expansion=audit,
                rendered_tool_order={"B1":sorted(baseline), "B1+Graph":sorted(expanded)},
                reference_tools=sorted(targets), targets_outside_pool=sorted(targets-set(pool)),
                rescued_targets=sorted(targets & set(audit["added"])),
                displaced_targets=sorted(targets & set(audit["displaced"])),
                metrics={"B1":evaluate(baseline, targets),"B1+Graph":evaluate(expanded,targets)},
                timings_ms={"bm25":bm25_ms,"graph_extra":graph_ms},
            ))
            if calls:
                responses = backend.execute(calls, instances, set(pool))
                if any(r.startswith("Error during execution:") for r in responses):
                    raise ValueError(f"Reference execution failed: {job['job_id']} turn {turn}")
                history.append({"role":"assistant","content":"["+", ".join(render_call(c) for c in calls)+"]"})
                history.append({"role":"user","content":"Tool execution results:\n"+json.dumps(
                    [dict(call=render_call(c),result=r) for c,r in zip(calls,responses)],ensure_ascii=False)})
            history.append({"role":"assistant","content":"[]"})
    summary = {str(n): summarize([r for r in rows if r["pool_size"]==n]) for n in (32,64)}
    provenance = dict(
        scope="development / oracle reference turn starts / ranking only",
        inputs_sha256={str(p.relative_to(checkout)):file_hash(p) for p in sources},
        baseline_manifest_sha256=file_hash(BASELINE/"baseline_manifest.json"),
        graph_sha256=file_hash(graph_path),
        code_sha256={str(p.relative_to(ROOT)):file_hash(p) for p in
                     (Path(__file__), Path(__file__).with_name("run.py"),
                      Path(__file__).with_name("core.py"), ROOT/"scripts/run_strong_baseline.py")},
        expansion=dict(seeds=SEED_COUNT, protected=PROTECTED, k=K,
                       tie_break="graph support sum descending, then BM25 rank, then ID"),
        notes=["One state per turn start, prior turns replayed; no Gemma requests",
               "Current turn reference-tool set is a proxy for coverage, not a required simultaneous call set",
               "Empty-reference states have no retrieval score; abstention is a later model metric",
               "Timing measures one full BM25 ranking and incremental graph expansion, not closed-loop latency"],
    )
    output.mkdir(parents=True, exist_ok=False)
    for name, value in (("manifest.json",provenance),("summary.json",summary)):
        (output/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n")
    with (output/"states.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row,ensure_ascii=False)+"\n")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bfcl", type=Path, default=BFCL)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.bfcl.resolve(), args.output.resolve())
