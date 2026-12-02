"""ToolBench pilot for public schema evidence in Decider reranking."""
from __future__ import annotations

import argparse
from contextlib import closing
import fcntl
from functools import cache
from pathlib import Path
import sqlite3
from statistics import mean

from scripts.run_strong_baseline import metrics, ranking, sha
from standalone.harness.benchmark_data import load_labels
from standalone.strong_baseline.decider import GROUPS, METRICS, QUESTION, read_json
from standalone.strong_baseline.decider_local import load_scores, preflight, request, score
from standalone.strong_baseline.run import ROOT, rows_by_id, save, validate_row

DEFAULT_A5 = ROOT / "results/strong_baseline_decider_local_all500"
DEFAULT_BASELINE = ROOT / "results/strong_baseline_bge_m3"
PREVIOUS_PILOTS = {
    ROOT / "results/toolbench_a7_graph_pilot_4pergroup_v1":
        "46437f4155067923dee6c42f37077c7bad5be3eff09ff4e6c11dfc1f77286eb9",
    ROOT / "results/toolbench_a7_graph_pilot_v1":
        "abda46b677082b3d551ec9e0553e991376e208b1cbcbe9a4ec27e9f63e1da35f",
}
TOOLBENCH_DATA = ROOT.parent / "ToolBench/data"
EVIDENCE_LIMIT = 128

WEEE = "eCommerce/weee_grocery_api_sayweee_com_browsing_searching_details.json"
SCUBA = "Travel/world_scuba_diving_sites_api.json"
WATCHMODE = "Entertainment/watchmode.json"
OTT = "Movies/ott_details.json"


def build_graph(toolenv: Path) -> dict:
    """Validate the pilot's manually specified edges against public tool files."""
    sources = {}

    @cache
    def api(path: str, name: str) -> tuple[str, dict]:
        file = toolenv / "tools" / path
        sources[path] = sha(file)
        doc = read_json(file)
        matches = [row for row in doc["api_list"] if row["name"] == name]
        if len(matches) != 1:
            raise ValueError(f"Expected one public endpoint {path}::{name}")
        return f"{doc['tool_name']}::{name}", matches[0]

    edges = []

    def edge(source, target, fields, reason, output_contract):
        producer, src = api(*source)
        consumer, dst = api(*target)
        target_fields = {arg["name"]: arg["type"] for arg in dst["required_parameters"]}
        if src.get("statuscode") != 200 or not output_contract(src, dst) or any(
            target_fields.get(param) != expected for param, expected in fields.items()
        ):
            raise ValueError(f"Public schema contract changed for {producer} -> {consumer}")
        edges.append(dict(producer=producer, consumer=consumer, producer_file=source[0],
                          consumer_file=target[0], evidence=reason))

    edge((WEEE, "product search (zipcode, keyword)"), (WEEE, "product details (zipcode, product_id)"),
         {"product_id": "STRING"},
         "Product search supplies product_id to Product details. Product details also requires a zipcode.",
         lambda src, dst: "product_id should come from the product search endpoint" in dst["description"])

    scuba = (SCUBA, "Query Divesites by a country or a region.")
    for target, mapped in (
        (("Travel/airbnb_listings.json", "Listings by lat lng"), {"lat": "NUMBER", "lng": "NUMBER"}),
        (("Weather/wavebase.json", "Ocean Conditions Closest to Latitude / Longitude"),
         {"latitude": "NUMBER", "longitude": "NUMBER"}),
    ):
        edge(scuba, target, mapped,
             f"Dive site data[].lat and data[].lng can supply {' and '.join(mapped)} after numeric conversion.",
             lambda src, dst: all(src["schema"]["properties"]["data"]["items"]["properties"][k]["type"] == "string"
                                  for k in ("lat", "lng")))

    edge((WATCHMODE, "Search"), (WATCHMODE, "Title Seasons"), {"id": "STRING"},
         "Search returns title_results[].imdb_id, which Title Seasons accepts as id for a TV title.",
         lambda src, dst: isinstance(src["body"]["title_results"][0]["imdb_id"], str)
         and "pass an IMDB ID" in dst["required_parameters"][0]["description"])

    for target in ("Title Details", "Additional Title Details"):
        edge((OTT, "Advanced Search"), (OTT, target), {"imdbid": "STRING"},
             f"Advanced Search returns results[].imdbid, which {target} accepts as its required imdbid.",
             lambda src, dst: isinstance(src["body"]["results"][0]["imdbid"], str))
    return {"scope": "manual public-schema pilot", "source_sha256": sources, "edges": edges}


def evidence_for(candidates: list[str], graph: dict) -> dict:
    """Find one-hop paths between each candidate and the RRF top ten."""
    seeds = {tool: i for i, tool in enumerate(candidates[:10])}
    evidence = {}
    for tool in candidates:
        touching = []
        for edge in graph["edges"]:
            producer, consumer = edge["producer"], edge["consumer"]
            if tool == producer:
                neighbor, direction = consumer, "outgoing"
            elif tool == consumer:
                neighbor, direction = producer, "incoming"
            else:
                continue
            if neighbor in seeds:
                touching.append((seeds[neighbor], neighbor, direction, edge["evidence"]))
        evidence[tool] = [
            {"neighbor": neighbor, "direction": direction, "relation": relation}
            for _, neighbor, direction, relation in sorted(touching)[:2]
        ]
    return evidence


def state_for(task: dict, tool: str, docs: dict, evidence: list, method: str) -> tuple[str, str]:
    """Append only candidate-local evidence to the unchanged A5 state prefix."""
    state = f"User request: {task['query']}\nTool document: {docs[tool]}"
    if not evidence:
        return state, ""
    if method == "A7":
        lines = [
            f"{row['direction'].capitalize()} data flow relative to candidate, "
            f"neighbor {row['neighbor']}. {row['relation']}"
            for row in evidence
        ]
        block = "\nGraph evidence:\n" + "\n".join(lines)
    else:
        lines = []
        for row in evidence:
            name = row["neighbor"]
            description = docs[name].partition(": ")[2].split()
            lines.append(f"Neighbor: {name}. {' '.join(description[:10])}")
        block = "\nNeighbor descriptions:\n" + "\n".join(lines)
    return state + block, block


def prepare(args) -> tuple[list, dict, dict, dict, dict]:
    """Freeze the first saved tasks per group and verify the cached A5 baseline."""
    source = read_json(args.a5 / "manifest.json")
    endpoint = f"{args.base_url}/v1/systemone"
    if (source["split"], source["endpoint"], source["model"], source["question"]) != (
        "development", endpoint, args.model, QUESTION
    ):
        raise ValueError("A5 endpoint, model, question, or split differs from A7")
    for name in ("manifest.json", "queries.json", "documents.json", "A2.jsonl"):
        if sha(args.baseline / name) != source["baseline_sha256"][name]:
            raise ValueError(f"A5 frozen baseline differs: {name}")
    for group in GROUPS:
        name = f"{group}_instruction.json"
        if sha(args.labels / name) != source["label_sha256"][name]:
            raise ValueError(f"A5 frozen labels differ: {name}")
    queries = read_json(args.baseline / "queries.json")
    docs = read_json(args.baseline / "documents.json")
    a2 = rows_by_id(args.baseline / "A2.jsonl")
    tasks = []
    for group in GROUPS:
        selected = [task for task in queries if task["group"] == f"toolbench/{group}"][:args.per_group]
        if not selected or (args.per_group is not None and len(selected) != args.per_group):
            raise ValueError(f"Not enough frozen tasks for {group}")
        tasks.extend(selected)
    if args.per_group is None and (len(queries) != 500 or len(tasks) != 500):
        raise ValueError("Expected all 500 frozen development queries across G1/G2/G3")
    if len({task["id"] for task in tasks}) != len(tasks):
        raise ValueError("Duplicate query IDs in the A7 sample")
    graph = build_graph(args.toolenv)
    plan, cached = {}, {}
    identity = read_json(args.a5 / "server.json")
    with closing(sqlite3.connect((args.a5 / "scores.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        for task in tasks:
            qid = task["id"]
            if qid not in source["query_ids"]:
                raise ValueError(f"Missing A5 task: {qid}")
            validate_row(a2[qid], docs)
            candidates = a2[qid]["final_ids"]
            if len(candidates) != 30:
                raise ValueError(f"Expected 30 candidates: {qid}")
            saved = load_scores(db, qid)
            cached[qid] = {tool:saved[tool] for tool in candidates if tool in saved}
            if len(cached[qid]) != 30:
                raise ValueError(f"A5 scores are incomplete: {qid}")
            plan[qid] = dict(candidates=candidates, seeds=candidates[:10],
                             evidence=evidence_for(candidates, graph))
    manifest = dict(split="development", endpoint=endpoint, model=args.model, question=QUESTION,
                    per_group=args.per_group, query_ids=list(plan),
                    evidence_token_limit=EVIDENCE_LIMIT, a5_manifest_sha256=sha(args.a5/"manifest.json"),
                    a5_scores=cached, identity=identity, source_sha256=graph["source_sha256"],
                    code_sha256={file.name:sha(file) for file in (
                        Path(__file__), Path(__file__).with_name("decider_local.py"),
                        Path(__file__).with_name("decider.py"), ROOT / "scripts/run_strong_baseline.py",
                    )})
    for name, data in (("manifest.json", manifest), ("graph.json", graph), ("plan.json", plan)):
        path = args.output / name
        if path.exists():
            old = read_json(path)
            compatible = data
            if name == "manifest.json" and args.output.resolve() in PREVIOUS_PILOTS:
                compatible = {**data, "code_sha256": {
                    **data["code_sha256"], Path(__file__).name: PREVIOUS_PILOTS[args.output.resolve()],
                }}
            if old != data and old != compatible:
                raise ValueError(f"Frozen A7 input changed: {name}. Use a new --output.")
        else:
            save(path, data)
    return tasks, docs, plan, cached, identity


def reuse_pilot(output: Path, plan: dict) -> dict:
    """Reuse existing pilot scores when the exact scoring inputs still match."""
    current = read_json(output / "manifest.json")
    graph = read_json(output / "graph.json")
    keys = ("split", "endpoint", "model", "question", "evidence_token_limit", "identity",
            "source_sha256", "a5_manifest_sha256")
    reused = {}
    for pilot, runner_hash in PREVIOUS_PILOTS.items():
        score_path = pilot / "scores.json"
        if not score_path.exists():
            continue
        old = read_json(pilot / "manifest.json")
        if any(current[key] != old.get(key) for key in keys) or (
            old.get("code_sha256", {}).get(Path(__file__).name) != runner_hash
        ) or graph != read_json(pilot / "graph.json"):
            continue
        old_plan = read_json(pilot / "plan.json")
        for arm, queries in read_json(score_path).items():
            if arm not in ("A7", "A7_neighbor_text"):
                continue
            for qid, rows in queries.items():
                if qid not in plan or plan[qid] != old_plan[qid] or (
                    current["a5_scores"][qid] != old["a5_scores"][qid]
                ):
                    continue
                scores = reused.setdefault(arm, {}).setdefault(qid, {})
                for tool, result in rows.items():
                    if plan[qid]["evidence"].get(tool):
                        scores.setdefault(tool, result)
    return reused


def report(args, plan: dict, cached: dict, saved: dict) -> None:
    """Evaluate complete rankings and show evidence coverage and extra model cost."""
    labels, _ = load_labels(args.labels, ROOT, "toolbench")
    rows = {}
    costs = {}
    for qid, design in plan.items():
        gold = labels[qid]
        candidates = design["candidates"]
        evidence_tools = {tool for tool, lines in design["evidence"].items() if lines}
        plain = ranking({k:r["score"] for k,r in cached[qid].items()}, 30)
        row = dict(evidence_tools=sorted(evidence_tools), ranks={"A2":candidates, "A5":plain}, changes={})
        methods = ["A7"]
        if args.with_control or "A7_neighbor_text" in saved:
            methods.append("A7_neighbor_text")
        for method in methods:
            fresh = saved.get(method, {}).get(qid, {})
            values = list(fresh.values())
            costs.setdefault(method, {})[qid] = dict(
                new_scores=len(values), seconds=sum(r["seconds"] for r in values),
                input_tokens=sum(r["input_tokens"] or 0 for r in values),
                input_usage_missing=sum(r["input_tokens"] is None for r in values),
                output_tokens=sum(r["output_tokens"] or 0 for r in values),
                output_usage_missing=sum(r["output_tokens"] is None for r in values))
            if fresh.keys() == evidence_tools:
                complete = {**cached[qid], **fresh}
                order = ranking({k:r["score"] for k,r in complete.items()}, 30)
                row["ranks"][method] = order
                old, new = gold.intersection(plain[:10]), gold.intersection(order[:10])
                row["changes"][method] = dict(rescued=sorted(new-old), displaced=sorted(old-new))
        row["metrics"] = {m:{key:value[key] for key in METRICS}
                          for m,order in row["ranks"].items() for value in (metrics(order,gold),)}
        rows[qid] = row
    averages = {}
    for method in ("A7", "A7_neighbor_text"):
        matched = [row for row in rows.values() if method in row["metrics"]]
        if matched:
            averages[method] = dict(tasks=len(matched), metrics={
                m:{k:mean(row["metrics"][m][k] for row in matched) for k in METRICS}
                for m in ("A2", "A5", method)})
    save(args.output / "summary.json", dict(tasks=rows, matched=averages, model_usage=costs))
    group_counts = {group:sum(qid.split(":")[1] == group for qid in rows) for group in GROUPS}
    covered = [row for row in rows.values() if row["evidence_tools"]]
    evidence_count = sum(len(row["evidence_tools"]) for row in covered)
    scored_count = sum(cost["new_scores"] for cost in costs["A7"].values())
    lines = ["# ToolBench A7 圖證據評估", "",
             "、".join(f"{group} {count} 題" for group, count in group_counts.items())
             + f"，共 {len(rows)} 題。", "",
             f"圖證據覆蓋 {len(covered)}/{len(rows)} 題，{evidence_count}/{len(rows)*30} 個候選。"
             f"A7 圖證據評分已保存 {scored_count}/{evidence_count} 筆。", "",
             "| 題目 | 有圖證據的候選 | A7 已評分 | A5 Recall@10 | A7 Recall@10 |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for qid, row in rows.items():
        a7 = row["metrics"].get("A7")
        a7_recall = f"{a7['recall_at_10']:.2%}" if a7 else "—"
        lines.append(f"| {qid} | {len(row['evidence_tools'])}/30 | {costs['A7'][qid]['new_scores']} "
                     f"| {row['metrics']['A5']['recall_at_10']:.2%} | {a7_recall} |")
    for arm, comparison in averages.items():
        lines.extend(["", f"{arm} 已有 {comparison['tasks']} 題可配對。", "",
                      "| 方法 | Recall@10 | nDCG@10 | All@10 |", "| --- | ---: | ---: | ---: |"])
        for method, values in comparison["metrics"].items():
            lines.append(f"| {method} | " + " | ".join(f"{values[k]:.2%}" for k in METRICS) + " |")
    lines.extend(["", "| 方法 | 新增評分 | 輸入 tokens | 輸出 tokens | 請求秒數 |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for method, queries in costs.items():
        if not any(cost["new_scores"] for cost in queries.values()):
            continue
        totals = [sum(cost[k] for cost in queries.values()) for k in
                  ("new_scores", "input_tokens", "output_tokens", "seconds")]
        lines.append(f"| {method} | {totals[0]} | {totals[1]:,} | {totals[2]:,} | {totals[3]:.2f} |")
    lines.extend(["", "使用相同 RRF top-30。每題沒有合格邊的候選直接重用其 A5 分數。",
                  "用量包含從既有試跑沿用的同設定評分。",
                  "本輪使用人工核對的少量公開資料流邊。逐題用量及缺失計數見 summary.json。"])
    path = args.output / "report.md.tmp"
    path.write_text("\n".join(lines)+"\n", encoding="utf-8")
    path.replace(args.output / "report.md")
    print(f"Report: {args.output / 'report.md'}")


def execute(args) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tasks, docs, plan, cached, expected_identity = prepare(args)
        path = args.output / "scores.json"
        saved = read_json(path) if path.exists() else reuse_pilot(args.output, plan)
        if saved and not path.exists():
            save(path, saved)
        try:
            if args.stage in ("prepare", "report"):
                return
            methods = ["A7"]
            if args.with_control:
                methods.append("A7_neighbor_text")
            jobs = []
            for method in methods:
                for task in tasks:
                    qid = task["id"]
                    for tool, edges in plan[qid]["evidence"].items():
                        if edges and (args.stage == "check" or tool not in saved.get(method,{}).get(qid,{})):
                            state, block = state_for(task, tool, docs, edges, method)
                            jobs.append((method, qid, tool, state, block))
            if not jobs and args.stage == "run":
                return
            if preflight(args) != expected_identity:
                raise ValueError("Live Decider identity differs from the cached A5 deployment")
            for block in sorted({block for _,_,_,_,block in jobs}):
                tokens = request(f"{args.base_url}/tokenize", {"content":block,"add_special":False}).get("tokens")
                if not isinstance(tokens, list) or len(tokens) > EVIDENCE_LIMIT:
                    raise ValueError("A7 evidence block does not fit 128 Decider tokens")
            if args.stage == "check":
                if jobs:
                    method, qid, tool, request_state, _ = max(jobs, key=lambda job:len(job[3]))
                    save(args.output / "check.json", dict(method=method, qid=qid, tool=tool,
                                                         usage=score(args, request_state)))
                else:
                    print("No validated graph edges are present in the sampled candidates.")
                return
            for method, qid, tool, state, _ in jobs:
                result = score(args, state)
                saved.setdefault(method, {}).setdefault(qid, {})[tool] = result
                save(path, saved)
                print(f"{method} {qid} {tool}: {result['seconds']:.2f}s", flush=True)
        finally:
            report(args, plan, cached, saved)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="run", choices=("prepare", "check", "run", "report"))
    parser.add_argument("--a5", type=Path, default=DEFAULT_A5)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--per-group", type=int,
                        help="Run a smaller sample of this many queries per group (default: all 500)")
    parser.add_argument("--toolenv", type=Path, default=TOOLBENCH_DATA / "toolenv")
    parser.add_argument("--labels", type=Path, default=TOOLBENCH_DATA / "test_instruction")
    parser.add_argument("--base-url", default="http://127.0.0.1:8087")
    parser.add_argument("--model", default="pplx-decider-v1.3")
    parser.add_argument("--with-control", action="store_true", help="Also score candidates with neighbor text only")
    args = parser.parse_args()
    if args.per_group is not None and args.per_group < 1:
        parser.error("--per-group must be at least 1")
    if args.output is None:
        name = ("toolbench_a7_graph_all500_v1" if args.per_group is None
                else f"toolbench_a7_graph_pilot_{args.per_group}pergroup_v1")
        args.output = ROOT / "results" / name
    args.base_url = args.base_url.rstrip("/").removesuffix("/v1")
    try:
        execute(args)
    except (OSError, ValueError, KeyError, sqlite3.Error) as exc:
        parser.exit(2, f"A7: {exc}\n")


if __name__ == "__main__":
    main()
