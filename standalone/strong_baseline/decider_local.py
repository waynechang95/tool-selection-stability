"""Compare A5 candidate reranking and A6 full-pool ranking on local Decider."""
from __future__ import annotations

import argparse
from contextlib import closing
import fcntl
import json
import math
from pathlib import Path
import sqlite3
from statistics import mean
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from scripts.run_strong_baseline import metrics, ranking, sha
from standalone.harness.benchmark_data import load_labels
from standalone.strong_baseline.decider import GROUPS, METRICS, QUESTION, read_json
from standalone.strong_baseline.run import ROOT, rows_by_id, save, validate_row

LOCAL_HTTP = build_opener(ProxyHandler({}))
A6_PER_GROUP = 5
# These versions used the same score key, request, and model checks.
LEGACY_A6_CAPS = {
    "951d10704200afacf0f81a5cc8994ba42bfa8b8a7a368ea2aabc02a7c929aeef": 10,
    "98fe027c1c2bbdfd09b6e37d65a50ec8804cae0623a7396b87e33de712674cf0": None,
    "287b228035ee7111ee9eb1ce248439697079949136b76d00b00357a8b988cf81": None,
}


def request(url: str, payload: dict | None = None) -> dict:
    """Read JSON from a native llama.cpp endpoint."""
    body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    try:
        req = Request(url, data=body, headers={"Content-Type": "application/json"})
        with LOCAL_HTTP.open(req, timeout=120) as response:
            result = json.load(response)
    except HTTPError as exc:
        raise ValueError(f"{url} returned HTTP {exc.code}") from None
    except URLError as exc:
        raise ValueError(f"Cannot reach {url}: {exc.reason}") from None
    if not isinstance(result, dict) or result.get("error"):
        raise ValueError(f"Invalid response from {url}")
    return result


def preflight(args: argparse.Namespace) -> dict:
    """Verify the model identity and make one synthetic native-choice request."""
    listed = request(f"{args.base_url}/v1/models").get("data", [])
    if not isinstance(listed, list) or any(not isinstance(row, dict) for row in listed):
        raise ValueError("Invalid response from /v1/models")
    model = next((row for row in listed if row.get("id") == args.model), None)
    if model is None:
        raise ValueError(f"Expected local model {args.model!r}; advertised IDs: {[row.get('id') for row in listed]}")
    modalities = (model.get("architecture") or {}).get("output_modalities")
    if modalities is not None and "decisions" not in modalities:
        raise ValueError(f"{args.model!r} does not advertise native decisions")
    score(args, "User request: Check today's weather.\nTool document: Returns daily weather forecasts.")
    print(f"Native choice verified on {args.base_url}/v1/systemone ({args.model}).")
    return {key: model.get(key) for key in ("id", "architecture", "meta")}


def score(args: argparse.Namespace, state: str) -> dict:
    """Score one query and one tool, using the same binary question as A5."""
    started = time.perf_counter()
    response = request(f"{args.base_url}/v1/systemone", {
        "model": args.model, "state": state, "questions": {"relevance": QUESTION},
    })
    if response.get("model") != args.model:
        raise ValueError(f"Decision response model {response.get('model')!r} differs from {args.model!r}")
    answers = response.get("answers")
    answer = answers.get("relevance") if isinstance(answers, dict) else None
    probs = answer.get("probabilities") if isinstance(answer, dict) else None
    if (
        not isinstance(answer, dict)
        or answer.get("type") != "choice"
        or not isinstance(probs, dict)
        or set(probs) != {"yes", "no"}
        or answer.get("choice") not in probs
        or any(type(value) not in (int, float) or not 0 <= value <= 1 for value in probs.values())
        or not math.isclose(sum(probs.values()), 1, abs_tol=0.005)
    ):
        raise ValueError("Local Decider returned invalid yes/no probabilities")
    usage = response.get("usage") or {}
    if not isinstance(usage, dict) or any(
        value is not None and (type(value) is not int or value < 0)
        for value in (usage.get("input_tokens"), usage.get("output_tokens"))
    ):
        raise ValueError("Local Decider returned invalid token usage")
    return {
        "score": probs["yes"],
        "seconds": time.perf_counter() - started,
        "input_tokens": usage.get("input_tokens"),
        "output_tokens": usage.get("output_tokens"),
    }


def prepare(args: argparse.Namespace) -> tuple[list, set[str], dict, dict]:
    """Freeze tasks, original baseline rankings and the full tool pool."""
    baseline = args.baseline
    meta = read_json(baseline / "manifest.json")
    queries = read_json(baseline / "queries.json")
    docs = read_json(baseline / "documents.json")
    if meta["config"]["split"] != "development" or len(queries) != 500 or len(docs) != 2024:
        raise ValueError("Expected the frozen 500-query, 2,024-tool development baseline")
    tasks = []
    a6_query_ids = []
    for group in GROUPS:
        subset = [row for row in queries if row["group"] == f"toolbench/{group}"]
        if not subset or (args.per_group is not None and len(subset) < args.per_group):
            raise ValueError(f"Not enough {group} queries")
        selected = subset[:args.per_group]
        tasks.extend(selected)
        a6_query_ids.extend(row["id"] for row in selected[:A6_PER_GROUP])
    if args.per_group is None and len(tasks) != len(queries):
        raise ValueError("Some development queries are outside G1/G2/G3")
    if len({task["id"] for task in tasks}) != len(tasks):
        raise ValueError("Duplicate query IDs in selected tasks")
    baseline_rows = {method: rows_by_id(baseline / f"{method}.jsonl") for method in ("A2", "A4")}
    for task in tasks:
        qid = task["id"]
        a2 = baseline_rows["A2"][qid]
        if len(a2["final_ids"]) != 30:
            raise ValueError(f"Expected a 30-tool A2 ranking for {qid}")
        validate_row(a2, docs)
        validate_row(baseline_rows["A4"][qid], docs, a2["final_ids"])
    hashes = {name: sha(args.source / name) for name in (f"{g}_instruction.json" for g in GROUPS)}
    expected = {Path(name).name: digest for name, digest in meta["source_sha256"].items()}
    if any(expected.get(name) != digest for name, digest in hashes.items()):
        raise ValueError("ToolBench label sources differ from the baseline")
    manifest = {
        "split": "development",
        "selection": "all saved queries" if args.per_group is None else "first saved queries per group",
        "model": args.model, "endpoint": f"{args.base_url}/v1/systemone",
        "question": QUESTION, "query_ids": [task["id"] for task in tasks],
        "a6_query_ids": a6_query_ids,
        "baseline_sha256": {
            name: sha(baseline / name)
            for name in ("manifest.json", "queries.json", "documents.json", "A2.jsonl", "A4.jsonl")
        },
        "label_sha256": hashes,
        "runner_sha256": {str(path.relative_to(ROOT)): sha(path) for path in (
            Path(__file__).resolve(), ROOT / "standalone/strong_baseline/decider.py",
            ROOT / "scripts/run_strong_baseline.py",
        )},
    }
    path = args.output / "manifest.json"
    existing = read_json(path) if path.exists() else None
    if existing is not None and existing != manifest:
        legacy = {key: value for key, value in manifest.items() if key != "a6_query_ids"}
        runner_key = str(Path(__file__).resolve().relative_to(ROOT))
        recorded = existing.get("runner_sha256", {}).get(runner_key)
        legacy["runner_sha256"] = {**manifest["runner_sha256"], runner_key: recorded}
        legacy_cap = LEGACY_A6_CAPS.get(recorded)
        if legacy_cap is not None:
            legacy["a6_query_ids"] = []
            for group in GROUPS:
                ids = [row["id"] for row in tasks if row["group"] == f"toolbench/{group}"]
                legacy["a6_query_ids"].extend(ids[:legacy_cap])
        if recorded not in LEGACY_A6_CAPS or existing != legacy:
            raise ValueError("Frozen experiment inputs changed. Use a new --output directory.")
    if existing != manifest:
        save(path, manifest)
    return tasks, set(a6_query_ids), docs, baseline_rows


def load_scores(db: sqlite3.Connection, qid: str) -> dict:
    """Read saved scores for one query using the SQLite primary key."""
    return {
        api: json.loads(data)
        for api, data in db.execute("SELECT api, result FROM scores WHERE qid = ?", (qid,))
    }


def summarize_task(qid: str, pool: set[str], baseline: dict, gold: set[str],
                   saved: dict, a6_eligible: bool) -> tuple[dict, dict]:
    """Summarize a query without retaining its raw scores in memory."""
    a2 = baseline["A2"][qid]["final_ids"]
    a5_scores = {api: saved[api] for api in a2 if api in saved}
    ranks = {"A2": a2, "A4": baseline["A4"][qid]["final_ids"]}
    if len(a5_scores) == len(a2):
        ranks["A5"] = ranking({api: result["score"] for api, result in a5_scores.items()}, 30)
    if a6_eligible and pool == saved.keys():
        ranks["A6"] = ranking({api: result["score"] for api, result in saved.items()}, 50)
    row = {
        "id": qid, "a5_scored": len(a5_scores), "a6_scored": len(saved) if a6_eligible else None,
        "top50": ranks, "metrics": {},
    }
    for method, order in ranks.items():
        values = metrics(order, gold)
        row["metrics"][method] = {key: values[key] for key in METRICS}
    if "A6" in ranks:
        a5_hits = gold.intersection(ranks["A5"][:10])
        a6_hits = gold.intersection(ranks["A6"][:10])
        row["rescued_outside_a2"] = sorted(a6_hits - set(a2))
        row["displaced_a5_hits"] = sorted(a5_hits - a6_hits)
    usage = {}
    for arm, scores in (("A5", a5_scores), ("A6", saved if a6_eligible else {})):
        values = scores.values()
        usage[arm] = {"scored": len(values), "request_seconds": sum(value["seconds"] for value in values)}
        for field in ("input_tokens", "output_tokens"):
            usage[arm][field] = sum(value[field] for value in values if value[field] is not None)
            usage[arm][field + "_missing"] = sum(value[field] is None for value in values)
    return row, usage


def write_report(args: argparse.Namespace, pool_size: int, summaries: dict) -> None:
    """Report fully ranked arms and paired metrics on the completed intersection."""
    rows = [row for row, _ in summaries.values()]
    paired_rows = [row for row in rows if "A6" in row["metrics"]]
    methods = ("A2", "A4", "A5", "A6")
    a5_rows = [row for row in rows if "A5" in row["metrics"]]
    comparisons = (
        ("a5_paired", "A2／A4／A5", methods[:3], a5_rows),
        ("paired", "A2／A4／A5／A6", methods, paired_rows),
    )
    averages = {}
    for key, _, compared_methods, complete_rows in comparisons:
        averages[key] = {
            method: {k: mean(row["metrics"][method][k] for row in complete_rows) for k in METRICS}
            for method in compared_methods
        } if complete_rows else {}
    totals = {}
    for arm in ("A5", "A6"):
        fields = ("scored", "request_seconds", "input_tokens", "input_tokens_missing",
                  "output_tokens", "output_tokens_missing")
        totals[arm] = {key: sum(usage[arm][key] for _, usage in summaries.values()) for key in fields}
    a6_tasks = sum(row["a6_scored"] is not None for row in rows)
    planned = {"A5": 30 * len(rows), "A6": pool_size * a6_tasks}

    save(args.output / "summary.json", {
        "split": "development", "model": args.model, "backend": "llama.cpp /v1/systemone",
        "pool_size": pool_size, "planned_tasks": len(rows), "planned_a6_tasks": a6_tasks,
        "planned_scores": planned,
        "paired_tasks": len(paired_rows), "a5_paired_tasks": len(a5_rows),
        **averages, "usage": totals, "tasks": rows,
    })
    lines = [
        "# ToolBench 本機 Decider A5／A6", "",
        f"A5 題單共 {len(rows)} 題。A6 題單共 {a6_tasks} 題，按既有題單順序各組最多取 {A6_PER_GROUP} 題。", "",
        "| 題目 | A5 已評 | A6 已評 | A2 Recall@10 | A4 Recall@10 | A5 Recall@10 | A6 Recall@10 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        cells = [
            f"{row['metrics'][method]['recall_at_10']:.2%}" if method in row["metrics"] else "—"
            for method in methods
        ]
        a6_progress = "—" if row["a6_scored"] is None else f"{row['a6_scored']}/{pool_size}"
        lines.append(f"| {row['id']} | {row['a5_scored']}/30 | {a6_progress} | {' | '.join(cells)} |")
    for key, label, _, complete_rows in comparisons:
        if not complete_rows or (key == "a5_paired" and len(a5_rows) == len(paired_rows)):
            continue
        lines.extend([
            "", f"{label} 配對平均使用這些方法皆已完成的 {len(complete_rows)} 題。", "",
            "| 方法 | Recall@10 | nDCG@10 | All@10 |", "| --- | ---: | ---: | ---: |",
        ])
        for method, by_metric in averages[key].items():
            cells = " | ".join(f"{by_metric[key]:.2%}" for key in METRICS)
            lines.append(f"| {method} | {cells} |")
    lines.extend([
        "", "| 方法 | 已評配對 | 成功請求秒數 | 輸入 tokens | 輸出 tokens |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for method, usage in totals.items():
        lines.append(f"| {method} | {usage['scored']:,}/{planned[method]:,} | {usage['request_seconds']:.2f} | {usage['input_tokens']:,} | {usage['output_tokens']:,} |")
    lines.extend(["", "A6 累計包含與 A5 共用的評分。缺失 token 用量另記於 summary.json。"])
    path = args.output / "report.md.tmp"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.replace(args.output / "report.md")


def execute(args: argparse.Namespace, db: sqlite3.Connection, tasks: list, a6_query_ids: set[str],
            docs: dict, baseline: dict) -> None:
    """Run A5 first and reuse its local scores while filling A6."""
    labels, _ = load_labels(args.source, ROOT, "toolbench")
    pool = set(docs)
    full_candidates = sorted(pool)
    summaries = {
        qid: summarize_task(qid, pool, baseline, labels[qid], load_scores(db, qid), qid in a6_query_ids)
        for qid in (task["id"] for task in tasks)
    }
    write_report(args, len(pool), summaries)
    if args.stage in {"prepare", "status"}:
        return
    phases = ("a5", "a6") if args.stage == "run" else (args.stage,)
    phase_tasks = {"a5": tasks, "a6": [task for task in tasks if task["id"] in a6_query_ids]}
    if args.stage == "check" or any(
        summaries[task["id"]][1][phase.upper()]["scored"] < (30 if phase == "a5" else len(pool))
        for phase in phases for task in phase_tasks[phase]
    ):
        identity = preflight(args)
        path = args.output / "server.json"
        if path.exists() and read_json(path) != identity:
            raise ValueError("Served model metadata changed. Use a new --output directory.")
        if not path.exists():
            save(path, identity)
    if args.stage == "check":
        return

    last_report = time.monotonic()
    try:
        for phase in phases:
            for index, task in enumerate(phase_tasks[phase], 1):
                qid = task["id"]
                a6_eligible = qid in a6_query_ids
                candidates = baseline["A2"][qid]["final_ids"] if phase == "a5" else full_candidates
                if summaries[qid][1][phase.upper()]["scored"] == len(candidates):
                    continue
                current = load_scores(db, qid)
                pending = [api for api in candidates if api not in current]
                try:
                    for count, api in enumerate(pending, len(candidates) - len(pending) + 1):
                        state = f"User request: {task['query']}\nTool document: {docs[api]}"
                        result = score(args, state)
                        db.execute("INSERT INTO scores VALUES (?, ?, ?)", (qid, api, json.dumps(result, allow_nan=False)))
                        db.commit()
                        current[api] = result
                        if count % 50 == 0 or count == len(candidates):
                            print(f"{phase.upper()} [{index}/{len(phase_tasks[phase])}] {qid} {count}/{len(candidates)}", flush=True)
                        if time.monotonic() - last_report >= 60:
                            summaries[qid] = summarize_task(qid, pool, baseline, labels[qid], current, a6_eligible)
                            write_report(args, len(pool), summaries)
                            last_report = time.monotonic()
                finally:
                    # Read committed rows in case of interruption between commit and updating current.
                    summaries[qid] = summarize_task(qid, pool, baseline, labels[qid], load_scores(db, qid), a6_eligible)
            if phase != phases[-1]:
                write_report(args, len(pool), summaries)
    finally:
        write_report(args, len(pool), summaries)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, epilog=f"A6 uses up to the first {A6_PER_GROUP} selected queries per group."
    )
    parser.add_argument("stage", nargs="?", default="run", choices=("prepare", "check", "a5", "a6", "run", "status"))
    parser.add_argument("--base-url", default="http://127.0.0.1:8087")
    parser.add_argument("--model", default="pplx-decider-v1.3", help="Exact ID advertised by /v1/models")
    parser.add_argument("--per-group", type=int, help="Sample this many queries per group (default: all 500 queries)")
    parser.add_argument("--baseline", type=Path, default=ROOT / "results/strong_baseline_bge_m3")
    parser.add_argument("--source", type=Path, default=ROOT.parent / "ToolBench/data/test_instruction")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.per_group is not None and args.per_group < 1:
        parser.error("--per-group must be at least 1")
    args.base_url = args.base_url.rstrip("/").removesuffix("/v1")
    if args.output is None:
        sample = "all500" if args.per_group is None else f"{args.per_group}pergroup"
        args.output = ROOT / f"results/strong_baseline_decider_local_{sample}"
    try:
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            tasks, a6_query_ids, docs, baseline = prepare(args)
            with closing(sqlite3.connect(args.output / "scores.sqlite3")) as db:
                db.execute("CREATE TABLE IF NOT EXISTS scores (qid TEXT, api TEXT, result TEXT, PRIMARY KEY (qid, api))")
                execute(args, db, tasks, a6_query_ids, docs, baseline)
    except BlockingIOError:
        if args.stage != "status" or not (args.output / "summary.json").exists():
            print("Another runner is using this output directory.", file=sys.stderr)
            return 2
    except (OSError, ValueError, KeyError, sqlite3.Error) as exc:
        print(f"Local Decider: {exc}. Saved scores can be resumed.", file=sys.stderr)
        return 2
    if args.stage == "status":
        summary = read_json(args.output / "summary.json")
        for method, planned in summary.get("planned_scores", {}).items():
            print(f"{method}: {summary['usage'][method]['scored']:,}/{planned:,} scored")
    print(f"Report: {args.output / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
