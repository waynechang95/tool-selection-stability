"""Run the paired three-query ToolBench A5 pilot on OpenRouter Decisions."""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import re
from statistics import mean
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from scripts.run_strong_baseline import metrics, ranking, sha
from standalone.harness.benchmark_data import load_labels
from standalone.strong_baseline.run import ROOT, rows_by_id, save, validate_row

MODEL = "perplexity/pplx-decider-v1.3:free"
CANONICAL_MODEL = "perplexity/pplx-decider-v1.3-20261112"
RESPONSE_MODELS = {
    MODEL,
    MODEL.removesuffix(":free"),
    CANONICAL_MODEL,
    CANONICAL_MODEL + ":free",
}
# The previous revision used the same request body and ranking rules.
PREVIOUS_RUNNER_SHA256 = "32d541662733818a0ff3f67832eb2ce390921c95695e5e16e1d41475c651c3d0"
ENDPOINT = "https://openrouter.ai/api/alpha/decisions"
QUESTION = {
    "type": "choice",
    "instructions": "Is this tool relevant to fulfilling the user request?",
    "criteria": {"yes": "The tool is relevant.", "no": "The tool is not relevant."},
}
METRICS = ("recall_at_10", "ndcg_at_10", "all_relevant_at_10")
GROUPS = ("G1", "G2", "G3")
REQUEST_INTERVAL_SECONDS = 3.1


class RunBlocked(Exception):
    """The current request must be retried in a later run."""


def read_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(baseline: Path, source: Path, output: Path) -> tuple:
    """Freeze the first saved query in each group and its matching baseline inputs."""
    metadata = read_json(baseline / "manifest.json")
    queries = read_json(baseline / "queries.json")
    docs = read_json(baseline / "documents.json")
    if metadata["config"]["split"] != "development" or len(queries) != 500 or len(docs) != 2024:
        raise ValueError("Expected the frozen ToolBench development baseline")
    tasks = []
    for group in GROUPS:
        task = next((row for row in queries if row["group"] == f"toolbench/{group}"), None)
        if task is None:
            raise ValueError(f"Missing queries for {group}")
        tasks.append(task)

    baselines = {method: rows_by_id(baseline / f"{method}.jsonl") for method in ("A2", "A4")}
    for task in tasks:
        qid = task["id"]
        a2 = baselines["A2"][qid]
        a4 = baselines["A4"][qid]
        validate_row(a2, docs)
        validate_row(a4, docs, a2["final_ids"])
        if len(a2["final_ids"]) != 30:
            raise ValueError(f"Expected 30 candidates for {qid}")

    expected_sources = {Path(path).name: digest for path, digest in metadata["source_sha256"].items()}
    label_hashes = {name: sha(source / name) for name in (f"{g}_instruction.json" for g in GROUPS)}
    if any(expected_sources.get(name) != digest for name, digest in label_hashes.items()):
        raise ValueError("ToolBench labels differ from the frozen baseline sources")

    manifest = {
        "split": "development",
        "selection": "first saved query per G1/G2/G3",
        "model": MODEL,
        "endpoint": ENDPOINT,
        "question": QUESTION,
        "query_ids": [task["id"] for task in tasks],
        "candidates": {task["id"]: baselines["A2"][task["id"]]["final_ids"] for task in tasks},
        "baseline_sha256": {
            name: sha(baseline / name)
            for name in ("manifest.json", "queries.json", "documents.json", "A2.jsonl", "A4.jsonl")
        },
        "labels_sha256": label_hashes,
        "runner_sha256": sha(Path(__file__)),
        "request_interval_seconds": REQUEST_INTERVAL_SECONDS,
    }
    path = output / "manifest.json"
    previous = read_json(path) if path.exists() else None
    if previous is not None and previous not in (
        manifest, dict(manifest, runner_sha256=PREVIOUS_RUNNER_SHA256)
    ):
        raise ValueError("Frozen pilot inputs changed. Select a new --output directory.")
    if previous != manifest:
        save(path, manifest)
    return tasks, docs, baselines


def api_key(path: Path) -> str:
    """Read a single raw OpenRouter token from the environment or local key file."""
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        key = path.read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"sk-or-v1-[A-Za-z0-9_-]+", key):
        raise ValueError("Expected a raw OpenRouter key in OPENROUTER_API_KEY or the key file")
    return key


def request_score(state: str, key: str) -> dict:
    """Submit one binary choice and keep only validated scoring and usage fields."""
    body = {"model": MODEL, "state": state, "questions": {"relevance": QUESTION}}
    request = Request(
        ENDPOINT,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urlopen(request, timeout=120) as response:
            data = json.load(response)
    except HTTPError as exc:
        headers = [
            f"{name}={value}"
            for name in ("Retry-After", "X-RateLimit-Remaining", "X-RateLimit-Reset")
            if (value := exc.headers.get(name)) and value.isascii() and value.isdecimal()
        ]
        details = f" ({', '.join(headers)})" if headers else ""
        raise RunBlocked(f"OpenRouter HTTP {exc.code}{details}") from None
    except (URLError, OSError, ValueError):
        raise RunBlocked("OpenRouter connection, timeout or JSON error") from None

    if not isinstance(data, dict) or data.get("error"):
        raise RunBlocked("Invalid OpenRouter response or upstream error")
    model = data.get("model")
    if not isinstance(model, str) or model not in RESPONSE_MODELS:
        reported = (
            model
            if isinstance(model, str) and re.fullmatch(r"[A-Za-z0-9_./:-]{1,120}", model)
            else "missing or invalid"
        )
        raise RunBlocked(f"OpenRouter returned an unexpected model ({reported}); requested {MODEL}")
    answers = data.get("answers")
    answer = answers.get("relevance") if isinstance(answers, dict) else None
    if not isinstance(answer, dict) or answer.get("type") != "choice":
        raise RunBlocked("Decisions response lacks a valid relevance choice")
    probs = answer.get("probabilities")
    if (
        not isinstance(probs, dict)
        or probs.keys() != {"yes", "no"}
        or answer.get("choice") not in probs
        or any(type(value) not in (int, float) or not 0 <= value <= 1 for value in probs.values())
        or not math.isclose(sum(probs.values()), 1.0, abs_tol=0.005)
    ):
        raise RunBlocked("Decisions response has invalid yes/no probabilities")
    usage = data.get("usage") or {}
    if not isinstance(usage, dict):
        usage = {}
    cost = usage.get("cost")
    if cost is not None and (type(cost) not in (int, float) or cost != 0):
        raise RunBlocked("OpenRouter reported a nonzero cost or invalid cost for the free request")
    return {
        "score": probs["yes"],
        "probabilities": probs,
        "model": model,
        "provider": data.get("provider"),
        "request_id": data.get("id"),
        "wall_ms": (time.perf_counter() - started) * 1000,
        "usage": {name: usage[name] for name in ("input_tokens", "output_tokens", "cost") if name in usage},
    }


def report(output: Path, source: Path, tasks: list, baselines: dict, scores: dict) -> None:
    """Write partial coverage and only compare methods on the same completed tasks."""
    labels, _ = load_labels(source, ROOT, "toolbench")
    rows = []
    completed = []
    for task in tasks:
        qid = task["id"]
        saved = scores.get(qid, {})
        candidates = baselines["A2"][qid]["final_ids"]
        row = {"query_id": qid, "scored": len(saved), "planned": len(candidates)}
        row["metrics"] = {
            method: {name: result[name] for name in METRICS}
            for method, baseline in baselines.items()
            for result in (metrics(baseline[qid]["final_ids"], labels[qid]),)
        }
        if set(saved) == set(candidates):
            row["ranking"] = ranking({api: result["score"] for api, result in saved.items()}, 30)
            result = metrics(row["ranking"], labels[qid])
            row["metrics"]["A5"] = {name: result[name] for name in METRICS}
            completed.append(row)
        rows.append(row)

    paired = {
        method: {name: mean(row["metrics"][method][name] for row in completed) for name in METRICS}
        for method in ("A2", "A4", "A5")
    } if completed else {}
    usage = [result for saved in scores.values() for result in saved.values()]
    totals = {
        field: {
            "sum": sum(row["usage"][field] for row in usage if field in row["usage"]),
            "missing": sum(field not in row["usage"] for row in usage),
        }
        for field in ("input_tokens", "output_tokens", "cost")
    }
    save(output / "summary.json", {
        "split": "development", "model": MODEL, "completed": len(completed),
        "planned": len(tasks), "scored_pairs": len(usage), "planned_pairs": 30 * len(tasks),
        "completed_request_wall_seconds": sum(row["wall_ms"] for row in usage) / 1000,
        "usage": totals, "paired": paired, "tasks": rows,
    })
    lines = [
        "# ToolBench A5 OpenRouter Decider Pilot", "",
        f"Development. 完成 {len(completed)}/{len(tasks)} 題，{len(usage)}/{30 * len(tasks)} 個工具配對。", "",
        "| 題目 | 已評工具 | A2 Recall@10 | A4 Recall@10 | A5 Recall@10 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        recall = [f"{row['metrics'][method]['recall_at_10']:.2%}" if method in row["metrics"] else "—"
                  for method in ("A2", "A4", "A5")]
        lines.append(f"| {row['query_id']} | {row['scored']}/{row['planned']} | {' | '.join(recall)} |")
    if paired:
        lines.extend(["", f"配對平均只使用 A5 已完成的 {len(completed)} 題。", "",
                      "| 方法 | Recall@10 | nDCG@10 | All@10 |", "| --- | ---: | ---: | ---: |"])
        for method, values in paired.items():
            cells = " | ".join(f"{values[name]:.2%}" for name in METRICS)
            lines.append(f"| {method} | {cells} |")
    lines.extend(["", "時間與 token 用量見 summary.json。請求時間只加總已保存的成功評分，另有節流間隔。"])
    tmp = output / "report.md.tmp"
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(output / "report.md")


def run(args: argparse.Namespace) -> None:
    """Check inputs, resume the pilot, or refresh offline status."""
    tasks, docs, baselines = prepare(args.baseline, args.source, args.output)
    score_file = args.output / "A5_scores.json"
    scores = read_json(score_file) if score_file.exists() else {}
    pools = {task["id"]: set(baselines["A2"][task["id"]]["final_ids"]) for task in tasks}
    if any(qid not in pools or not set(saved) <= pools[qid] for qid, saved in scores.items()):
        raise ValueError("Saved scoring records do not match the frozen candidates")

    try:
        if args.stage == "run" and sum(map(len, scores.values())) < 90:
            key = api_key(args.key_file)
            next_request = 0.0
            for task in tasks:
                qid = task["id"]
                saved = scores.setdefault(qid, {})
                for api in baselines["A2"][qid]["final_ids"]:
                    if api in saved:
                        continue
                    time.sleep(max(0.0, next_request - time.monotonic()))
                    next_request = time.monotonic() + REQUEST_INTERVAL_SECONDS
                    state = f"User request: {task['query']}\nTool document: {docs[api]}"
                    saved[api] = request_score(state, key)
                    save(score_file, scores)
                    print(f"{qid} {len(saved)}/30", flush=True)
    finally:
        report(args.output, args.source, tasks, baselines, scores)

    print(f"{sum(map(len, scores.values()))}/90 scored pairs. Report: {args.output / 'report.md'}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="run", choices=("check", "run", "status"))
    parser.add_argument("--baseline", type=Path, default=ROOT / "results/strong_baseline_bge_m3")
    parser.add_argument("--source", type=Path, default=ROOT.parent / "ToolBench/data/test_instruction")
    parser.add_argument("--output", type=Path, default=ROOT / "results/strong_baseline_decider_pilot3")
    parser.add_argument("--key-file", type=Path, default=ROOT / "openrouter_api.txt")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        with (args.output / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args)
    except BlockingIOError:
        print("Another Decider pilot is using this output directory.", file=sys.stderr)
        return 2
    except RunBlocked as exc:
        print(f"{exc}. Progress saved. Rerun ./run_decider.sh after the service is available.",
              file=sys.stderr)
        return 2
    except (OSError, ValueError, KeyError) as exc:
        print(f"Decider pilot failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
