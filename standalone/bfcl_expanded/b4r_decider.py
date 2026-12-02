"""Evaluate local Decider reranking with Gemma E4B on the 12 BFCL B4R tasks."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import fcntl
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from types import SimpleNamespace

from standalone.laya.client import validate_response
from standalone.strong_baseline.decider_local import preflight as check_decider, request

from . import b4r_choice2_12 as original
from . import graph_closed_loop as pilot
from . import run as harness
from .core import BM25, ROOT, digest, file_hash, load_rows, ranking
from .e4b_1123 import freeze, resolve_executor

OUTPUT = ROOT / "results/bfcl_e4b_b4r_decider_12_v1"
A5_OUTPUT = ROOT / "results/strong_baseline_decider_local_all500"
METHOD = "B4R_decider"
QUESTIONS = {"relevance": original.QUESTION}


class DeciderRequestError(ValueError):
    """An unavailable scoring request leaves the episode unresolved."""


class Rerank:
    """Use the original B4R input format and ask Decider for each score."""

    def __init__(self, args, tokenizer, registry: dict, output: Path):
        self.args, self.tokenizer, self.registry, self.output = args, tokenizer, registry, output
        self.job_id, self.attempt, self.decision = "check", 1, 0

    def select(self, method: str, query: str, pool: list[str]) -> tuple[list[str], dict]:
        if method != METHOD:
            raise ValueError(f"Unexpected arm: {method}")
        docs = {tool: self.registry[tool]["document"] for tool in pool}
        initial = ranking(BM25(docs).scores(query), 30)
        if len(initial) != 30:
            raise ValueError("Expected 30 BM25 candidates")
        query_ids = self.tokenizer(query, add_special_tokens=False, verbose=False)["input_ids"]
        visible = self.tokenizer.decode(query_ids[:192], skip_special_tokens=True).strip()
        audit = dict(initial_ids=initial, query_tokens=len(query_ids), query_prefix_tokens=min(192, len(query_ids)),
                     pairs=[], reranked_ids=[])
        scores = {}
        try:
            for tool in initial:
                state = f"Current request and history: {visible}\nCandidate tool: {tool}\nTool document: {docs[tool]}"
                started = perf_counter()
                try:
                    raw = request(f"{self.args.base_url}/v1/systemone", {
                        "model": self.args.model, "state": state, "questions": QUESTIONS,
                    })
                except (ValueError, OSError) as exc:
                    raise DeciderRequestError(str(exc)) from exc
                elapsed = (perf_counter() - started) * 1000
                if raw.get("model") != self.args.model:
                    raise ValueError(f"Unexpected Decider response model: {raw.get('model')!r}")
                answer = validate_response(raw, QUESTIONS)["relevance"]
                if answer.get("type") != "choice":
                    raise ValueError("Expected a native Decider choice response")
                usage = raw.get("usage")
                if not isinstance(usage, dict):
                    raise ValueError("Missing Decider token usage")
                tokens = {key: usage.get(key) for key in ("input_tokens", "output_tokens")}
                if any(type(n) is not int or n < 0 for n in tokens.values()):
                    raise ValueError("Expected nonnegative Decider token counts")
                scores[tool] = answer["probabilities"]["yes"]
                audit["pairs"].append(dict(tool_id=tool, score=scores[tool], inference_ms=elapsed, **tokens))
            audit["reranked_ids"] = ranking(scores, len(initial))
        finally:
            harness.append(self.output / "decider_decisions.jsonl", dict(
                job_id=self.job_id, episode_attempt=self.attempt, decision_index=self.decision, **audit))
        self.decision += 1
        return sorted(audit["reranked_ids"][:10]), audit


def prepare(args):
    """Freeze the old diagnostic sample and verify the original controls."""
    with TemporaryDirectory(prefix="bfcl-decider-") as tmp:
        scratch = Path(tmp)
        config, jobs, backend, _, _ = pilot.prepare(args.bfcl, scratch)
        base = pilot.read_json(scratch / "manifest.json")
    jobs = [job for job in jobs if job["method"] == "B1"]
    original_plan = pilot.read_json(original.OUTPUT / "plan.json")
    old_manifest = pilot.read_json(original.OUTPUT / "manifest.json")
    if len(jobs) != 12 or old_manifest["config"] != config or [
        (j["task_id"], j["pool_hash"], j["pool_ids"]) for j in jobs
    ] != [(j["task_id"], j["pool_hash"], j["pool_ids"]) for j in original_plan]:
        raise ValueError("Historical plan or source configuration differs from the original B4R")
    plan = [dict(job, method=METHOD, job_id=f'{job["task_id"]}__{METHOD}__64') for job in jobs]
    model = pilot.read_json(original.MODEL_META)
    tokenizer = Path(model["path"]) / "tokenizer"
    files = {f.name: file_hash(f) for f in sorted(tokenizer.iterdir()) if f.is_file()}
    if model["resolved_revision"] != original.REVISION or not files or any(
        old_manifest["laya"]["files_sha256"].get(f"tokenizer/{name}") != value for name, value in files.items()
    ):
        raise ValueError("Original B4R tokenizer files differ")
    manifest = dict(base, scope="development; same 12 BFCL B4R diagnostic tasks",
                    plan_sha256=digest(plan), baseline_sha256=file_hash(original.OUTPUT / "summary.json"),
                    generator=dict(base_url=args.e4b_base_url, model_id=args.e4b_model_id),
                    decider=dict(model=args.model, endpoint=f"{args.base_url}/v1/systemone",
                                 questions=QUESTIONS, query_prefix_tokens=192, tokenizer_sha256=files))
    for path in (Path(__file__), Path(original.__file__), ROOT / "standalone/laya/client.py",
                 ROOT / "standalone/strong_baseline/decider_local.py", ROOT / "standalone/bfcl_expanded/e4b_1123.py"):
        manifest["code_sha256"][str(path.relative_to(ROOT))] = file_hash(path)
    for name, value in (("manifest.json", manifest), ("plan.json", plan)):
        path = args.output / name
        if path.exists() and pilot.read_json(path) != value:
            raise ValueError(f"Frozen input changed: {name}")
        if not path.exists():
            harness.save(path, value)
    return config, plan, backend, tokenizer, digest(manifest)


def report(output: Path, plan: list[dict]) -> int:
    """Summarize paired closed-loop outcomes and measured model costs."""
    rows = {row["job_id"]: row for row in harness.effective_rows(original.read(output, "episodes.jsonl"))}
    baseline = pilot.read_json(original.OUTPUT / "summary.json")
    laya = {row["task_id"]: row["laya"] for row in baseline["cases"]}
    cases = []
    paired = Counter()
    for job in plan:
        row = rows.get(job["job_id"], {})
        check = row.get("check") or {}
        control = laya[job["task_id"]]
        case = dict(task_id=job["task_id"], gemma31b_laya=control, status=row.get("status", "pending"),
                    success=check.get("task_success"), strict_success=check.get("strict_success"), error=row.get("error"))
        if case["status"] == control["status"] == "completed":
            paired[("both_success" if control["success"] else "decider_only") if case["success"]
                   else ("laya_only" if control["success"] else "both_failed")] += 1
        else:
            paired["unresolved"] += 1
        cases.append(case)
    reqs = original.read(output, "requests.jsonl")
    decisions = original.read(output, "decider_decisions.jsonl")
    pairs = [pair for decision in decisions for pair in decision["pairs"]]
    gemma_usage = [(row["response"].get("usage") or {}) for row in reqs if "response" in row]
    summary = dict(
        planned=len(plan), completed=sum(case["status"] == "completed" for case in cases),
        task_success=sum(case["success"] is True for case in cases),
        strict_success=sum(case["strict_success"] is True for case in cases),
        generator="Gemma E4B", historical_generator="Gemma 31B",
        paired_vs_31b_laya={key: paired[key] for key in ("both_success", "decider_only", "laya_only", "both_failed", "unresolved")},
        gemma_requests=len(reqs), gemma_chat_ms=sum(row.get("generation_ms", 0) for row in reqs),
        gemma_tokens={key: sum(usage.get(key) or 0 for usage in gemma_usage)
                      for key in ("prompt_tokens", "completion_tokens")},
        decider_scores=len(pairs), decider_ms=sum(pair["inference_ms"] for pair in pairs),
        decider_tokens={key: sum(pair[key] for pair in pairs) for key in ("input_tokens", "output_tokens")},
        cases=cases,
    )
    harness.save(output / "summary.json", summary)
    print(f"Decider B4R: {summary['completed']}/{len(plan)} completed, "
          f"{summary['task_success']} successful, {len(pairs)} scores. {output / 'summary.json'}", flush=True)
    return summary["completed"]


def wait_for_a5(args) -> None:
    """Wait for the full A5 phase to publish its committed results."""
    path = args.a5_output / "summary.json"
    last_status = None
    while True:
        try:
            summary = pilot.read_json(path)
        except FileNotFoundError:
            status = f"waiting for {path}"
        else:
            if (summary.get("split"), summary.get("model"), summary.get("planned_tasks"),
                summary.get("planned_scores", {}).get("A5")) != ("development", args.model, 500, 15_000):
                raise ValueError(f"Expected the 500-task ToolBench A5 Decider summary: {path}")
            scored = summary["usage"]["A5"]["scored"]
            tasks = summary["a5_paired_tasks"]
            status = f"{scored:,}/15,000 scores, {tasks}/500 queries"
            if scored == 15_000 and tasks == 500:
                print(f"ToolBench A5 complete: {status}.", flush=True)
                return
        if status != last_status:
            print(f"Waiting for ToolBench A5: {status}.", flush=True)
            last_status = status
        sleep(args.a5_poll_seconds)


def execute(args) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config, plan, backend, tokenizer_path, manifest_hash = prepare(args)
        if args.stage in ("prepare", "report"):
            report(args.output, plan)
            return
        rows = original.read(args.output, "episodes.jsonl")
        completed = {row["job_id"] for row in harness.effective_rows(rows) if row["status"] == "completed"}
        if args.stage == "run":
            if len(completed) == len(plan):
                report(args.output, plan)
                return
            wait_for_a5(args)
        identity = check_decider(args)
        server = args.output / "decider_server.json"
        if server.exists() and pilot.read_json(server) != identity:
            raise ValueError("Local Decider metadata changed. Use a new output directory.")
        harness.save(server, identity)
        config = resolve_executor(config, args.e4b_base_url, args.e4b_model_id)
        freeze(args.output / "e4b_executor.json", config["executor"])
        episode_args = SimpleNamespace(output=args.output, bfcl=args.bfcl, manifest_hash=manifest_hash)
        harness.preflight(episode_args, config)
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
        tasks = {task["id"]: task for task in load_rows(args.bfcl / "bfcl_eval/data/BFCL_v4_multi_turn_base.json")}
        if args.stage == "check":
            with TemporaryDirectory(prefix="bfcl-decider-check-") as tmp:
                selector = Rerank(args, tokenizer, backend.registry, Path(tmp))
                first = plan[0]
                query = "\n".join(m["content"] for m in reversed(tasks[first["task_id"]]["question"][0]))
                selected, audit = selector.select(METHOD, query, first["pool_ids"])
                harness.save(args.output / "decider_check.json", dict(selected=selected, **audit))
                elapsed = sum(pair["inference_ms"] for pair in audit["pairs"]) / 1000
                print(f"BFCL Decider check: 30 scores in {elapsed:.2f}s; 10 selected.")
            return

        attempts = defaultdict(int)
        for row in rows + original.read(args.output, "requests.jsonl") + original.read(args.output, "decider_decisions.jsonl"):
            attempts[row["job_id"]] = max(attempts[row["job_id"]], row["episode_attempt"])
        selector = Rerank(args, tokenizer, backend.registry, args.output)
        try:
            for job in plan:
                key, tid = job["job_id"], job["task_id"]
                if key in completed:
                    continue
                selector.job_id, selector.attempt, selector.decision = key, attempts[key] + 1, 0
                episode_args.episode_attempt = selector.attempt
                started = perf_counter()
                decider_blocked = False
                print(f"Start {key}, attempt {selector.attempt}", flush=True)
                try:
                    row = harness.episode(episode_args, config, backend, selector, tasks[tid], METHOD, job["pool_ids"], key)
                except (ValueError, SyntaxError, OSError) as exc:
                    decider_blocked = isinstance(exc, DeciderRequestError)
                    row = dict(status="failed", task_id=tid, method=METHOD, check=None,
                               error=f"{type(exc).__name__}: {exc}", wall_ms=(perf_counter()-started)*1000)
                row.update(job_id=key, episode_attempt=selector.attempt, pool_size=len(job["pool_ids"]),
                           pool_hash=job["pool_hash"], manifest_hash=manifest_hash)
                if isinstance(row.get("error"), str) and row["error"].startswith("ModelOutcome:"):
                    row = harness.terminal_result(row, original.read(args.output, "requests.jsonl"))
                harness.append(args.output / "episodes.jsonl", row)
                print(key, row["status"], row.get("error", ""), flush=True)
                if decider_blocked:
                    break
        finally:
            total = report(args.output, plan)
        if total != len(plan):
            raise ValueError(f"{len(plan)-total} unresolved episodes. See summary.json and rerun.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="run", choices=("prepare", "check", "run", "report"))
    parser.add_argument("--bfcl", type=Path, default=pilot.BFCL)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--base-url", default="http://127.0.0.1:8087")
    parser.add_argument("--model", default="pplx-decider-v1.3", help="Exact alias from llama.cpp /v1/models")
    parser.add_argument("--e4b-base-url", default=os.environ.get("BFCL_E4B_BASE_URL", "http://127.0.0.1:8083/v1"))
    parser.add_argument("--e4b-model-id", default=os.environ.get("BFCL_E4B_MODEL_ID", "gemma-4-E4B-it"))
    parser.add_argument("--a5-output", type=Path, default=A5_OUTPUT, help="Full ToolBench A5 results directory")
    parser.add_argument("--a5-poll-seconds", type=int, default=30, help="Seconds between A5 checks in run mode")
    args = parser.parse_args()
    if args.a5_poll_seconds < 1:
        parser.error("--a5-poll-seconds must be at least 1")
    args.base_url = args.base_url.rstrip("/").removesuffix("/v1")
    args.e4b_base_url = args.e4b_base_url.rstrip("/")
    try:
        execute(args)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"{exc}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Stopped. Rerun to resume.\n")


if __name__ == "__main__":
    main()
