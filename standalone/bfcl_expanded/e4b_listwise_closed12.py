"""Run Graph + E4B + LAYA selection inside the frozen 12-task BFCL study."""
import argparse
from collections import Counter
import fcntl
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from . import e4b_1123 as suite
from . import graph_listwise_laya as listwise
from . import run as harness
from .core import ROOT, BM25, digest, file_hash
from .graph_listwise_eval import read_if_present

OUTPUT = ROOT / "results/bfcl_e4b_listwise_closed12"
METHOD = "Graph_E4B_LAYA"


class Selector:
    """Select ten tools anew from the episode's visible history at each decision."""

    def __init__(self, service, scorer, graph, registry, output, job_id, attempt):
        self.service, self.scorer, self.graph = service, scorer, graph
        self.registry, self.output = registry, output
        self.job_id, self.attempt, self.decision = job_id, attempt, 0

    def select(self, method, query, pool):
        self.decision += 1
        key = f"{self.job_id}:{self.attempt}:{self.decision}"
        scores = BM25({tool: self.registry[tool]["document"] for tool in pool}).scores(query)
        ranked = harness.ranking(scores, len(pool))
        try:
            result = listwise.compare(query, ranked, self.registry, self.graph,
                                      self.service, self.scorer, self.output, key)
        except ValueError as exc:
            if suite.content_violation(exc) or str(exc) == "Gemma list generation exceeded its output budget":
                raise harness.ModelOutcome(f"listwise_selection_failed: {exc}") from exc
            raise
        harness.append(self.output / "selections.jsonl", dict(
            state_id=key, job_id=self.job_id, episode_attempt=self.attempt, **result))
        return sorted(result["lists"][result["selected_index"]]), dict(
            state_id=key, selected_index=result["selected_index"])


def read(path):
    return read_if_present(path)


def cost(requests):
    responses = [row["response"].get("usage") or {} for row in requests if "response" in row]
    return dict(requests=len(requests), chat_seconds=sum(row.get("generation_ms", 0) for row in requests)/1000,
                input_tokens=sum(u.get("prompt_tokens", 0) or 0 for u in responses),
                output_tokens=sum(u.get("completion_tokens", 0) or 0 for u in responses),
                missing_usage=sum(any(u.get(k) is None for k in ("prompt_tokens", "completion_tokens"))
                                  for u in responses))


def report(output, plan):
    episodes = {r["job_id"]: r for r in harness.effective_rows(read(output / "episodes.jsonl"))}
    done = {r["task_id"]: r["check"]["task_success"] for r in episodes.values() if r["status"] == "completed"}
    old = {(r["task_id"], r["method"]): r for r in harness.effective_rows(
        read(suite.OUTPUT / "closed12/episodes.jsonl")) if r["status"] == "completed"}
    comparisons = {}
    for arm in suite.CLOSED_ARMS:
        counts = Counter(dict(both=0, new_only=0, old_only=0, neither=0, unresolved=0))
        for job in plan:
            tid = job["task_id"]
            reference = old.get((tid, arm))
            if tid not in done or not reference or reference["pool_hash"] != job["pool_hash"]:
                counts["unresolved"] += 1
                continue
            a, b = done[tid], reference["check"]["task_success"]
            counts["both" if a and b else "new_only" if a else "old_only" if b else "neither"] += 1
        comparisons[arm] = dict(counts)
    laya = [x for row in read(output / "listwise/selections.jsonl") for x in row["laya"]]
    totals = dict(listwise=cost(read(output / "listwise/requests.jsonl")),
                  execution=cost(read(output / "requests.jsonl")),
                  laya=dict(calls=len(laya), seconds=sum(x["inference_ms"] for x in laya)/1000,
                            input_tokens=sum(x.get("input_tokens") or 0 for x in laya)))
    summary = dict(planned=len(plan), attempted=len(episodes), completed=len(done),
                   task_success=sum(done.values()), strict_success=sum(
                       r["check"]["strict_success"] for r in episodes.values() if r["status"] == "completed"),
                   outcomes=list(episodes.values()), costs=totals, paired_historical=comparisons)
    harness.save(output / "summary.json", summary)
    lines = ["# Graph＋E4B＋LAYA｜BFCL 12 題閉環", "",
             f'已嘗試 {len(episodes)}/{len(plan)} 組，結案 {len(done)} 組，'
             f'任務／嚴格成功 {summary["task_success"]}／{summary["strict_success"]}。', "",
             "每步以當時歷史重算 BM25，沿用圖擴展、五份提案與 LAYA 選表，再執行選出的 10 個工具。"
             "提案重複或截斷按模型失敗結案，其他格式錯誤保留待查。", "",
             "| 階段 | 請求／打分 | 記錄秒數 | 輸入 token | 輸出 token |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for label in ("listwise", "execution"):
        x = totals[label]
        lines.append(f'| {label} | {x["requests"]} | {x["chat_seconds"]:.2f} | {x["input_tokens"]:,} | {x["output_tokens"]:,} |')
    lines.append(f'| LAYA | {len(laya)} | {totals["laya"]["seconds"]:.2f} | {totals["laya"]["input_tokens"]:,} | — |')
    lines += ["", "成本含補跑，缺失用量見摘要。歷史同題配對僅比較共同結案且工具池雜湊一致的題目。", "",
              "| 歷史方法 | 共同成功 | 僅新方法成功 | 僅歷史方法成功 | 共同失敗 | 未配對 |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for label, counts in comparisons.items():
        lines.append("| " + label + " | " + " | ".join(str(v) for v in counts.values()) + " |")
    temp = output / "report.md.tmp"
    temp.write_text("\n".join(lines) + "\n")
    temp.replace(output / "report.md")
    return len(done)


def execute(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage == "report":
            report(output, suite.pilot.read_json(output / "listwise_plan.json"))
            return
        if not (output / "listwise_plan.json").exists() and any(
                p.name not in (".lock", "inputs.json", "closed_plan.json") for p in output.iterdir()):
            raise ValueError("Use a fresh BFCL_E4B_LISTWISE_CLOSED_OUTPUT")
        config, cases, jobs, backend, model, graph, tasks, inputs = suite.prepare(args.bfcl, output)
        plan = [dict(job, method=METHOD, job_id=f'{job["task_id"]}__{METHOD}__64')
                for job in jobs if job["method"] == "B1"]
        suite.freeze(output / "listwise_plan.json", plan)
        if args.stage == "prepare":
            return
        config = suite.resolve_executor(config, args.base_url.rstrip("/"), args.model_id)
        generation = suite.listwise_config(config)
        manifest = dict(inputs_sha256=digest(inputs), plan_sha256=digest(plan), executor=config["executor"],
                        listwise_executor=generation["executor"], runner_sha256=file_hash(Path(__file__)))
        manifest_hash = digest(manifest)
        suite.freeze(output / "model.json", manifest)
        probes = output / "check"
        probes.mkdir(exist_ok=True)
        harness.preflight(SimpleNamespace(output=probes), config)
        service = harness.Service(generation)
        scorer = listwise.ListScorer(model, config["seed"])
        if args.stage == "check":
            row, query, _ = next(c for c in cases if listwise.shortlist(c[0]["bm25_ranked"], graph)[1])
            try:
                result = listwise.compare(query, row["bm25_ranked"], backend.registry, graph, service,
                                          scorer, probes, "listwise-check")
            except ValueError as exc:
                if not suite.content_violation(exc):
                    raise
                result = suite.probe_violation(query, backend.registry, scorer, probes, exc)
            harness.save(probes / "listwise.json", result)
            print(f'Listwise probe: {result.get("status", "valid")}')
            return
        proposals = output / "listwise"
        proposals.mkdir(exist_ok=True)
        previous = read(output / "episodes.jsonl")
        attempts = Counter()
        for row in previous + read(output / "requests.jsonl") + read(proposals / "selections.jsonl"):
            key = row["job_id"]
            attempts[key] = max(attempts[key], row["episode_attempt"])
        for row in read(proposals / "requests.jsonl"):
            key, attempt, _ = row["state_id"].rsplit(":", 2)
            attempts[key] = max(attempts[key], int(attempt))
        done = {row["job_id"] for row in harness.effective_rows(previous) if row["status"] == "completed"}
        try:
            for job in plan:
                key, tid = job["job_id"], job["task_id"]
                if key in done:
                    continue
                attempt = attempts[key] + 1
                run_args = SimpleNamespace(output=output, bfcl=args.bfcl, manifest_hash=manifest_hash,
                                           episode_attempt=attempt)
                selector = Selector(service, scorer, graph, backend.registry, proposals, key, attempt)
                print(f"Start {key} (attempt {attempt})")
                start = perf_counter()
                try:
                    row = harness.episode(run_args, config, backend, selector, tasks[tid],
                                          METHOD, job["pool_ids"], key)
                except Exception as exc:
                    row = dict(status="failed", task_id=tid, method=METHOD, check=None,
                               wall_ms=(perf_counter()-start)*1000, error=f"{type(exc).__name__}: {exc}")
                row.update(job_id=key, pool_hash=job["pool_hash"], pool_size=64,
                           episode_attempt=attempt, manifest_hash=manifest_hash)
                if row["status"] == "failed" and (
                    row["error"].startswith("ModelOutcome: listwise_selection_failed:") or
                    any(code in row["error"] for code in harness.MODEL_FAILURES)
                ):
                    row = harness.terminal_result(row, read(output / "requests.jsonl"))
                harness.append(output / "episodes.jsonl", row)
                print(key, row["status"], row.get("error", ""))
        finally:
            completed = report(output, plan)
        if completed != len(plan):
            raise ValueError(f"{len(plan)-completed} unresolved tasks. Inspect report.md and resume.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="run", choices=("prepare", "check", "run", "report"))
    parser.add_argument("--bfcl", type=Path, default=os.environ.get("BFCL_CHECKOUT", suite.pilot.BFCL))
    parser.add_argument("--output", type=Path, default=os.environ.get("BFCL_E4B_LISTWISE_CLOSED_OUTPUT", OUTPUT))
    parser.add_argument("--base-url", default=os.environ.get("BFCL_E4B_BASE_URL", "http://127.0.0.1:8083/v1"))
    parser.add_argument("--model-id", default=os.environ.get("BFCL_E4B_MODEL_ID"))
    try:
        execute(parser.parse_args())
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
