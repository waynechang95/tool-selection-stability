"""Compare E4B tool selection and closed-loop execution on the frozen BFCL batches."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import fcntl
from itertools import combinations
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from urllib.parse import urlsplit

from . import b4r_choice2_12 as b4r
from . import b4r_graph_context as context
from . import graph_closed_loop as pilot
from . import graph_expansion_40 as graph40
from . import graph_listwise_laya as listwise
from . import origin_40 as origin
from . import run as harness
from .core import ROOT, digest, file_hash, load_rows
from .graph_listwise_eval import ZERO, read_if_present, task_macro

OUTPUT = ROOT / "results/bfcl_e4b_1123_closed12"
PUBLISHED_REPORT = ROOT / "report_e4b_1123.md"
REFERENCE_FIXED = ROOT / "results/bfcl_graph_listwise_laya_4096/manifest.json"
CLOSED_ARMS = (*pilot.ARMS, origin.METHOD)
E4B_ARMS = ("E4BFirst", "E4B+LAYA")
FIXED_ARMS = ("BM25", *context.METHODS, *E4B_ARMS)
# Content rules of graph_listwise_laya.parse_lists. A reply that is valid JSON
# over allowlisted IDs but repeats a tool or a whole set is a scored E4B
# failure (zero, not retried; temperature 0 would repeat it), not an interface
# error. graph_listwise_laya.py stays byte-identical to the reference run.
CONTENT_RULES = ("Five candidate sets must differ", "Duplicate tool in a candidate list")


def content_violation(exc):
    return isinstance(exc, ValueError) and str(exc).startswith(CONTENT_RULES)


def probe_violation(query, registry, scorer, probes, exc):
    """Still exercise LAYA whole-list scoring on the distinct sets of a rule-breaking reply."""
    request = [r for r in read_if_present(probes / "requests.jsonl") if r.get("state_id") == "listwise-check"][-1]
    content = request["response"]["choices"][0]["message"]["content"].strip()
    fenced = re.fullmatch(r"```(?:json)?\s*([\s\S]+?)\s*```", content)
    ids = request["allowed_ids"]
    distinct = list({frozenset(row): [ids[v] for v in row]
                     for row in json.loads(fenced.group(1) if fenced else content)}.values())
    scores, visibility = scorer.score(query, distinct, registry)
    return dict(status="content_rule_violation", error=str(exc), distinct_sets=len(distinct),
                laya=scores, visibility=visibility)


def prepare(checkout, output):
    """Reconstruct and verify both frozen study samples."""
    with TemporaryDirectory(prefix="bfcl-e4b-") as directory:
        scratch = Path(directory)
        config, fixed_plan, backend, model, fixed_bundle = b4r.prepare(checkout, scratch)
        fixed_manifest = pilot.read_json(scratch / "manifest.json")
        cases = list(context.state_cases(checkout, config, backend, fixed_plan))
        closed_scratch = scratch / "pilot12"
        closed_scratch.mkdir()
        closed_config, closed_plan, _, graph, closed_bundle = pilot.prepare(checkout, closed_scratch)
        tasks = {r["id"]: r for r in load_rows(checkout / "bfcl_eval/data/BFCL_v4_multi_turn_base.json")}
    if config != closed_config or file_hash(context.GRAPH / "schema_graph.json") != fixed_manifest["graph_sha256"]:
        raise ValueError("Fixed-state and closed-loop inputs disagree on the baseline or schema graph")

    reference = pilot.read_json(REFERENCE_FIXED)
    case_ids = [[row["task_id"], row["turn"]] for row, _, _ in cases]
    frozen_states = file_hash(context.FIXED / "states.jsonl")
    if len(cases) != 43 or case_ids != reference["cases"] or frozen_states != reference["fixed_sha256"]:
        raise ValueError("Fixed states differ from the original 43-state batch")
    if any(not row["reference_tools"] for row, _, _ in cases):
        raise ValueError("A frozen state has no reference tools")
    if digest(closed_plan) != pilot.read_json(pilot.DEFAULT_OUTPUT / "manifest.json")["plan_sha256"]:
        raise ValueError("Closed-loop plan differs from the original 12-task batch")

    # Rotate the full-exposure arm through the three positions while preserving
    # the relative order of the two original arms on each task.
    jobs = []
    for i in range(0, len(closed_plan), 2):
        pair = closed_plan[i:i + 2]
        tid = pair[0]["task_id"]
        pair.insert((i // 2) % 3, dict(pair[0], method=origin.METHOD,
                                      job_id=f"{tid}__{origin.METHOD}__64"))
        jobs.extend(pair)
    if len(jobs) != 36 or len({job["task_id"] for job in jobs}) != 12:
        raise ValueError("Expected 12 tasks with three arms each")

    inputs = dict(suite="bfcl_e4b_1123", cases=case_ids, fixed_sha256=frozen_states,
                  fixed_bundle_sha256=fixed_bundle, closed_bundle_sha256=closed_bundle,
                  graph_sha256=fixed_manifest["graph_sha256"], plan_sha256=digest(jobs),
                  code_sha256={p.name: file_hash(p) for p in (Path(__file__), Path(listwise.__file__),
                               Path(context.__file__), Path(origin.__file__))})
    freeze(output / "inputs.json", inputs)
    freeze(output / "closed_plan.json", jobs)
    print("Frozen samples verified: 12 tasks / 43 states; 12 tasks / 36 episodes.")
    return config, cases, jobs, backend, model, graph, tasks, inputs


def freeze(path, value):
    if path.exists():
        if pilot.read_json(path) != value:
            raise ValueError(f"Frozen inputs changed: {path}. Use a fresh BFCL_E4B_OUTPUT.")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        harness.save(path, value)


def resolve_executor(config, base, requested):
    """Require an exact E4B ID advertised by llama.cpp."""
    url = urlsplit(base)
    if url.scheme not in ("http", "https") or not url.hostname or url.path != "/v1" or (
            url.username or url.password or url.query or url.fragment):
        raise ValueError("BFCL_E4B_BASE_URL must be an http(s) URL ending in /v1")
    config = deepcopy(config)
    config["executor"].update(base_url=base, model_id_env="BFCL_E4B_MODEL_ID")
    models = harness.request(base + "/models", None, config, timeout=5)
    is_e4b = re.compile(r"(?<![a-z0-9])e4b(?![a-z0-9])", re.IGNORECASE)
    matches = {}
    for entry in models.get("data", []):
        model_id = entry["id"]
        names = [model_id, *(entry.get("aliases") or [])]
        if any(is_e4b.search(name) for name in names):
            matches[model_id] = entry
    if requested:
        if requested not in matches:
            raise ValueError(f"Requested ID must be an advertised E4B: {requested}; matches={list(matches)}")
        model_id = requested
    elif len(matches) == 1:
        model_id = next(iter(matches))
    else:
        raise ValueError(f"Expected one E4B at {base}/models. Set BFCL_E4B_MODEL_ID to its exact ID. "
                         f"Advertised IDs: {[entry['id'] for entry in models.get('data', [])]}")
    meta = matches[model_id].get("meta") or {}
    advertised = meta.get("n_ctx")
    executor = config["executor"]
    executor.update(model_id=model_id, requested_model="Gemma E4B",
                    model_identity_evidence="llama.cpp /v1/models",
                    model_revision=None, quantization=meta.get("ftype"),
                    server_listen_url=base.removesuffix("/v1"))
    if isinstance(advertised, int) and advertised > 0:
        executor["context_length"] = min(executor["context_length"], advertised)
    return config


def listwise_config(config):
    config = deepcopy(config)
    config["executor"].update(max_output_tokens=listwise.MAX_OUTPUT_TOKENS,
                              request_timeout_seconds=listwise.REQUEST_TIMEOUT_SECONDS)
    return config


def check(output, config, cases, jobs, backend, model, graph, tasks):
    """Probe both model interfaces using output separate from the study."""
    probes = output / "check"
    probes.mkdir(exist_ok=True)
    harness.preflight(SimpleNamespace(output=probes), config)
    preflight = pilot.read_json(probes / "preflight.json")
    if preflight["followup"]["choices"][0].get("finish_reason") == "length":
        raise ValueError("Literal-call followup was truncated")
    service = harness.Service(config)
    full_jobs = [job for job in jobs if job["method"] == origin.METHOD]

    def probe_messages(job):
        schemas = [backend.registry[t]["schema"] for t in sorted(job["pool_ids"])]
        return [{"role": "system", "content": "Use only these benchmark tools. Return a literal "
                 "Python list of calls or [].\n" + json.dumps(schemas, ensure_ascii=False)},
                *tasks[job["task_id"]]["question"][0]]

    largest = max(full_jobs, key=lambda job: sum(len(m["content"]) for m in probe_messages(job)))
    prompt_tokens = service.count_tokens(probe_messages(largest))
    settings = config["executor"]
    if prompt_tokens + settings["max_output_tokens"] > settings["context_length"]:
        raise ValueError(f"64-tool context probe needs {prompt_tokens + settings['max_output_tokens']} "
                         f"tokens; E4B limit is {settings['context_length']}")
    print(f"64-tool template/context probe passed ({prompt_tokens} input tokens).")

    return dict(model=service.model, context_limit=settings["context_length"],
                full_tool_prompt_tokens=prompt_tokens)



def run_fixed(output, checkout, config, cases, backend, model, graph):
    context.execute(SimpleNamespace(stage="run", output=output / "laya_context", bfcl=checkout))
    path = output / "listwise"
    path.mkdir(exist_ok=True)
    completed = {row["state_id"] for row in read_if_present(path / "states.jsonl")}
    violated = {row["state_id"] for row in read_if_present(path / "violations.jsonl")}
    settled = completed | violated
    keys = {f'{row["task_id"]}:{row["turn"]}' for row, _, _ in cases}
    if not settled <= keys or completed & violated:
        raise ValueError("Unexpected state in the E4B listwise ledger")
    if settled == keys:
        return
    service = harness.Service(listwise_config(config))
    scorer = listwise.ListScorer(model, config["seed"])
    for row, query, _ in cases:
        key = f'{row["task_id"]}:{row["turn"]}'
        if key in settled:
            continue
        try:
            result = listwise.compare(query, row["bm25_ranked"], backend.registry, graph,
                                      service, scorer, path, key)
        except (ValueError, OSError, KeyError, IndexError) as exc:
            if content_violation(exc):
                harness.append(path / "violations.jsonl", dict(state_id=key, error=str(exc)))
                print(f"{key} listwise E4B rule violation, scored as failure: {exc}")
                continue
            harness.append(path / "errors.jsonl", dict(state_id=key, error=f"{type(exc).__name__}: {exc}"))
            print(f"{key} listwise unresolved: {exc}")
            continue
        harness.append(path / "states.jsonl", dict(result, state_id=key))
        print(f"{key} listwise completed")


def run_closed(output, checkout, config, jobs, backend, graph, tasks, manifest_hash):
    path = output / "closed12"
    path.mkdir(exist_ok=True)
    episode_log = path / "episodes.jsonl"
    request_log = path / "requests.jsonl"
    existing = read_if_present(episode_log)
    attempts = Counter()
    keys = {job["job_id"] for job in jobs}
    for row in existing + read_if_present(request_log):
        key = row["job_id"]
        if key not in keys or row["manifest_hash"] != manifest_hash:
            raise ValueError("Closed-loop ledger disagrees with the frozen E4B run")
        attempts[key] = max(attempts[key], row["episode_attempt"])
    done = {row["job_id"] for row in harness.effective_rows(existing) if row["status"] == "completed"}
    pilot_selector = pilot.PilotSelector(config, backend, path, graph)
    full_selector = origin.FullExposure()
    for job in jobs:
        key, tid, arm = (job[k] for k in ("job_id", "task_id", "method"))
        if key in done:
            continue
        args = SimpleNamespace(output=path, bfcl=checkout, manifest_hash=manifest_hash,
                               episode_attempt=attempts[key] + 1)
        start = perf_counter()
        selector = full_selector if arm == origin.METHOD else pilot_selector
        print(f"Start {key} (attempt {args.episode_attempt})")
        try:
            result = harness.episode(args, config, backend, selector, tasks[tid], arm, job["pool_ids"], key)
        except Exception as exc:
            result = dict(status="failed", task_id=tid, method=arm, check=None,
                          wall_ms=(perf_counter() - start) * 1000, error=f"{type(exc).__name__}: {exc}")
        result.update(job_id=key, pool_size=64, pool_hash=job["pool_hash"],
                      episode_attempt=args.episode_attempt, manifest_hash=manifest_hash)
        if result["status"] == "failed" and any(code in result["error"] for code in harness.MODEL_FAILURES):
            result = harness.terminal_result(result, read_if_present(request_log))
        harness.append(episode_log, result)
        print(key, result["status"], result.get("error", ""))


def report(output, *, publish: bool = False):
    """Rebuild the fixed-state and closed-loop comparisons from the ledgers."""
    inputs = pilot.read_json(output / "inputs.json")
    jobs = pilot.read_json(output / "closed_plan.json")
    fixed_path = context.FIXED / "states.jsonl"
    if file_hash(fixed_path) != inputs["fixed_sha256"] or digest(jobs) != inputs["plan_sha256"]:
        raise ValueError("Report inputs disagree with the frozen plan")
    refs = {(r["task_id"], r["turn"]): r for r in load_rows(fixed_path) if r["pool_size"] == 64}
    local = {(r["task_id"], r["turn"]): r for r in context.read_results(output / "laya_context")}
    proposed = {r["state_id"]: r for r in read_if_present(output / "listwise/states.jsonl")}
    fixed = []
    for tid, turn in inputs["cases"]:
        row = refs[tid, turn]
        gold = set(row["reference_tools"])
        metric = {"BM25": context.evaluate(row["bm25_ranked"][:10], gold)}
        if (tid, turn) in local:
            metric.update(local[tid, turn]["metrics"])
        result = proposed.get(f"{tid}:{turn}")
        if result:
            metric.update(E4BFirst=context.evaluate(result["lists"][0], gold))
            metric["E4B+LAYA"] = context.evaluate(result["lists"][result["selected_index"]], gold)
        fixed.append(dict(task_id=tid, turn=turn, metrics=metric))
    valid = {arm: sum(arm in row["metrics"] for row in fixed) for arm in FIXED_ARMS}
    case_keys = {f"{tid}:{turn}" for tid, turn in inputs["cases"]}
    violations = sorted({r["state_id"] for r in read_if_present(output / "listwise/violations.jsonl")} & case_keys)
    fixed_settled = {arm: valid[arm] + (len(violations) if arm in E4B_ARMS else 0) for arm in FIXED_ARMS}
    quality = {arm: task_macro([dict(row, metrics={arm: row["metrics"].get(arm, ZERO)})
                               for row in fixed], arm) for arm in FIXED_ARMS}

    requests = read_if_present(output / "closed12/requests.jsonl")
    episodes = {r["job_id"]: r for r in harness.effective_rows(read_if_present(output / "closed12/episodes.jsonl"))}
    closed = {}
    for arm in CLOSED_ARMS:
        planned = [job for job in jobs if job["method"] == arm]
        keys = {job["job_id"] for job in planned}
        recorded = [episodes[k] for k in keys if k in episodes]
        settled = [r for r in recorded if r["status"] == "completed"]
        calls = [r for r in requests if r["job_id"] in keys]
        usage = [(r["response"].get("usage") or {}) for r in calls if "response" in r]
        closed[arm] = dict(planned=len(planned), attempted=len(recorded), completed=len(settled),
                           task_success=sum(r["check"]["task_success"] for r in settled),
                           strict_success=sum(r["check"]["strict_success"] for r in settled),
                           requests=len(calls), chat_seconds=sum(r.get("generation_ms", 0) for r in calls) / 1000,
                           prompt_tokens=sum(u.get("prompt_tokens") or 0 for u in usage),
                           output_tokens=sum(u.get("completion_tokens") or 0 for u in usage),
                           responses_missing_usage=sum(not all(u.get(k) is not None for k in
                                                       ("prompt_tokens", "completion_tokens")) for u in usage))
    pairs = {}
    cases = {j["task_id"]: {} for j in jobs}
    for job in jobs:
        r = episodes.get(job["job_id"], {})
        cases[job["task_id"]][job["method"]] = dict(status=r.get("status", "pending"),
                        success=(r.get("check") or {}).get("task_success"), error=r.get("error"))
    for left, right in combinations(CLOSED_ARMS, 2):
        count = Counter(dict(both_success=0, left_only=0, right_only=0, both_failed=0, unresolved=0))
        for arms in cases.values():
            a, b = arms[left], arms[right]
            if a["status"] != "completed" or b["status"] != "completed":
                count["unresolved"] += 1
            else:
                count["both_success" if a["success"] and b["success"] else
                      "left_only" if a["success"] else "right_only" if b["success"] else "both_failed"] += 1
        pairs[f"{left} vs {right}"] = dict(count)

    fixed_requests = read_if_present(output / "listwise/requests.jsonl")
    fixed_ms = sum(r["generation_ms"] for r in fixed_requests)
    executor = output / "model.json"
    model = pilot.read_json(executor)["executor"]["model_id"] if executor.is_file() else "待確認"
    summary = dict(model=model, fixed=dict(valid=valid, settled=fixed_settled, rule_violations=violations,
                   task_macro=quality, states=fixed,
                   listwise_requests=len(fixed_requests), listwise_chat_ms=fixed_ms),
                   closed=closed, pairs=pairs, cases=cases)
    harness.save(output / "summary.json", summary)

    lines = ["# BFCL E4B development", "", f"模型 `{model}`。", "",
             "## 固定狀態", "", "固定狀態測試延後執行。下表保留原評估欄位，尚無推論結果。"
             "每題等權，未交付計零。BM25、B4R 與兩種 SecondPass 沿用原演算法。",
             "", "| 方法 | 有效狀態 | 規則違反 | Recall@10 | All@10 | nDCG@10 |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for arm, value in quality.items():
        broken = len(violations) if arm in E4B_ARMS else "—"
        lines.append(f'| {arm} | {valid[arm]}/43 | {broken} | {value["recall"]:.2%} | '
                     f'{value["all"]:.2%} | {value["ndcg"]:.2%} |')
    lines += ["", "E4B 回覆為合法 JSON 但違反清單規則（清單內工具重複，或五組成員非全異）時，"
              "該狀態兩個 E4B 方法皆計零且不重試；清單見 summary.json 的 rule_violations。",
              "", f"Listwise E4B 回覆 {len(fixed_requests)} 次，Chat {fixed_ms / 60000:.2f} 分鐘。",
              "", "## 12 題閉環", "",
              "三臂共用同一題單與逐題 64 工具池，各自重置 backend 並重建真實互動歷史。",
              "", "| 方法 | 結案／計畫 | 任務／嚴格成功 | 請求 | 輸入／輸出 token | Chat 分鐘 |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for arm, v in closed.items():
        lines.append(f'| {arm} | {v["completed"]}/{v["planned"]} | {v["task_success"]}/{v["strict_success"]} | '
                     f'{v["requests"]} | {v["prompt_tokens"]:,}/{v["output_tokens"]:,} | {v["chat_seconds"] / 60:.2f} |')
    lines += ["", "| 同題配對 | 共同成功 | 僅左成功 | 僅右成功 | 共同失敗 | 未結案 |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for label, count in pairs.items():
        lines.append("| " + label + " | " + " | ".join(str(n) for n in count.values()) + " |")
    lines += ["", "閉環用量累加有回報的 token，缺失筆數見 summary.json。Check 的請求保存在獨立目錄。", ""]
    markdown = "\n".join(lines)
    destinations = [output / "report.md"]
    if publish:
        destinations.append(PUBLISHED_REPORT)
    for destination in destinations:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent,
                                prefix=f".{destination.name}.", delete=False) as temp:
            temp.write(markdown)
        Path(temp.name).replace(destination)
        print(f"Report: {destination}")
    return summary


def execute(args):
    output, checkout = args.output.resolve(), args.bfcl.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (output / "inputs.json").exists() and any(p.name != ".lock" for p in output.iterdir()):
            raise ValueError("Use a new or existing E4B suite directory for BFCL_E4B_OUTPUT")
        if args.stage == "report":
            report(output, publish=True)
            return
        config, cases, jobs, backend, model, graph, tasks, inputs = prepare(checkout, output)
        if args.stage == "prepare":
            return
        try:
            config = resolve_executor(config, args.base_url.rstrip("/"), args.model_id)
            model_manifest = dict(inputs_sha256=digest(inputs), executor=config["executor"],
                                  listwise_executor=listwise_config(config)["executor"])
            model_path = output / "model.json"
            if model_path.is_file():
                freeze(model_path, model_manifest)
            result = check(output, config, cases, jobs, backend, model, graph, tasks)
            freeze(model_path, model_manifest)
            harness.save(output / "check.json", dict(status="passed", **result))
        except Exception as exc:
            harness.save(output / "check.json", dict(status="blocked", base_url=args.base_url,
                         error=f"{type(exc).__name__}: {exc}"))
            raise ValueError(f"E4B preflight blocked at {args.base_url}: {exc}") from exc
        if args.stage == "check":
            return
        try:
            run_closed(output, checkout, config, jobs, backend, graph, tasks, digest(model_manifest))
        finally:
            summary = report(output, publish=True)
        if any(
                result["completed"] != 12 for result in summary["closed"].values()):
            raise ValueError("Unresolved results remain. Inspect report.md and rerun to resume.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="run", choices=("prepare", "check", "run", "report"))
    parser.add_argument("--bfcl", type=Path, default=os.environ.get("BFCL_CHECKOUT", pilot.BFCL))
    parser.add_argument("--output", type=Path, default=os.environ.get("BFCL_E4B_OUTPUT", OUTPUT))
    parser.add_argument("--base-url", default=os.environ.get("BFCL_E4B_BASE_URL", "http://127.0.0.1:8082/v1"))
    parser.add_argument("--model-id", default=os.environ.get("BFCL_E4B_MODEL_ID"))
    args = parser.parse_args()
    try:
        execute(args)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
