"""Run BFCL's prompting loop and evaluator with three paired tool exposure policies."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from contextlib import redirect_stdout
import fcntl
import inspect
from itertools import combinations
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

from . import b4r_choice2_12 as b4r
from . import gemma31b_full as full
from . import run as harness
from .core import ROOT, digest, file_hash, load_rows, parse_calls, render_call
from .e4b_1123 import freeze
from .e4b_mult import CATEGORIES as AUGMENTED, CategoryBackend, tool_availability
from .graph_fixed_state import BFCL, read_json
from .graph_listwise_eval import read_if_present

CATEGORIES = ("multi_turn_base", *AUGMENTED)
OUTPUT = ROOT / "results/bfcl_e4b_official40"
SIZE = 40


def prepare(args):
    backend = CategoryBackend(args.bfcl)
    if len(backend.registry) != 128:
        raise ValueError("Expected 128 registry tools")
    config = read_json(full.CONFIG)
    config["executor"].update(base_url=args.base_url.rstrip("/"), model_id=args.model_id,
                              model_id_env="BFCL_E4B_MODEL_ID", context_length=args.context,
                              temperature=0.001, max_output_tokens=4096)
    meta = read_json(b4r.MODEL_META)
    model = Path(meta["path"])
    if meta["resolved_revision"] != b4r.REVISION or not model.is_dir():
        raise ValueError("Pinned LAYA checkpoint is unavailable")
    plan, tasks, label_paths = [], {}, {}
    sources = list(backend.docs_paths)
    for category in CATEGORIES:
        data = args.bfcl / "bfcl_eval/data"
        path = data / f"BFCL_v4_{category}.json"
        label_paths[category] = data / "possible_answer" / path.name
        sources.extend((path, label_paths[category]))
        all_tasks = load_rows(path)
        if len(all_tasks) != 200 or len({t["id"] for t in all_tasks}) != 200:
            raise ValueError(f"{category}: expected 200 unique tasks")
        sample = sorted(all_tasks, key=lambda t: digest([42, category, t["id"]]))[:SIZE]
        for i, task in enumerate(sample):
            tid = task["id"]
            tasks[tid] = task
            tool_availability(task, backend.registry)
            shift = i % len(full.METHODS)
            for method in full.METHODS[shift:] + full.METHODS[:shift]:
                plan.append(dict(job_id=f"{tid}__{method}", task_id=tid, category=category, method=method))
    bfcl_sources = ("model_handler/base_handler.py", "model_handler/utils.py",
                    "model_handler/local_inference/gemma.py", "constants/default_prompts.py",
                    "eval_checker/eval_runner.py", "eval_checker/eval_runner_helper.py",
                    "eval_checker/multi_turn_eval/multi_turn_checker.py")
    sources.extend(args.bfcl / "bfcl_eval" / name for name in bfcl_sources)
    sources.extend(Path(inspect.getfile(cls)).resolve() for cls in backend.classes.values())
    manifest = dict(plan_sha256=digest(plan), config=config, sample_seed=42, pool_size=128,
                    registry_sha256=digest(backend.registry), laya_revision=b4r.REVISION,
                    laya_sha256={str(f.relative_to(model)): file_hash(f) for f in model.rglob("*") if f.is_file()},
                    sources_sha256={str(f.relative_to(args.bfcl)): file_hash(f) for f in sources},
                    runner_sha256=file_hash(Path(__file__)))
    freeze(args.output / "manifest.json", manifest)
    freeze(args.output / "plan.json", plan)
    print(f"Prepared {len(tasks)} tasks and {len(plan)} episodes.")
    return config, backend, plan, tasks, label_paths, manifest


class Worker:
    """Use the existing LAYA environment for B4R scoring."""
    def __init__(self, python, checkout, output, seed):
        command = [str(python), "-u", "-m", "standalone.bfcl_expanded.e4b_official40",
                   "laya-worker", str(checkout), str(output), str(seed)]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        text=True, cwd=ROOT)

    def select(self, query, pool, key, attempt, decision):
        self.process.stdin.write(json.dumps(dict(query=query, pool=pool, key=key, attempt=attempt,
                                                  decision=decision), ensure_ascii=False) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("LAYA worker stopped. Inspect its stderr and BFCL_LAYA_PYTHON.")
        response = json.loads(line)
        if "error" in response:
            raise RuntimeError(response["error"])
        return response["selected"]

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait()


def worker_main(checkout, output, seed):
    backend = CategoryBackend(Path(checkout))
    with redirect_stdout(sys.stderr):
        model = Path(read_json(b4r.MODEL_META)["path"])
        selector = b4r.Rerank(model, int(seed), backend.registry, Path(output))
    for line in sys.stdin:
        msg = json.loads(line)
        try:
            selector.job_id, selector.attempt, selector.decision = msg["key"], msg["attempt"], msg["decision"]
            with redirect_stdout(sys.stderr):
                selected, audit = selector.select(b4r.METHOD, msg["query"], msg["pool"])
            if len(set(selected)) != 10 or len(audit["pairs"]) != 30:
                raise ValueError("B4R did not score 30 candidates and select 10")
            response = dict(selected=selected)
        except Exception as exc:
            response = dict(error=f"{type(exc).__name__}: {exc}")
        print(json.dumps(response), flush=True)


def single_episode(config, backend, task, job, attempt, output, worker, get_reference):
    """Run official inference and scoring with a literal-only dispatch adapter."""
    from bfcl_eval.constants.default_prompts import (
        DEFAULT_SYSTEM_PROMPT_FORMAT, DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_FC)
    from bfcl_eval.eval_checker import eval_runner
    from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_checker as checker_module
    from bfcl_eval.model_handler import base_handler as official
    from bfcl_eval.model_handler.local_inference.gemma import GemmaHandler
    from bfcl_eval.model_handler.local_inference.base_oss_handler import OSSHandler
    from bfcl_eval.model_handler.utils import default_decode_execute_prompting, formulate_system_prompt

    service = harness.Service(config)
    method, key = job["method"], job["job_id"]
    seed = config["seed"]
    excluded, hidden = tool_availability(task, backend.registry)
    current_pool = set(backend.registry) - excluded - set().union(*hidden.values())
    exposed = set()
    turn = -1
    decision = 0
    replay = False
    exposed_by_decision = []
    replay_allowlists = iter(exposed_by_decision)
    states = {}
    original = set(task["involved_classes"])

    def dispatch(func_call_list, initial_config, involved_classes, model_name, test_entry_id,
                 long_context=False, is_evaL_run=False):
        # Inference, scored replay and reference replay have independent instances.
        namespace = (model_name, is_evaL_run)
        if namespace not in states:
            states[namespace] = backend.instances(task, backend.classes, seed)
        instances = states[namespace]
        calls = []
        for expression in func_call_list:
            call, = parse_calls("[" + expression + "]")
            if call["name"] not in backend.registry:
                matches = [alias for alias, entry in backend.registry.items()
                           if entry["method"] == call["name"] and entry["backend"] in original]
                if len(matches) != 1:
                    raise ValueError(f"Ambiguous or unavailable reference tool: {call['name']}")
                call["name"] = matches[0]
            calls.append(call)
        responses = backend.execute(calls, instances, set(backend.registry) if is_evaL_run else exposed)
        return responses, {cls: instances[cls] for cls in involved_classes}

    class Handler(official.BaseHandler):
        _format_prompt = GemmaHandler._format_prompt
        _parse_query_response_prompting = OSSHandler._parse_query_response_prompting
        _add_assistant_message_prompting = OSSHandler._add_assistant_message_prompting
        _add_execution_results_prompting = OSSHandler._add_execution_results_prompting

        def _pre_query_processing_prompting(self, entry):
            return {"message": []}

        def add_first_turn_message_prompting(self, inference_data, messages):
            return self._add_next_turn_user_message_prompting(inference_data, messages)

        def _add_next_turn_user_message_prompting(self, inference_data, messages):
            nonlocal turn
            turn += 1
            if turn in hidden:
                current_pool.update(hidden[turn] - excluded)
                # The system prompt carries the selected schemas for this decision.
                # The release notice must not reveal definitions outside that selection.
                messages = [dict(role="user", content=DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_FC)]
            inference_data["message"].extend(deepcopy(messages))
            return inference_data

        def decode_execute(self, result, has_tool_call_tag):
            allowlist = next(replay_allowlists) if replay else exposed
            decoded = default_decode_execute_prompting(result, has_tool_call_tag)
            calls = [parse_calls("[" + expression + "]")[0] for expression in decoded]
            if any(call["name"] not in allowlist for call in calls):
                raise ValueError("Tool call is outside this decision's allowlist")
            return [render_call(call) for call in calls]

        def _query_prompting(self, inference_data):
            nonlocal exposed, decision
            decision += 1
            history = inference_data["message"]
            pieces, length = [], 0
            for msg in reversed(history):
                part = str(msg["content"])
                if pieces and length + len(part) > config["runner"]["retrieval_history_char_budget"]:
                    break
                pieces.append(part)
                length += len(part)
            query = "\n".join(pieces)
            if method == b4r.METHOD:
                tools = worker.select(query, sorted(current_pool), key, attempt, decision)
            else:
                tools, _ = standard.select(method, query, sorted(current_pool))
            exposed = set(tools)
            exposed_by_decision.append(exposed)
            schema = [backend.registry[tool]["schema"] for tool in tools]
            instruction = formulate_system_prompt(DEFAULT_SYSTEM_PROMPT_FORMAT, schema)
            messages = [dict(role="system", content=instruction)]
            messages.extend(dict(msg, role="model" if msg["role"] == "assistant" else msg["role"])
                            for msg in history)
            prompt = self._format_prompt(messages, schema)
            origin = service.base.removesuffix("/v1")
            tokenized = harness.request(origin + "/tokenize", {"content": prompt, "add_special": False}, config)
            tokens = len(tokenized["tokens"])
            remaining = config["executor"]["context_length"] - tokens - 2
            if remaining <= 0:
                raise ValueError("context_infeasible: official prompt exceeds configured context")
            payload = dict(model=service.model, prompt=prompt, temperature=self.temperature,
                           max_tokens=min(4096, remaining), stop=["<end_of_turn>"])
            start = perf_counter()
            raw = harness.request(service.base + "/completions", payload, config,
                                  timeout=config["executor"]["request_timeout_seconds"])
            elapsed = perf_counter() - start
            harness.append(output / "requests.jsonl", dict(job_id=key, episode_attempt=attempt,
                           decision=decision, turn=turn, selected_ids=tools, response=raw,
                           generation_ms=elapsed*1000, input_tokens=tokens))
            choice = raw["choices"][0]
            usage = raw.get("usage") or {}
            return SimpleNamespace(choices=[SimpleNamespace(text=choice["text"])],
                                   usage=SimpleNamespace(prompt_tokens=usage.get("prompt_tokens"),
                                   completion_tokens=usage.get("completion_tokens"))), elapsed

    standard = harness.Selector(config, backend, output)
    handler = Handler(model_name=service.model, registry_name=key,
                      temperature=config["executor"]["temperature"], is_fc_model=False)
    entry = deepcopy(task)
    entry["function"] = []
    entry["missed_function"] = {str(i): [backend.registry[a]["schema"] for a in sorted(tools - excluded)]
                                for i, tools in hidden.items()}
    with patch.object(official, "execute_multi_turn_func_call", dispatch), patch.object(
            checker_module, "execute_multi_turn_func_call", dispatch):
        raw_result, metadata = handler.inference_multi_turn_prompting(
            deepcopy(entry), include_input_log=False, exclude_state_log=True)
        replay = True
        scored = eval_runner._evaluate_single_multi_turn_entry(
            handler, task["id"], raw_result, get_reference(), entry, key, job["category"])
    return dict(status="completed", valid=scored["valid"], evaluation=scored, result=raw_result, metadata=metadata)


def report(output, plan):
    outcomes = {r["job_id"]: r for r in harness.effective_rows(read_if_present(output / "episodes.jsonl"))}
    requests = read_if_present(output / "requests.jsonl")
    laya = read_if_present(output / "laya_decisions.jsonl")
    groups, pairs = {}, {}
    for category in CATEGORIES:
        by_arm = {}
        for arm in full.METHODS:
            jobs = [j for j in plan if (j["category"], j["method"]) == (category, arm)]
            keys = {j["job_id"] for j in jobs}
            observed = [outcomes[k] for k in keys if k in outcomes]
            done = [r for r in observed if r["status"] == "completed"]
            by_arm[arm] = {r["task_id"]: r["valid"] for r in done}
            scores = [x for r in laya if r["job_id"] in keys for x in r["pairs"]]
            raw = [r for r in requests if r["job_id"] in keys]
            usages = [(r["response"].get("usage") or {}) for r in raw]
            groups[f"{category}/{arm}"] = dict(planned=len(jobs), attempted=len(observed), completed=len(done),
                success=sum(by_arm[arm].values()), accuracy=sum(by_arm[arm].values())/len(jobs),
                errors=dict(Counter(r.get("error") for r in observed if r["status"] != "completed")),
                requests=len(raw), chat_seconds=sum(r["generation_ms"] for r in raw)/1000,
                input_tokens=sum(u.get("prompt_tokens") or 0 for u in usages),
                output_tokens=sum(u.get("completion_tokens") or 0 for u in usages),
                laya_calls=len(scores), laya_input_tokens=sum(s.get("input_tokens") or 0 for s in scores),
                laya_seconds=sum(s["inference_ms"] for s in scores)/1000)
        for left, right in combinations(full.METHODS, 2):
            a, b = by_arm[left], by_arm[right]
            common = a.keys() & b.keys()
            counts = Counter((a[t], b[t]) for t in common)
            pairs[f"{category}/{left}/{right}"] = dict(common=len(common), both=counts[True, True],
                left_only=counts[True, False], right_only=counts[False, True], neither=counts[False, False])
    official_mean = {arm: sum(groups[f"{cat}/{arm}"]["accuracy"] for cat in CATEGORIES)/len(CATEGORIES)
                     for arm in full.METHODS}
    harness.save(output / "summary.json", dict(groups=groups, multi_turn_macro=official_mean, paired=pairs))
    lines = ["# BFCL Gemma E4B｜四類各 40 題", "",
             "使用 BFCL Prompt 多輪迴圈與官方逐題 evaluator，配合自訂 128 工具庫和本機 llama.cpp。",
             "各類 40 題等權計入分母，未結案時為已確認成功下限。四類分數再等權平均。", "",
             "| 類別／方法 | 已嘗試 | 結案 | 成功／40 | 準確率 | Chat 秒 | E4B 入／出 token | LAYA 秒／入 token |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, g in groups.items():
        lines.append(f'| {name} | {g["attempted"]} | {g["completed"]} | {g["success"]}/40 | '
                     f'{g["accuracy"]:.2%} | {g["chat_seconds"]:.2f} | {g["input_tokens"]:,}／{g["output_tokens"]:,} | '
                     f'{g["laya_seconds"]:.2f}／{g["laya_input_tokens"]:,} |')
    lines += ["", "| 方法 | Multi-Turn 四類平均 |", "| --- | ---: |"]
    lines.extend(f"| {arm} | {score:.2%} |" for arm, score in official_mean.items())
    lines += ["", "同題配對與執行錯誤見 summary.json。"]
    temp = output / "report.md.tmp"
    temp.write_text("\n".join(lines) + "\n")
    temp.replace(output / "report.md")
    return sum(g["completed"] for g in groups.values())


def execute(args):
    args.bfcl, args.output = args.bfcl.resolve(), args.output.resolve()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage == "report":
            report(output, read_json(output / "plan.json"))
            return
        config, backend, plan, tasks, labels, manifest = prepare(args)
        if args.stage == "prepare":
            return
        service = harness.Service(config)
        available = harness.request(service.base + "/models", None, config, timeout=5)
        matched = next((m for m in available.get("data", []) if m["id"] == service.model), None)
        if not matched:
            raise ValueError(f"Exact model {service.model} not found at {service.base}")
        live_context = (matched.get("meta") or {}).get("n_ctx")
        if isinstance(live_context, int) and 0 < live_context < args.context:
            raise ValueError(f"Server context is {live_context}, below configured {args.context}")
        identity = digest(manifest)

        def load_reference(category, tid):
            return next(row["ground_truth"] for row in load_rows(labels[category]) if row["id"] == tid)

        if args.stage == "check":
            output = output / "check"
            output.mkdir(exist_ok=True)
            # Probe the exact completions transport and LAYA with the actual format.
            chosen = [next(j for j in plan if j["category"] == CATEGORIES[0] and j["method"] == m)
                      for m in ("Bfull", b4r.METHOD)]
            previous = []
        else:
            chosen = plan
            previous = read_if_present(output / "episodes.jsonl")
        keys = {j["job_id"] for j in chosen}
        ledger = previous + read_if_present(output / "requests.jsonl") + read_if_present(output / "laya_decisions.jsonl")
        attempts = Counter()
        for row in ledger:
            key = row["job_id"]
            if key not in keys or row.get("manifest_hash", identity) != identity:
                raise ValueError("Existing ledger disagrees with the frozen plan")
            attempts[key] = max(attempts[key], row["episode_attempt"])
        done = {r["job_id"] for r in harness.effective_rows(previous) if r["status"] == "completed"}
        worker = None
        try:
            for job in chosen:
                key, tid, category = (job[k] for k in ("job_id", "task_id", "category"))
                if key in done:
                    continue
                attempt = attempts[key] + 1
                if job["method"] == b4r.METHOD and worker is None:
                    worker = Worker(args.laya_python, args.bfcl, output, config["seed"])
                print(f"Start {key}, attempt {attempt}")
                try:
                    row = single_episode(config, backend, tasks[tid], job, attempt, output, worker,
                                         lambda: load_reference(category, tid))
                except (ValueError, SyntaxError, KeyError) as exc:
                    row = dict(status="failed", valid=False, error=f"{type(exc).__name__}: {exc}")
                harness.append(output / "episodes.jsonl", dict(row, **job, episode_attempt=attempt,
                               manifest_hash=identity))
                print(key, row["status"], f'valid={row["valid"]}', row.get("error", ""))
                if args.stage == "check" and row["status"] != "completed":
                    raise ValueError(row["error"])
        finally:
            if worker is not None:
                worker.close()
            if args.stage == "run":
                completed = report(output, plan)
        if args.stage == "run" and completed != len(plan):
            raise ValueError(f"{len(plan)-completed} unresolved episodes. Inspect summary.json and resume.")


def main():
    if sys.argv[1:2] == ["laya-worker"]:
        worker_main(*sys.argv[2:])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="run", choices=("prepare", "check", "run", "report"))
    parser.add_argument("--bfcl", type=Path, default=os.environ.get("BFCL_CHECKOUT", BFCL))
    parser.add_argument("--output", type=Path, default=os.environ.get("BFCL_E4B_OFFICIAL40_OUTPUT", OUTPUT))
    parser.add_argument("--base-url", default=os.environ.get("BFCL_E4B_BASE_URL", "http://127.0.0.1:8083/v1"))
    parser.add_argument("--context", type=int, default=os.environ.get("BFCL_E4B_CONTEXT", "32768"))
    parser.add_argument("--model-id", default=os.environ.get("BFCL_E4B_MODEL_ID", full.E4B_MODEL))
    parser.add_argument("--laya-python", type=Path, default=os.environ.get(
        "BFCL_LAYA_PYTHON", ROOT / "standalone/laya/.venv/bin/python"))
    try:
        execute(parser.parse_args())
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
