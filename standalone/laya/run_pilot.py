#!/usr/bin/env python3
"""Run a bounded pilot against the resident local Laya service and record costs."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from client import validate_response
from experiment import run_task, summarize, validate_tasks
from pipeline import ROOT, read_json, versions, write_json


class HttpClient:
    def __init__(self, url: str):
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("Pilot only permits a local HTTP service")
        self.url = url.rstrip("/")
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.truncated_calls = 0
        self.errors = []
        self.routes = set()

    def predict(self, state: dict, questions: dict) -> dict:
        request = urllib.request.Request(
            self.url + "/v1/systemone",
            data=json.dumps({"model": "english", "state": state, "questions": questions}).encode(),
            headers={"Content-Type": "application/json"})
        self.calls += 1
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                result = json.load(response)
            usage = result.get("usage", {})
            self.input_tokens += usage.get("input_tokens", 0)
            self.output_tokens += usage.get("output_tokens", 0)
            self.truncated_calls += bool(usage.get("truncated"))
            self.routes.add(result.get("routing", {}).get("repo", "unknown"))
            validate_response(result, questions)
            return result
        except Exception as exc:
            self.errors.append(f"{type(exc).__name__}: {exc}")
            raise


def get_health(url: str) -> dict:
    with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=10) as response:
        return json.load(response)


def sample_process(pid: int) -> dict:
    result = subprocess.run(["ps", "-p", str(pid), "-o", "rss=,%cpu=,time="],
                            capture_output=True, text=True, check=True)
    rss, cpu, cpu_time = result.stdout.split()
    return {"at": datetime.now(timezone.utc).isoformat(), "rss_kib": int(rss),
            "cpu_percent": float(cpu), "cumulative_cpu_time": cpu_time}


def task_variant(task: dict, variant: int) -> dict:
    task = copy.deepcopy(task)
    tools = list(task["tools"].items())
    if variant:
        # Reuse the same order across all policies; candidate order is the only perturbation.
        random.Random(1000 + variant).shuffle(tools)
    task["tools"] = dict(tools)
    return task


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--variants", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.variants <= 10:
        parser.error("variants must be between 1 and 10")
    runtime = read_json(ROOT / "results/service/runtime.json")
    client = HttpClient(runtime["url"])
    health_before = get_health(client.url)
    if health_before.get("status") != "ok" or "english" not in health_before.get("loaded", []):
        raise RuntimeError("English checkpoint is not ready")
    source = ROOT / "data/tasks.jsonl"
    tasks = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    validate_tasks(tasks)
    matrix = [{"id": "none", "policy": {"name": "none"}}]
    matrix += [{"id": f"fixed_{strength}", "policy": {"name": "fixed", "strength": strength}}
               for strength in (0.1, 0.2, 0.35)]
    matrix += [{"id": f"margin_{margin}", "policy": {"name": "margin", "margin": margin}}
               for margin in (0.05, 0.15, 0.25)]
    output = args.output or ROOT / "results" / f"pilot_{time.time_ns()}"
    output.mkdir(parents=True, exist_ok=False)
    metadata = {"started_at": datetime.now(timezone.utc).isoformat(), "status": "running",
                "mode": "closed_loop_synthetic", "service": runtime, "health_before": health_before,
                "versions": versions(), "matrix": matrix, "variants": args.variants,
                "task_ids": [task["id"] for task in tasks], "max_steps": 6,
                "planned_episodes": len(tasks) * len(matrix) * args.variants,
                "dataset_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                  for name in ("run_pilot.py", "experiment.py", "client.py", "serve.py")}}
    write_json(output / "metadata.json", metadata)
    samples = []
    monitor_errors = []
    stop = threading.Event()

    def monitor():
        with (output / "resources.jsonl").open("w") as handle:
            while not stop.is_set():
                try:
                    sample = sample_process(runtime["pid"])
                    samples.append(sample)
                    handle.write(json.dumps(sample) + "\n")
                    handle.flush()
                except Exception as exc:
                    monitor_errors.append(str(exc))
                stop.wait(0.5)

    thread = threading.Thread(target=monitor, daemon=True)
    started = time.perf_counter()
    thread.start()
    rows = []
    failures = []
    warmup_calls = 0
    try:
        # Warmup is accounted separately; the resident model's loading cost is excluded.
        warmup = client.predict({"message": "Please refund a duplicate payment."}, {
            "team": {"type": "choice", "instructions": "Choose the relevant team.",
                     "criteria": {"billing": "Payments and refunds", "technical": "Software bugs"}}})
        warmup_calls = 1
        write_json(output / "warmup.json", warmup)
        with (output / "trajectories.jsonl").open("w") as handle:
            for variant in range(args.variants):
                for task in tasks:
                    # Counterbalance configuration position; record actual order in JSONL.
                    configs = list(matrix)
                    random.Random(f"{task['id']}:{variant}").shuffle(configs)
                    for setting in configs:
                        label = f"{task['id']}/variant_{variant}/{setting['id']}"
                        calls_before = client.calls
                        try:
                            row = run_task(client, task_variant(task, variant), setting["policy"], 6)
                            row.update(policy=setting["id"], policy_config=setting["policy"], variant=variant)
                            rows.append(row)
                            handle.write(json.dumps(row) + "\n")
                            handle.flush()
                            print(f"{len(rows) + len(failures)}/{metadata['planned_episodes']} {label}: "
                                  f"success={row['success']} calls={client.calls - calls_before}", flush=True)
                        except Exception as exc:
                            failure = {"episode": label, "calls": client.calls - calls_before,
                                       "error": f"{type(exc).__name__}: {exc}"}
                            failures.append(failure)
                            write_json(output / "failures.json", {"failures": failures})
                            print(f"FAILED {label}: {exc}", flush=True)
                            if len(failures) >= 3:
                                raise RuntimeError("Pilot stopped after three infrastructure/contract failures")
        write_json(output / "summary.json", summarize(rows))
        metadata["status"] = "completed" if not failures else "completed_with_failures"
    except Exception as exc:
        metadata.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        stop.set()
        thread.join(timeout=5)
        cost = {"wall_seconds": time.perf_counter() - started,
                "http_calls_including_warmup": client.calls, "warmup_calls": warmup_calls,
                "input_tokens_including_warmup": client.input_tokens,
                "output_tokens_including_warmup": client.output_tokens,
                "usage_definition": "Model-reported tokens processed, not billed provider tokens",
                "truncated_calls": client.truncated_calls, "request_errors": client.errors,
                "completed_episodes": len(rows), "infra_failures": failures,
                "sample_count": len(samples), "monitor_errors": monitor_errors,
                "server_peak_sampled_rss_kib": max((s["rss_kib"] for s in samples), default=None),
                "server_peak_sampled_cpu_percent": max((s["cpu_percent"] for s in samples), default=None),
                "server_cpu_time_before": samples[0]["cumulative_cpu_time"] if samples else None,
                "server_cpu_time_after": samples[-1]["cumulative_cpu_time"] if samples else None,
                "model_routes": sorted(client.routes), "paid_provider_api_calls": 0,
                "monetary_cost": None, "energy_kwh": None,
                "cost_limitations": "No electricity, power or hardware amortization measured. RSS is process resident memory, not total GPU/unified memory. Sampled peaks may miss spikes. Shared service traffic could affect observations. Loading/download/setup excluded."}
        write_json(output / "cost.json", cost)
        try:
            metadata["health_after"] = get_health(client.url)
        except Exception as exc:
            metadata["health_after_error"] = str(exc)
        metadata["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "metadata.json", metadata)
    print(f"Results: {output.resolve()}")


if __name__ == "__main__":
    main()
