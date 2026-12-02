#!/usr/bin/env python3
"""Local, resumable LangGraph harness for the standalone Laya sandbox."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
import os
import random
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")
os.environ["LANGSMITH_TRACING"] = "false"
sys.path.insert(0, str(REPO / "standalone" / "laya"))
from langgraph.checkpoint.sqlite import SqliteSaver
from experiment import validate_tasks
from worker import build_episode_graph, run_episode
from support import (sha, file_sha, canonical, now, readiness, validate_suite,
                     environment, sources, model_snapshot, run_lock, write_json, archive_sources)


def load_suite(path: Path) -> tuple[dict, list[dict], Path]:
    suite = json.loads(path.read_text(encoding="utf-8"))
    suite.setdefault("state_template", "current")
    dataset = (path.parent / suite["dataset"]).resolve()
    tasks = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    validate_tasks(tasks)
    validate_suite(suite, tasks)
    if suite.get("model_manifest"):
        suite["model_manifest_path"] = str((path.parent / suite["model_manifest"]).resolve())
    return suite, tasks, dataset


def init_db(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(path)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("""CREATE TABLE IF NOT EXISTS episodes (
        episode_key TEXT PRIMARY KEY, job_id TEXT NOT NULL, task_id TEXT NOT NULL,
        variant INTEGER NOT NULL, policy_id TEXT NOT NULL, status TEXT NOT NULL,
        attempt INTEGER NOT NULL DEFAULT 0, result_json TEXT, error TEXT,
        updated_at TEXT NOT NULL, order_index INTEGER NOT NULL DEFAULT 0)""")
    db.commit()
    return db


def report(run_dir: Path, db: sqlite3.Connection) -> dict:
    rows = db.execute("SELECT policy_id,status,result_json FROM episodes ORDER BY policy_id").fetchall()
    policies = {}
    for policy_id, status, raw in rows:
        group = policies.setdefault(policy_id, {"planned": 0, "completed": 0, "successes": 0,
                                                "steps": [], "switching": [], "latencies": [], "infra_failures": 0, "invalid_outputs": 0, "timeouts": 0, "pending": 0,
                                                "input_tokens": 0, "output_tokens": 0, "truncated_calls": 0,
                                                "model_repositories": set()})
        group["planned"] += 1
        if status == "completed" and raw:
            result = json.loads(raw)
            group["completed"] += 1
            group["successes"] += bool(result["success"])
            group["steps"].append(len(result["steps"]))
            group["switching"].append(result["switching_rate"])
            group["latencies"].extend(s["inference_seconds"] for s in result["steps"])
            for step in result["steps"]:
                raw_response = step.get("raw_response", {})
                usage = raw_response.get("usage", {})
                group["input_tokens"] += usage.get("input_tokens", 0)
                group["output_tokens"] += usage.get("output_tokens", 0)
                group["truncated_calls"] += bool(usage.get("truncated"))
                repo = raw_response.get("routing", {}).get("repo")
                if repo:
                    group["model_repositories"].add(repo)
        elif status == "failed_infra":
            group["infra_failures"] += 1
        elif status == "invalid_output":
            group["invalid_outputs"] += 1
        elif status == "timed_out":
            group["timeouts"] += 1
        else:
            group["pending"] += 1
    result = {}
    for name, group in policies.items():
        done, planned = group["completed"], group["planned"]
        result[name] = {"planned_episodes": planned, "completed_episodes": done,
            "infrastructure_failures": group["infra_failures"],
            "invalid_outputs": group["invalid_outputs"], "timed_out": group["timeouts"],
            "unfinished_episodes": group["pending"], "completion_rate": done / planned if planned else None,
            "overall_pass_rate": group["successes"] / planned if planned else None,
            "conditional_task_success_rate": group["successes"] / done if done else None,
            "mean_steps": sum(group["steps"]) / done if done else None,
            "mean_switching_rate": sum(group["switching"]) / done if done else None,
            "laya_input_tokens": group["input_tokens"], "laya_output_tokens": group["output_tokens"],
            "truncated_calls": group["truncated_calls"],
            "model_repositories": sorted(group["model_repositories"]),
            "inference_p50_seconds": percentile(group["latencies"], .50),
            "inference_p95_seconds": percentile(group["latencies"], .95)}
    out = {"usage_scope": "completed trajectories only; all attempted requests including failures are in events.jsonl", "run_dir": str(run_dir.resolve()), "policies": result,
           "updated_at": datetime.now(timezone.utc).isoformat()}
    attempted = {'requests': 0, 'responses': 0, 'reported_input_tokens': 0,
                 'reported_output_tokens': 0, 'truncated_responses': 0, 'attempt_failures': 0}
    for path in (run_dir / 'episodes').rglob('events.jsonl'):
        for line in path.read_text(encoding='utf-8').splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                attempted['malformed_event_lines'] = attempted.get('malformed_event_lines', 0) + 1
                continue
            kind = event.get('type')
            if kind == 'model_request': attempted['requests'] += 1
            if kind == 'attempt_failed': attempted['attempt_failures'] += 1
            if kind == 'model_response':
                attempted['responses'] += 1
                raw = event.get('response')
                usage = raw.get('usage', {}) if isinstance(raw, dict) else {}
                if not isinstance(usage, dict): usage = {}
                attempted['reported_input_tokens'] += usage.get('input_tokens', 0)
                attempted['reported_output_tokens'] += usage.get('output_tokens', 0)
                attempted['truncated_responses'] += bool(usage.get('truncated'))
    attempted['unanswered_requests'] = attempted['requests'] - attempted['responses']
    attempted['limitation'] = 'Model usage cannot be measured for requests without a persisted response; includes failed and resumed attempts.'
    out['all_attempts_usage'] = attempted
    write_json(run_dir / "report.json", out)
    return out


def write_completed_episodes(run_dir: Path, db: sqlite3.Connection) -> None:
    target = run_dir / "episodes.jsonl"
    temporary = run_dir / "episodes.jsonl.tmp"
    rows = db.execute("SELECT result_json FROM episodes WHERE status='completed' "
                      "AND result_json IS NOT NULL ORDER BY order_index").fetchall()
    with temporary.open("w", encoding="utf-8") as handle:
        for (raw,) in rows:
            handle.write(raw + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, target)


def percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    import math
    return values[max(0, math.ceil(p * len(values)) - 1)]


def run_pending(suite: dict, tasks: list[dict], run_dir: Path, db) -> None:
    before = readiness(suite["service_url"], suite.get("expected_device"))
    if suite.get("service_health_before"):
        original = suite["service_health_before"]
        if before.get("checkpoint_devices", before.get("device")) != original.get("checkpoint_devices", original.get("device")):
            raise RuntimeError("Service device changed since run creation")
    write_json(run_dir / "health.latest.json", before)
    with SqliteSaver.from_conn_string(str(run_dir / "checkpoints.sqlite")) as checkpointer:
        graph = build_episode_graph(checkpointer)
        task_by_id = {task["id"]: task for task in tasks}
        while True:
            row = db.execute("SELECT episode_key,task_id,variant,policy_id,attempt FROM episodes "
                             "WHERE status='pending' ORDER BY order_index LIMIT 1").fetchone()
            if row is None:
                break
            key, task_id, variant, policy_id, attempt = row
            policy = next(p for p in suite["policies"] if p["id"] == policy_id)
            db.execute("UPDATE episodes SET status='running',attempt=?,updated_at=? WHERE episode_key=?",
                       (attempt + 1, now(), key))
            db.commit()
            episode_dir = run_dir / "episodes" / policy_id / f"variant_{variant}" / task_id
            episode_dir.mkdir(parents=True, exist_ok=True)
            event_file = episode_dir / "events.jsonl"
            try:
                task = copy.deepcopy(task_by_id[task_id])
                tools = list(task["tools"].items())
                if variant:
                    random.Random(suite["seed"] + variant).shuffle(tools)
                task["tools"] = dict(tools)
                expected_route = (suite.get("model_snapshot") or {}).get("route")
                result = run_episode(graph, task, policy, suite["max_steps"], suite["service_url"],
                                     suite["request_timeout_seconds"], str(event_file), sha(key.encode()),
                                     attempt + 1, expected_route=expected_route,
                                     state_template=suite["state_template"])
                result.update(variant=variant, episode_key=key, attempt=attempt + 1)
                db.execute("UPDATE episodes SET status='completed',result_json=?,error=NULL,updated_at=? WHERE episode_key=?",
                           (json.dumps(result, ensure_ascii=False), now(), key))
                print(f"{policy_id} {task_id} variant={variant}: success={result['success']} steps={len(result['steps'])}", flush=True)
            except Exception as exc:
                status = "timed_out" if isinstance(exc, TimeoutError) else ("invalid_output" if isinstance(exc, ValueError) else "failed_infra")
                db.execute("UPDATE episodes SET status=?,error=?,updated_at=? WHERE episode_key=?",
                           (status, f"{type(exc).__name__}: {exc}", now(), key))
                with event_file.open('a', encoding='utf-8') as handle:
                    handle.write(json.dumps({"type": "attempt_failed", "attempt": attempt + 1,
                        "status": status, "error": f"{type(exc).__name__}: {exc}", "at": now()}) + "\n")
                print(f"FAILED {key}: {exc}", flush=True)
            db.commit()
            write_completed_episodes(run_dir, db)
            report(run_dir, db)
        write_completed_episodes(run_dir, db)
        print(json.dumps(report(run_dir, db), indent=2, ensure_ascii=False))


def verify_resume(run_dir: Path) -> tuple[dict, list[dict]]:
    snapshot_path = run_dir / 'suite.resolved.json'
    if file_sha(snapshot_path) != (run_dir / 'suite.resolved.sha256').read_text().strip():
        raise RuntimeError('Resolved suite changed since run creation')
    suite = json.loads(snapshot_path.read_text())
    dataset = Path(suite['dataset_path'])
    if file_sha(dataset) != suite['dataset_sha256']:
        raise RuntimeError('Dataset changed since run creation')
    if sources() != suite['source_sha256']:
        raise RuntimeError('Harness or adapter source changed since run creation')
    if environment() != suite['environment']:
        raise RuntimeError('Python environment changed since run creation')
    if suite.get('model_snapshot'):
        current = model_snapshot(Path(suite['model_manifest_path']))
        if current != suite['model_snapshot']:
            raise RuntimeError('Model checkpoint changed since run creation')
    tasks = [json.loads(line) for line in dataset.read_text().splitlines() if line.strip()]
    validate_tasks(tasks)
    validate_suite(suite, tasks)
    return suite, tasks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('plan', 'preflight', 'run'):
        p = sub.add_parser(name)
        p.add_argument('--suite', type=Path, default=ROOT / 'suites/laya_pilot.json')
        if name == 'run':
            p.add_argument('--output', type=Path)
    for name in ('resume', 'report'):
        sub.add_parser(name).add_argument('run_dir', type=Path)
    args = parser.parse_args()
    if args.command in {'resume', 'report'}:
        run_dir = args.run_dir.resolve()
        if not (run_dir / 'harness.sqlite').is_file() or not (run_dir / 'suite.resolved.json').is_file():
            raise ValueError('Existing run database and resolved suite required')
        with run_lock(run_dir), init_db(run_dir / 'harness.sqlite') as db:
            if args.command == 'report':
                write_completed_episodes(run_dir, db)
                print(json.dumps(report(run_dir, db), indent=2))
                return
            suite, tasks = verify_resume(run_dir)
            readiness(suite['service_url'], suite.get('expected_device'))
            db.execute("UPDATE episodes SET status='pending' WHERE status IN ('running','failed_infra','timed_out')")
            db.commit()
            run_pending(suite, tasks, run_dir, db)
        return
    suite, tasks, dataset = load_suite(args.suite.resolve())
    plan = {'suite': suite['name'], 'tasks': len(tasks), 'variants': suite['variants'],
            'policies': [p['id'] for p in suite['policies']],
            'planned_episodes': len(tasks) * len(suite['policies']) * suite['variants'],
            'dataset_sha256': file_sha(dataset)}
    if args.command == 'plan':
        print(json.dumps(plan, indent=2))
        return
    info = readiness(suite['service_url'], suite.get('expected_device'))
    model = model_snapshot(Path(suite['model_manifest_path']) if suite.get('model_manifest_path') else None)
    if args.command == 'preflight':
        print(json.dumps(dict(plan, service_health=info, model_snapshot=model, environment=environment()), indent=2))
        return
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    run_dir = (args.output or ROOT / 'runs' / f"{suite['name']}_{stamp}").resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    resolved = dict(suite, dataset_path=str(dataset), dataset_sha256=file_sha(dataset),
                    suite_sha256=sha(canonical(suite).encode()), source_sha256=sources(),
                    environment=environment(), service_health_before=info,
                    model_snapshot=model, created_at=now(),
                    execution_mode='closed_loop_synthetic', policy_semantics='raw_probability_v1')
    archive_sources(run_dir, resolved['source_sha256'])
    write_json(run_dir / 'suite.resolved.json', resolved)
    (run_dir / 'suite.resolved.sha256').write_text(file_sha(run_dir / 'suite.resolved.json') + '\n')
    with run_lock(run_dir), init_db(run_dir / 'harness.sqlite') as db:
        order_index = 0
        for variant in range(suite['variants']):
            for task in tasks:
                configs = list(suite['policies'])
                random.Random(f"{task['id']}:{variant}").shuffle(configs)
                for policy in configs:
                    key = f"{policy['id']}::{task['id']}::variant_{variant}"
                    job_id = sha(canonical({'suite': resolved, 'policy': policy}).encode())
                    db.execute('INSERT INTO episodes VALUES(?,?,?,?,?,?,?,?,?,?,?)',
                        (key, job_id, task['id'], variant, policy['id'], 'pending', 0, None, None, now(), order_index))
                    order_index += 1
        db.commit()
        run_pending(resolved, tasks, run_dir, db)
    print(f'Results: {run_dir}')


if __name__ == '__main__':
    main()
