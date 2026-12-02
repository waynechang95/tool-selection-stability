"""Run the 40-task backend-balanced BFCL Graph development comparison."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import fcntl
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

from . import graph_closed_loop as pilot
from . import run as harness
from .core import ROOT, digest, file_hash, load_rows

OUTPUT = ROOT / "results/bfcl_graph_expansion_40_v1"
SEED = 1122
SAMPLES = 2000


def sample_plan(tasks: dict, frozen_jobs: list[dict], excluded: set[str]) -> list[dict]:
    """Draw one task from each turn-count half of every backend combination."""
    strata = defaultdict(list)
    for job in frozen_jobs:
        tid = job["task_id"]
        if job["pool_size"] == 64 and tid not in excluded:
            strata[tuple(sorted(tasks[tid]["involved_classes"]))].append(job)
    selected = []
    for family, jobs in sorted(strata.items()):
        ordered = sorted(jobs, key=lambda j: (len(tasks[j["task_id"]]["question"]),
                                              digest([SEED, "length_tie", j["task_id"]])))
        split = len(ordered)//2
        for band, half in (("shorter", ordered[:split]), ("longer", ordered[split:])):
            job = min(half, key=lambda j: digest([SEED, "sample", j["task_id"]]))
            tid = job["task_id"]
            pool = job["pool_ids"]
            if len(pool)!=64 or len(set(pool))!=64 or digest(pool)!=job["pool_hash"]:
                raise ValueError(f"Invalid frozen pool for {tid}")
            selected.append(dict(task_id=tid, backends=list(family), length_band=band,
                                 turns=len(tasks[tid]["question"]), pool_ids=pool,
                                 pool_hash=job["pool_hash"], eligible_in_band=len(half)))
    selected.sort(key=lambda j: digest([SEED, "execution_order", j["task_id"]]))
    if len(strata)!=20 or len({j["task_id"] for j in selected})!=40:
        raise ValueError("Expected 40 tasks across 20 backend strata")
    return [dict(job, method=arm, job_id=f'{job["task_id"]}__{arm}__64')
            for i,job in enumerate(selected)
            for arm in (pilot.ARMS if i%2==0 else pilot.ARMS[::-1])]


def prepare(checkout: Path, output: Path):
    # Standalone output uses the same input contract and selector as the pilot.
    with TemporaryDirectory(prefix="bfcl-graph40-") as tmp:
        scratch = Path(tmp)
        config, pilot_plan, backend, adjacency, _ = pilot.prepare(checkout,scratch)
        original = pilot.read_json(scratch/"manifest.json")
    excluded = {job["task_id"] for job in pilot_plan}
    tasks = {t["id"]:t for t in load_rows(checkout/"bfcl_eval/data/BFCL_v4_multi_turn_base.json")}
    plan = sample_plan(tasks,pilot.read_json(pilot.BASELINE/"b1_jobs.json"),excluded)
    manifest = dict(original,
        scope="development; balanced by backend combination and within-combination turn count",
        plan_sha256=digest(plan), excluded_diagnostic_tasks=sorted(excluded),
        sampling=dict(seed=SEED, tasks=40, backend_combinations=20, per_combination=2,
                      sampling_basis="involved_classes and question turn count; no outcome stratification"),
        analysis=dict(primary="paired task success difference Graph minus B1",
                      resampling="backend-combination cluster bootstrap (descriptive)", draws=SAMPLES,
                      rng_seed=SEED),
        code_sha256={**original["code_sha256"],str(Path(__file__).relative_to(ROOT)):file_hash(Path(__file__))})
    for name,value in (("manifest.json",manifest),("plan.json",plan)):
        path = output/name
        if path.exists():
            if pilot.read_json(path)!=value:
                raise ValueError(f"Frozen input changed: {name}; use a new output directory")
        else:
            harness.save(path,value)
    return config,plan,backend,adjacency,tasks,digest(manifest)


def write_report(output: Path, plan: list[dict]) -> None:
    pilot.report(output,plan)
    summary = pilot.read_json(output/"summary.json")
    backends = {job["task_id"]:tuple(job["backends"]) for job in plan}
    counts = Counter(dict(both_success=0, graph_only=0, b1_only=0, both_failed=0))
    by_backend = defaultdict(list)
    unresolved = []
    for pair in summary["pairs"]:
        tid = pair["task_id"]
        left,right = (pair["outcomes"][arm] for arm in pilot.ARMS)
        if not all(r["status"]=="completed" and isinstance(r["success"],bool) for r in (left,right)):
            unresolved.append(tid)
            continue
        l,r = left["success"],right["success"]
        counts["both_success" if l and r else "graph_only" if r else "b1_only" if l else "both_failed"]+=1
        by_backend[backends[tid]].append(int(r)-int(l))
    paired = dict(counts=counts, resolved_pairs=sum(counts.values()), unresolved_tasks=unresolved,
                  difference_over_40=None, descriptive_cluster_bootstrap_ci95=None)
    if not unresolved:
        cluster_means = [sum(v)/len(v) for _,v in sorted(by_backend.items())]
        rng = random.Random(SEED)
        draws = sorted(sum(rng.choices(cluster_means,k=len(cluster_means)))/len(cluster_means)
                       for _ in range(SAMPLES))
        paired.update(difference_over_40=(counts["graph_only"]-counts["b1_only"])/40,
                      descriptive_cluster_bootstrap_ci95=[draws[50],draws[1949]],
                      bootstrap_note="Backend-cluster resampling describes this balanced development sample. "
                                     "A zero-width interval with no discordance is not evidence of equivalence.")
    summary["paired"] = paired
    harness.save(output/"summary.json",summary)
    print(f'Paired progress: {paired["resolved_pairs"]}/40 resolved. Summary: {output/"summary.json"}')


def execute(checkout: Path, output: Path, stage: str) -> None:
    output.mkdir(parents=True,exist_ok=True)
    with (output/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config,plan,backend,adjacency,tasks,manifest_hash = prepare(checkout,output)
        args = SimpleNamespace(output=output,bfcl=checkout,manifest_hash=manifest_hash)
        ep,requests = output/"episodes.jsonl",output/"requests.jsonl"
        rows = load_rows(ep) if ep.exists() else []
        keys = {job["job_id"] for job in plan}
        if any(r["job_id"] not in keys or r.get("manifest_hash")!=manifest_hash for r in rows):
            raise ValueError("Existing episode ledger disagrees with the frozen 40-task manifest")
        done = {r["job_id"] for r in harness.effective_rows(rows) if r["status"]=="completed"}
        try:
            if stage=="check":
                harness.preflight(args,config)
            if stage!="run" or done==keys:
                return
            harness.preflight(args,config)
            selector = pilot.PilotSelector(config,backend,output,adjacency)
            ledger = rows+(load_rows(requests) if requests.exists() else [])
            if any(r["job_id"] not in keys or r.get("manifest_hash")!=manifest_hash for r in ledger):
                raise ValueError("Existing request ledger disagrees with the frozen 40-task manifest")
            attempts = defaultdict(int)
            for row in ledger:
                attempts[row["job_id"]] = max(attempts[row["job_id"]],row.get("episode_attempt",1))
            for job in plan:
                key,tid,arm = (job[k] for k in ("job_id","task_id","method"))
                if key in done:
                    continue
                args.episode_attempt = attempts[key]+1
                print(f'Start {key} (attempt {args.episode_attempt})',flush=True)
                start = perf_counter()
                try:
                    value = harness.episode(args,config,backend,selector,tasks[tid],arm,job["pool_ids"],key)
                except Exception as exc:
                    value = dict(status="failed",task_id=tid,method=arm,check=None,
                                 wall_ms=(perf_counter()-start)*1000,error=f"{type(exc).__name__}: {exc}")
                value.update(job_id=key,pool_size=64,pool_hash=job["pool_hash"],
                             episode_attempt=args.episode_attempt,manifest_hash=manifest_hash)
                if value["status"]=="failed" and any(x in value["error"] for x in harness.MODEL_FAILURES):
                    value = harness.terminal_result(value,load_rows(requests) if requests.exists() else [])
                harness.append(ep,value)
                print(key,value["status"],value.get("error",""),flush=True)
            effective = harness.effective_rows(load_rows(ep))
            if {r["job_id"] for r in effective if r["status"]=="completed"}!=keys:
                raise ValueError("Unresolved outcomes remain; see summary.json")
        finally:
            write_report(output,plan)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","check","run","report"))
    parser.add_argument("--bfcl",type=Path,default=pilot.BFCL)
    parser.add_argument("--output",type=Path,default=OUTPUT)
    args = parser.parse_args()
    try:
        execute(args.bfcl.resolve(),args.output.resolve(),args.stage)
    except (ValueError, OSError) as exc:
        parser.exit(2,f"{exc}\n")
