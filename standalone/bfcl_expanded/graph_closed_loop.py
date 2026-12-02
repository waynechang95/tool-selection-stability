"""Run a frozen, diagnostic BFCL B1 vs. one-slot Graph closed-loop pilot."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import fcntl
from pathlib import Path
from types import SimpleNamespace

from . import run as harness
from .core import Backend, BM25, ROOT, digest, file_hash, load_rows, ranking
from .graph_fixed_state import BASELINE, BFCL, GRAPH, K, read_json
from .graph_rank_gate import GATED, MAX_BM25_RANK, one_slot

RANK_STUDY = ROOT/"results/bfcl_graph_rank_gate_v1"
DEFAULT_OUTPUT = ROOT/"results/bfcl_graph_closed_loop_v1"
ARMS = ("B1", "B1_graph_rank_gate")


class PilotSelector(harness.Selector):
    """Keep B1 as implemented; constrain Graph to the frozen one-slot rule."""

    def __init__(self, config, backend, output, adjacency):
        super().__init__(config, backend, output)
        self.adjacency = adjacency

    def select(self, method, query, pool):
        if method == "B1":
            return super().select(method, query, pool)
        if method != ARMS[1]:
            raise ValueError(f"Unsupported arm: {method}")
        scores = BM25({a:self.backend.registry[a]["document"] for a in pool}).scores(query)
        ordered = ranking(scores,len(pool))
        selected, swap = one_slot(ordered,self.adjacency,MAX_BM25_RANK)
        if len(set(selected))!=K or not set(selected)<=set(pool):
            raise ValueError("Invalid graph candidate list")
        return sorted(selected), dict(initial_ids=ordered[:30], final_ranked_ids=selected,
                                      graph_swap=swap, baseline_ids=ordered[:K])


def make_plan() -> list[dict]:
    jobs = {r["task_id"]:r for r in read_json(BASELINE/"b1_jobs.json") if r["pool_size"]==64}
    evidence = defaultdict(Counter)
    for row in load_rows(RANK_STUDY/"states.jsonl"):
        if row["pool_size"]!=64:
            continue
        if row["pool_hash"]!=jobs[row["task_id"]]["pool_hash"]:
            raise ValueError("Diagnostic state pool differs from frozen B1")
        arm = row[GATED]
        evidence[row["task_id"]].update({
            "rescues":len(arm["rescued_targets"]), "displacements":len(arm["displaced_targets"]),
            "swaps":bool(arm["swap"]),
        })
    if set(jobs)!=set(evidence):
        raise ValueError("Fixed-state study does not cover all eligible size-64 tasks")
    tags = defaultdict(list)
    for task in jobs:
        counts = evidence[task]
        tag = ("coverage_changed" if counts["rescues"] or counts["displacements"]
               else "swap_only" if counts["swaps"] else "no_swap")
        tags[tag].append(task)
    sample = []
    for tag, n in (("coverage_changed",7),("swap_only",3),("no_swap",2)):
        members = sorted(tags[tag],key=lambda t:(digest(["graph_closed_loop_v1",42,t]),t))
        if len(members)<n or (tag=="coverage_changed" and len(members)!=n):
            raise ValueError(f"Frozen selection stratum size changed: {tag}")
        for task in members[:n]:
            job = jobs[task]
            sample.append(dict(task_id=task, pool_ids=job["pool_ids"], pool_hash=job["pool_hash"],
                               stratum=tag, fixed_state_counts=dict(evidence[task])))
    plan = []
    for index,row in enumerate(sample):
        for arm in (ARMS if index%2==0 else ARMS[::-1]):
            plan.append(dict(row, method=arm, job_id=f'{row["task_id"]}__{arm}__64'))
    return plan


def prepare(checkout: Path, output: Path):
    baseline = read_json(BASELINE/"baseline_manifest.json")
    for name, expected in baseline["outputs_sha256"].items():
        if file_hash(BASELINE/name)!=expected:
            raise ValueError(f"Frozen baseline changed: {name}")
    original = ROOT/baseline["source_dir"]/"manifest.json"
    if file_hash(original)!=baseline["source_artifacts_sha256"]["manifest.json"]:
        raise ValueError("Historical manifest changed")
    source_manifest = read_json(original)
    for source, expected in source_manifest["sources"].items():
        relative = Path(source.split("/bfcl_eval/",1)[1])
        if file_hash(checkout/"bfcl_eval"/relative)!=expected:
            raise ValueError(f"BFCL source changed: {relative}")
    graph = GRAPH/"schema_graph.json"
    graph_hash = file_hash(graph)
    for reference in (RANK_STUDY/"manifest.json",GRAPH/"graph_manifest.json"):
        m = read_json(reference)
        if graph_hash!=m.get("graph_sha256",m.get("outputs_sha256",{}).get(graph.name)):
            raise ValueError("Frozen Graph hash mismatch")
    config = read_json(BASELINE/"effective_config.json")
    plan = make_plan()
    backend = Backend(checkout)
    adjacency = read_json(graph)["adjacency"]
    if set(adjacency)!=set(backend.registry):
        raise ValueError("Graph aliases differ from backend")
    for row in plan:
        pool = row["pool_ids"]
        if len(pool)!=64 or len(set(pool))!=64 or digest(pool)!=row["pool_hash"] or not set(pool)<=set(adjacency):
            raise ValueError(f'Invalid pool: {row["job_id"]}')
    manifest = dict(scope="development, deliberately enriched behavior diagnostic",
                    config=config, pool_size=64, graph_sha256=graph_hash, plan_sha256=digest(plan),
                    baseline_manifest_sha256=file_hash(BASELINE/"baseline_manifest.json"),
                    fixed_state_sha256=file_hash(RANK_STUDY/"states.jsonl"),
                    sources_sha256=source_manifest["sources"],
                    code_sha256={str(p.relative_to(ROOT)):file_hash(p) for p in
                                 (Path(__file__),Path(__file__).with_name("run.py"),
                                  Path(__file__).with_name("core.py"),
                                  Path(__file__).with_name("graph_rank_gate.py"),
                                  ROOT/"scripts/run_strong_baseline.py")})
    for name, value in (("manifest.json",manifest),("plan.json",plan)):
        path = output/name
        if path.exists() and read_json(path)!=value:
            raise ValueError(f"Frozen pilot changed: {name}")
        if not path.exists():
            harness.save(path,value)
    return config, plan, backend, adjacency, digest(manifest)


def report(output: Path, plan: list[dict]) -> None:
    path = output/"episodes.jsonl"
    rows = harness.effective_rows(load_rows(path)) if path.exists() else []
    lookup = {r["job_id"]:r for r in rows}
    requests_path = output/"requests.jsonl"
    requests = load_rows(requests_path) if requests_path.exists() else []
    groups = {}
    for arm in ARMS:
        values = [lookup[r["job_id"]] for r in plan if r["method"]==arm and r["job_id"] in lookup]
        reqs = [r for r in requests if r["job_id"].split("__")[-2]==arm]
        responses = [r["response"].get("usage",{}) for r in reqs if "response" in r]
        groups[arm] = dict(planned=len(plan)//2,attempted=len(values),
                           completed=sum(r["status"]=="completed" for r in values),
                           task_success=sum((r.get("check") or {}).get("task_success") is True for r in values),
                           strict_success=sum((r.get("check") or {}).get("strict_success") is True for r in values),
                           tool_calls_completed_with_counts=sum(r.get("tool_calls",0) for r in values),
                           request_attempts=len(reqs),
                           known_prompt_tokens=sum(u.get("prompt_tokens") or 0 for u in responses),
                           known_completion_tokens=sum(u.get("completion_tokens") or 0 for u in responses),
                           responses_missing_usage=sum(not all(u.get(k) is not None for k in
                               ("prompt_tokens","completion_tokens")) for u in responses),
                           chat_wall_ms=sum(r.get("generation_ms",0) for r in reqs),
                           prompt_ms=sum((r["response"].get("timings") or {}).get("prompt_ms",0)
                                         for r in reqs if "response" in r),
                           cached_prompt_tokens=sum((r["response"].get("timings") or {}).get("cache_n",0)
                                                    for r in reqs if "response" in r),
                           episode_wall_ms=sum(r.get("wall_ms",0) for r in values),
                           failures=dict(Counter(r.get("error") for r in values if r["status"]!="completed")))
    pairs = []
    for tid in dict.fromkeys(r["task_id"] for r in plan):
        result = {arm:lookup.get(f"{tid}__{arm}__64",{}) for arm in ARMS}
        pairs.append(dict(task_id=tid, outcomes={a:dict(status=r.get("status","missing"),
                         success=(r.get("check") or {}).get("task_success"),error=r.get("error"))
                         for a,r in result.items()}))
    harness.save(output/"summary.json",dict(groups=groups,pairs=pairs))


def execute(checkout: Path, output: Path, stage: str) -> None:
    output.mkdir(parents=True,exist_ok=True)
    with (output/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config, plan, backend, adjacency, manifest_hash = prepare(checkout,output)
        args = SimpleNamespace(bfcl=checkout,output=output,manifest_hash=manifest_hash)
        try:
            if stage!="run":
                return
            harness.preflight(args,config)
            tasks = {t["id"]:t for t in load_rows(checkout/"bfcl_eval/data/BFCL_v4_multi_turn_base.json")}
            selector = PilotSelector(config,backend,output,adjacency)
            ep = output/"episodes.jsonl"
            rows = load_rows(ep) if ep.exists() else []
            done = {r["job_id"] for r in harness.effective_rows(rows) if r["status"]=="completed"}
            for job in plan:
                key, arm = job["job_id"],job["method"]
                if key in done:
                    continue
                # Read the request ledger too, so an interrupted episode gets a new ID.
                requests = output/"requests.jsonl"
                ledger = rows+(load_rows(requests) if requests.exists() else [])
                args.episode_attempt = max((r.get("episode_attempt",1) for r in ledger if r["job_id"]==key),default=0)+1
                start = harness.time.perf_counter()
                try:
                    value = harness.episode(args,config,backend,selector,tasks[job["task_id"]],arm,job["pool_ids"],key)
                except Exception as exc:
                    value = dict(status="failed",task_id=job["task_id"],method=arm,
                                 wall_ms=(harness.time.perf_counter()-start)*1000,
                                 error=f"{type(exc).__name__}: {exc}",check=None)
                value.update(job_id=key,pool_size=64,pool_hash=job["pool_hash"],
                             manifest_hash=manifest_hash,episode_attempt=args.episode_attempt)
                if value["status"]=="failed" and any(x in value["error"] for x in harness.MODEL_FAILURES):
                    value = harness.terminal_result(value,load_rows(requests) if requests.exists() else [])
                harness.append(ep,value)
                print(key,value["status"],value.get("error",""),flush=True)
            if any(r["status"]!="completed" for r in harness.effective_rows(load_rows(ep))):
                raise ValueError("Pilot has unresolved outcomes; see summary.json")
        finally:
            report(output,plan)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","run","report"))
    parser.add_argument("--bfcl",type=Path,default=BFCL)
    parser.add_argument("--output",type=Path,default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    execute(args.bfcl.resolve(),args.output.resolve(),args.stage)
