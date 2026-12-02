"""Evaluate LAYA choice2 reranking on the previous 12 BFCL diagnostic tasks."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

from . import graph_closed_loop as pilot
from . import run as harness
from .core import ROOT, BM25, digest, file_hash, load_rows, ranking

OUTPUT = ROOT/"results/bfcl_b4r_choice2_12_v1"
HISTORY = pilot.DEFAULT_OUTPUT
MODEL_META = ROOT/"standalone/laya/models/c517d8f70fb63a87.json"
REVISION = "7b928d828b7b0e022f929d9bd2e44165aa270148"
METHOD = "B4R_choice2"
QUESTION = dict(type="choice",instructions="Is this tool relevant to fulfilling the current request?",
                criteria={"yes":"The tool is relevant.","no":"The tool is not relevant."})


class Rerank:
    """Preserve the BM25 candidate pool while scoring one tool at a time."""

    def __init__(self, model_path: Path, seed: int, registry: dict, output: Path):
        import torch
        from laya.common import build_head, build_sequence
        from standalone.laya.client import LayaClient

        torch.set_num_threads(4)
        self.client = LayaClient(str(model_path),"cpu",seed)
        self.tok = self.client.agent.tok
        self.max_length = self.client.agent.cfg.get("max_len",512)
        self.head_length = self.client.agent.cfg.get("head_max_len",192)
        self.question = dict(t=QUESTION["type"],ins=QUESTION["instructions"],crit=QUESTION["criteria"])
        _,_,stats = build_head(self.tok,self.question,self.head_length)
        if stats["tokens_per_option"] is not None or stats["options_distinct"]!=2:
            raise ValueError("LAYA binary answer options did not fit")
        self.build_sequence = build_sequence
        self.registry,self.output = registry,output
        self.job_id,self.attempt,self.decision = "",1,0

    def lengths(self,state: str) -> dict:
        _,_,stats = self.build_sequence(self.tok,state,self.question,self.max_length,self.head_length,
                                        return_truncation_stats=True)
        return stats

    def select(self,method,query,pool):
        if method!=METHOD:
            raise ValueError(f"Unexpected arm: {method}")
        docs = {a:self.registry[a]["document"] for a in pool}
        initial = ranking(BM25(docs).scores(query),30)
        scores,audit = {},[]
        for tool in initial:
            # Place query first with a fixed token cap, leaving the remaining
            # state budget for the tool's name, description and schema text.
            query_ids = self.tok(query,add_special_tokens=False,verbose=False)["input_ids"]
            visible = self.tok.decode(query_ids[:192],skip_special_tokens=True).strip()
            prefix = f"Current request and history: {visible}\nCandidate tool: {tool}\nTool document: "
            if self.lengths(prefix)["truncated"]:
                raise ValueError("LAYA cannot see the query prefix and candidate tool ID")
            # BFCL document starts with the canonical alias already.
            state = prefix+docs[tool]
            lengths = self.lengths(state)
            start = perf_counter()
            raw = self.client.predict(state,{"relevance":QUESTION})
            elapsed = (perf_counter()-start)*1000
            score = raw["answers"]["relevance"]["probabilities"]["yes"]
            scores[tool] = score
            audit.append(dict(tool_id=tool,score=score,query_tokens=len(query_ids),
                query_token_prefix=min(192,len(query_ids)),state_token_stats=lengths,
                input_tokens=raw.get("usage",{}).get("input_tokens"),inference_ms=elapsed))
        final = ranking(scores,10)
        recorded = dict(initial_ids=initial,reranked_ids=ranking(scores,len(initial)),pairs=audit)
        harness.append(self.output/"laya_decisions.jsonl",dict(job_id=self.job_id,
                       episode_attempt=self.attempt,decision_index=self.decision,**recorded))
        self.decision += 1
        return sorted(final),recorded


def prepare(checkout,output):
    with TemporaryDirectory(prefix="bfcl-b4r12-") as temp:
        scratch=Path(temp)
        config,old_plan,backend,_,_=pilot.prepare(checkout,scratch)
        base=pilot.read_json(scratch/"manifest.json")
    model=pilot.read_json(MODEL_META)
    path=Path(model["path"])
    if model["resolved_revision"]!=REVISION or not path.is_dir():
        raise ValueError("Pinned LAYA checkpoint is missing or differs")
    plan=[dict(j,method=METHOD,job_id=f'{j["task_id"]}__{METHOD}__64')
          for j in old_plan if j["method"]=="B1"]
    assert len({j["task_id"] for j in plan})==len(plan)==12
    previous=HISTORY/"summary.json"
    manifest=dict(base,scope="B4R-choice2 development; same 12 diagnostic cases; historical B1/Graph controls",
                  plan_sha256=digest(plan),control_summary_sha256=file_hash(previous),
                  laya=dict(revision=REVISION,device="cpu",query_prefix_tokens=192,
                            question=QUESTION, files_sha256={str(f.relative_to(path)):file_hash(f)
                                for f in sorted(path.rglob("*")) if f.is_file()}),
                  code_sha256={**base["code_sha256"],str(Path(__file__).relative_to(ROOT)):file_hash(Path(__file__)),
                               "standalone/laya/client.py":file_hash(ROOT/"standalone/laya/client.py")})
    for name,value in (("manifest.json",manifest),("plan.json",plan)):
        dest=output/name
        if dest.exists() and pilot.read_json(dest)!=value:
            raise ValueError(f"Frozen input changed: {name}")
        if not dest.exists():
            harness.save(dest,value)
    return config,plan,backend,path,digest(manifest)


def read(output,name):
    path=output/name
    return load_rows(path) if path.exists() else []


def report(output,plan):
    results={r["job_id"]:r for r in harness.effective_rows(read(output,"episodes.jsonl"))}
    old={r["task_id"]:r["outcomes"] for r in pilot.read_json(HISTORY/"summary.json")["pairs"]}
    by_case=[]
    for j in plan:
        row=results.get(j["job_id"],{})
        by_case.append(dict(task_id=j["task_id"],historical=old[j["task_id"]],
            laya=dict(status=row.get("status","pending"),success=(row.get("check") or {}).get("task_success"),
                      strict_success=(row.get("check") or {}).get("strict_success"),error=row.get("error"))))
    paired={}
    for arm in pilot.ARMS:
        counts=Counter()
        for pair in by_case:
            a,b=pair["historical"][arm],pair["laya"]
            if a["status"]!="completed" or b["status"]!="completed":
                counts["unresolved"]+=1
            else:
                counts["both_success" if a["success"] and b["success"] else "laya_only" if b["success"]
                       else "control_only" if a["success"] else "both_failed"]+=1
        paired[arm]={k:counts[k] for k in ("both_success","laya_only","control_only","both_failed","unresolved")}
    queries=read(output,"requests.jsonl")
    pairs=[p for r in read(output,"laya_decisions.jsonl") for p in r["pairs"]]
    harness.save(output/"summary.json",dict(planned=12,
        completed=sum(r["laya"]["status"]=="completed" for r in by_case),
        task_success=sum(r["laya"]["success"] is True for r in by_case),
        strict_success=sum(r["laya"]["strict_success"] is True for r in by_case),
        gemma_requests=len(queries),gemma_chat_ms=sum(r.get("generation_ms",0) for r in queries),
        laya_pair_inferences=len(pairs),laya_inference_ms=sum(p["inference_ms"] for p in pairs),
        laya_truncated_tool_states=sum(p["state_token_stats"]["truncated"] for p in pairs),
        laya_capped_query_states=sum(p["query_tokens"]>192 for p in pairs),
        paired_vs_historical=paired,cases=by_case))


def execute(stage,checkout,output):
    output.mkdir(parents=True,exist_ok=True)
    with (output/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config,plan,backend,path,manifest_hash=prepare(checkout,output)
        args=SimpleNamespace(output=output,bfcl=checkout,manifest_hash=manifest_hash)
        try:
            if stage in ("prepare","report"):
                return
            if stage=="laya-check":
                task=next(t for t in load_rows(checkout/"bfcl_eval/data/BFCL_v4_multi_turn_base.json")
                          if t["id"]==plan[0]["task_id"])
                selector=Rerank(path,config["seed"],backend.registry,output)
                # Smoke telemetry is kept separate from the actual model-rate counts.
                with TemporaryDirectory() as temp:
                    selector.output=Path(temp)
                    selector.job_id="laya-check"
                    query="\n".join(m["content"] for m in reversed(task["question"][0]))
                    ids,audit=selector.select(METHOD,query,plan[0]["pool_ids"])
                harness.save(output/"laya_check.json",dict(task_id=task["id"],selected=ids,**audit))
                print(f"LAYA check: {len(audit['pairs'])} scores, {len(ids)} selected")
                return
            ep=read(output,"episodes.jsonl")
            done={r["job_id"] for r in harness.effective_rows(ep) if r["status"]=="completed"}
            if len(done)==len(plan):
                return
            harness.preflight(args,config)
            selector=Rerank(path,config["seed"],backend.registry,output)
            tasks={r["id"]:r for r in load_rows(checkout/"bfcl_eval/data/BFCL_v4_multi_turn_base.json")}
            attempts=defaultdict(int)
            for row in ep+read(output,"requests.jsonl")+read(output,"laya_decisions.jsonl"):
                attempts[row["job_id"]]=max(attempts[row["job_id"]],row["episode_attempt"])
            for j in plan:
                key,tid=j["job_id"],j["task_id"]
                if key in done:
                    continue
                selector.job_id=key
                args.episode_attempt=selector.attempt=attempts[key]+1
                selector.decision=0
                print(f"Start {key} attempt {args.episode_attempt}",flush=True)
                start=perf_counter()
                try:
                    row=harness.episode(args,config,backend,selector,tasks[tid],METHOD,j["pool_ids"],key)
                except Exception as exc:
                    row=dict(task_id=tid,method=METHOD,status="failed",check=None,
                             wall_ms=(perf_counter()-start)*1000,error=f"{type(exc).__name__}: {exc}")
                row.update(job_id=key,pool_size=64,pool_hash=j["pool_hash"],
                           episode_attempt=args.episode_attempt,manifest_hash=manifest_hash)
                if row["status"]=="failed" and any(x in row["error"] for x in harness.MODEL_FAILURES):
                    row=harness.terminal_result(row,read(output,"requests.jsonl"))
                harness.append(output/"episodes.jsonl",row)
                print(key,row["status"],row.get("error",""),flush=True)
            if any(r["status"]!="completed" for r in harness.effective_rows(read(output,"episodes.jsonl"))):
                raise ValueError("B4R has unresolved outcomes; see summary.json")
        finally:
            report(output,plan)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","laya-check","run","report"))
    parser.add_argument("--bfcl",type=Path,default=pilot.BFCL)
    parser.add_argument("--output",type=Path,default=OUTPUT)
    args=parser.parse_args()
    try:
        execute(args.stage,args.bfcl.resolve(),args.output.resolve())
    except (ValueError,OSError) as exc:
        parser.exit(2,f"{exc}\n")
