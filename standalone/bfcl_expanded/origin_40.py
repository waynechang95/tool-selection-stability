"""Full-exposure Gemma control on the same 40 BFCL development tasks."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import fcntl
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from . import run as harness
from .core import ROOT, Backend, digest, file_hash, load_rows
from .graph_closed_loop import BFCL, read_json

SOURCE = ROOT/"results/bfcl_graph_expansion_40_v1"
OUTPUT = ROOT/"results/bfcl_origin_40_v1"
METHOD = "Bfull"


class FullExposure:
    """Return every tool from the frozen pool in canonical prompt order."""

    def select(self, method, query, pool):
        if method!=METHOD or len(pool)!=64 or len(set(pool))!=64:
            raise ValueError("Expected a 64-tool full-exposure control")
        ids=sorted(pool)
        return ids,dict(initial_ids=ids)


def read_rows(output: Path, name: str) -> list[dict]:
    path=output/name
    return load_rows(path) if path.exists() else []


def prepare(checkout: Path, output: Path):
    reference=read_json(SOURCE/"manifest.json")
    parent_plan=read_json(SOURCE/"plan.json")
    if digest(parent_plan)!=reference["plan_sha256"]:
        raise ValueError("The reference 40-task plan hash differs")
    config=reference["config"]
    if config["executor"]["model_id"]!="unsloth/gemma-4-31B-it-GGUF:Q4_K_M":
        raise ValueError("Expected the same local Gemma 4 31B model as run_1122")
    for source,expected in reference["sources_sha256"].items():
        relative=source.split("/bfcl_eval/",1)[1]
        if file_hash(checkout/"bfcl_eval"/relative)!=expected:
            raise ValueError(f"Reference BFCL source changed: {relative}")
    backend=Backend(checkout)
    plan=[]
    for j in parent_plan:
        if j["method"]!="B1":
            continue
        tid,pool=j["task_id"],j["pool_ids"]
        if len(pool)!=64 or len(set(pool))!=64 or digest(pool)!=j["pool_hash"] or not set(pool)<=set(backend.registry):
            raise ValueError(f"Invalid full tool pool: {tid}")
        plan.append(dict(j,method=METHOD,job_id=f"{tid}__{METHOD}__64"))
    if len(plan)!=40 or len({j["task_id"] for j in plan})!=40:
        raise ValueError("Expected 40 distinct cases")
    reference_summary=read_json(SOURCE/"summary.json")
    if reference_summary["paired"]["resolved_pairs"]!=40 or {
            r["task_id"] for r in reference_summary["pairs"]}!={j["task_id"] for j in plan}:
        raise ValueError("Reference 40-task comparison must be complete")
    manifest=dict(
        scope="development; all 64 tools always visible; no runtime retrieval, graph or LAYA",
        config=config, plan_sha256=digest(plan),
        reference_manifest_sha256=file_hash(SOURCE/"manifest.json"),
        reference_summary_sha256=file_hash(SOURCE/"summary.json"),
        sources_sha256=reference["sources_sha256"],
        code_sha256={str(p.relative_to(ROOT)):file_hash(p) for p in
                     (Path(__file__),Path(__file__).with_name("run.py"),Path(__file__).with_name("core.py"))},
    )
    for name,value in (("manifest.json",manifest),("plan.json",plan)):
        path=output/name
        if path.exists() and read_json(path)!=value:
            raise ValueError(f"Frozen control changed: {name}")
        if not path.exists():
            harness.save(path,value)
    return config,plan,backend,reference_summary,digest(manifest)


def report(output: Path, plan: list[dict], reference: dict) -> None:
    rows=harness.effective_rows(read_rows(output,"episodes.jsonl"))
    effective={r["job_id"]:r for r in rows}
    outcome={j["task_id"]:effective.get(j["job_id"],{}) for j in plan}
    complete=[r for r in rows if r["status"]=="completed"]
    paired={}
    cases=[]
    for original in reference["pairs"]:
        tid=original["task_id"]
        row=outcome[tid]
        cases.append(dict(task_id=tid, historical=original["outcomes"],
                          full=dict(status=row.get("status","pending"),
                                    task_success=(row.get("check") or {}).get("task_success"),
                                    error=row.get("error"))))
    for arm in ("B1","B1_graph_rank_gate"):
        counts=Counter()
        for case in cases:
            full,old=case["full"],case["historical"][arm]
            if full["status"]!="completed":
                counts["unresolved"]+=1
            else:
                a,b=full["task_success"],old["success"]
                counts["both_success" if a and b else "full_only" if a else
                       "control_only" if b else "both_failed"]+=1
        paired[arm]={k:counts[k] for k in ("both_success","full_only","control_only","both_failed","unresolved")}
    requests=read_rows(output,"requests.jsonl")
    usages=[r["response"].get("usage") or {} for r in requests if "response" in r]
    summary=dict(
        planned=40,attempted=len(rows),completed=len(complete),
        task_success=sum(r["check"]["task_success"] for r in complete),
        strict_success=sum(r["check"]["strict_success"] for r in complete),
        errors=dict(Counter(r.get("error") for r in rows if r["status"]!="completed")),
        dispatched_tool_calls=sum(len(r["calls"]) for r in read_rows(output,"steps.jsonl")),
        request_attempts=len(requests),prompt_tokens=sum(u.get("prompt_tokens") or 0 for u in usages),
        output_tokens=sum(u.get("completion_tokens") or 0 for u in usages),
        responses_missing_usage=sum(u.get("prompt_tokens") is None or u.get("completion_tokens") is None for u in usages),
        chat_minutes=sum(r.get("generation_ms",0) for r in requests)/60000,
        paired_vs_historical=paired,cases=cases)
    harness.save(output/"summary.json",summary)
    lines=["# 40 題 Gemma 4 31B 全工具對照","",
           "沿用 run_1122.sh 的同一批題目、逐題 64 工具池及本機 Gemma。每步直接提供 64 個工具；"
           "排序只按 ID。執行期間不做 BM25、Graph 或 LAYA。工具池沿用原本建池結果。","",
           f'已嘗試 {summary["attempted"]}／40，已結案 {summary["completed"]}／40，'
           f'任務成功 {summary["task_success"]}、嚴格成功 {summary["strict_success"]}。',"",
           "| 歷史對照 | 兩組皆成功 | 僅全工具成功 | 僅歷史組成功 | 兩組皆失敗 | 未結案 |",
           "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for arm,c in paired.items():
        lines.append(f'| {arm} | {c["both_success"]} | {c["full_only"]} | {c["control_only"]} | '
                     f'{c["both_failed"]} | {c["unresolved"]} |')
    lines.extend(["",f'推論成本（含補跑）：{summary["request_attempts"]} 次請求，'
                  f'{summary["prompt_tokens"]:,}／{summary["output_tokens"]:,} 輸入／輸出 token，'
                  f'Chat {summary["chat_minutes"]:.2f} 分鐘。', "",
                  "與歷史兩組是同題配對，各批執行時段不同；耗時比較需揭露服務負載。",""])
    temp=output/"report.md.tmp"
    temp.write_text("\n".join(lines))
    temp.replace(output/"report.md")
    print(f'Completed {summary["completed"]}/40. Report: {output/"report.md"}',flush=True)


def execute(stage: str, checkout: Path, output: Path) -> None:
    output.mkdir(parents=True,exist_ok=True)
    with (output/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config,plan,backend,reference,manifest_hash=prepare(checkout,output)
        args=SimpleNamespace(output=output,bfcl=checkout,manifest_hash=manifest_hash)
        try:
            if stage in ("prepare","report"):
                return
            existing=read_rows(output,"episodes.jsonl")
            ledger=existing+read_rows(output,"requests.jsonl")
            keys={j["job_id"] for j in plan}
            if any(r["job_id"] not in keys or r.get("manifest_hash")!=manifest_hash for r in ledger):
                raise ValueError("Ledger differs from the frozen control manifest")
            done={r["job_id"] for r in harness.effective_rows(existing) if r["status"]=="completed"}
            if stage=="run" and len(done)==len(plan):
                return
            harness.preflight(args,config)
            if stage=="check":
                return
            tasks={t["id"]:t for t in load_rows(checkout/"bfcl_eval/data/BFCL_v4_multi_turn_base.json")}
            selector=FullExposure()
            attempts=defaultdict(int)
            for r in ledger:
                attempts[r["job_id"]]=max(attempts[r["job_id"]],r.get("episode_attempt",1))
            for j in plan:
                key,tid=j["job_id"],j["task_id"]
                if key in done:
                    continue
                args.episode_attempt=attempts[key]+1
                print(f"Start {key} (attempt {args.episode_attempt})",flush=True)
                start=perf_counter()
                try:
                    row=harness.episode(args,config,backend,selector,tasks[tid],METHOD,j["pool_ids"],key)
                except Exception as exc:
                    row=dict(task_id=tid,method=METHOD,status="failed",check=None,
                             error=f"{type(exc).__name__}: {exc}",wall_ms=(perf_counter()-start)*1000)
                row.update(job_id=key,pool_hash=j["pool_hash"],pool_size=64,
                           episode_attempt=args.episode_attempt,manifest_hash=manifest_hash)
                if row["status"]=="failed" and any(x in row["error"] for x in harness.MODEL_FAILURES):
                    row=harness.terminal_result(row,read_rows(output,"requests.jsonl"))
                harness.append(output/"episodes.jsonl",row)
                print(key,row["status"],row.get("error",""),flush=True)
                if row["status"]=="completed":
                    done.add(key)
            if done!=keys:
                raise ValueError("Unresolved outcomes remain; see summary.json")
        finally:
            report(output,plan,reference)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","check","run","report"))
    parser.add_argument("--bfcl",type=Path,default=BFCL)
    parser.add_argument("--output",type=Path,default=OUTPUT)
    args=parser.parse_args()
    try:
        execute(args.stage,args.bfcl.resolve(),args.output.resolve())
    except (ValueError,OSError) as exc:
        parser.exit(2,f"{exc}\n")
