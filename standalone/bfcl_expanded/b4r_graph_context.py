"""Test Graph evidence in a second LAYA pass on fixed BFCL reference states."""
from __future__ import annotations

import argparse
from collections import defaultdict
import fcntl
import importlib.metadata
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

from . import b4r_choice2_12 as b4r
from . import graph_closed_loop as pilot
from . import run as harness
from .core import ROOT, digest, file_hash, load_rows, render_call
from .graph_fixed_state import GRAPH, OUTPUT as FIXED, evaluate, retrieval_query

OUTPUT = ROOT/"results/bfcl_b4r_graph_context_v1"
METHODS = ("B4R","SecondPass","SecondPassGraph")
NEUTRAL = "Graph evidence: not provided."
QUERY_CAP = 192


def nominate(bm25: list[str], ranked: list[str], adjacency: dict) -> tuple[str | None, dict]:
    """Make the shortlist once; the second-pass arms share it."""
    if len(ranked)!=30 or set(ranked)!=set(bm25[:30]):
        raise ValueError("LAYA ranking does not match the BM25 top30")
    evidence=defaultdict(list)
    for tool in bm25[:5]:
        for edge in adjacency.get(tool,[]):
            evidence[edge["to_tool"]].append(edge)
    rank={t:i for i,t in enumerate(ranked)}
    eligible=[t for t in ranked[10:15] if evidence.get(t)]
    if not eligible:
        return None, {}
    candidate=min(eligible,key=lambda t:(-sum(e["weight"] for e in evidence[t]),rank[t],bm25.index(t),t))
    return candidate,{t:evidence.get(t,[]) for t in (ranked[9],candidate)}


def graph_text(edges: list[dict]) -> str:
    if not edges:
        return NEUTRAL
    edge=min(edges,key=lambda e:(-e["weight"],e["from_tool"],e["output_path"],e["input_path"]))
    return ("Graph evidence (schema compatibility only): "
            f'{edge["from_tool"]}.{edge["output_path"].split("/")[-1]} can supply '
            f'{edge["to_tool"]}.{edge["input_path"].split("/")[-1]}. '
            "Whether to use the tool depends on the request.")


def score_second(selector: b4r.Rerank, query: str, tool: str, edges: list[dict]) -> dict:
    """Match query/doc visibility across the two prompts and audit both lengths."""
    def tokens(text):
        return selector.tok(text,add_special_tokens=False,verbose=False)["input_ids"]

    def decode(ids):
        return selector.tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)

    query_ids=tokens(query)
    visible=decode(query_ids[:QUERY_CAP]).strip()
    document=selector.registry[tool]["document"]
    doc_tokens=tokens(document)
    texts={"SecondPass":NEUTRAL,"SecondPassGraph":graph_text(edges)}
    prefixes={arm:f"Current request and history: {visible}\nCandidate tool: {tool}\n{context}\nTool document: "
              for arm,context in texts.items()}
    if any(selector.lengths(prefix)["truncated"] for prefix in prefixes.values()):
        raise ValueError("Second-pass query, candidate ID or Graph evidence did not fit")
    retain=len(doc_tokens)
    states={arm:prefix+document for arm,prefix in prefixes.items()}
    audit={arm:selector.lengths(state) for arm,state in states.items()}
    while any(v["truncated"] for v in audit.values()):
        retain-=max(1,max(v["state_tokens_dropped"] for v in audit.values()))
        if retain<=0:
            raise ValueError("Second pass left no room for candidate document")
        document=decode(doc_tokens[:retain])
        states={arm:prefix+document for arm,prefix in prefixes.items()}
        audit={arm:selector.lengths(state) for arm,state in states.items()}
    result={}
    for arm,state in states.items():
        start=perf_counter()
        response=selector.client.predict(state,{"relevance":b4r.QUESTION})
        result[arm]=dict(score=response["answers"]["relevance"]["probabilities"]["yes"],
                         inference_ms=(perf_counter()-start)*1000,
                         input_tokens=(response.get("usage") or {}).get("input_tokens"),
                         state_lengths=audit[arm],context=texts[arm],
                         query_tokens_original=len(query_ids),query_prefix_tokens=min(QUERY_CAP,len(query_ids)),
                         shared_document_tokens_original=len(doc_tokens),shared_document_prefix_tokens=retain,
                         document_hash=digest(document),graph_evidence_visible=arm=="SecondPassGraph" and bool(edges))
    return result


def compare(selector,query,pool,bm25,graph):
    _,first=selector.select(b4r.METHOD,query,pool)
    ranked=first["reranked_ids"]
    if first["initial_ids"]!=bm25[:30]:
        raise ValueError("First-pass BM25 ranking differs from the fixed-state artifact")
    alt,evidence=nominate(bm25,ranked,graph)
    first10=ranked[:10]
    results={arm:first10[:] for arm in METHODS}
    scores={}
    if alt is not None:
        incumbent=first10[-1]
        scores={t:score_second(selector,query,t,evidence[t]) for t in (incumbent,alt)}
        for arm in METHODS[1:]:
            if scores[alt][arm]["score"]>scores[incumbent][arm]["score"]:
                results[arm][-1]=alt
    for ids in results.values():
        if len(ids)!=10 or len(set(ids))!=10 or ids[:9]!=first10[:9] or not set(ids)<=set(pool):
            raise ValueError("Second-pass candidate contract failed")
    return dict(shortlist=alt,evidence=evidence,first_pass=first,second_pass=scores,rankings=results)


def state_cases(checkout,config,backend,plan):
    data=checkout/"bfcl_eval/data"
    task_path=data/"BFCL_v4_multi_turn_base.json"
    tasks={r["id"]:r for r in load_rows(task_path)}
    refs={r["id"]:r["ground_truth"] for r in load_rows(data/"possible_answer"/task_path.name)}
    src={(r["task_id"],r["turn"]):r for r in load_rows(FIXED/"states.jsonl") if r["pool_size"]==64}
    for job in plan:
        tid,pool=job["task_id"],job["pool_ids"]
        task=tasks[tid]
        turns=harness.reference_trajectory(task,refs[tid],backend)
        if len(turns)!=len(task["question"]):
            raise ValueError(f"Reference turn count mismatch: {tid}")
        classes=sorted({backend.registry[a]["backend"] for a in pool}|set(task["involved_classes"]))
        instances=backend.instances(task,classes,config["seed"])
        history=[]
        for turn,(messages,reference) in enumerate(zip(task["question"],turns)):
            history.extend(messages)
            query=retrieval_query(history,config["runner"]["retrieval_history_char_budget"])
            fixed=src[tid,turn]
            if (fixed["history_hash"],fixed["query_hash"],fixed["pool_hash"]) != (
                    digest(history),digest(query),digest(pool)):
                raise ValueError(f"Saved fixed state differs: {tid}/{turn}")
            yield fixed,query,pool
            calls=reference["steps"][0]["calls"]
            if calls:
                responses=backend.execute(calls,instances,set(pool))
                if any(x.startswith("Error during execution:") for x in responses):
                    raise ValueError(f"Reference replay failed: {tid}/{turn}")
                history.append({"role":"assistant","content":"["+", ".join(render_call(c) for c in calls)+"]"})
                history.append({"role":"user","content":"Tool execution results:\n"+json.dumps(
                    [dict(call=render_call(c),result=r) for c,r in zip(calls,responses)],ensure_ascii=False)})
            history.append({"role":"assistant","content":"[]"})


def read_results(output):
    path=output/"states.jsonl"
    return load_rows(path) if path.exists() else []


def report(output,expected):
    rows=read_results(output)
    groups=defaultdict(list)
    for row in rows:
        if row["reference_tools"]:
            groups[row["task_id"]].append(row)
    quality={}
    for arm in METHODS:
        quality[arm]=dict(
            task_macro={k:mean(mean(r["metrics"][arm][k] for r in g) for g in groups.values())
                        if groups else None for k in ("all","recall","ndcg")},
            swaps=sum(r["rankings"][arm]!=r["rankings"]["B4R"] for r in rows),
            rescued=sum(len(r["changes"][arm]["rescued"]) for r in rows),
            displaced=sum(len(r["changes"][arm]["displaced"]) for r in rows))
    first=[p for row in rows for p in row["first_pass"]["pairs"]]
    second=[d for row in rows for tool in row["second_pass"].values() for d in tool.values()]
    harness.save(output/"summary.json",dict(
        expected_states=expected,completed_states=len(rows),scored_states=sum(map(len,groups.values())),
        scored_tasks=len(groups),nomination_states=sum(bool(r["shortlist"]) for r in rows),
        graph_context_changed_decision=sum(r["rankings"]["SecondPass"]!=r["rankings"]["SecondPassGraph"] for r in rows),
        metrics=quality,first_pass_calls=len(first),second_pass_calls=len(second),
        first_pass_truncated_states=sum(p["state_token_stats"]["truncated"] for p in first),
        second_pass_evidence_visible=sum(p["graph_evidence_visible"] for p in second),
        local_inference_ms=sum(p["inference_ms"] for p in first+second),
        note="Raw results descriptive for reference turn starts; incomplete coverage is reported explicitly."))
    print(f"Completed {len(rows)}/{expected} states. {output/'summary.json'}",flush=True)


def execute(args):
    output=args.output
    output.mkdir(parents=True,exist_ok=True)
    with (output/".lock").open("a") as lock, TemporaryDirectory(prefix="b4r-context-") as scratch:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        temp=Path(scratch)
        config,plan,backend,model,_=b4r.prepare(args.bfcl,temp)
        base=pilot.read_json(temp/"manifest.json")
        path=GRAPH/"schema_graph.json"
        graph=pilot.read_json(path)["adjacency"]
        if file_hash(path)!=base["graph_sha256"]:
            raise ValueError("Graph changed")
        cases=list(state_cases(args.bfcl,config,backend,plan))
        if len(cases)!=43:
            raise ValueError("Expected 43 shared fixed states")
        if args.stage=="smoke":
            cases=cases[:2]
        manifest=dict(scope="development fixed states; second pass with and without schema evidence",
                      total_states=len(cases),stage_scope="smoke" if args.stage=="smoke" else "full",
                      input_bundle_sha256=digest(base),graph_sha256=file_hash(path),
                      fixed_states_sha256=file_hash(FIXED/"states.jsonl"),
                      code_sha256=file_hash(Path(__file__)),
                      packages={p:importlib.metadata.version(p) for p in ("torch","transformers")},
                      policy=dict(bm25_seeds=5,laya_nomination_ranks=[11,15],protected=9,
                                  second_question=b4r.QUESTION,tie="keep incumbent"))
        frozen=output/"manifest.json"
        if frozen.exists() and pilot.read_json(frozen)!=manifest:
            raise ValueError("Frozen inputs or smoke/full scope changed; use a separate output")
        if not frozen.exists():
            harness.save(frozen,manifest)
        done={(r["task_id"],r["turn"]) for r in read_results(output)}
        expected={(r["task_id"],r["turn"]) for r,_,_ in cases}
        if not done<=expected:
            raise ValueError("Saved result contains unknown state IDs")
        try:
            if args.stage in ("prepare","report") or done==expected:
                return
            selector=b4r.Rerank(model,config["seed"],backend.registry,temp)
            for fixed,query,pool in cases:
                key=(fixed["task_id"],fixed["turn"])
                if key in done:
                    continue
                result=compare(selector,query,pool,fixed["bm25_ranked"],graph)
                target=set(fixed["reference_tools"])
                baseline=set(result["rankings"]["B4R"])
                result["metrics"]={arm:evaluate(ids,target) for arm,ids in result["rankings"].items()}
                result["changes"]={arm:dict(rescued=sorted((set(ids)-baseline)&target),
                                             displaced=sorted((baseline-set(ids))&target))
                                   for arm,ids in result["rankings"].items()}
                result.update({k:fixed[k] for k in ("task_id","turn","pool_hash","query_hash","history_hash","reference_tools")})
                harness.append(output/"states.jsonl",result)
                print(f"{key[0]} turn={key[1]} nominee={result['shortlist'] or '-'}",flush=True)
        finally:
            report(output,len(cases))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("run","smoke","prepare","report"))
    parser.add_argument("--bfcl",type=Path,default=pilot.BFCL)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    args.bfcl=args.bfcl.resolve()
    args.output=(args.output or (OUTPUT if args.stage!="smoke" else OUTPUT.with_name(OUTPUT.name+"_smoke"))).resolve()
    try:
        execute(args)
    except (ValueError,OSError) as exc:
        parser.exit(2,f"{exc}\n")
