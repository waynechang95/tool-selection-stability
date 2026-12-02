"""Run all 200 BFCL development tasks against the free OpenRouter Gemma route."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import fcntl
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from . import graph_closed_loop as pilot
from . import run as harness
from .core import ROOT, decode_assistant_message, digest, file_hash, load_rows

MODEL = "google/gemma-4-31b-it:free"
API = "https://openrouter.ai/api/v1"
OUTPUT = ROOT / "results/bfcl_graph_full200_openrouter_v1"
ROUTING = dict(allow_fallbacks=False, require_parameters=True,
               max_price=dict(prompt=0, completion=0, request=0))
SEED = 1122


class ProviderBlocked(Exception):
    """Transport or provider issue that should pause the current run."""


class OpenRouter:
    def __init__(self, key_file: Path):
        key = key_file.read_text().strip()
        if not re.fullmatch(r"sk-or-v1-[A-Za-z0-9_-]+", key):
            raise ValueError("Expected one raw OpenRouter API key in the key file")
        self.key = key
        self.next_request = 0.0

    def call(self, path: str, payload: dict | None = None) -> dict:
        req = Request(API + path, headers={"Authorization": f"Bearer {self.key}",
                      "Content-Type": "application/json"},
                      data=json.dumps(payload).encode() if payload is not None else None)
        try:
            with urlopen(req, timeout=120) as response:
                result = json.load(response)
        except HTTPError as exc:
            headers = ", ".join(f"{name}={value}" for name in
                                ("Retry-After","X-RateLimit-Remaining","X-RateLimit-Reset")
                                if (value:=exc.headers.get(name)) and re.fullmatch(r"[0-9]+",value))
            hint = " Resume after quota or rate limit resets." if exc.code == 429 else ""
            raise ProviderBlocked(f"OpenRouter {path} HTTP {exc.code}"
                                  + (f" ({headers})." if headers else ".") + hint) from None
        except (URLError, OSError, ValueError):
            raise ProviderBlocked(f"OpenRouter {path} failed (connection, timeout or invalid JSON)") from None
        if not isinstance(result,dict) or "error" in result:
            raise ProviderBlocked(f"OpenRouter {path} returned an API error")
        return result

    def generate(self, messages: list[dict]):
        delay = self.next_request - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        start = time.monotonic()
        self.next_request = start + 3.1
        raw = self.call("/chat/completions", dict(
            model=MODEL, messages=messages, temperature=0, max_tokens=2048,
            stream=False, provider=ROUTING))
        elapsed = (time.monotonic()-start)*1000
        if raw.get("model") not in (MODEL,MODEL.removesuffix(":free")):
            raise ProviderBlocked("OpenRouter returned a different model")
        usage = raw.get("usage")
        if isinstance(usage,dict) and float(usage.get("cost") or 0)>0:
            raise ProviderBlocked("OpenRouter returned a nonzero request cost")
        if usage is None:
            raw["usage"] = {}
        choices = raw.get("choices")
        if not choices or not isinstance(choices[0].get("message"),dict):
            raise ProviderBlocked("OpenRouter returned no valid chat choice")
        if choices[0].get("finish_reason")=="error":
            raise ProviderBlocked("OpenRouter reported an upstream generation error")
        # No llama.cpp tokenize RPC. The server reports prompt tokens after generation.
        return raw,None,elapsed


def preflight(client: OpenRouter, output: Path) -> None:
    state = dict(model=MODEL,status="blocked",at=datetime.now().astimezone().isoformat())
    try:
        quota = client.call("/key").get("data",{}).get("free_model_daily_requests")
        if isinstance(quota,dict):
            daily={k:quota.get(k) for k in ("used","limit","remaining")
                   if isinstance(quota.get(k),int)}
            state["free_model_daily_requests"] = daily
            if daily.get("remaining",3)<3:
                raise ProviderBlocked("Fewer than 3 free requests remain; resume after reset")
        if MODEL not in {m["id"] for m in client.call("/models").get("data",[])}:
            raise ProviderBlocked("Exact free model is missing from /models")
        prompt = [
            {"role":"system","content":"Return ONLY a Python list of literal tool calls. "
             "Available tool: MathAPI__add(a: int, b: int). When done return []."},
            {"role":"user","content":"Call MathAPI__add with a=2 and b=3."},
        ]
        raw,_,_ = client.generate(prompt)
        choice = raw["choices"][0]
        calls, audit = decode_assistant_message(choice["message"])
        expected = [
            {"name":"MathAPI__add","args":[],"kwargs":{"a":2,"b":3}},
            {"name":"MathAPI__add","args":[2,3],"kwargs":{}},
        ]
        if choice.get("finish_reason")=="length" or len(calls)!=1 or calls[0] not in expected:
            raise ProviderBlocked("OpenRouter prompt-call fixture did not return the expected literal call")
        prompt += [{"role":"assistant","content":audit["normalized_content"]},
                   {"role":"user","content":"Tool execution results: 5. Task complete. Return [] now."}]
        raw_end,_,_ = client.generate(prompt)
        end = raw_end["choices"][0]
        if end.get("finish_reason")=="length" or decode_assistant_message(end["message"])[0]:
            raise ProviderBlocked("OpenRouter follow-up fixture did not terminate")
        state.update(status="passed", providers=[raw.get("provider"),raw_end.get("provider")])
    except (ValueError, SyntaxError) as exc:
        state["error"] = type(exc).__name__
        raise ProviderBlocked("OpenRouter fixture response could not be decoded") from None
    except ProviderBlocked as exc:
        state["error"] = str(exc)
        raise
    finally:
        harness.save(output/"preflight.json",state)


def prepare(checkout: Path, output: Path):
    with TemporaryDirectory(prefix="graph-full200-") as tmp:
        scratch = Path(tmp)
        config,_,backend,adjacency,_ = pilot.prepare(checkout,scratch)
        original = pilot.read_json(scratch/"manifest.json")
    config["executor"].update(base_url=API, model_id=MODEL,
                              stop_sequences=[], temperature=0, max_output_tokens=2048,
                              transport_retries=0, provider_owner="OpenRouter",
                              interface="openrouter_prompt_literal_calls")
    for name in ("server_listen_url","model_identity_evidence","server_owner","quantization","context_length"):
        config["executor"].pop(name,None)
    tasks = {r["id"]:r for r in load_rows(checkout/"bfcl_eval/data/BFCL_v4_multi_turn_base.json")}
    pools = {r["task_id"]:r for r in pilot.read_json(pilot.BASELINE/"b1_jobs.json") if r["pool_size"]==64}
    if set(pools)!=set(tasks) or len(tasks)!=200:
        raise ValueError("Expected all 200 tasks to have frozen 64-tool pools")
    strata = defaultdict(list)
    for tid,task in tasks.items():
        strata[tuple(sorted(task["involved_classes"]))].append(tid)
    ordered = [tid for family in sorted(strata)
               for tid in sorted(strata[family],key=lambda t:digest([SEED,"split",t]))]
    waves = [sorted(ordered[i::2],key=lambda t:digest([SEED,"run",t])) for i in range(2)]
    plan = []
    for wave,tids in enumerate(waves,1):
        for i,tid in enumerate(tids):
            pool = pools[tid]["pool_ids"]
            if len(pool)!=64 or len(set(pool))!=64 or digest(pool)!=pools[tid]["pool_hash"] or not set(pool)<=set(adjacency):
                raise ValueError(f"Invalid frozen pool: {tid}")
            for arm in (pilot.ARMS if i%2==0 else pilot.ARMS[::-1]):
                plan.append(dict(wave=wave,task_id=tid,method=arm,pool_ids=pool,
                                 pool_hash=pools[tid]["pool_hash"],job_id=f"{tid}__{arm}__64"))
    manifest = dict(original, scope="BFCL multi_turn_base development, all 200 distinct tasks",
        config=config, plan_sha256=digest(plan), routing=ROUTING,
        transport=dict(api=API,pacing_seconds=3.1,timeout_seconds=120,stop=[],prompt_count="server usage only"),
        code_sha256={**original["code_sha256"],str(Path(__file__).relative_to(ROOT)):file_hash(Path(__file__))},
        phases=dict(first=100,second=100,split_seed=SEED))
    for name,value in (("manifest.json",manifest),("plan.json",plan)):
        path=output/name
        if path.exists() and pilot.read_json(path)!=value:
            raise ValueError(f"Frozen experiment changed: {name}; use a new output directory")
        if not path.exists():
            harness.save(path,value)
    return config,tasks,backend,adjacency,plan,digest(manifest)


def ledger(output: Path, name: str) -> list[dict]:
    path=output/name
    return load_rows(path) if path.exists() else []


def statistics(plan: list[dict], outcomes: list[dict], requests: list[dict]) -> dict:
    keys={j["job_id"] for j in plan}
    done={r["job_id"]:r for r in harness.effective_rows(outcomes)
          if r["job_id"] in keys and r["status"]=="completed"}
    counts=Counter()
    for tid in {j["task_id"] for j in plan}:
        pair=[done.get(f"{tid}__{arm}__64") for arm in pilot.ARMS]
        if any(r is None for r in pair):
            counts["unresolved"]+=1
            continue
        a,b=[r["check"]["task_success"] for r in pair]
        counts["both_success" if a and b else "graph_only" if b else "b1_only" if a else "both_failed"]+=1
    groups={}
    for arm in pilot.ARMS:
        jobs={j["job_id"] for j in plan if j["method"]==arm}
        rows=[r for r in requests if r["job_id"] in jobs]
        usage=[r["response"].get("usage") or {} for r in rows if "response" in r]
        groups[arm]=dict(planned=len(jobs),completed=len(jobs & done.keys()),
            success=sum(done[k]["check"]["task_success"] for k in jobs & done.keys()),
            strict_success=sum(done[k]["check"]["strict_success"] for k in jobs & done.keys()),
            requests=len(rows), prompt_tokens=sum(u.get("prompt_tokens") or 0 for u in usage),
            completion_tokens=sum(u.get("completion_tokens") or 0 for u in usage),
            chat_minutes=sum(r.get("generation_ms",0) for r in rows)/60000,
            usage_missing=sum(u.get("prompt_tokens") is None or u.get("completion_tokens") is None for u in usage),
            providers=dict(Counter(r["response"].get("provider") or "unknown" for r in rows if "response" in r)))
    return dict(groups=groups,paired={k:counts[k] for k in
        ("both_success","graph_only","b1_only","both_failed","unresolved")})


def write_report(output: Path, report_path: Path, plan: list[dict]) -> None:
    outcomes,requests=(ledger(output,name) for name in ("episodes.jsonl","requests.jsonl"))
    first=statistics([j for j in plan if j["wave"]==1],outcomes,requests)
    snapshot=output/"first100.json"
    if not first["paired"]["unresolved"] and not snapshot.exists():
        harness.save(snapshot,first)
    total=statistics(plan,outcomes,requests)
    harness.save(output/"summary.json",dict(first100=first,full200=total))
    lines=["# BFCL Full200：OpenRouter Gemma 4 31B Free","",
           "BFCL multi_turn_base development。固定 64 工具池，B1 與 B1+Graph 各一組，共 400 組。",
           "前半 100 題逐題配對結案後封存 first100，再執行後半。所有成本包含已記錄的重跑。","",
           f"模型：`{MODEL}`。OpenRouter 路由與本機 llama.cpp 結果分開解讀。",""]
    preflight_path=output/"preflight.json"
    if preflight_path.exists():
        check=pilot.read_json(preflight_path)
        lines.extend([f'最近服務預檢：{check["status"]}。', ""])
    for label,stats,n in (("前 100 題檢查點",pilot.read_json(snapshot) if snapshot.exists() else first,100),
                          ("全 200 題進度",total,200)):
        p=stats["paired"]
        lines.extend([f"## {label}","",f'已結案配對 {n-p["unresolved"]}／{n}。'
            f' 雙成功 {p["both_success"]}、僅 Graph {p["graph_only"]}、'
            f'僅 B1 {p["b1_only"]}、雙失敗 {p["both_failed"]}、未結案 {p["unresolved"]}。',"",
            "| 方法 | 結案 | 任務／嚴格成功 | 請求 | 輸入／輸出 tokens | Chat 分鐘 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |"])
        for arm,row in stats["groups"].items():
            lines.append(f'| {arm} | {row["completed"]}/{row["planned"]} | {row["success"]}/{row["strict_success"]} | '
                         f'{row["requests"]} | {row["prompt_tokens"]:,}/{row["completion_tokens"]:,} | {row["chat_minutes"]:.2f} |')
        if not p["unresolved"]:
            lines.extend(["",f'配對成功率差（Graph − B1）：{100*(p["graph_only"]-p["b1_only"])/n:+.2f} 個百分點。'])
        lines.append("")
    lines.extend([f"原始產物目錄：`{output}`。", ""])
    tmp=report_path.with_suffix(report_path.suffix+".tmp")
    tmp.write_text("\n".join(lines))
    tmp.replace(report_path)


def execute(args) -> None:
    output=args.output
    output.mkdir(parents=True,exist_ok=True)
    with (output/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config,tasks,backend,graph,plan,args.manifest_hash=prepare(args.bfcl,output)
        rows=ledger(output,"episodes.jsonl")
        requests=ledger(output,"requests.jsonl")
        ids={j["job_id"] for j in plan}
        if any(r["job_id"] not in ids or r.get("manifest_hash")!=args.manifest_hash for r in rows+requests):
            raise ValueError("Existing ledgers disagree with the frozen manifest")
        done={r["job_id"] for r in harness.effective_rows(rows) if r["status"]=="completed"}
        try:
            if args.stage in ("prepare","report") or (args.stage=="run" and done==ids):
                return
            client=OpenRouter(args.key_file)
            preflight(client,output)
            if args.stage=="check":
                print("OpenRouter preflight passed.")
                return
            selector=pilot.PilotSelector(config,backend,output,graph)
            attempts=defaultdict(int)
            for r in rows+requests:
                attempts[r["job_id"]]=max(attempts[r["job_id"]],r.get("episode_attempt",1))
            # The existing single-process episode loop uses the exact same local
            # retrieval, literal decoder and verifier; only the transport is replaced.
            with patch.object(harness,"Service",return_value=client):
                for wave in (1,2):
                    phase=[j for j in plan if j["wave"]==wave]
                    for j in phase:
                        key,tid,arm=(j[k] for k in ("job_id","task_id","method"))
                        if key in done:
                            continue
                        args.episode_attempt=attempts[key]+1
                        print(f"Phase {wave} start {key} (attempt {args.episode_attempt})",flush=True)
                        start=time.monotonic()
                        blocked=False
                        try:
                            row=harness.episode(args,config,backend,selector,tasks[tid],arm,j["pool_ids"],key)
                        except Exception as exc:
                            blocked=isinstance(exc,ProviderBlocked)
                            row=dict(status="failed",task_id=tid,method=arm,check=None,
                                     error=f"{type(exc).__name__}: {exc}",wall_ms=(time.monotonic()-start)*1000)
                        row.update(job_id=key,pool_hash=j["pool_hash"],pool_size=64,
                                   manifest_hash=args.manifest_hash,episode_attempt=args.episode_attempt)
                        if not blocked and row["status"]=="failed" and any(
                                x in row["error"] for x in harness.MODEL_FAILURES):
                            row=harness.terminal_result(row,ledger(output,"requests.jsonl"))
                        harness.append(output/"episodes.jsonl",row)
                        print(key,row["status"],row.get("error",""),flush=True)
                        if blocked:
                            raise ProviderBlocked(row["error"])
                        if row["status"]=="completed":
                            done.add(key)
                    if any(j["job_id"] not in done for j in phase):
                        raise ValueError(f"Phase {wave} has unresolved jobs. Review summary and resume.")
                    write_report(output,args.report,plan)
                    print(f"Phase {wave} completed; report written to {args.report}",flush=True)
        finally:
            write_report(output,args.report,plan)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","check","run","report"))
    parser.add_argument("--bfcl",type=Path,default=pilot.BFCL)
    parser.add_argument("--output",type=Path,default=OUTPUT)
    parser.add_argument("--key-file",type=Path,default=ROOT/"openrouter_api.txt")
    parser.add_argument("--report",type=Path,default=ROOT/"report_full200.md")
    args=parser.parse_args()
    args.bfcl=args.bfcl.resolve()
    args.output=args.output.resolve()
    try:
        execute(args)
    except (ProviderBlocked, ValueError, OSError) as exc:
        parser.exit(2,f"{exc}\n")
