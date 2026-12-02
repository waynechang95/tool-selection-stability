"""Offline paired BM25 versus Graph/Gemma/LAYA evaluation on 43 frozen states."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import fcntl
from pathlib import Path
from statistics import mean

from . import run as harness
from .core import digest, file_hash, load_rows
from .graph_fixed_state import OUTPUT as FIXED, evaluate
from .graph_listwise_laya import OUTPUT, N_LISTS, K
from .graph_closed_loop import read_json

BASELINE, METHOD = "BM25", "Graph+Gemma+LAYA"
METRICS = ("all", "recall", "ndcg")
ZERO = dict(all=False, recall=0.0, ndcg=0.0)


def read_if_present(path: Path) -> list[dict]:
    return load_rows(path) if path.exists() else []


def index(rows: list[dict], key) -> dict:
    result = {}
    for row in rows:
        ident = key(row)
        if ident in result:
            raise ValueError(f"Duplicate state: {ident}")
        result[ident] = row
    return result


def task_macro(rows: list[dict], arm: str) -> dict:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["task_id"]].append(row["metrics"][arm])
    return {key:mean(mean(m[key] for m in group) for group in grouped.values())
            if grouped else None for key in METRICS}


def calculate(source: Path):
    manifest = read_json(source/"manifest.json")
    cases = manifest["cases"]
    case_ids = [f"{tid}:{turn}" for tid,turn in cases]
    if manifest["total"]!=43 or len(set(case_ids))!=len(case_ids) or len(case_ids)!=43:
        raise ValueError("Use a complete-run source manifest with 43 unique states, not smoke")
    fixed = FIXED/"states.jsonl"
    if file_hash(fixed)!=manifest["fixed_sha256"]:
        raise ValueError("Frozen reference state file differs from the listwise input")
    refs = index([r for r in load_rows(fixed) if r["pool_size"]==64],
                 lambda r:f'{r["task_id"]}:{r["turn"]}')
    result_path=source/"states.jsonl"
    error_path=source/"errors.jsonl"
    request_path=source/"requests.jsonl"
    results=index(read_if_present(result_path),lambda r:r["state_id"])
    errors={r["state_id"]:r["error"] for r in read_if_present(error_path)}
    requests=read_if_present(request_path)
    requested={r["state_id"] for r in requests}
    if not (set(results)|set(errors)|requested)<=set(case_ids):
        raise ValueError("Listwise artifacts include states outside their manifest")
    rows=[]
    for key in case_ids:
        ref=refs[key]
        gold=set(ref["reference_tools"])
        baseline=ref["bm25_ranked"][:K]
        pool=set(ref["bm25_ranked"])
        if len(pool)!=64 or len(set(baseline))!=K or not gold or digest(sorted(pool))!=ref["pool_hash"]:
            raise ValueError(f"Invalid frozen pool, reference labels or baseline: {key}")
        state=results.get(key)
        current=None
        if state:
            for k in ("task_id","turn","pool_hash","query_hash","reference_tools"):
                if state[k]!=ref[k]:
                    raise ValueError(f"Cannot pair {key}: {k} differs")
            lists=state["lists"]
            if len(lists)!=N_LISTS or len({frozenset(x) for x in lists})!=N_LISTS or any(
                    len(x)!=K or len(set(x))!=K or not set(x)<=pool for x in lists):
                raise ValueError(f"Invalid saved list: {key}")
            scores=state["laya"]
            if len(scores)!=N_LISTS or state["selected_index"]!=min(range(N_LISTS),key=lambda i:(-scores[i]["score"],i)):
                raise ValueError(f"Saved selection disagrees with LAYA scores: {key}")
            current=lists[state["selected_index"]]
            status="valid"
        elif key in errors:
            status="failed"
        elif key in requested:
            status="incomplete"
        else:
            status="unattempted"
        rows.append(dict(state_id=key,task_id=ref["task_id"],turn=ref["turn"],
            pool_hash=ref["pool_hash"],query_hash=ref["query_hash"],reference_tools=ref["reference_tools"],
            status=status,error=errors.get(key) if status=="failed" else None,
            lists={BASELINE:baseline,METHOD:current},
            metrics={BASELINE:evaluate(baseline,gold), METHOD:evaluate(current,gold) if current else ZERO.copy()}))
    counts=Counter(r["status"] for r in rows)
    common=[r for r in rows if r["status"]=="valid"]
    full={arm:task_macro(rows,arm) for arm in (BASELINE,METHOD)}
    matched={arm:task_macro(common,arm) for arm in (BASELINE,METHOD)}
    switches=Counter()
    for row in rows:
        a,b=(row["metrics"][arm]["all"] for arm in (BASELINE,METHOD))
        switches["both_all" if a and b else "method_only" if b else "bm25_only" if a else "neither_all"]+=1
    summary=dict(
        scope="development reference turn starts; candidate retrieval only",
        states=len(rows),tasks=len({r["task_id"] for r in rows}),
        status={k:counts[k] for k in ("valid","failed","incomplete","unattempted")},
        delivered_fraction=counts["valid"]/len(rows),
        status_provisional=bool(counts["unattempted"] or counts["incomplete"]),
        failure_types=dict(Counter(r["error"] for r in rows if r["status"]=="failed")),
        full_with_no_delivery_zero=full, valid_paired_only=matched,
        delta_full={key:full[METHOD][key]-full[BASELINE][key] for key in METRICS},
        delta_valid={key:matched[METHOD][key]-matched[BASELINE][key] if common else None for key in METRICS},
        valid_paired_states=len(common),valid_paired_tasks=len({r["task_id"] for r in common}),
        all_at_10_state_counts=dict(switches), gemma_responses=len(requests),
        gemma_chat_ms=sum(r["generation_ms"] for r in requests),
        laya_calls_on_valid_states=sum(len(r["laya"]) for r in results.values()),
        laya_ms_on_valid_states=sum(s["inference_ms"] for r in results.values() for s in r["laya"]),
        generation=manifest.get("generation"),
        input_sha256={k:file_hash(v) for k,v in {
            "manifest":source/"manifest.json","fixed":fixed,"states":result_path,
            "errors":error_path,"requests":request_path}.items() if v.exists()})
    return rows,summary


def markdown(summary: dict) -> str:
    counts=summary["status"]
    scope="暫定下界，尚有未執行或中斷狀態" if summary["status_provisional"] else "目前批次所有狀態皆有結果或失敗紀錄"
    lines=["# 純 BM25 vs. Graph＋Gemma 五份提案＋LAYA","",
           "相同 12 題的 43 個參考 turn 起點、64 工具池、參考工具標註與 top10 預算。"
           "評分以題內狀態先平均，再跨題平均。僅評候選清單。","",
           f'有效清單 {counts["valid"]}/43，失敗 {counts["failed"]}，'
           f'中斷 {counts["incomplete"]}，未執行 {counts["unattempted"]}。{scope}。',"",
           "| 分母 | 方法 | All@10 | Recall@10 | nDCG@10 |",
           "| --- | --- | ---: | ---: | ---: |"]
    for label,group in (("全 43 狀態，未交付為 0",summary["full_with_no_delivery_zero"]),
                        (f'共同有效 {summary["valid_paired_states"]} 狀態',summary["valid_paired_only"])):
        for method,s in group.items():
            cells=["—" if s[k] is None else f'{100*s[k]:.2f}%' for k in METRICS]
            lines.append(f'| {label} | {method} | '+" | ".join(cells)+" |")
    c=summary["all_at_10_state_counts"]
    lines+=["",f'按狀態計的找齊情形：兩組皆找齊 {c.get("both_all",0)}、'
            f'只有新法 {c.get("method_only",0)}、只有 BM25 {c.get("bm25_only",0)}、'
            f'兩組皆未找齊 {c.get("neither_all",0)}（未交付計為未找齊）。',"",
            f'Gemma 回覆 {summary["gemma_responses"]} 次，Chat {summary["gemma_chat_ms"]/60000:.2f} 分鐘。'
            f'有效狀態留下 {summary["laya_calls_on_valid_states"]} 次 LAYA 選表推論。',"",
            "未交付的零分用於估計實際交付的候選品質；共同有效狀態的分數只解讀為條件式比較。"
            "兩臂差值包含圖、LLM 生成與 LAYA 選表的整體影響。"]
    for error,n in sorted(summary["failure_types"].items()):
        lines.append(f"- {n} 個狀態：{error}")
    return "\n".join(lines)+"\n"


def execute(source: Path) -> None:
    if not (source/"manifest.json").is_file():
        raise ValueError(f"Listwise has no prepared run: {source}")
    with (source/".lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print("Waiting for run_graph_listwise.sh to exit ...",flush=True)
            fcntl.flock(lock,fcntl.LOCK_EX)
        rows,summary=calculate(source)
        output=source/"paired_bm25"
        output.mkdir(exist_ok=True)
        harness.save(output/"states.json",rows)
        harness.save(output/"summary.json",summary)
        temp=output/"report.md.tmp"
        temp.write_text(markdown(summary))
        temp.replace(output/"report.md")
        print(f'Paired evaluation saved to {output/"report.md"}',flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=OUTPUT)
    args=parser.parse_args()
    try:
        execute(args.source.resolve())
    except (ValueError,OSError,KeyError) as exc:
        parser.exit(2,f"{type(exc).__name__}: {exc}\n")
