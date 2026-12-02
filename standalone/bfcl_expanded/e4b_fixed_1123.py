"""Run B4R and Graph/E4B/LAYA on the original 43 fixed BFCL states."""
import argparse
import fcntl
import os
from pathlib import Path

from . import e4b_1123 as suite
from . import graph_listwise_laya as listwise
from . import run as harness
from .core import ROOT, digest
from .graph_listwise_eval import read_if_present

OUTPUT = ROOT / "results/bfcl_e4b_fixed_1123"


def report(output):
    """Write the fixed-state table using the shared validated evaluator."""
    summary = suite.report(output)
    text = (output / "report.md").read_text().split("## 12 題閉環")[0]
    text = text.replace("固定狀態測試延後執行。下表保留原評估欄位，尚無推論結果。",
                        "同 12 題、43 個參考回合起點、64 工具池，最後交出 10 個工具。")
    text += "\n原始請求、五份提案與 LAYA 分數保存在本目錄。\n"
    temp = output / "report.md.tmp"
    temp.write_text(text)
    temp.replace(output / "report.md")
    return summary


def execute(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage == "report":
            report(output)
            return
        config, cases, _, backend, model, graph, _, inputs = suite.prepare(args.bfcl.resolve(), output)
        if args.stage == "prepare":
            return
        config = suite.resolve_executor(config, args.base_url.rstrip("/"), args.model_id)
        manifest = dict(inputs_sha256=digest(inputs), executor=suite.listwise_config(config)["executor"],
                        runner_sha256=suite.file_hash(Path(__file__)))
        suite.freeze(output / "model.json", manifest)
        probes = output / "check"
        probes.mkdir(exist_ok=True)
        try:
            row, query, pool = next(c for c in cases if listwise.shortlist(c[0]["bm25_ranked"], graph)[1])
            reranker = suite.b4r.Rerank(model, config["seed"], backend.registry, probes)
            local = suite.context.compare(reranker, query, pool, row["bm25_ranked"], graph)
            harness.save(probes / "b4r.json", local)
            scorer = listwise.ListScorer(model, config["seed"])
            try:
                result = listwise.compare(query, row["bm25_ranked"], backend.registry, graph,
                                         harness.Service(suite.listwise_config(config)), scorer, probes,
                                         "listwise-check")
            except ValueError as exc:
                if not suite.content_violation(exc):
                    raise
                result = suite.probe_violation(query, backend.registry, scorer, probes, exc)
            harness.save(probes / "listwise.json", result)
            harness.save(output / "check.json", dict(status="passed", model=config["executor"]["model_id"],
                         listwise_content_status=result.get("status", "valid")))
        except Exception as exc:
            harness.save(output / "check.json", dict(status="blocked", error=f"{type(exc).__name__}: {exc}"))
            raise
        if args.stage == "check":
            print("Fixed-state E4B and local LAYA interfaces passed.")
            return
        try:
            suite.run_fixed(output, args.bfcl.resolve(), config, cases, backend, model, graph)
        finally:
            summary = report(output)
        if any(n != 43 for n in summary["fixed"]["settled"].values()):
            raise ValueError("Unresolved states remain. Inspect errors.jsonl and resume.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="run", choices=("prepare", "check", "run", "report"))
    parser.add_argument("--output", type=Path, default=os.environ.get("BFCL_E4B_FIXED_OUTPUT", OUTPUT))
    parser.add_argument("--bfcl", type=Path, default=os.environ.get("BFCL_CHECKOUT", suite.pilot.BFCL))
    parser.add_argument("--base-url", default=os.environ.get("BFCL_E4B_BASE_URL", "http://127.0.0.1:8083/v1"))
    parser.add_argument("--model-id", default=os.environ.get("BFCL_E4B_MODEL_ID"))
    try:
        execute(parser.parse_args())
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
