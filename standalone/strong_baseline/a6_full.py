"""Resume ToolBench A6 over all 500 development queries and 2,024 tools."""
from __future__ import annotations

import argparse
from contextlib import closing
import fcntl
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from . import decider_local as local

BASELINE = local.ROOT / "results/strong_baseline_bge_m3"
PILOT = local.ROOT / "results/strong_baseline_decider_local_all500"
OUTPUT = local.ROOT / "results/strong_baseline_decider_a6_all500"


def copy_scores(pilot: Path, output: Path, tasks: list, candidates: dict,
                completed_a6: list[str], docs: dict) -> None:
    """Verify the finished pilot and seed the full run with a SQLite snapshot."""
    source = (pilot / "scores.sqlite3").resolve().as_uri() + "?mode=ro"
    with TemporaryDirectory(dir=output, prefix="seed-") as work:
        copy = Path(work) / "scores.sqlite3"
        with closing(sqlite3.connect(source, uri=True)) as db, closing(sqlite3.connect(copy)) as backup:
            db.backup(backup)
            for task in tasks:
                qid = task["id"]
                known = local.load_scores(backup, qid)
                if not set(candidates[qid]["final_ids"]) <= known.keys():
                    raise ValueError(f"Missing A5 scores in pilot for {qid}")
                if qid in completed_a6 and known.keys() != docs.keys():
                    raise ValueError(f"Missing full-pool A6 scores in pilot for {qid}")
        copy.replace(output / "scores.sqlite3")


def prepare(args) -> tuple[list, set[str], dict, dict]:
    """Keep the finished 15-query pilot and seed a separate full-run directory."""
    pilot_manifest_path = args.pilot / "manifest.json"
    pilot_manifest = local.read_json(pilot_manifest_path)
    with TemporaryDirectory(prefix="a6-full-") as work:
        tasks, _, docs, baseline = local.prepare(SimpleNamespace(**{
            **vars(args), "output": Path(work), "per_group": None,
        }))
        expected = local.read_json(Path(work) / "manifest.json")
    if pilot_manifest != expected:
        raise ValueError("The pilot inputs differ from the verified development baseline")

    ids = [task["id"] for task in tasks]
    manifest = {**expected, "a6_query_ids": ids, "pilot_manifest_sha256": local.sha(pilot_manifest_path)}
    identity = local.read_json(args.pilot / "server.json")
    for name, content in (("manifest.json", manifest), ("server.json", identity)):
        path = args.output / name
        if path.exists() and local.read_json(path) != content:
            raise ValueError(f"Frozen full A6 inputs changed: {name}. Use a new --output.")
        if not path.exists():
            local.save(path, content)
    if not (args.output / "scores.sqlite3").exists():
        copy_scores(args.pilot, args.output, tasks, baseline["A2"], expected["a6_query_ids"], docs)
    return tasks, set(ids), docs, baseline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="run", choices=("prepare", "check", "run", "status"))
    parser.add_argument("--pilot", type=Path, default=PILOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--source", type=Path, default=local.ROOT.parent / "ToolBench/data/test_instruction")
    parser.add_argument("--base-url", default="http://127.0.0.1:8087")
    parser.add_argument("--model", default="pplx-decider-v1.3")
    args = parser.parse_args()
    args.base_url = args.base_url.rstrip("/").removesuffix("/v1")
    args.output = args.output.resolve()
    if args.output == args.pilot.resolve():
        parser.error("--output must differ from the pilot results directory")
    try:
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            prepared = prepare(args)
            if args.stage == "run":
                args.stage = "a6"
            with closing(sqlite3.connect(args.output / "scores.sqlite3")) as db:
                local.execute(args, db, *prepared)
    except BlockingIOError:
        if args.stage != "status" or not (args.output / "summary.json").exists():
            parser.exit(2, "Another runner is using this full A6 output directory.\n")
    except (OSError, ValueError, KeyError, sqlite3.Error) as exc:
        parser.exit(2, f"Full A6: {exc}\n")
    if args.stage == "status":
        summary = local.read_json(args.output / "summary.json")
        print(f"A6: {summary['paired_tasks']}/{summary['planned_a6_tasks']} queries, "
              f"{summary['usage']['A6']['scored']:,}/{summary['planned_scores']['A6']:,} scores")
    print(f"Report: {args.output / 'report.md'}")


if __name__ == "__main__":
    main()
