#!/usr/bin/env python3
"""Independent Laya commands: doctor, download, smoke, run."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time

from client import LayaClient
from experiment import run_task, summarize, validate_policies, validate_tasks

ROOT = Path(__file__).resolve().parent


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def versions() -> dict:
    result = {"python": sys.version, "platform": platform.platform()}
    for name in ("laya", "torch", "transformers", "huggingface_hub", "numpy"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def manifest_path(model: dict) -> Path:
    source = {key: model.get(key) for key in ("repo", "revision", "subfolder")}
    key = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()[:16]
    return ROOT / "models" / f"{key}.json"


def download(model: dict) -> None:
    from huggingface_hub import HfApi, snapshot_download

    repo = model["repo"]
    revision = model["revision"]
    subfolder = model.get("subfolder")
    if subfolder and (Path(subfolder).is_absolute() or ".." in Path(subfolder).parts):
        raise ValueError("subfolder must be a relative model directory")
    sha = HfApi().model_info(repo, revision=revision).sha
    snapshot = snapshot_download(
        repo_id=repo, revision=sha, cache_dir=str(ROOT / "models" / "hub"),
        allow_patterns=[(f"{subfolder}/" if subfolder else "") + name for name in
                        ("rl_agent_config.json", "model.safetensors", "tokenizer/*", "encoder/*")],
    )
    model_path = Path(snapshot) / subfolder if subfolder else Path(snapshot)
    if not (model_path / "rl_agent_config.json").is_file():
        raise ValueError(f"Downloaded checkpoint has no rl_agent_config.json: {model_path}")
    manifest = manifest_path(model)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    write_json(manifest, {"repo": repo, "requested_revision": revision, "resolved_revision": sha,
                          "subfolder": subfolder, "path": str(model_path.resolve())})
    print(json.dumps(read_json(manifest), indent=2))


def load_client(model: dict, device: str | None) -> tuple[LayaClient, dict]:
    manifest = manifest_path(model)
    if not manifest.is_file():
        raise ValueError("Checkpoint manifest missing. Run the download command with the same config first.")
    resolved = read_json(manifest)
    path = Path(resolved["path"])
    if not (path / "rl_agent_config.json").is_file():
        raise ValueError("Local checkpoint missing; run download again")
    # Execution must use the downloaded checkpoint and never fetch another model.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    client = LayaClient(str(path), device or model["device"], model["seed"])
    return client, resolved


def smoke(client: LayaClient) -> dict:
    questions = {
        "action": {"type": "choice", "instructions": "Which action addresses the customer's request?",
                   "criteria": {"refund": "Refund a duplicate payment", "weather": "Show a weather forecast"}},
        "duplicate": {"type": "noul", "instructions": "Was the customer charged twice?",
                      "criteria": {"true": "The customer reports two charges", "false": "There is no duplicate charge"}},
        "urgency": {"type": "score", "instructions": "Rate the urgency of the payment issue.",
                    "criteria": ["Low", "Moderate", "High"]},
    }
    started = time.perf_counter()
    response = client.predict({"message": "I was charged twice. Please refund the duplicate payment."}, questions)
    return {"contract_passed": True, "semantic_accuracy_validated": False,
            "elapsed_seconds": time.perf_counter() - started, "questions": questions, "response": response}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["doctor", "download", "smoke", "run"])
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.json")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, help="New output directory; existing directories are refused")
    args = parser.parse_args()
    if args.command == "doctor":
        info = versions()
        if info["torch"]:
            import torch
            info["cuda_available"] = torch.cuda.is_available()
            info["mps_available"] = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        print(json.dumps(info, indent=2))
        return
    config = read_json(args.config.resolve())
    model = config["model"]
    if args.command == "download":
        download(model)
        return
    tasks = None
    if args.command == "run":
        if args.limit is not None and args.limit <= 0:
            raise ValueError("limit must be positive")
        if not isinstance(config["max_steps"], int) or isinstance(config["max_steps"], bool) or config["max_steps"] <= 0:
            raise ValueError("max_steps must be a positive integer")
        validate_policies(config["policies"])
        dataset = Path(config["dataset"])
        # Dataset paths are relative to this independent project, not shell cwd.
        dataset = dataset if dataset.is_absolute() else ROOT / dataset
        tasks = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
        validate_tasks(tasks)
        tasks = tasks[:args.limit] if args.limit else tasks
    output = args.output or ROOT / "results" / f"{args.command}_{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() % 1000000000:09d}"
    if output.exists():
        raise ValueError(f"Refusing to overwrite output directory: {output}")
    client, resolved = load_client(model, args.device)
    output.mkdir(parents=True, exist_ok=False)
    metadata = {"backend": "laya", "model": resolved, "device": client.device,
                "config": config, "versions": versions(), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "status": "running", "benchmark": "synthetic_sandbox"}
    if tasks is not None:
        metadata["dataset_sha256"] = hashlib.sha256(dataset.read_bytes()).hexdigest()
        metadata["selected_task_ids"] = [task["id"] for task in tasks]
    write_json(output / "metadata.json", metadata)
    try:
        # Validate all three official decision types before any experiment.
        write_json(output / "smoke.json", smoke(client))
        if args.command == "run":
            rows = []
            with (output / "trajectories.jsonl").open("w", encoding="utf-8") as handle:
                for task in tasks:
                    for policy in config["policies"]:
                        print(f"Running {task['id']} / {policy['name']}", flush=True)
                        row = run_task(client, task, policy, config["max_steps"])
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                        handle.flush()
                        rows.append(row)
            summary = summarize(rows)
            write_json(output / "summary.json", summary)
            with (output / "summary.tsv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["policy", *next(iter(summary.values())).keys()], delimiter="\t")
                writer.writeheader()
                writer.writerows({"policy": name, **metrics} for name, metrics in summary.items())
            print(json.dumps(summary, indent=2))
        metadata["status"] = "completed"
    except Exception as exc:
        metadata.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(output / "metadata.json", metadata)
    print(f"Results: {output.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, ImportError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
