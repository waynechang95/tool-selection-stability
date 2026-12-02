#!/usr/bin/env python3
"""scripts/run_laya_pipeline.py — Command-line runner for Laya Tool Stability Experiments.

Usage:
  python3 scripts/run_laya_pipeline.py [--config configs/laya_experiment.yaml] [--limit 10] [--backend auto|laya|mock]
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time

# Ensure src/ is on sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from tool_stability.experiments.laya_pipeline import LayaExperimentPipeline


def load_config(path: str) -> dict:
    """Load config from YAML or JSON, with graceful fallback if pyyaml is missing."""
    if not os.path.exists(path):
        return {}

    try:
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except ImportError:
        pass

    # If JSON file exists or path is JSON
    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    json_path = path.rsplit(".", 1)[0] + ".json"
    if os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f)

    # Lightweight recursive YAML parser for simple configs
    return _parse_simple_yaml(path)


def _parse_simple_yaml(path: str) -> dict:
    """Minimal YAML parser fallback for standard hierarchical config files."""
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    root: dict = {}
    current_section = root
    current_key = None
    current_list: list = []

    for raw_line in lines:
        line = raw_line.rstrip()
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        indent = len(line) - len(line.lstrip())

        # Top level section
        if indent == 0 and ":" in stripped and not stripped.startswith("-"):
            sec_name = stripped.split(":", 1)[0].strip()
            root[sec_name] = {}
            current_section = root[sec_name]
            current_key = sec_name
            continue

        # Nested list item
        if stripped.startswith("-"):
            item_str = stripped[1:].strip()
            if current_key not in current_section or not isinstance(current_section[current_key], list):
                current_section[current_key] = []

            if ":" in item_str:
                k, v = item_str.split(":", 1)
                item_dict = {k.strip(): _parse_val(v.strip())}
                current_section[current_key].append(item_dict)
            else:
                current_section[current_key].append(_parse_val(item_str))
            continue

        # Sub-key under list item
        if indent >= 4 and ":" in stripped and current_key in current_section and isinstance(current_section[current_key], list):
            k, v = stripped.split(":", 1)
            if current_section[current_key] and isinstance(current_section[current_key][-1], dict):
                current_section[current_key][-1][k.strip()] = _parse_val(v.strip())
            continue

        # Normal key-value pair under current section
        if ":" in stripped:
            k, v = stripped.split(":", 1)
            v_val = v.split("#")[0].strip()
            if not v_val:
                current_key = k.strip()
                current_section[current_key] = {}
            else:
                current_section[k.strip()] = _parse_val(v_val)

    return root


def _parse_val(val_str: str) -> Any:
    val_str = val_str.split("#")[0].strip()
    if val_str.lower() in ("true", "yes"):
        return True
    if val_str.lower() in ("false", "no"):
        return False
    if val_str.lower() in ("null", "none"):
        return None
    try:
        if "." in val_str:
            return float(val_str)
        return int(val_str)
    except ValueError:
        return val_str.strip("\"'")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Laya System-1 Tool Stability and Inertia Ablation Experiment"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=os.path.join(PROJECT_ROOT, "configs", "laya_experiment.yaml"),
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["toolbench", "synthetic"],
        default=None,
        help="Override dataset source (toolbench or synthetic)",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=["G1", "G2", "G3"],
        default=None,
        help="Override dataset split (for ToolBench: G1, G2, G3)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Override number of tasks to evaluate",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["auto", "laya", "mock"],
        default=None,
        help="Override Laya model backend (auto, laya, mock)",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["cpu", "cuda", "mps"],
        default=None,
        help="Device to run Laya model on",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to output JSON result file",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable detailed debug logging",
    )
    return parser.parse_args()


def print_table(summary: dict):
    """Print an ASCII / Markdown results table."""
    headers = [
        "Policy",
        "Switching Rate",
        "Gold Recall",
        "Mean Traj Len",
        "Justification (Noul)",
        "Trajectory Score (1-5)",
        "Thrashing Prob",
    ]
    col_widths = [14, 16, 13, 15, 22, 24, 16]

    def format_row(row_items):
        return " | ".join(f"{str(item):<{w}}" for item, w in zip(row_items, col_widths))

    border = "-+-".join("-" * w for w in col_widths)

    print("\n" + "=" * len(border))
    print(" EXPERIMENT RESULTS SUMMARY ")
    print("=" * len(border))
    print(format_row(headers))
    print(border)

    for p_name, metrics in summary.items():
        row = [
            p_name,
            f"{metrics['mean_switching_rate']:.4f}",
            f"{metrics['mean_gold_recall']:.4f}",
            f"{metrics['mean_trajectory_len']:.2f}",
            f"{metrics['mean_transition_justification']:.4f}",
            f"{metrics['mean_trajectory_score']:.3f}",
            f"{metrics['mean_thrashing_probability']:.4f}",
        ]
        print(format_row(row))

    print(border + "\n")


def main():
    args = parse_args()

    # Logging setup
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        level=level,
    )

    # Load base config
    cfg = load_config(args.config)
    if not cfg:
        print(f"Notice: Config file {args.config} empty or not found. Using default structure.")

    # CLI Overrides
    if args.dataset:
        cfg.setdefault("dataset", {})["source"] = args.dataset
    if args.split:
        cfg.setdefault("dataset", {})["split"] = args.split
    if args.limit:
        cfg.setdefault("dataset", {})["limit"] = args.limit
    if args.backend:
        cfg.setdefault("model", {})["backend"] = args.backend
    if args.device:
        cfg.setdefault("model", {})["device"] = args.device

    # Resolve paths relative to project root if needed
    data_path = cfg.get("dataset", {}).get("path", "../ToolBench/data")
    if not os.path.isabs(data_path):
        cfg.setdefault("dataset", {})["path"] = os.path.abspath(os.path.join(PROJECT_ROOT, data_path))

    out_dir = cfg.get("output", {}).get("dir", "results")
    if not os.path.isabs(out_dir):
        cfg.setdefault("output", {})["dir"] = os.path.abspath(os.path.join(PROJECT_ROOT, out_dir))

    print("=" * 70)
    print("🚀 Tool-Invocation-Stability: Laya Experiment Pipeline")
    print("=" * 70)
    print(f"Config File:     {args.config}")
    print(f"Model:           {cfg.get('model', {}).get('name', 'convaiinnovations/laya')}")
    print(f"Backend:         {cfg.get('model', {}).get('backend', 'auto')}")
    print(f"Dataset Source:  {cfg.get('dataset', {}).get('source', 'toolbench')}")
    print(f"Dataset Split:   {cfg.get('dataset', {}).get('split', 'G1')}")
    print(f"Tasks Limit:     {cfg.get('dataset', {}).get('limit', 20)}")
    policies_display = [p.get("type", str(p)) if isinstance(p, dict) else str(p) for p in cfg.get("inertia_policies", [])]
    print(f"Inertia Policies:{policies_display}")
    print("-" * 70)

    pipeline = LayaExperimentPipeline(cfg)
    results = pipeline.run_experiment(limit=args.limit)

    # Print summary
    print_table(results.get("summary", {}))

    # Export
    out_file = pipeline.export_results(results, output_path=args.output)
    print(f"Full results saved to: {out_file}")
    print(f"TSV summary saved to:  {out_file.rsplit('.', 1)[0] + '.tsv'}")
    print(f"Total time elapsed:    {results.get('meta', {}).get('elapsed_seconds', 0)} seconds")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
