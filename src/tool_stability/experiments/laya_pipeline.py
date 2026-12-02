"""src/tool_stability/experiments/laya_pipeline.py — End-to-End Laya Experiment Pipeline.

Connects:
1. Benchmark Task & Tool Loader (ToolBench G1/G2/G3, BFCL, or Synthetic)
2. Graph Transition Provider (CHAIN_TO edges for graph-aware inertia)
3. Laya System-1 Tool Scorer / Selector
4. Inertia Controller Ablation Matrix (none, fixed, margin, adaptive, graph_aware)
5. Stability Metrics (switching rate, sequence similarity)
6. Laya Semantic Trajectory Judge (justification rate, efficiency score)
7. Report Generation (JSON & TSV metrics)
"""
from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Callable, Dict, List, Optional

from ..adapters.stabletoolbench import StableToolBenchAdapter
from ..evaluation.laya_judge import LayaTrajectoryJudge
from ..evaluation.stability import (
    cross_run_stability,
    sequence_similarity,
    set_similarity,
    tool_switching_rate,
)
from ..inertia import chain_transition_provider, make_inertia
from ..models.laya_client import LayaClient
from ..selection.laya import LayaToolSelector

logger = logging.getLogger("tool_stability.experiments.laya")


class LayaExperimentPipeline:
    """Orchestrates Laya-based tool stability ablation experiments."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.exp_cfg = config.get("experiment", {})
        self.model_cfg = config.get("model", {})
        self.dataset_cfg = config.get("dataset", {})
        self.retrieval_cfg = config.get("retrieval", {})
        self.eval_cfg = config.get("evaluation", {})
        self.output_cfg = config.get("output", {})

        # 1. Initialize Laya client & judge
        self.client = LayaClient(
            checkpoint=self.model_cfg.get("name", "convaiinnovations/laya"),
            backend=self.model_cfg.get("backend", "auto"),
            device=self.model_cfg.get("device", "cpu"),
            preload=self.model_cfg.get("preload", True),
        )
        self.judge = LayaTrajectoryJudge(client=self.client)

        # 2. Setup dataset & graph
        self.adapter = None
        self.transition_fn = None
        self._setup_dataset()

    def _setup_dataset(self) -> None:
        source = self.dataset_cfg.get("source", "toolbench").lower()
        data_path = self.dataset_cfg.get("path", "../ToolBench/data")

        if source == "toolbench" and os.path.exists(data_path):
            splits = [self.dataset_cfg.get("split", "G1")]
            logger.info(f"Loading ToolBench adapter from {data_path} (splits: {splits})")
            self.adapter = StableToolBenchAdapter(data_path, splits=splits)
            edges = self.adapter.graph_edges()
            co_edges = edges.get("co_occurs", {})
            self.transition_fn = chain_transition_provider(co_edges)
        else:
            logger.info(f"Dataset source '{source}' (path: {data_path}) not found. Using built-in synthetic benchmark tasks.")
            self.adapter = None
            # Synthetic transitions
            synthetic_chain = {
                ("cd", "ls"): 10.0,
                ("ls", "cat"): 10.0,
                ("search_orders", "get_order_status"): 10.0,
                ("get_order_status", "send_notification"): 10.0,
                ("get_user_info", "verify_identity"): 10.0,
                ("verify_identity", "process_refund"): 10.0,
            }
            self.transition_fn = chain_transition_provider(synthetic_chain)

    def load_tasks(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Load tasks from adapter or synthetic generator."""
        lim = limit or self.dataset_cfg.get("limit", 20)

        if self.adapter:
            raw_tasks = self.adapter.load_tasks()
            tool_pool = self.adapter.tool_pool()
            tasks = []
            for t in raw_tasks[:lim]:
                candidates = {
                    c: tool_pool.get(c, {}).get("description", c)
                    for c in t.get("candidates", [])[: self.retrieval_cfg.get("top_k", 15)]
                }
                tasks.append({
                    "id": t["id"],
                    "query": t["query"],
                    "gold": t["gold"],
                    "candidates": candidates,
                    "max_steps": min(4, max(2, len(t["gold"]))),
                })
            return tasks

        # Synthetic test tasks
        return self._generate_synthetic_tasks(lim)

    def _generate_synthetic_tasks(self, limit: int) -> List[Dict[str, Any]]:
        base_templates = [
            {
                "query": "Check file directory content and print customer report text.",
                "gold": {"cd", "ls", "cat"},
                "candidates": {
                    "cd": "Change current working directory",
                    "ls": "List directory contents",
                    "cat": "Concatenate and display file content",
                    "rm": "Remove file or directory (destructive)",
                    "grep": "Search text patterns inside files",
                },
                "max_steps": 3,
            },
            {
                "query": "Locate customer order ID and retrieve the current shipment status.",
                "gold": {"search_orders", "get_order_status"},
                "candidates": {
                    "search_orders": "Search orders by customer email or date to get order ID",
                    "get_order_status": "Get shipment tracking status given order ID",
                    "cancel_order": "Cancel an active customer order",
                    "search_products": "Search product inventory items",
                },
                "max_steps": 3,
            },
            {
                "query": "Verify user identity and approve refund transaction.",
                "gold": {"get_user_info", "verify_identity", "process_refund"},
                "candidates": {
                    "get_user_info": "Retrieve account details by user email",
                    "verify_identity": "Run two-factor or security verification on account",
                    "process_refund": "Execute payment refund transaction",
                    "block_user": "Suspend or block suspicious user account",
                    "send_email": "Send arbitrary email message to user",
                },
                "max_steps": 3,
            },
        ]
        tasks = []
        for i in range(limit):
            tmpl = base_templates[i % len(base_templates)]
            tasks.append({
                "id": f"synthetic_{i+1:03d}",
                "query": tmpl["query"],
                "gold": set(tmpl["gold"]),
                "candidates": dict(tmpl["candidates"]),
                "max_steps": tmpl["max_steps"],
            })
        return tasks

    def run_task_multi_step(
        self,
        task: Dict[str, Any],
        inertia_cfg: Any,
    ) -> Dict[str, Any]:
        """Run a single task under a given inertia policy across multiple steps."""
        selector = LayaToolSelector(client=self.client, inertia_cfg=inertia_cfg)
        history: List[str] = []
        step_logs: List[Dict[str, Any]] = []

        max_steps = task.get("max_steps", 3)
        query = task["query"]
        candidates = task["candidates"]

        for step_idx in range(max_steps):
            sel_res = selector.select(
                task_query=query,
                candidates=candidates,
                history=history,
                transition_fn=self.transition_fn,
            )
            chosen = sel_res["selected_tool"]
            if not chosen:
                break

            history.append(chosen)
            step_logs.append({
                "step": step_idx + 1,
                "chosen_tool": chosen,
                "raw_top_scores": sorted(sel_res["raw_scores"].items(), key=lambda x: x[1], reverse=True)[:3],
                "adjusted_top_scores": sorted(sel_res["adjusted_scores"].items(), key=lambda x: x[1], reverse=True)[:3],
            })

        # Stability metrics
        sw_rate = tool_switching_rate(history)

        # Gold recall
        gold = task.get("gold", set())
        gold_hits = len(set(history) & gold)
        recall = gold_hits / max(1, len(gold))

        # Semantic judge
        judge_res = self.judge.evaluate_trajectory(query, history)

        return {
            "policy": selector.inertia.name,
            "trajectory": history,
            "switching_rate": round(sw_rate, 4),
            "gold_recall": round(recall, 4),
            "mean_transition_justification": judge_res["mean_transition_justification"],
            "trajectory_efficiency_score": judge_res["trajectory_efficiency_score"],
            "thrashing_probability": judge_res["thrashing_probability"],
            "steps": step_logs,
        }

    def run_experiment(self, limit: Optional[int] = None) -> Dict[str, Any]:
        """Execute full experiment across all configured inertia policies and tasks."""
        start_time = time.time()
        tasks = self.load_tasks(limit=limit)
        policies = self.config.get("inertia_policies", [{"type": "none"}, {"type": "fixed"}])

        logger.info(f"Running Laya experiment: {len(tasks)} tasks x {len(policies)} policies")

        task_results = []
        policy_aggregates: Dict[str, Dict[str, List[float]]] = {}

        for p_cfg in policies:
            p_name = p_cfg.get("type", "unknown") if isinstance(p_cfg, dict) else str(p_cfg)
            policy_aggregates[p_name] = {
                "switching_rate": [],
                "gold_recall": [],
                "trajectory_len": [],
                "mean_transition_justification": [],
                "trajectory_efficiency_score": [],
                "thrashing_probability": [],
            }

        for task_idx, task in enumerate(tasks, 1):
            t_entry = {"task_id": task["id"], "query": task["query"], "policies": {}}
            for p_cfg in policies:
                p_name = p_cfg.get("type", "unknown") if isinstance(p_cfg, dict) else str(p_cfg)
                res = self.run_task_multi_step(task, p_cfg)
                t_entry["policies"][p_name] = res

                # Aggregate
                agg = policy_aggregates[p_name]
                agg["switching_rate"].append(res["switching_rate"])
                agg["gold_recall"].append(res["gold_recall"])
                agg["trajectory_len"].append(len(res["trajectory"]))
                agg["mean_transition_justification"].append(res["mean_transition_justification"])
                agg["trajectory_efficiency_score"].append(res["trajectory_efficiency_score"])
                agg["thrashing_probability"].append(res["thrashing_probability"])

            task_results.append(t_entry)

        # Compute summary averages
        summary = {}
        for p_name, metrics in policy_aggregates.items():
            n = max(1, len(metrics["switching_rate"]))
            summary[p_name] = {
                "tasks_count": n,
                "mean_switching_rate": round(sum(metrics["switching_rate"]) / n, 4),
                "mean_gold_recall": round(sum(metrics["gold_recall"]) / n, 4),
                "mean_trajectory_len": round(sum(metrics["trajectory_len"]) / n, 2),
                "mean_transition_justification": round(sum(metrics["mean_transition_justification"]) / n, 4),
                "mean_trajectory_score": round(sum(metrics["trajectory_efficiency_score"]) / n, 3),
                "mean_thrashing_probability": round(sum(metrics["thrashing_probability"]) / n, 4),
            }

        elapsed = time.time() - start_time
        return {
            "meta": {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "elapsed_seconds": round(elapsed, 2),
                "model_backend": self.client.active_backend,
                "model_checkpoint": self.client.checkpoint,
                "n_tasks": len(tasks),
                "policies": list(policy_aggregates.keys()),
            },
            "summary": summary,
            "tasks": task_results,
        }

    def export_results(self, results: Dict[str, Any], output_path: Optional[str] = None) -> str:
        """Export results to JSON and print/save TSV summary."""
        out_dir = self.output_cfg.get("dir", "results")
        os.makedirs(out_dir, exist_ok=True)

        if not output_path:
            ts = time.strftime("%Y%m%d_%H%M%S")
            output_path = os.path.join(out_dir, f"laya_experiment_{ts}.json")

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        # Also write a clean TSV summary
        tsv_path = output_path.rsplit(".", 1)[0] + ".tsv"
        with open(tsv_path, "w", encoding="utf-8") as f:
            headers = [
                "policy",
                "mean_switching_rate",
                "mean_gold_recall",
                "mean_traj_len",
                "mean_transition_justification",
                "mean_trajectory_score",
                "mean_thrashing_prob",
            ]
            f.write("\t".join(headers) + "\n")
            for p, metrics in results.get("summary", {}).items():
                row = [
                    p,
                    str(metrics["mean_switching_rate"]),
                    str(metrics["mean_gold_recall"]),
                    str(metrics["mean_trajectory_len"]),
                    str(metrics["mean_transition_justification"]),
                    str(metrics["mean_trajectory_score"]),
                    str(metrics["mean_thrashing_probability"]),
                ]
                f.write("\t".join(row) + "\n")

        logger.info(f"Results exported to {output_path} and {tsv_path}")
        return output_path
