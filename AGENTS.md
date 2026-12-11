# Tool Selection Stability

This is the thesis reviewer repository. Start with [README.md](README.md) for the research questions and methods. Run commands from this repository's root with Python 3.10 or newer. Check the interpreter version before using `python3`.

## Review a claim

1. Read the linked result page. Identify the comparison, evaluation unit, and denominator.
2. Run `python3 scripts/verify_results.py <result-id>` using the ID below. Omit the ID to check all groups. The script requires a digest for each packaged input, compares results with the documented reference values, and prints the statistics as JSON.
3. Cite the result page and relevant artifact or implementation. State which quantities were recomputed and which came from saved evaluations. These are development results. The manifest's `artifact_sha256` identifies bundled files. Its `source_sha256` records historical inputs, some of which require external data or the original run archive.

| Research question | Result ID and evidence page | Main experiment entry |
| --- | --- | --- |
| RQ1 · ToolBench initial retrieval and reranking | [`toolbench-retrieval`](docs/results/toolbench-retrieval.md) | [Baseline](standalone/strong_baseline/run.py), [A5 Decider](standalone/strong_baseline/decider_local.py) |
| RQ2 · BFCL graph replacement at fixed states | [`bfcl-graph-fixed-state`](docs/results/bfcl-graph-fixed-state.md) | [Fixed-state replay](standalone/bfcl_expanded/graph_fixed_state.py), [rank gate](standalone/bfcl_expanded/graph_rank_gate.py) |
| RQ3 · BFCL closed-loop candidate budget | [`bfcl-candidate-budget`](docs/results/bfcl-candidate-budget.md) | [128-tool closed loop](standalone/bfcl_expanded/gemma31b_full.py) |
| RQ4 · Historical tool-call sequence | [`bfcl-history-sequence`](docs/results/bfcl-history-sequence.md) | 1211 archived pilot and formal design described on the result page |
| RQ4 · Synthetic fixed-reuse baseline | [`synthetic-inertia`](docs/results/synthetic-inertia.md) | [Closed-loop harness](standalone/harness/worker.py), [inertia rules](standalone/laya/experiment.py) |

Use the runners above for thesis methods. For the 1206 fixed-state and 1209 closed-loop graph comparisons, use [`bfcl-recent-graph`](docs/results/bfcl-recent-graph.md). Some modules in `src/tool_stability/` are framework sketches with historical `SOURCE:` references. Keep fixed-state coverage, benchmark task success, and synthetic sandbox outcomes distinct.

## Run a check

Use these offline commands for a small smoke test and assertions. The mock smoke writes JSON and TSV under `results/`.

```sh
python3 scripts/run_laya_pipeline.py --dataset synthetic --backend mock --limit 2 --output results/mock-smoke.json
python3 tests/test_inertia.py
python3 tests/test_laya_pipeline.py
```

- **Reproduce a full experiment** when requested. Read [docs/reproduction.md](docs/reproduction.md) for required inputs and stages. Use an explicit stage and a separate output directory. Some launchers default to inference when the stage is omitted.
- **Connect a model or API** when requested. Read [docs/model-backends.md](docs/model-backends.md) for the model revision, endpoint contract, credentials and preflight. Keep credentials in the local environment and treat saved model responses as experiment data.
- **Change a method or metric** using the result page and corresponding runner as references. Preserve the candidate budget, tie-breaking, score scale and planned versus completed denominators unless the requested change calls for a different definition. Write new runs under `results/` and tie any update to `artifacts/` to a documented source batch.
