#!/usr/bin/env bash
# Independent ToolBench baseline pipeline; does not launch or mutate BFCL runs.
set -euo pipefail
TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$TASK_ROOT"
PYTHON="${BASELINE_PYTHON:-$TASK_ROOT/standalone/laya/.venv/bin/python}"
CONFIG="${BASELINE_CONFIG:-$TASK_ROOT/configs/strong_baseline.json}"
OUTPUT="${BASELINE_OUTPUT:-$TASK_ROOT/results/strong_baseline_bge_m3}"
STAGE="${1:-resume}"
if [[ "$STAGE" == "--help" || "$STAGE" == "-h" ]]; then
    cat <<'HELP'
Usage: bash baseline_run.sh [resume|prepare|preflight|a0|dense|hybrid|a3|a4|report|status|test]
Default resume: prepare -> A0 import/compute -> dense -> hybrid -> A3 -> A4 -> report.
Only missing query/pair/document chunks are inferred. Frozen source/config/code required.
Dense: Ollama bge-m3:latest. A3: pinned local MiniLM FP64. A4: LAYA pairwise choice2.
Overrides: BASELINE_PYTHON, BASELINE_CONFIG, BASELINE_OUTPUT.
BFCL has its separate run.sh entry. Historical BM25-only A3/A4 are not reused here.
HELP
    exit 0
fi
if [[ ! -x "$PYTHON" ]]; then echo "Missing Python: $PYTHON" >&2; exit 2; fi
if [[ "$STAGE" == "test" ]]; then
    "$PYTHON" tests/test_strong_baseline.py
    exec "$PYTHON" tests/test_strong_baseline_resume.py
fi
case "$STAGE" in resume|prepare|preflight|a0|dense|hybrid|a3|a4|report|status) ;;
    *) echo "Unknown stage: $STAGE" >&2; exit 2 ;;
esac
mkdir -p "$OUTPUT/logs"
run_stage() {
    "$PYTHON" -m standalone.strong_baseline.run "$1" --config "$CONFIG" --output "$OUTPUT" \
        2>&1 | tee -a "$OUTPUT/logs/$1.log"
}
finish() {
    local code=$?
    trap - EXIT
    "$PYTHON" -m standalone.strong_baseline.run report --config "$CONFIG" --output "$OUTPUT" || true
    exit "$code"
}
trap finish EXIT
if [[ "$STAGE" == "resume" ]]; then
    for stage in prepare a0 dense hybrid a3 a4; do run_stage "$stage"; done
else
    run_stage "$STAGE"
fi
