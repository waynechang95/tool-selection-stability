#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
    echo "Missing isolated environment. Run: bash $ROOT/setup.sh" >&2
    exit 1
fi
exec "$ROOT/.venv/bin/python" "$ROOT/pipeline.py" "$@"
