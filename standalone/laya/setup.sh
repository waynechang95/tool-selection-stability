#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${LAYA_PYTHON:-$(command -v python3.12 || command -v python3)}"
export PIP_CACHE_DIR="$ROOT/.cache/pip"
"$PYTHON" -c 'import sys; assert sys.version_info >= (3, 10), "Python >=3.10 required"'
"$PYTHON" -m venv "$ROOT/.venv"
"$ROOT/.venv/bin/python" -m pip install --upgrade pip
"$ROOT/.venv/bin/python" -m pip install -r "$ROOT/requirements.txt"
"$ROOT/.venv/bin/python" -m pip check
"$ROOT/.venv/bin/python" -m pip freeze > "$ROOT/requirements.resolved.txt"
"$ROOT/.venv/bin/python" "$ROOT/pipeline.py" doctor
