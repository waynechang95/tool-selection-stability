"""src/tool_stability/registry/loaders/benchmark.py — Load tools from BFCL.

STATUS: DONE
- bfcl_tool_classes(func_source_dir): authoritative {method_name: {ClassName}} map,
  parsed from BFCL multi_turn func_source_code/*.py. Class names match the datasets'
  `involved_classes` exactly (e.g. TwitterAPI, GorillaFileSystem), unlike func_doc
  filenames (snake_case, and posting_api.json -> TwitterAPI). Feeds BackendRelevanceGate.
"""
from __future__ import annotations

import glob
import os
import re

_CLASS = re.compile(r"^class\s+([A-Za-z_]\w*)")
_DEF = re.compile(r"^(\s+)def\s+([A-Za-z_]\w*)\s*\(")


def bfcl_tool_classes(func_source_dir: str) -> dict[str, set[str]]:
    """Parse every class in func_source_code/*.py and map each public method name
    to its owning class(es). Skips dunder / private (_-prefixed) methods."""
    out: dict[str, set[str]] = {}
    for path in glob.glob(os.path.join(func_source_dir, "*.py")):
        cur = None
        for line in open(path):
            m = _CLASS.match(line)
            if m:
                cur = m.group(1)
                continue
            d = _DEF.match(line)
            if d and cur:
                method = d.group(2)
                if method.startswith("_"):
                    continue
                out.setdefault(method, set()).add(cur)
    return out
