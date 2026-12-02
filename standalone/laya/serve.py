#!/usr/bin/env python3
"""Serve the downloaded English Laya checkpoint on localhost, without auto routing."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from pipeline import ROOT, manifest_path, read_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.json")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    config = read_json(args.config)
    model = config["model"]
    if model.get("subfolder"):
        parser.error("This English-only service requires model.subfolder=null")
    resolved = read_json(manifest_path(model))
    model_path = Path(resolved["path"])
    if not (model_path / "rl_agent_config.json").is_file():
        parser.error("Local checkpoint missing; run download first")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    import uvicorn
    from laya import Router
    from laya.mcp.device import agent_device, router_agent
    from laya.serve import create_app

    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    torch.manual_seed(model["seed"])
    router = Router(models={"english": str(model_path)}, device=args.device,
                    default="english", lang_guess="en", vega=False, max_loaded=1)
    # Router normally registers three checkpoints. Restrict this local service to
    # the one downloaded model and disable the optional Vega lane explicitly.
    router.models = {"english": str(model_path)}
    router.preload(["english"])
    actual = agent_device(router_agent(router, "english"))
    if actual != args.device:
        raise RuntimeError(f"Requested {args.device}, got {actual}")
    print(f"Loaded revision {resolved['resolved_revision']} on {actual}", flush=True)
    uvicorn.run(create_app(router=router), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
