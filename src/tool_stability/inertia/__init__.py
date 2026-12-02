"""Invocation-inertia controllers. `make_inertia(cfg)` builds one from config."""
from .base import InertiaController, normalize
from .none import NoInertia
from .fixed import FixedInertia
from .margin import SwitchingMargin
from .adaptive import AdaptiveInertia
from .graph_aware import (GraphAwareInertia, chain_transition_provider,
                          neo4j_transition_provider)

_REGISTRY = {
    "none": NoInertia,
    "fixed": FixedInertia,
    "margin": SwitchingMargin,
    "adaptive": AdaptiveInertia,
    "graph_aware": GraphAwareInertia,
}


def make_inertia(cfg: dict | str | None) -> InertiaController:
    """cfg: {"type": "fixed", "strength": 0.3, ...} or a bare type string."""
    if cfg is None:
        return NoInertia()
    if isinstance(cfg, str):
        cfg = {"type": cfg}
    kind = cfg.get("type", "none")
    kwargs = {k: v for k, v in cfg.items() if k != "type"}
    cls = _REGISTRY.get(kind)
    if cls is None:
        raise ValueError(f"unknown inertia type: {kind!r} (have {list(_REGISTRY)})")
    return cls(**kwargs)


__all__ = ["InertiaController", "normalize", "NoInertia", "FixedInertia",
           "SwitchingMargin", "AdaptiveInertia", "GraphAwareInertia",
           "chain_transition_provider", "neo4j_transition_provider", "make_inertia"]
