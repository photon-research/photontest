"""Lazy resolver for the headless research core. Keeps photontest imports out of module scope so the
backend boots/tests without photontest installed (same contract as run_manager._import_adapter).

The import is deferred until the resolver is called so the backend can still
boot in environments without the optional core package."""
from __future__ import annotations
import importlib
from types import SimpleNamespace


def _collect(prefix: str) -> SimpleNamespace:
    opt = importlib.import_module(f"{prefix}.optimizer")
    wf = importlib.import_module(f"{prefix}.walk_forward")
    pa = importlib.import_module(f"{prefix}.portfolio_adapter")
    return SimpleNamespace(
        optimize=opt.optimize,
        walk_forward_optimize=wf.walk_forward_optimize,
        cross_validated_optimize=wf.cross_validated_optimize,
        make_build_fn=pa.make_build_fn,
        validate_param_space=pa.validate_param_space,
        serialize_optimize_result=pa.serialize_optimize_result,
        serialize_wfo_result=pa.serialize_wfo_result,
    )


def import_research() -> SimpleNamespace:
    return _collect("photontest.research")
