"""Run config/metrics diff endpoint."""
import dataclasses
import json
import math
from fastapi import APIRouter, HTTPException

from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig

router = APIRouter(prefix="/api/sessions", tags=["run_diff"])
global_router = APIRouter(prefix="/api/runs", tags=["run_diff"])


def _get_run_store():
    from photondesk.main import _run_store
    if _run_store is None:
        raise RuntimeError("Run store not initialized")
    return _run_store


def _field_defaults(cls) -> dict:
    out = {}
    for f in dataclasses.fields(cls):
        if f.name.startswith("_"):
            continue
        if f.default is not dataclasses.MISSING:
            out[f.name] = f.default
        elif f.default_factory is not dataclasses.MISSING:
            out[f.name] = f.default_factory()
    return out


_PORTFOLIO_DEFAULTS = _field_defaults(PortfolioConfig)
_STRATEGY_DEFAULTS = _field_defaults(StrategyConfig)


def normalize_run_config(config):
    """Fill engine defaults so an absent or null field equals its default.

    Guided configs carry explicit defaults (``position_mode: orders``,
    ``python_parameters: {}``) while PTS-parsed configs omit them; without
    this a Guided -> Source round trip
    shows changes that do not change the run.
    """
    if not isinstance(config, dict):
        return config

    def fill(defaults: dict, d: dict) -> dict:
        # An empty string is no value too (a target strategy's unused entry_setup).
        return {**defaults, **{k: v for k, v in d.items() if v is not None and v != ""}}

    out = fill(_PORTFOLIO_DEFAULTS, config)
    out.pop("created_at", None)
    out.pop("updated_at", None)
    out["strategies"] = [
        _drop_target_unused(fill(_STRATEGY_DEFAULTS, s)) if isinstance(s, dict) else s
        for s in out.get("strategies") or []
    ]
    return out


# Target-mode strategies size from quantity_expr; these fields do not reach the run
# (the validator refuses side and max_positions, and PTS does not write them).
_TARGET_UNUSED = ("side", "max_positions", "quantity")


def _drop_target_unused(strategy: dict) -> dict:
    if str(strategy.get("position_mode") or "").lower() == "target":
        for key in _TARGET_UNUSED:
            strategy.pop(key, None)
    return strategy


def config_diff(config_a, config_b) -> list[dict]:
    return _flat_diff(normalize_run_config(config_a), normalize_run_config(config_b))


def _diff_lists(la: list, lb: list, prefix: str) -> list[dict]:
    """Diff two lists of dicts by matching on 'name' key or index, then recurse."""
    if not la or not lb or not isinstance(la[0], dict) or not isinstance(lb[0], dict):
        if json.dumps(la, sort_keys=True) != json.dumps(lb, sort_keys=True):
            return [{"key": prefix, "run_a": la, "run_b": lb}]
        return []
    # Match by 'name' if available, else by index
    by_name = all(isinstance(d, dict) and "name" in d for d in la + lb)
    diffs: list[dict] = []
    if by_name:
        names_a = {d["name"]: d for d in la}
        names_b = {d["name"]: d for d in lb}
        for name in sorted(set(names_a) | set(names_b)):
            item_prefix = f"{prefix}[{name}]"
            if name not in names_a:
                diffs.append({"key": item_prefix, "run_a": None, "run_b": "(added)"})
            elif name not in names_b:
                diffs.append({"key": item_prefix, "run_a": "(removed)", "run_b": None})
            else:
                diffs.extend(_flat_diff(names_a[name], names_b[name], item_prefix))
    else:
        for i in range(max(len(la), len(lb))):
            item_prefix = f"{prefix}[{i}]"
            if i >= len(la):
                diffs.append({"key": item_prefix, "run_a": None, "run_b": lb[i]})
            elif i >= len(lb):
                diffs.append({"key": item_prefix, "run_a": la[i], "run_b": None})
            elif isinstance(la[i], dict) and isinstance(lb[i], dict):
                diffs.extend(_flat_diff(la[i], lb[i], item_prefix))
            elif la[i] != lb[i]:
                diffs.append({"key": item_prefix, "run_a": la[i], "run_b": lb[i]})
    return diffs


def _flat_diff(a: dict | None, b: dict | None, prefix: str = "") -> list[dict]:
    """Compute flat key-level diffs between two dicts."""
    a = a or {}
    b = b or {}
    diffs: list[dict] = []
    all_keys = sorted(set(list(a.keys()) + list(b.keys())))
    for key in all_keys:
        full_key = f"{prefix}.{key}" if prefix else key
        va = a.get(key)
        vb = b.get(key)
        if isinstance(va, dict) and isinstance(vb, dict):
            diffs.extend(_flat_diff(va, vb, full_key))
        elif isinstance(va, list) and isinstance(vb, list):
            diffs.extend(_diff_lists(va, vb, full_key))
        elif va != vb:
            diffs.append({"key": full_key, "run_a": va, "run_b": vb})
    return diffs


def _build_metrics_diff(metrics_a: dict, metrics_b: dict) -> dict:
    """Build a strict-JSON-safe metric comparison.

    Undefined metrics are represented as ``null`` on the wire. This preserves
    the distinction between a real zero and an unavailable metric while keeping
    every API response valid JSON.
    """
    result = {}
    for key in sorted(set(metrics_a) | set(metrics_b)):
        raw_a = metrics_a.get(key)
        raw_b = metrics_b.get(key)
        value_a = None if isinstance(raw_a, float) and not math.isfinite(raw_a) else raw_a
        value_b = None if isinstance(raw_b, float) and not math.isfinite(raw_b) else raw_b
        delta = None
        if (
            isinstance(value_a, (int, float))
            and isinstance(value_b, (int, float))
            and math.isfinite(float(value_a))
            and math.isfinite(float(value_b))
        ):
            delta = round(value_b - value_a, 6)
        result[key] = {"run_a": value_a, "run_b": value_b, "delta": delta}
    return result


@router.get("/{session_id}/runs/{run_a_id}/diff/{run_b_id}")
def diff_runs(session_id: str, run_a_id: str, run_b_id: str):
    """Compare two runs' configs and metrics."""
    store = _get_run_store()
    run_a = store.get(run_a_id)
    run_b = store.get(run_b_id)

    if run_a is None or run_a.session_id != session_id:
        raise HTTPException(status_code=404, detail=f"Run {run_a_id} not found")
    if run_b is None or run_b.session_id != session_id:
        raise HTTPException(status_code=404, detail=f"Run {run_b_id} not found")

    metrics_a = run_a.metrics or {}
    metrics_b = run_b.metrics or {}
    metrics_diff = _build_metrics_diff(metrics_a, metrics_b)

    return {
        "run_a_id": run_a_id,
        "run_b_id": run_b_id,
        "run_a_number": run_a.run_number,
        "run_b_number": run_b.run_number,
        "metrics_diff": metrics_diff,
        "config_diff": config_diff(run_a.portfolio_config, run_b.portfolio_config),
    }


@global_router.get("/{run_a_id}/diff/{run_b_id}")
def diff_runs_global(run_a_id: str, run_b_id: str):
    """Compare two runs regardless of session."""
    store = _get_run_store()
    run_a = store.get(run_a_id)
    run_b = store.get(run_b_id)

    if run_a is None:
        raise HTTPException(status_code=404, detail=f"Run {run_a_id} not found")
    if run_b is None:
        raise HTTPException(status_code=404, detail=f"Run {run_b_id} not found")

    metrics_a = run_a.metrics or {}
    metrics_b = run_b.metrics or {}
    metrics_diff = _build_metrics_diff(metrics_a, metrics_b)

    return {
        "run_a_id": run_a_id,
        "run_b_id": run_b_id,
        "run_a_number": run_a.run_number,
        "run_b_number": run_b.run_number,
        "metrics_diff": metrics_diff,
        "config_diff": config_diff(run_a.portfolio_config, run_b.portfolio_config),
    }
