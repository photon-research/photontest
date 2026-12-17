"""§5.1 IS/OOS-grouped serialization helpers — the hard project convention, in one place.

§5.1 is a hard project rule: every serializer that surfaces IS and OOS stats must present them
**grouped by metric** as ``{"Sharpe": {"is": .., "oos": ..}}`` (NOT two separate metric dicts the
consumer has to re-pair). This module centralizes that grouping so the WFO/optimize serializers in
:mod:`photontest.research.portfolio_adapter` and any GUI payload builder share one implementation.

``_jsonable`` lives here (not in ``portfolio_adapter``) so this low-level module has no dependency on
the adapter; the adapter imports it back from here, avoiding an import cycle.
"""
from __future__ import annotations

import math
from typing import Optional


def _jsonable(v):
    """Coerce numpy/None/non-finite scalars to JSON-safe Python values.

    None stays None; bool/int/str pass through; anything float-coercible becomes a float (non-finite
    -> None so ``json.dumps`` never emits ``NaN``/``Infinity``); everything else becomes ``str(v)``."""
    if v is None:
        return None
    if isinstance(v, (bool, int, str)):
        return v
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(f):
        return None
    return f


def is_oos_metrics(is_result, oos_result) -> dict:
    """Group two metric dicts by metric name into the §5.1 ``{metric: {"is": .., "oos": ..}}`` shape.

    The key set is the union of both inputs; a metric missing from one side is ``None`` there. Values
    are passed through :func:`_jsonable` so the result is JSON-safe (numpy scalars coerced, NaN/Inf ->
    None). Either argument may be ``None`` (treated as an empty dict)."""
    is_result = is_result or {}
    oos_result = oos_result or {}
    keys = list(is_result.keys()) + [k for k in oos_result if k not in is_result]
    return {
        m: {"is": _jsonable(is_result.get(m)), "oos": _jsonable(oos_result.get(m))}
        for m in keys
    }


def sample_metrics(full_result=None, is_result=None, oos_result=None) -> dict:
    """Group metrics without inventing a sample role for unsuffixed full-run values."""
    full_result = full_result or {}
    is_result = is_result or {}
    oos_result = oos_result or {}
    keys = list(full_result)
    keys += [key for key in is_result if key not in full_result]
    keys += [key for key in oos_result if key not in full_result and key not in is_result]
    return {
        metric: {
            "full": _jsonable(full_result.get(metric)),
            "is": _jsonable(is_result.get(metric)),
            "oos": _jsonable(oos_result.get(metric)),
        }
        for metric in keys
    }


def serialize_for_gui(
    *,
    is_metrics,
    oos_metrics,
    equity: Optional[list] = None,
    max_equity_points: int = 2000,
) -> dict:
    """JSON-safe GUI payload: §5.1 IS/OOS-grouped metrics plus an optional down-sampled equity curve.

    ``metrics`` is :func:`is_oos_metrics` over the two inputs. ``equity`` (when given) is strided down
    to at most ``max_equity_points`` points (same stride rule as ``serialize_wfo_result``) and each
    point is made JSON-safe; an absent/empty curve yields ``[]``."""
    eq = list(equity or [])
    if len(eq) > max_equity_points and max_equity_points > 0:
        step = math.ceil(len(eq) / max_equity_points)
        eq_out = [_jsonable(x) for x in eq[::step]]
    else:
        eq_out = [_jsonable(x) for x in eq]
    return {
        "metrics": is_oos_metrics(is_metrics, oos_metrics),
        "equity": eq_out,
    }
