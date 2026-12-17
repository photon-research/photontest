"""Read-only stability diagnostics for an existing walk-forward result."""
from __future__ import annotations

import math

import numpy as np

from .reporting import _jsonable
from .walk_forward import WFOResult


def wfo_stability_report(result: WFOResult) -> dict:
    """Summarize winner drift, churn, stored WFE values, and window statuses.

    This is pure post-processing: it neither re-runs the engine nor requires the
    optional candidate-OOS capture used by the overfitting gate.
    """
    ok_window_indices = [int(window.index) for window in result.windows if window.status == "ok"]
    history = [
        {str(key): _jsonable(value) for key, value in config.items()}
        for config in (result.param_history or [])
    ]
    indexed_history = list(zip(ok_window_indices, history))

    axes = sorted({key for _, config in indexed_history for key in config})
    parameter_drift = {
        key: [
            {"window_index": window_index, "value": config.get(key)}
            for window_index, config in indexed_history
        ]
        for key in axes
    }

    comparisons = max(len(history) - 1, 0)
    changes = sum(left != right for left, right in zip(history, history[1:]))
    churn_rate = changes / comparisons if comparisons else None

    per_window_wfe = []
    wfe_values = []
    for window in result.windows:
        value = getattr(window, "wfe", None)
        if value is None:
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(numeric):
            continue
        safe_value = _jsonable(numeric)
        per_window_wfe.append({"window_index": int(window.index), "wfe": safe_value})
        wfe_values.append(numeric)

    if wfe_values:
        q1, median, q3 = np.percentile(wfe_values, [25, 50, 75])
        wfe_distribution = {
            "per_window": per_window_wfe,
            "median": _jsonable(median),
            "q1": _jsonable(q1),
            "q3": _jsonable(q3),
            "iqr": _jsonable(q3 - q1),
        }
    else:
        wfe_distribution = {
            "per_window": [],
            "median": None,
            "q1": None,
            "q3": None,
            "iqr": None,
        }

    status_counts: dict[str, int] = {}
    for window in result.windows:
        status = str(window.status)
        status_counts[status] = status_counts.get(status, 0) + 1

    return {
        "parameter_drift": parameter_drift,
        "winner_churn": {
            "changes": int(changes),
            "comparisons": int(comparisons),
            "rate": _jsonable(churn_rate),
        },
        "wfe_distribution": wfe_distribution,
        "window_status_counts": status_counts,
    }
