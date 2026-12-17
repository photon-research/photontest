"""§5.1 IS/OOS-grouped serialization — the hard project convention, in one place."""
from __future__ import annotations

import pytest

from photontest.research.reporting import is_oos_metrics, serialize_for_gui


def test_is_oos_groups_by_metric():
    out = is_oos_metrics({"Sharpe": 1.2, "MAR": 0.8, "MaxDD": -0.3},
                         {"Sharpe": 0.4, "MAR": 0.1, "MaxDD": -0.5})
    assert out == {"Sharpe": {"is": 1.2, "oos": 0.4},
                   "MAR": {"is": 0.8, "oos": 0.1},
                   "MaxDD": {"is": -0.3, "oos": -0.5}}


def test_missing_metric_becomes_none():
    out = is_oos_metrics({"Sharpe": 1.0}, {"MAR": 0.2})
    assert out["Sharpe"] == {"is": 1.0, "oos": None}
    assert out["MAR"] == {"is": None, "oos": 0.2}


def test_serialize_for_gui_is_json_safe_and_downsamples_equity():
    import numpy as np
    payload = serialize_for_gui(
        is_metrics={"Sharpe": np.float64(1.5)},
        oos_metrics={"Sharpe": float("nan")},
        equity=[100.0 + i for i in range(5000)], max_equity_points=100)
    assert payload["metrics"]["Sharpe"] == {"is": 1.5, "oos": None}   # NaN -> None
    assert len(payload["equity"]) <= 100
    import json
    json.dumps(payload)   # must not raise


def test_wfo_serializer_emits_full_is_oos_metric_pairs_and_wfe():
    # The REAL serializer over a WFOResult (Task 9a fields) must group FULL metrics per window,
    # not just the objective — and surface per-window + mean WFE.
    import json
    from photontest.research.walk_forward import WFOWindow, WFOResult
    from photontest.research.portfolio_adapter import serialize_wfo_result
    w = WFOWindow(
        index=0, is_date_range=(None, None), oos_date_range=(None, None),
        best_config={"q": 0.5}, is_objective=1.3, n_is_trials=4,
        oos_equity=[100.0, 101.0, 102.0], oos_dates=[None, None, None], oos_return=0.02,
        status="ok", is_metrics={"Sharpe": 1.3, "MAR": 0.9, "MaxDD": -0.2},
        oos_metrics={"Sharpe": 0.7, "MAR": 0.3, "MaxDD": -0.4}, wfe=0.54)
    wfo = WFOResult(windows=[w], param_history=[{"q": 0.5}], oos_equity=[100.0, 102.0],
                    oos_dates=[None, None], n_windows=1, anchored=True, mean_wfe=0.54)
    out = serialize_wfo_result(wfo)
    win = out["windows"][0]
    # full metric pairs, grouped by metric — Sharpe AND MAR AND MaxDD, each with is+oos.
    assert win["is_oos"]["Sharpe"] == {"is": 1.3, "oos": 0.7}
    assert win["is_oos"]["MAR"] == {"is": 0.9, "oos": 0.3}
    assert win["is_oos"]["MaxDD"] == {"is": -0.2, "oos": -0.4}
    assert win["wfe"] == pytest.approx(0.54)
    assert out["mean_wfe"] == pytest.approx(0.54)
    json.dumps(out)   # JSON-safe
