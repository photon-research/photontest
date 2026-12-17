import json

import numpy as np
import pytest

from photontest.research.walk_forward import WFOResult, WFOWindow
from photontest.research.wfo_report import wfo_stability_report


def _window(index, status, config, wfe):
    return WFOWindow(
        index=index,
        is_date_range=(f"is-{index}-a", f"is-{index}-b"),
        oos_date_range=(f"oos-{index}-a", f"oos-{index}-b"),
        best_config=config,
        is_objective=1.0 if status == "ok" else None,
        n_is_trials=3,
        oos_equity=[],
        oos_dates=[],
        oos_return=0.1 if status == "ok" else None,
        status=status,
        wfe=wfe,
    )


def test_wfo_stability_report_summarizes_drift_churn_wfe_and_statuses():
    windows = [
        _window(1, "ok", {"lookback": np.int64(10), "side": "long"}, np.float64(0.5)),
        _window(2, "empty_oos", None, None),
        _window(3, "ok", {"lookback": 20, "side": "long"}, 0.8),
        _window(4, "ok", {"lookback": 20, "side": "short"}, 1.1),
    ]
    result = WFOResult(
        windows=windows,
        param_history=[windows[0].best_config, windows[2].best_config, windows[3].best_config],
        oos_equity=[],
        oos_dates=[],
        n_windows=4,
        anchored=False,
        windows_used=[
            {"is_idx": (0, 9), "oos_idx": (10, 14)},
            {"is_idx": (5, 14), "oos_idx": (15, 19)},
            {"is_idx": (10, 19), "oos_idx": (20, 24)},
            {"is_idx": (15, 24), "oos_idx": (25, 29)},
        ],
    )

    report = wfo_stability_report(result)

    assert report["parameter_drift"] == {
        "lookback": [
            {"window_index": 1, "value": 10},
            {"window_index": 3, "value": 20},
            {"window_index": 4, "value": 20},
        ],
        "side": [
            {"window_index": 1, "value": "long"},
            {"window_index": 3, "value": "long"},
            {"window_index": 4, "value": "short"},
        ],
    }
    assert report["winner_churn"] == {"changes": 2, "comparisons": 2, "rate": 1.0}
    distribution = report["wfe_distribution"]
    assert distribution["per_window"] == [
        {"window_index": 1, "wfe": 0.5},
        {"window_index": 3, "wfe": 0.8},
        {"window_index": 4, "wfe": 1.1},
    ]
    assert distribution["median"] == pytest.approx(0.8)
    assert distribution["q1"] == pytest.approx(0.65)
    assert distribution["q3"] == pytest.approx(0.95)
    assert distribution["iqr"] == pytest.approx(0.3)
    assert report["window_status_counts"] == {"ok": 3, "empty_oos": 1}
    assert json.loads(json.dumps(report)) == report
