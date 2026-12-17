from photondesk.services.walk_forward import _serialize_wfo
from photontest.research.walk_forward import WFOResult, WFOWindow


def test_true_wfo_backend_payload_includes_stability_report():
    window = WFOWindow(
        index=1,
        is_date_range=("2025-01-01", "2025-06-30"),
        oos_date_range=("2025-07-01", "2025-09-30"),
        best_config={"lookback": 20},
        is_objective=1.0,
        n_is_trials=2,
        oos_equity=[100.0, 105.0],
        oos_dates=["2025-07-01", "2025-09-30"],
        oos_return=0.05,
        status="ok",
        wfe=0.75,
    )
    result = WFOResult(
        windows=[window],
        param_history=[{"lookback": 20}],
        oos_equity=[100.0, 105.0],
        oos_dates=window.oos_dates,
        n_windows=1,
        anchored=True,
    )

    payload = _serialize_wfo(result)

    assert payload["stability"]["parameter_drift"]["lookback"] == [
        {"window_index": 1, "value": 20}
    ]
    assert payload["stability"]["winner_churn"]["rate"] is None
    assert payload["stability"]["wfe_distribution"]["median"] == 0.75
    assert payload["stability"]["window_status_counts"] == {"ok": 1}
