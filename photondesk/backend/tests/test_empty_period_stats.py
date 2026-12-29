"""Empty trade samples serialize as blank statistics in every period mode."""
import pytest

from .test_compare_api import _completed_run, client, stores


@pytest.mark.asyncio
@pytest.mark.parametrize("period_request", [
    {"period": "year"},
    {"period": "is", "split_date": "2020-01-05"},
    {"period": "oos", "split_date": "2022-01-01"},
])
async def test_empty_period_trade_statistics_are_blank(client, stores, period_request):
    run, _, _ = _completed_run(*stores)
    response = await client.post("/api/stats", json={"run_ids": [run.id], **period_request})
    assert response.status_code == 200
    rows = [row for row in response.json()["rows"] if row["metrics"]["Trades"] == 0]
    assert rows
    for row in rows:
        metrics = row["metrics"]
        assert metrics["Trades"] == metrics["Trades_per_year"] == 0
        for key in ("PctWins", "Expectancy", "Expectancy_1Y", "AvgWin", "AvgLoss",
                    "WinLen", "LossLen", "ProfitFactor", "TharpSQN", "MAE", "MFE"):
            assert metrics[key] is None, key
            assert row["metric_states"][key]["status"] == "unavailable"
        assert metrics["NetProfit"] is not None


def test_a_period_shows_no_interest_number_of_the_whole_run(stores):
    from photondesk.services.run_stats import compute_window_metrics

    run, _, _ = _completed_run(*stores)
    run.metrics.update(Interest=1234.0, SharpeAboveInterest=0.5)  # a run with IdleCash
    metrics = compute_window_metrics(run, "2021-01-01", "2021-12-31")["metrics"]
    assert metrics["Sharpe"] is not None and not {"Interest", "SharpeAboveInterest"} & set(metrics)
