"""Offline public managed pipeline, including tracker identity and saved results."""

import numpy as np
import pytest

from photontest.app_services.adapters.photontest_adapter import run_full_backtest
from photontest.app_services.domain.models import ResultModel, RunSpec
from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
from tests.test_scheduled_market_execution import _end_labeled_hourly_frame


@pytest.mark.parametrize("benchmark", [False, True])
@pytest.mark.parametrize("authoring", ["python", "rts"])
def test_managed_csv_mixed_tracker_preserves_account_and_serialized_identity(tmp_path, authoring, benchmark, monkeypatch):
    if benchmark:
        import pandas as pd
        import sys
        from types import SimpleNamespace
        prices = pd.DataFrame({"Close": [100., 110., 120.]},
                              index=pd.date_range("2025-01-06", periods=3))
        monkeypatch.setitem(sys.modules, "yfinance", SimpleNamespace(download=lambda *a, **k: prices))
    path = tmp_path / "hourly.csv"
    frame = _end_labeled_hourly_frame().reset_index().rename(columns={
        "O": "open", "H": "high", "L": "low", "C": "close", "V": "volume",
    })
    frame.to_csv(path, index=False)
    metadata = {"SYNTH": {"price_currency": "USD", "point_value": 1}}
    real = StrategyConfig(name="Hourly", side="long", decision_timeframe="1h",
                          entry_setup="C > 0", exit_rule="BarsHeld >= 1",
                          qty_type="shares", quantity=1.)
    tracker = StrategyConfig(name="DailyTracker", side="long", decision_timeframe="1d",
                             entry_setup="C > 0", exit_rule="False", is_tracker=True,
                             qty_type="shares", quantity=1.)

    baseline_strategies = [real]
    combined_strategies = [real, tracker]
    imported_options = {}
    if authoring == "rts":
        from photontest.rts_import import import_rts
        script = tmp_path / "mixed.rts"
        script.write_text("""Settings:
    BarSize: Hourly
Template: Common
    Side: Long
    QtyType: Shares
    Quantity: 1
    EntrySetup: C > 0
    ExitRule: BarsHeld >= 1
Strategy: Hourly
    Using: Common
    BarSize: Hourly
Strategy: Daily
    Using: Common
    BarSize: Daily
    Tracker: Visible
""", encoding="utf-8")
        imported, notes = import_rts(script)
        assert not [note for note in notes if note.level == "error"]
        combined_strategies = [StrategyConfig.from_dict(row) for row in imported["strategies"]]
        baseline_strategies = [row for row in combined_strategies if not row.is_tracker]
        tracker = next(row for row in combined_strategies if row.is_tracker)
        assert tracker.name == "Daily_track"
        assert len(combined_strategies) == 3
        imported_options = imported.get("engine_options", {})

    def execute(strategies):
        config = PortfolioConfig(name="MixedTrackers", initial_capital=100000.,
                                 account_model="usd_cash_equities", data_source=str(path),
                                 start_date="2025-01-06", end_date="2025-01-08",
                                 benchmark_source="yfinance:SPY" if benchmark else None,
                                 engine_options={**imported_options, "instrument_metadata_by_symbol": metadata},
                                 strategies=strategies)
        # Exercise the same saved configuration representation used by managed callers.
        options = {**imported_options, "use_portfolio_config": True, "portfolio_config_json": config.to_json(),
                   "timeframe": "1h", "flexdata_timeframe": "1h", "bar_label": "end",
                   "bars_per_session": 2, "time_index_guard": "off", "liquidate_on_end": True,
                   "instrument_metadata_by_symbol": metadata}
        spec = RunSpec(config.name, str(path), config.start_date, config.end_date,
                       initial_capital=100000., engine_options=options)
        return run_full_backtest("mixed-tracker-managed-test", spec)

    baseline = execute(baseline_strategies)
    together = execute(combined_strategies)
    np.testing.assert_array_equal(together.equity_curves["Combined"], baseline.equity_curves["Combined"])
    for key in ("Trades", "NetProfit", "PctWins"):
        assert together.portfolio_metrics[key] == baseline.portfolio_metrics[key]
    real_trades = [trade for trade in together.trades if trade["account_participating"]]
    tracker_trades = [trade for trade in together.trades if trade["is_tracker"]]
    assert len(real_trades) == len(baseline.trades)
    assert tracker_trades
    assert all(trade["strategy"] == tracker.name and not trade["account_participating"]
               for trade in tracker_trades)
    restored = ResultModel.from_persisted_json(together.to_persisted_json())
    assert restored.trades == together.trades
    assert restored.equity_dates == together.equity_dates
    assert restored.temporal_contract == together.temporal_contract
    assert restored.benchmark_metrics == together.benchmark_metrics
    if benchmark:
        assert together.benchmark_metrics["status"] == "available"
        assert together.benchmark_metrics == baseline.benchmark_metrics
    else:
        assert together.benchmark_metrics is None
