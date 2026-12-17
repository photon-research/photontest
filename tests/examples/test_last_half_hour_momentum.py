"""Synthetic completed daily-to-intraday signal and session-close smoke."""
import pandas as pd
from examples.strategy_library.intraday import last_half_hour_momentum as example
from tests.examples.test_orb_qqq_nq import minute_data, actual_trades


def test_last_half_hour_smoke():
    data = minute_data("SPY", days=4)
    # Make the first window's return positive then negative against previous close.
    data.loc[(slice("2024-01-09", "2024-01-09 15:59"), "SPY"), ["O", "H", "L", "C"]] += 10
    prepared = example.prepare_data(data)
    assert prepared.iloc[:29].first_window_close.isna().all()
    trades = actual_trades(example.run_example(data))
    assert len(trades) == 3
    assert {t["side"] for t in trades} == {"long", "short"}
    for trade in trades:
        entry, exit = pd.Timestamp(trade["entry_timestamp"]), pd.Timestamp(trade["exit_timestamp"])
        assert (entry.hour, entry.minute) == (15, 30)
        assert (exit.hour, exit.minute) == (15, 59)
        assert entry.date() == exit.date()
    changed = data.copy()
    changed.loc[(pd.Timestamp("2024-01-09 10:00"), "SPY"), "H"] += 100
    changed.loc[(pd.Timestamp("2024-01-09 10:00"), "SPY"), "C"] += 100
    # The completed first-window value must not change with subsequent prices.
    altered = example.prepare_data(changed)
    pd.testing.assert_series_equal(prepared.first_window_close, altered.first_window_close)
    futures = minute_data("ES", days=4)
    futures.loc[(slice("2024-01-10", "2024-01-11 15:59"), "ES"), "contract"] = "ESM24"
    f = example.prepare_data(futures, "ES")
    day = f.index.get_level_values("date").date
    assert not f.loc[day == pd.Timestamp("2024-01-10").date(), "previous_close_valid"].any()


def test_last_half_hour_etf_cost_row():
    import pytest
    data = minute_data('SPY',days=4)
    low = actual_trades(example.run_example(data,etf_cost_bps=.25))
    stress = actual_trades(example.run_example(data,etf_cost_bps=1.))
    assert len(low)==len(stress)==3
    for a,b in zip(low,stress):
        sign=1 if a['side']=='long' else -1
        raw=data.loc[(pd.Timestamp(a['exit_timestamp']).tz_localize(None),'SPY'),'C']
        assert a['exit_price']==pytest.approx(raw*(1-sign*.25/10000))
        assert b['exit_price']==pytest.approx(raw*(1-sign*1./10000))
