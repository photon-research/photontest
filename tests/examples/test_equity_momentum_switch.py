import numpy as np
import pandas as pd
from photontest.engine.run import run_backtest
from examples.strategy_library._data import ETF_OPTIONS


def bars(symbols, dates, closes):
    frames = []
    for j, symbol in enumerate(symbols):
        c = np.asarray(closes[j], dtype=float)
        frame = pd.DataFrame({"O": c + 0.3, "H": c + 1, "L": c - 1, "C": c, "V": 1e6}, index=dates)
        frame["symbol"] = symbol
        frames.append(frame.rename_axis("date").reset_index().set_index(["date", "symbol"]))
    return pd.concat(frames).sort_index()


def run(strategies, data, **options):
    metadata = {s: {"price_currency": "USD", "point_value": options.get("point_value", 1.0)}
                for s in data.index.get_level_values("symbol").unique()}
    results = run_backtest(strategies, data, initial_capital=1e6,
        options={**ETF_OPTIONS, "bar_core": "off", "instrument_metadata_by_symbol": metadata, **options})
    return results[-1] if isinstance(results, list) else results

from examples.strategy_library.rotation import equity_momentum_switch as example
from examples.strategy_library._data import sessions


def test_absolute_gate_fallback_monthly_clock_and_next_open():
    dates = sessions(pd.to_datetime(["2024-01-01", "2024-04-30"]))
    n = len(dates)
    data = bars(example.SYMBOLS, dates, [100-np.arange(n)*0.1, 100+np.arange(n)*0.2,
                                       100+np.arange(n)*0.01, 100+np.arange(n)*0.02])
    prepared = example.prepare_data(data, lookback_months=1)
    decision = prepared.xs(pd.Timestamp("2024-02-29"), level="date").b2_target
    assert decision.AGG == 1 and decision.SPY == 0 and decision.EFA == 0
    assert prepared.xs(pd.Timestamp("2024-03-04"), level="date").b2_target.isna().all()
    result = run(example.create_strategies(), prepared)
    target = result["target"]
    assert not any(x.get("status") == "error" for x in target["decisions"])
    fills = [f for f in target["fills"] if f.get("record_type") != "target_external_fill"]
    assert fills and pd.Timestamp(result["bar_dates"][fills[0]["bar_index"]]) == pd.Timestamp("2024-03-01")
    # Prefix preparation is causal: later prices do not change earlier decisions.
    prefix = example.prepare_data(data.loc[:"2024-03-15"], lookback_months=1)
    pd.testing.assert_series_equal(prefix.b2_target, prepared.loc[prefix.index, "b2_target"])

    # Positive US absolute momentum selects the stronger risky asset.
    for us, foreign, chosen in [(0.1, 0.2, "EFA"), (0.2, 0.1, "SPY"), (0.2, 0.2, "SPY")]:
        rising = bars(example.SYMBOLS, dates, [100+np.arange(n)*us, 100+np.arange(n)*foreign,
            100+np.arange(n)*0.01, 100+np.arange(n)*0.02])
        targets = example.prepare_data(rising, lookback_months=1).xs(pd.Timestamp("2024-02-29"), level="date").b2_target
        assert targets[chosen] == 1 and targets.BIL == 0 and targets.sum() == 1
    assert any(a.get("execution_reason") == "cash_at_fill" for a in target["adjustments"])
    assert result["account_summary"]["free_cash"] >= 0

    # April's last session moved from Apr 29 to Apr 28: match monthly endpoints.
    long_dates = sessions(pd.to_datetime(["2016-04-01", "2017-05-31"]))
    old = np.full(len(long_dates), 100.0)
    old[long_dates.get_loc(pd.Timestamp("2016-04-28"))] = 99.0
    old[long_dates.get_loc(pd.Timestamp("2016-04-29"))] = 102.0
    old[long_dates.get_loc(pd.Timestamp("2017-04-28"))] = 101.0
    anchored = bars(example.SYMBOLS, long_dates, [old]+[np.full(len(long_dates),100.0)]*3)
    default = example.prepare_data(anchored)
    assert default.loc[(pd.Timestamp("2017-04-28"), "AGG"), "b2_target"] == 1
    # One-session offset compares Apr 27 2017 with Apr 28 2016.
    shifted = example.prepare_data(anchored, rebalance_offset=1)
    assert shifted.loc[(pd.Timestamp("2017-04-27"), "SPY"), "b2_target"] == 1
