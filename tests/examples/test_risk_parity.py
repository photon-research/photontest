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

from examples.strategy_library.allocation import risk_parity as example
from examples.strategy_library._data import sessions, clock


def test_normalized_inverse_volatility_and_scheduled_native_targets():
    dates = sessions(pd.to_datetime(["2024-01-01", "2024-04-30"]))
    rng = np.random.default_rng(21)
    shocks = rng.normal(size=len(dates))
    data = bars(example.SYMBOLS, dates, [100*np.cumprod(1+shocks*s) for s in [0.004, 0.008, 0.012, 0.016]])
    prepared = example.prepare_data(data, vol_lookback=10)
    decision = prepared.xs(pd.Timestamp("2024-01-31"), level="date").b2_target
    assert np.allclose(decision.reindex(example.SYMBOLS).values, np.array([1, .5, 1/3, .25])/sum([1, .5, 1/3, .25]))
    assert np.isclose(decision.sum(), 1)
    weekly = example.prepare_data(data, vol_lookback=10, frequency="weekly")
    assert weekly.b2_target.notna().sum() > prepared.b2_target.notna().sum()
    assert not clock(pd.to_datetime(["2024-01-01", "2024-01-31"]), "weekly")[-1]
    assert not clock(pd.to_datetime(["2024-01-01", "2024-02-29"]), "quarterly")[-1]
    result = run(example.create_strategies(), prepared)
    assert result["target"]["fills"]
    assert not any(x.get("status") == "error" for x in result["target"]["decisions"])

    fills = [f for f in result["target"]["fills"] if f.get("record_type") == "target_attribution_fill"]
    allowed = set(np.flatnonzero(clock(dates)) + 1)
    assert all(f["bar_index"] in allowed for f in fills)
    assert result["account_summary"]["free_cash"] >= 0
    assert any(a.get("execution_reason") == "cash_at_fill" for a in result["target"]["adjustments"])
    prefix = example.prepare_data(data.loc[:"2024-03-15"], vol_lookback=10)
    pd.testing.assert_series_equal(prefix.b2_target, prepared.loc[prefix.index, "b2_target"])
