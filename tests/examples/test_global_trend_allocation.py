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

from examples.strategy_library.rotation import global_trend_allocation as example
from examples.strategy_library._data import sessions


def test_month_end_sma_cash_sleeves_and_target_fills():
    dates = sessions(pd.to_datetime(["2024-01-01", "2024-04-30"]))
    n = len(dates)
    data = bars(example.SYMBOLS, dates, [100+np.arange(n)*0.1, 100-np.arange(n)*0.1,
                100+np.arange(n)*0.05, 100-np.arange(n)*0.05, 100+np.arange(n)*0.2])
    prepared = example.prepare_data(data, sma_months=2)
    decision = prepared.xs(pd.Timestamp("2024-02-29"), level="date").b2_target
    assert np.isclose(decision.sum(), 0.6) and decision.EFA == 0 and decision.VNQ == 0
    assert example.engine_options(0.025)["target_policy"]["min_delta_weight"] == 0.025
    result = run(example.create_strategies(), prepared)
    fills = [f for f in result["target"]["fills"] if f.get("record_type") != "target_external_fill"]
    assert len(fills) >= 3
    assert all(f["bar_index"] in [dates.get_loc(pd.Timestamp("2024-03-01")),
                                     dates.get_loc(pd.Timestamp("2024-04-01"))] for f in fills)

    # All five active sleeves gap upward: E8 shares cash and drops the shortfall.
    all_up = bars(example.SYMBOLS, dates, [100+np.arange(n)*0.1 for _ in example.SYMBOLS])
    gap_result = run(example.create_strategies(), example.prepare_data(all_up, sma_months=2))
    adjustments = gap_result["target"]["adjustments"]
    clipped = [a for a in adjustments if a.get("execution_reason") == "cash_at_fill"]
    assert len(clipped) == 5
    attribution = [f for f in gap_result["target"]["fills"] if f.get("record_type") == "target_attribution_fill"]
    assert len(attribution) == 5
    assert {f["bar_index"] for f in attribution} == {dates.get_loc(pd.Timestamp("2024-03-01"))}
    assert len({f["signed_quantity"] for f in attribution}) == 1
    assert gap_result["account_summary"]["free_cash"] >= 0
    prefix = example.prepare_data(all_up.loc[:"2024-03-15"], sma_months=2)
    pd.testing.assert_series_equal(prefix.b2_target, example.prepare_data(all_up, sma_months=2).loc[prefix.index, "b2_target"])
