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

from examples.strategy_library.single_asset import trend_filter as example


def test_completed_close_confirmation_then_next_open():
    dates = pd.bdate_range("2024-01-02", periods=8)
    data = bars(["SPY"], dates, [[100, 100, 101, 102, 103, 98, 97, 96]])
    prepared = example.prepare_data(data, ma_days=2, confirmation_days=2)
    assert prepared.loc[(dates[3], "SPY"), "b2_entry"] == 1
    result = run([example.create_strategy()], prepared)
    trade = result["trades"][0]
    assert dates[int(trade["entry_date"])] == dates[4]
    assert dates[int(trade["exit_date"])] == dates[7]
    assert np.isclose(trade["entry_price"], 103.3 * 1.0001)
    assert max(result["gross_exposure_frac"]) <= 1 + 1e-9
