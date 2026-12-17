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

from examples.strategy_library.single_asset import ibs_mean_reversion as example


def test_close_execution_and_futures_point_value():
    dates = pd.bdate_range("2024-01-02", periods=5)
    data = bars(["QQQ"], dates, [[100, 99, 103, 104, 104]])
    data.loc[(dates[1], "QQQ"), "L"] = 98.9
    data.loc[(dates[1], "QQQ"), "H"] = 102
    prepared = example.prepare_data(data)
    assert prepared.loc[(dates[1], "QQQ"), "b2_ibs"] < 0.2
    result = run([example.create_strategy()], prepared)
    trade = result["trades"][0]
    assert dates[int(trade["entry_date"])] == dates[1]
    assert dates[int(trade["exit_date"])] == dates[2]
    assert np.isclose(trade["entry_price"], 99 * 1.0001)
    assert max(result["gross_exposure_frac"]) <= 1 + 1e-9
    # Fixed-contract DSL money path, independently recomputed at $20/point.
    future = prepared.rename(index={"QQQ": "NQM24"}, level="symbol")
    strategy = example.create_strategy("NQM24")
    strategy.qty_type, strategy.quantity = "shares", 1
    result = run([strategy], future, point_value=20, commission_rate=0, slippage_bps=0,
                 fee_model="commission", commission_fixed=6.5, qty_round_step=1,
                 account_model="usd_futures_margin", asset_class="futures",
                 continuous_futures_policy="not_applicable", roll_cost_policy="none")
    assert result["final_equity"] == 1e6 + (103-99)*20 - 2*6.5
    strategy.quantity, strategy.qty_type = 1.0, "percent"
    result = run([strategy], future, point_value=20, commission_rate=0, slippage_bps=0,
                 qty_round_step=1, account_model="usd_futures_margin", asset_class="futures",
                 continuous_futures_policy="not_applicable", roll_cost_policy="none")
    contracts = result["trades"][0]["shares"]
    assert contracts == 505 and int(contracts) == contracts
    assert contracts * 99 * 20 <= 1e6 < (contracts+1) * 99 * 20
