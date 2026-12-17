"""Offline PIT/liquidity and Sunday-signal to Monday-fill native smoke."""
import numpy as np
import pandas as pd

from examples.strategy_library.crypto.trend_vol_target import engine_options
from examples.strategy_library.crypto.xs_momentum_top5 import create_strategy, prepare_data
from photontest.engine.run import run_backtest


def test_xs_momentum_top5_smoke(monkeypatch, capsys):
    dates = pd.date_range("2020-01-01", periods=90, freq="D")
    parts = []
    # 52 coins: a future liquidity boom must not rewrite early top-50 membership.
    for i, symbol in enumerate(["BTCUSDT"] + [f"COIN{j:02}USDT" for j in range(51)] + ["USDCUSDT", "DEFIUSDT"]):
        close = 100 * np.exp(np.arange(90) * (.002 + i * .0002))
        volume = np.full(90, 1e6 - i * 1000.)
        if symbol == "COIN50USDT":
            volume[:60] = 1
            volume[60:] = 1e12
        parts.append(pd.DataFrame({"O": close, "H": close * 1.001, "L": close * .999,
                                   "C": close, "V": 1e6, "quote_volume": volume, "funding_rate": .0003},
                     index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"])))
    raw = pd.concat(parts).sort_index()
    data = prepare_data(raw)
    symbols = data.index.get_level_values("symbol").unique().tolist()
    assert "USDCUSDT" not in symbols and "DEFIUSDT" not in symbols
    sunday = dates[(dates.day_of_week == 6) & (dates >= dates[50])][0]
    assert data.loc[(sunday, "COIN50USDT"), "c2_weight"] == 0
    last_sunday = dates[dates.day_of_week == 6][-1]
    assert data.loc[(last_sunday, "COIN50USDT"), "c2_weight"] == .2
    assert data.loc[sunday].c2_weight.sum() == 1
    non_sunday = data.index.get_level_values("date").day_of_week != 6
    assert data.loc[non_sunday, "c2_weight"].isna().all()
    pd.testing.assert_frame_equal(prepare_data(raw.loc[(slice(None, dates[59]), slice(None)), :]),
                                  data.loc[(slice(None, dates[59]), slice(None)), :])
    options = engine_options(symbols)
    options.update(bar_core="off", liquidate_on_end=False, max_symbol_exposure=1.0)
    result = run_backtest(create_strategy(symbols), data, initial_capital=100_000, options=options)
    rows = result if isinstance(result, list) else [result]
    row = next(r for r in rows if r["strategy_name"] == "CryptoXSMomentumTop5")
    fills = row["target"]["fills"]
    assert fills
    assert all(dates[f["bar_index"]].day_of_week == 0 for f in fills)
    assert min(f["bar_index"] for f in fills) == dates.get_loc(sunday) + 1
    first = [f for f in fills if f["bar_index"] == dates.get_loc(sunday) + 1]
    assert len(first) == 5
    assert any(a.get("execution_reason") in {"cash_at_fill", "max_gross_exposure"}
               for a in row["target"]["adjustments"] if a["bar_index"] == dates.get_loc(sunday) + 1)
    assert all(f["symbol"] != "COIN50USDT" for f in fills if f["bar_index"] <= 60)
    # Preprocess full warmup before slicing. A rising two-bar fragment must not
    # override a bearish full 50-day BTC regime in the public CLI/research path.
    bearish = raw.copy()
    btc_mask = bearish.index.get_level_values("symbol") == "BTCUSDT"
    btc_close = np.r_[np.full(88, 300.), 100., 101.]
    bearish.loc[btc_mask, "C"] = btc_close
    bearish.loc[btc_mask, "H"] = btc_close * 1.001
    bearish.loc[btc_mask, "L"] = btc_close * .999
    bearish.loc[btc_mask, "O"] = btc_close
    prepared = prepare_data(bearish)
    assert not prepared.loc[(dates[-1], "BTCUSDT"), "c2_btc_risk_on"]
    fragment = prepared.loc[prepared.index.get_level_values("date") >= dates[-2]].copy()
    # Make its first day a rebalance decision to test just the external flag.
    fragment["c2_rebalance"] = True
    fragment["c2_weight"] = .2
    flat = run_backtest(create_strategy(symbols), fragment, initial_capital=100_000, options=options)
    flat_rows = flat if isinstance(flat, list) else [flat]
    assert not next(r for r in flat_rows if r["strategy_name"] == "CryptoXSMomentumTop5")["target"]["fills"]

    # Exercise the restored CLI with offline synthetic history and its real engine.
    from examples.strategy_library.crypto import xs_momentum_top5 as recipe
    import sys

    def load(symbols, start, end, *, truncate_missing_funding=False):
        assert start == "2019-09-13" and truncate_missing_funding
        return raw

    monkeypatch.setattr(recipe, "historical_symbols", lambda: symbols)
    monkeypatch.setattr(recipe, "load_crypto_market_data", load)
    monkeypatch.setattr(sys, "argv", ["xs_momentum_top5", "--start", "2020-02-20", "--end", "2020-03-30"])
    recipe.main()
    assert "Final equity:" in capsys.readouterr().out
