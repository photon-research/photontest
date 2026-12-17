"""Fast offline native-target smoke and causal volatility/channel checks."""
import numpy as np
import pandas as pd
import pytest

from examples.strategy_library.crypto.trend_vol_target import (
    create_strategy, engine_options, prepare_data,
)
from photontest.engine.run import run_backtest


def test_trend_vol_target_smoke(monkeypatch):
    dates = pd.date_range("2020-01-01", periods=100, freq="D")
    close = 100 * np.exp(np.arange(100) * .005 + .002 * np.sin(np.arange(100)))
    parts = []
    for symbol in ("BTCUSDT", "ETHUSDT"):
        parts.append(pd.DataFrame({"O": close, "H": close * 1.001, "L": close * .999,
                                   "C": close, "V": 1e6, "funding_rate": .0003},
                     index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"])))
    raw = pd.concat(parts).sort_index()
    data = prepare_data(raw)
    assert data.loc[(dates[49], "BTCUSDT"), "c1_weight"] == 0
    assert data.loc[(dates[50], "BTCUSDT"), "c1_weight"] == .5
    assert data.c1_weight.between(0, .5).all()
    altered = raw.copy()
    altered.loc[(dates[70], "BTCUSDT"), "H"] = 1e8
    changed = prepare_data(altered)
    # Today's high cannot move today's prior-channel midpoint.
    assert changed.loc[(dates[70], "BTCUSDT"), "c1_weight"] == .5
    assert changed.loc[(dates[71], "BTCUSDT"), "c1_weight"] == 0
    pd.testing.assert_frame_equal(prepare_data(raw.loc[(slice(None, dates[69]), slice(None)), :]),
                                  data.loc[(slice(None, dates[69]), slice(None)), :])
    options = engine_options(["BTCUSDT", "ETHUSDT"])
    options.update(bar_core="off", liquidate_on_end=False)
    result = run_backtest(create_strategy(), data, initial_capital=100_000, options=options)
    rows = result if isinstance(result, list) else [result]
    row = next(r for r in rows if r["strategy_name"] == "CryptoTrendVolTarget")
    fills = row["target"]["fills"]
    assert fills and min(f["bar_index"] for f in fills) == 51
    assert all(f["execution_price"] > 0 for f in fills)
    first = [f for f in fills if f["bar_index"] == 51]
    assert len(first) == 2
    assert 99_000 < sum(f["opened_quantity"] * f["execution_price"] for f in first) < 100_000
    assert any(a.get("execution_reason") in {"cash_at_fill", "max_gross_exposure", "max_symbol_exposure"}
               for a in row["target"]["adjustments"] if a["bar_index"] == 51)
    for fill in first:
        assert fill["commission"] == pytest.approx(abs(fill["signed_quantity"]) * fill["execution_price"] * .00045)
    no_funding = run_backtest(create_strategy(), data.assign(funding_rate=0.0),
                             initial_capital=100_000, options=options)
    zero_rows = no_funding if isinstance(no_funding, list) else [no_funding]
    zero = next(r for r in zero_rows if r["strategy_name"] == "CryptoTrendVolTarget")
    assert zero["equity_curve"][-1] > row["equity_curve"][-1]

    # No unavailable funding is zero-filled. A funded later tail never resumes.
    fd = pytest.importorskip("photondata")
    import photontest.data as loaders
    from examples.strategy_library.crypto.trend_vol_target import load_market_data
    sparse = raw.drop(index=(dates[75], "ETHUSDT"))
    monkeypatch.setattr(loaders, "load_flexdata", lambda *a, **k: sparse)
    def rates(symbol, **kwargs):
        assert pd.Timestamp(kwargs["end"]) < dates[-1] + pd.Timedelta(days=1)
        idx = dates.delete(70) if symbol == "BTCUSDT" else dates
        return pd.DataFrame({"funding_rate": .0003}, index=idx)
    monkeypatch.setattr(fd, "crypto_funding", rates, raising=False)
    with pytest.raises(ValueError, match="Missing daily funding for BTCUSDT"):
        load_market_data(["BTCUSDT", "ETHUSDT"], str(dates[0].date()), str(dates[-1].date()))
    prefix = load_market_data(["BTCUSDT", "ETHUSDT"], str(dates[0].date()),
                              str(dates[-1].date()), truncate_missing_funding=True)
    assert prefix.xs("BTCUSDT", level="symbol").index.max() == dates[69]
    assert prefix.xs("ETHUSDT", level="symbol").index.max() == dates[74]
    assert np.isfinite(prefix.funding_rate).all()
    assert {e["reason"] for e in prefix.attrs["funding_exclusions"]} == {"funding", "price_gap"}

    # A stale cache cannot silently become a shorter requested check window.
    with pytest.raises(ValueError, match="Missing daily prices for BTCUSDT"):
        load_market_data(["BTCUSDT", "ETHUSDT"], str(dates[0].date()),
                         str((dates[-1] + pd.Timedelta(days=1)).date()))

    with pytest.raises(ValueError, match="Missing daily prices for ETHUSDT"):
        load_market_data(["ETHUSDT"], str(dates[0].date()), str(dates[-1].date()))
