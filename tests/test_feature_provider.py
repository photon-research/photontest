"""P4: feature provider — enrich an OHLCV frame with PIT fundamentals/events/corp-actions and make
them expression-referenceable via SharedDataCache extra matrices.

Covers: recon-neutral no-op, numeric-vs-categorical encoding (the build_pit_fundamentals object-dtype
trap), PIT forward-fill (no look-ahead), event flags, corp-action matrices, name collisions, and an
end-to-end backtest whose entry rule references a feature.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.data_sources.feature_provider import build_enriched_cache, enrich_ohlcv_df
from photontest.shared_cache import SharedDataCache


def _ohlcv(symbols=("AAA", "BBB"), n=10, start="2024-01-01"):
    dates = pd.date_range(start, periods=n, freq="D")
    idx, data = [], {"O": [], "H": [], "L": [], "C": [], "V": []}
    for d in dates:
        for k, s in enumerate(symbols):
            px = 100.0 + k * 10.0
            idx.append((d, s))
            data["O"].append(px); data["H"].append(px + 1); data["L"].append(px - 1)
            data["C"].append(px); data["V"].append(1e6)
    return pd.DataFrame(data, index=pd.MultiIndex.from_tuples(idx, names=["date", "symbol"])).sort_index()


# ----------------------------------------------------------------- recon-neutral

def test_no_features_is_noop():
    df = _ohlcv()
    out = enrich_ohlcv_df(df)
    pd.testing.assert_frame_equal(out, df)


def test_no_features_cache_byte_identical():
    df = _ohlcv()
    base = SharedDataCache.from_df(df)
    enriched = build_enriched_cache(df)
    np.testing.assert_array_equal(base.C, enriched.C)
    assert not (enriched.extra_matrices or {})   # no spurious extra matrices


# ----------------------------------------------------------------- fundamentals

def test_fundamentals_numeric_kept_numeric_categorical_coded():
    df = _ohlcv(n=10)
    # market_cap reported on day 3 for AAA (numeric); sector is categorical.
    fund = pd.DataFrame({
        "date": ["2024-01-03", "2024-01-03"],
        "symbol": ["AAA", "BBB"],
        "market_cap": [1_500_000_000.0, 800_000_000.0],
        "sector": ["Tech", "Energy"],
    })
    cache = build_enriched_cache(df, fundamentals=fund, dtype="float64")
    mc = cache.get_matrix("market_cap")
    sec = cache.get_matrix("sector")
    assert mc is not None and sec is not None
    # PIT: NaN before the report date (2024-01-03 == index 2), real value from index 2 onward (ffill).
    j_aaa = cache.symbols.index("AAA")
    assert np.isnan(mc[0, j_aaa]) and np.isnan(mc[1, j_aaa])
    assert mc[2, j_aaa] == 1_500_000_000.0 and mc[9, j_aaa] == 1_500_000_000.0  # numeric, not a code
    # sector is coded to a small integer (NOT the giant market_cap value or a string)
    assert sec[2, j_aaa] in (1.0, 2.0)
    assert np.isnan(sec[0, j_aaa])


def test_fundamentals_no_lookahead():
    df = _ohlcv(symbols=("AAA",), n=6)
    fund = pd.DataFrame({"date": ["2024-01-04"], "symbol": ["AAA"], "pe": [15.0]})
    cache = build_enriched_cache(df, fundamentals=fund, dtype="float64")
    pe = cache.get_matrix("pe")[:, 0]
    assert np.all(np.isnan(pe[:3]))     # days 0-2 (before report) unknown
    assert pe[3] == 15.0 and pe[5] == 15.0


# ----------------------------------------------------------------- events

def test_events_flag_matrix():
    df = _ohlcv(symbols=("AAA", "BBB"), n=8)
    events = pd.DataFrame({"earnings_date": ["2024-01-03", "2024-01-05"], "symbol": ["AAA", "BBB"]})
    cache = build_enriched_cache(df, events=events, dtype="float64")
    flag = cache.get_matrix("has_earnings_today")
    j_aaa, j_bbb = cache.symbols.index("AAA"), cache.symbols.index("BBB")
    assert flag[2, j_aaa] == 1.0 and flag[4, j_bbb] == 1.0   # 2024-01-03 is index 2
    assert flag.sum() == 2.0                                  # exactly the two events on grid


# ----------------------------------------------------------------- corporate actions

def test_corporate_actions_matrices():
    df = _ohlcv(symbols=("AAA",), n=8)
    # long-form (date, symbol, action_type, value): a 2:1 split + a dividend.
    ca = pd.DataFrame({
        "date": ["2024-01-04", "2024-01-06"], "symbol": ["AAA", "AAA"],
        "action_type": ["split", "dividend"], "value": [2.0, 0.5],
    })
    cache = build_enriched_cache(df, corporate_actions=ca, dtype="float64")
    split = cache.get_matrix("split_ratio")
    div = cache.get_matrix("dividend")
    assert split is not None and div is not None
    assert split[3, 0] == 2.0 and split[0, 0] == 1.0   # split on 2024-01-04 (index 3); else 1.0
    assert div[5, 0] == 0.5 and div[0, 0] == 0.0        # dividend on 2024-01-06 (index 5); else 0.0


# ----------------------------------------------------------------- collisions

def test_collision_with_ohlcv_raises():
    df = _ohlcv(symbols=("AAA",), n=4)
    bad = pd.DataFrame({"date": ["2024-01-02"], "symbol": ["AAA"], "C": [1.0]})
    with pytest.raises(ValueError, match="collides with an OHLCV"):
        enrich_ohlcv_df(df, fundamentals=bad)


def test_collision_with_existing_feature_requires_overwrite():
    df = _ohlcv(symbols=("AAA",), n=4)
    f1 = pd.DataFrame({"date": ["2024-01-02"], "symbol": ["AAA"], "score": [1.0]})
    enriched = enrich_ohlcv_df(df, fundamentals=f1)
    f2 = pd.DataFrame({"date": ["2024-01-03"], "symbol": ["AAA"], "score": [2.0]})
    with pytest.raises(ValueError, match="already present"):
        enrich_ohlcv_df(enriched, fundamentals=f2)
    # overwrite=True succeeds
    again = enrich_ohlcv_df(enriched, fundamentals=f2, overwrite=True)
    assert "score" in again.columns


# ----------------------------------------------------------------- end-to-end (engine references it)

def test_feature_referenceable_in_entry_rule():
    from photontest import engine_advanced_fast as eng
    from photontest.advanced_strategy import AdvancedStrategy

    df = _ohlcv(symbols=("AAA", "BBB"), n=12)
    events = pd.DataFrame({"earnings_date": ["2024-01-04", "2024-01-04"], "symbol": ["AAA", "BBB"]})
    cache = build_enriched_cache(df, events=events)

    # entry only when the earnings flag is set => trades exist only because the feature is in scope.
    strat = AdvancedStrategy(name="ev", side="long", entry_setup="has_earnings_today > 0",
                             exit_rule="bars_held >= 2", max_positions=2,
                             qty_type="percent", quantity=0.4)
    results = eng.run_backtest_advanced_fast([strat], cache, 100_000.0,
                                             options={"liquidate_on_end": True})
    res = results[0] if isinstance(results, list) else results
    trades = res.get("trades") or []
    assert len(trades) >= 1   # the earnings-gated rule fired => feature reached the expression namespace
