import pandas as pd
import pandas_market_calendars as mcal
import pytest

from examples.quickstart.classic_etf_portfolio import run, target_weights
from photontest.quickstart import RANKED, SYMBOLS
from photontest.quickstart.data import made_up_panel


@pytest.fixture(scope="module")
def prices():
    return made_up_panel().loc[:"2012-12-14"]


def test_target_weights(prices):
    weights = target_weights(prices)
    closes = prices["C"].unstack("symbol")
    dates = closes.index
    assert weights.index.equals(dates)
    assert list(weights.columns) == list(SYMBOLS)

    # December is incomplete. Its last observed session is not a month-end.
    completed = dates[dates.to_period("M") < dates[-1].to_period("M")]
    month_ends = pd.Series(completed).groupby(completed.to_period("M")).max()
    expected_dates = pd.DatetimeIndex(month_ends[month_ends >= dates[252]])
    pd.testing.assert_index_equal(weights.dropna(how="all").index, expected_dates, check_names=False)
    assert weights.iloc[:252].isna().all().all()

    # Split the rotation's 40% into three slots. Unused slots go to SHY.
    counts = set()
    for day in expected_dates:
        i = dates.get_loc(day)
        scores = {
            symbol: sum(closes[symbol].iloc[i] / closes[symbol].iloc[i - lag] - 1
                        for lag in (21, 63, 126, 252)) / 4
            for symbol in RANKED
        }
        ranked = sorted(scores, key=scores.__getitem__, reverse=True)
        picks = [symbol for symbol in ranked[:3] if scores[symbol] > 0]
        counts.add(len(picks))
        for symbol in RANKED:
            assert weights.loc[day, symbol] == (0.4 / 3 if symbol in picks else 0)
        assert weights.loc[day, "SHY"] == pytest.approx((3 - len(picks)) * 0.4 / 3)
    assert 3 in counts and len(counts) > 1


def test_first_signal_requires_exactly_252_prior_sessions(prices):
    dates = prices.index.get_level_values("date").unique()
    month_end = pd.Timestamp("2007-02-28")
    start = dates.get_loc(month_end) - 252
    assert target_weights(prices.loc[dates[start]:month_end]).loc[month_end].notna().all()
    assert target_weights(prices.loc[dates[start + 1]:month_end]).isna().all().all()


def test_all_six_parts_trade_on_rust(prices):
    result = run(prices)
    assert result["core_path"] == "rust"
    dates = pd.DatetimeIndex(result["bar_dates"])
    opens = prices["O"].unstack("symbol").reindex(dates)
    closes = prices["C"].unstack("symbol").reindex(dates)
    nyse = mcal.get_calendar("NYSE").valid_days(dates[0], dates[-1] + pd.offsets.MonthEnd()).tz_localize(None)
    months = pd.Series(nyse).groupby(nyse.to_period("M"))
    month_ends = months.max()
    five_left = months.nth(-6)

    trades = result["trades"]
    assert {trade["strategy"] for trade in trades} == {
        "Rotation", "SpyOrTlt", "BondGoldTrend", "QqqDip", "WeakClose", "TltMonthEnd",
    }
    first_monthly = min(int(trade["entry_date"]) for trade in trades if trade["strategy"] in {"Rotation", "SpyOrTlt"})
    assert dates[first_monthly] == pd.Timestamp("2007-03-01")
    rotation_weights = target_weights(prices)
    switch_momentum = closes[["SPY", "TLT"]].pct_change(63)
    qqq = prices.xs("QQQ", level="symbol").reindex(dates)
    dip_level = qqq["H"].rolling(10).max() - 3 * (qqq["H"] - qqq["L"]).rolling(25).mean()
    rebound = qqq["C"] > qqq["H"].shift(1)
    ibs = (prices["C"] - prices["L"]) / (prices["H"] - prices["L"]).clip(lower=0.0001)
    trend = closes.rolling(200).mean()
    for trade in trades:
        entry = int(trade["entry_date"])
        exit_ = int(trade["exit_date"])
        symbol = trade["symbol"]
        strategy = trade["strategy"]
        assert entry >= 252
        assert trade["entry_commission"] == trade["exit_commission"] == 0
        assert trade["entry_price"] == pytest.approx(trade["raw_entry_price"] * 1.0001)
        assert trade["exit_price"] == pytest.approx(trade["raw_exit_price"] * 0.9999)
        if strategy in {"Rotation", "SpyOrTlt"}:
            signal = dates[entry - 1]
            assert signal in month_ends.values
            assert trade["raw_entry_price"] == pytest.approx(opens[symbol].iloc[entry])
            if strategy == "Rotation":
                assert rotation_weights.loc[signal, symbol] > 0
            else:
                assert symbol == switch_momentum.loc[signal].idxmax()
            continue
        if strategy == "BondGoldTrend":
            assert symbol in {"TLT", "GLD"}
            assert entry >= 253
            assert closes[symbol].iloc[entry - 1] > trend[symbol].iloc[entry - 1]
            assert trade["raw_entry_price"] == pytest.approx(opens[symbol].iloc[entry])
            continue

        assert trade["raw_entry_price"] == pytest.approx(closes[symbol].iloc[entry])
        assert trade["raw_exit_price"] == pytest.approx(closes[symbol].iloc[exit_])
        if strategy == "QqqDip":
            assert symbol == "QQQ"
            assert closes[symbol].iloc[entry] < dip_level.iloc[entry]
            last_day = min(entry + 10, len(dates) - 1)
            expected_exit = next((day for day in range(entry + 1, last_day) if rebound.iloc[day]), last_day)
            assert exit_ == expected_exit
        elif strategy == "WeakClose":
            assert symbol in {"SPY", "QQQ"}
            assert ibs.loc[(dates[entry], symbol)] < 0.2
            assert exit_ == min(entry + 1, len(dates) - 1)
        else:
            assert symbol == "TLT"
            assert dates[entry] in five_left.values
            assert dates[exit_] == min(month_ends.loc[dates[entry].to_period("M")], dates[-1])

    assert max(result["gross_exposure_frac"]) > 1
    assert result["account_interest_curve"][-1] < 0
