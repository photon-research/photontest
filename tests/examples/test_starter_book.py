"""Offline account smoke: both ETF sleeves, causal fills and sizing bases."""
import importlib.util

import numpy as np
import pandas as pd
import pytest


def test_starter_book_shared_account_sizing_and_timing():
    module = "examples.strategy_library.showcase.starter_book"
    assert importlib.util.find_spec(module) is not None, "starter book is missing"
    from examples.strategy_library.showcase import starter_book as book
    from examples.strategy_library._data import sessions
    from photontest.engine.run import run_backtest

    dates = sessions(pd.to_datetime(["2023-01-01", "2024-04-30"]))
    n = len(dates)
    frames = []
    dip = dates.get_loc(pd.Timestamp("2024-03-12"))
    for symbol in book.ETF_SYMBOLS:
        c = 70 + np.arange(n) * .1
        frame = pd.DataFrame({"O": c, "H": c+1, "L": c-1, "C": c, "V": 1e6}, index=dates)
        if symbol == "QQQ":
            frame.loc[dates[dip], ["H", "L"]] = [c[dip]+4, c[dip]-.1]
            frame.loc[dates[dip+1], ["O", "H", "L", "C"]] = c[dip]+np.array([5, 6, 4, 5])
        frame["symbol"] = symbol
        frames.append(frame)
    data = pd.concat(frames).rename_axis("date").reset_index().set_index(["date", "symbol"]).sort_index()
    strategies = book.create_strategies()
    assert [strategy.name for strategy in strategies] == ["GlobalTrendAllocation", "IBS_QQQ"]
    result = run_backtest(strategies, book.prepare_data(data), 1e6,
                          {**book.engine_options(data), "bar_core": "off"})
    account = result[-1]
    fills = [f for f in account["target"]["fills"] if f.get("record_type") == "target_attribution_fill"]
    assert fills and {f["strategy_name"] for f in fills} == {"GlobalTrendAllocation"}
    assert all(dates[f["bar_index"]].day <= 3 for f in fills)
    first_fills = [f for f in fills if f["bar_index"] == fills[0]["bar_index"]]
    assert len(first_fills) == 5
    assert sum(f["signed_quantity"] * f["execution_price"] for f in first_fills) == pytest.approx(400_000, abs=600)
    trades = account["trades"]
    assert {t["symbol"] for t in trades} == {"QQQ"}
    for trade in trades:
        prior_account_equity = account["equity_curve"][trade["entry_date"]-1]
        assert trade["shares"] * trade["raw_entry_price"] / prior_account_equity == pytest.approx(.30)
    qqq = trades[0]
    assert dates[qqq["entry_date"]] == dates[dip]
    assert dates[qqq["exit_date"]] == dates[dip+1]
    assert account["account_summary"]["free_cash"] >= 0
    assert max(account["gross_exposure_frac"]) <= 1+1e-9
    assert account["target"]["metrics"]["error_count"] == 0
    prefix = data.loc[:"2024-03-20"]
    pd.testing.assert_frame_equal(book.prepare_data(prefix), book.prepare_data(data).loc[prefix.index])


@pytest.mark.parametrize(("gross_cap", "a1_weight", "reason"),
                         [(0.5, 0.3, "max_gross_exposure"),
                          (1.0, 0.5, "max_symbol_exposure")])
def test_starter_book_native_caps_reject_an_excess_entry(gross_cap, a1_weight, reason):
    from examples.strategy_library.showcase import starter_book as book
    from photontest.engine.run import run_backtest

    dates = pd.bdate_range("2024-01-02", periods=205)
    index = pd.MultiIndex.from_product([dates, book.ETF_SYMBOLS], names=["date", "symbol"])
    data = pd.DataFrame({"O": 100., "H": 101., "L": 99., "C": 100., "V": 1e6,
                         "b2_target": np.nan,
                         "b2_ibs": .5, "b2_exit": 0.}, index=index)
    data.loc[(dates[-2], book.CORE_SYMBOLS), "b2_target"] = .2
    data.loc[(dates[-1], "QQQ"), "b2_ibs"] = .1
    data = data.sort_index()
    result = run_backtest(book.create_strategies(a1_weight=a1_weight), data, 1e6,
        {**book.engine_options(data), "bar_core": "off", "max_gross_exposure": gross_cap,
         "include_allocator_debug": True, "trace_strategies": ["IBS_QQQ"],
         "analysis_start": str(dates[-2].date())})[-1]
    assert result["target"]["fills"]  # R2 uses its intended 40% first.
    assert not result["trades"]  # QQQ would exceed the configured native cap.
    assert result["gross_exposure_frac"][-1] == pytest.approx(.40, abs=1e-4)
    assert any(event["event_type"] == "fill" and event.get("outcome") == ("exposure_cap" if reason == "max_gross_exposure" else reason)
               for event in result["allocator_trace"])
