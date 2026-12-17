"""Offline smoke for the five-sleeve starter portfolio.

Synthetic bars only. Checks the things that would silently break the book:
sleeve sizing off account equity, next-open fills for every sleeve, an absent
sleeve holding cash instead of being shared out, the shared `b2_exit` column
staying with its owning symbols, and prepare_data being causal.
"""
import importlib.util

import numpy as np
import pandas as pd
import pytest


def _bars(symbols, dates, *, member=()):
    frames = []
    n = len(dates)
    for symbol in symbols:
        close = 70 + np.arange(n) * 0.1
        frame = pd.DataFrame({"O": close, "H": close + 1, "L": close - 1,
                              "C": close, "V": 1e6,
                              "pit_member": symbol in member}, index=dates)
        frame["symbol"] = symbol
        frames.append(frame)
    return (pd.concat(frames).rename_axis("date").reset_index()
            .set_index(["date", "symbol"]).sort_index())


def test_module_is_importable():
    assert importlib.util.find_spec("examples.starter_portfolio.book") is not None
    assert importlib.util.find_spec(
        "examples.starter_portfolio.crypto_etf_trend") is not None


def test_weights_must_be_sane():
    from examples.starter_portfolio import book

    with pytest.raises(ValueError):
        book.create_strategies(weights={**book.WEIGHTS, "dip": 0.9})
    with pytest.raises(ValueError):
        book.create_strategies(["QQQ"])


def test_absent_sleeves_hold_cash_and_are_not_built():
    from examples.starter_portfolio import book

    names = [s.name for s in book.create_strategies()]
    assert "StockMonthlyMomentum" not in names, "no stock symbols means no stock sleeve"
    assert {"GlobalTrendAllocation", "IBS_QQQ", "Trend_GLD",
            "CryptoETFTrend_IBIT"} == set(names)
    # The absent sleeve's weight must not be redistributed to the others.
    weights = {s.name: getattr(s, "allocation_scale", s.allocation) for s in
               book.create_strategies()}
    assert weights["IBS_QQQ"] == pytest.approx(book.WEIGHTS["dip"])
    assert weights["Trend_GLD"] == pytest.approx(book.WEIGHTS["gold"])
    assert weights["CryptoETFTrend_IBIT"] == pytest.approx(book.WEIGHTS["crypto"])


def test_every_sleeve_fills_at_the_next_open():
    from examples.starter_portfolio import book

    for strategy in book.create_strategies():
        assert strategy.entry_time == "next_open", strategy.name
        assert strategy.exit_time == "next_open", strategy.name


def test_crypto_sleeve_reuses_the_frozen_trend_rule_unchanged():
    from examples.starter_portfolio import crypto_etf_trend
    from examples.strategy_library.single_asset import trend_filter

    mine = crypto_etf_trend.create_strategy("IBIT")
    frozen = trend_filter.create_strategy("IBIT")
    for field in ("entry_setup", "exit_rule", "max_positions", "qty_type",
                  "quantity", "entry_time", "exit_time", "side"):
        assert getattr(mine, field) == getattr(frozen, field), field


def test_signal_columns_stay_with_their_owning_symbols():
    from examples.starter_portfolio import book
    from examples.strategy_library._data import sessions

    dates = sessions(pd.to_datetime(["2023-01-01", "2024-06-30"]))
    data = book.prepare_data(_bars(book.ETF_SYMBOLS, dates))
    symbols = data.index.get_level_values("symbol")
    assert data.loc[symbols == "GLD", "b2_entry"].notna().any()
    assert data.loc[symbols == "SPY", "b2_ibs"].isna().all()
    assert data.loc[symbols == "QQQ", "b2_target"].isna().all()
    # The dip and trend sleeves share b2_exit; each symbol must carry its own.
    assert data.loc[symbols == "IBIT", "b2_exit"].notna().any()
    book.assert_signals_owned(data)

    tampered = data.copy()
    tampered.loc[(dates[-1], "SPY"), "b2_ibs"] = 0.1
    with pytest.raises(ValueError, match="b2_ibs"):
        book.assert_signals_owned(tampered)


def test_prepare_data_is_causal():
    from examples.starter_portfolio import book
    from examples.strategy_library._data import sessions

    dates = sessions(pd.to_datetime(["2023-01-01", "2024-06-30"]))
    data = _bars(book.ETF_SYMBOLS, dates)
    prefix = data.loc[: pd.Timestamp("2024-03-20")]
    pd.testing.assert_frame_equal(book.prepare_data(prefix),
                                  book.prepare_data(data).loc[prefix.index])


def test_stock_sleeve_requires_membership():
    from examples.starter_portfolio import book
    from examples.strategy_library._data import sessions

    dates = sessions(pd.to_datetime(["2023-01-01", "2024-06-30"]))
    data = _bars([*book.ETF_SYMBOLS, "AAA"], dates)
    with pytest.raises(ValueError, match="pit_member"):
        book.prepare_data(data.drop(columns=["pit_member"]), stock_symbols=["AAA"])


def test_account_runs_with_shared_cash_and_caps():
    from examples.starter_portfolio import book
    from examples.strategy_library._data import sessions
    from photontest.engine.run import run_backtest

    dates = sessions(pd.to_datetime(["2022-06-01", "2024-06-30"]))
    bars = _bars(book.ETF_SYMBOLS, dates)
    data = book.prepare_data(bars)
    options = {**book.engine_options(bars), "bar_core": "off",
               "analysis_start": str(dates[-120].date())}
    account = run_backtest(book.create_strategies(), data, 1e6, options)[-1]
    assert account["equity_curve"]
    assert account["account_summary"]["free_cash"] >= 0
    assert max(account["gross_exposure_frac"]) <= 1 + 1e-9
    # The two sleeves whose instruments were not supplied are never built, and
    # their share is simply not invested. Reporting capital is normalised across
    # the sleeves that do exist, so there is no separate cash row to look for;
    # what matters is that the account stays well short of fully invested.
    names = {row["name"] for row in run_backtest(
        book.create_strategies(), data, 1e6, options)[:-1]}
    assert "StockMonthlyMomentum" not in names
    assert max(account["gross_exposure_frac"]) < 1.0, (
        "at size 1.0 the book can never be fully invested, let alone borrow")


def test_size_multiplier_scales_orders_not_reporting_capital():
    """At size 2.0 the sleeves trade twice as much, but `allocation` must still
    satisfy the engine's rule that reporting capital sums to at most 1.0."""
    from examples.starter_portfolio import book

    for size in (1.0, 1.5, 2.0, 3.0):
        strategies = book.create_strategies(size=size)
        assert sum(s.allocation for s in strategies) <= 1.0 + 1e-9, size
        scaled = {s.name: getattr(s, "allocation_scale", None) for s in strategies}
        assert scaled["IBS_QQQ"] == pytest.approx(book.WEIGHTS["dip"] * size)
        assert scaled["Trend_GLD"] == pytest.approx(book.WEIGHTS["gold"] * size)
        rotation = next(s for s in strategies if s.name == "GlobalTrendAllocation")
        assert rotation.allocation == pytest.approx(
            min(0.95, book.WEIGHTS["rotation"] * size))
    with pytest.raises(ValueError):
        book.create_strategies(size=0)


def test_symbol_cap_scales_with_size_or_the_dip_sleeve_is_refused():
    """A 40% sleeve under a 40% per-symbol cap loses half its entries."""
    from examples.starter_portfolio import book
    from examples.strategy_library._data import sessions

    dates = sessions(pd.to_datetime(["2023-01-01", "2023-06-30"]))
    bars = _bars(book.ETF_SYMBOLS, dates)
    assert book.engine_options(bars, size=1.0)["max_symbol_exposure"] == pytest.approx(0.40)
    assert book.engine_options(bars, size=2.0)["max_symbol_exposure"] == pytest.approx(0.80)


def test_leverage_turns_on_the_margin_account_and_charges_for_it():
    from examples.starter_portfolio import book
    from examples.strategy_library._data import sessions

    dates = sessions(pd.to_datetime(["2023-01-01", "2023-06-30"]))
    bars = _bars(book.ETF_SYMBOLS, dates)

    cash = book.engine_options(bars, size=1.0)
    assert cash["max_gross_exposure"] == pytest.approx(1.0)
    assert "margin_interest_rate_annual" not in cash
    assert cash.get("account_model", "usd_cash_equities") == "usd_cash_equities"

    margin = book.engine_options(bars, size=2.0)
    assert margin["max_gross_exposure"] == pytest.approx(2.0)
    assert margin["account_model"] == "usd_margin_equities"
    assert margin["account_type"] == "margin"
    assert margin["enable_leverage"] is True
    assert margin["margin_interest_rate_annual"] == pytest.approx(book.MARGIN_RATE)
    # Idle cash is never credited: the asymmetry is deliberate and conservative.
    assert margin["cash_interest_rate_annual"] == pytest.approx(0.0)
    # Rust refuses leverage under the default selector; realtest runs it.
    assert margin["selector_mode"] == "realtest"

    capped = book.engine_options(bars, size=2.0, gross_cap=1.5)
    assert capped["max_gross_exposure"] == pytest.approx(1.5)
    assert capped["max_leverage"] == pytest.approx(1.5)


def test_leveraged_account_runs_and_can_exceed_100_percent_gross():
    from examples.starter_portfolio import book
    from examples.strategy_library._data import sessions
    from photontest.engine.run import run_backtest

    dates = sessions(pd.to_datetime(["2022-06-01", "2024-06-30"]))
    bars = _bars(book.ETF_SYMBOLS, dates)
    data = book.prepare_data(bars)
    options = {**book.engine_options(bars, size=2.0, gross_cap=1.5), "bar_core": "off",
               "analysis_start": str(dates[-120].date())}
    account = run_backtest(book.create_strategies(size=2.0), data, 1e6, options)[-1]
    assert account["equity_curve"]
    gross = account["gross_exposure_frac"]
    assert max(gross) <= 1.5 + 1e-9, "the gross cap must still bind"
    assert max(gross) > 1.0, "doubled sleeves on one rising panel should borrow"
