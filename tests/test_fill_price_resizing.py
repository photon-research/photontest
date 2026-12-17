"""
Tests for fill-time position resizing to prevent gap/split artifacts.

When use_prev_bar_for_entries=True, the engine computes desired shares using
the signal bar's close price.  If the fill bar's open differs significantly
(e.g. after a stock split or large gap), the original share count can vastly
over-allocate capital.

The fix re-computes desired shares at fill price so the intended dollar amount
(for qty_type=money) or equity fraction (for qty_type=percent) is respected
regardless of the price gap.

Wave D11: a market entry with no EntryTime set up on the prior bar is sized at that
bar's close, as an explicit NextOpen entry (the fill bar's open is unknown when the
order is sent). Fill-time resizing is the explicit ``qty_price="fill_price"`` opt-in.
"""

import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine_advanced_fast import run_backtest_advanced_fast


def _make_split_data_single(n_bars: int = 50, split_bar: int = 20):
    """Create single-symbol data with a reverse-split artifact.

    Before split_bar: close ~$10.
    At split_bar: open jumps to $50 (5x gap simulating bad adjusted data).
    After split_bar: stays ~$50.
    """
    dates = pd.bdate_range("2020-01-01", periods=n_bars)

    close = np.where(np.arange(n_bars) < split_bar, 10.0, 50.0)
    open_ = np.where(np.arange(n_bars) < split_bar, 10.0, 50.0)
    high = np.where(np.arange(n_bars) < split_bar, 10.5, 51.0)
    low = np.where(np.arange(n_bars) < split_bar, 9.5, 49.0)
    volume = np.full(n_bars, 1_000_000.0)

    rows = []
    for i in range(n_bars):
        rows.append((dates[i], "SYM_A", open_[i], high[i], low[i], close[i], volume[i]))

    df = (
        pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
        .set_index(["date", "symbol"])
        .sort_index()
    )
    return df


def _make_split_data_two_symbols(n_bars: int = 50, split_bar: int = 20):
    """Two symbols: SYM_A has a split artifact, SYM_B is stable at $20."""
    dates = pd.bdate_range("2020-01-01", periods=n_bars)

    rows = []
    for i in range(n_bars):
        # SYM_A: split at split_bar
        a_c = 10.0 if i < split_bar else 50.0
        a_o = 10.0 if i < split_bar else 50.0
        a_h = 10.5 if i < split_bar else 51.0
        a_l = 9.5 if i < split_bar else 49.0
        rows.append((dates[i], "SYM_A", a_o, a_h, a_l, a_c, 1_000_000))
        # SYM_B: stable
        rows.append((dates[i], "SYM_B", 20.0, 20.5, 19.5, 20.0, 1_000_000))

    df = (
        pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
        .set_index(["date", "symbol"])
        .sort_index()
    )
    return df


# ---------------------------------------------------------------------------
# Single-strategy fast path
# ---------------------------------------------------------------------------

class TestFillPriceResizingSingle:
    """Single-strategy arrays loop (use_prev_bar_for_entries=True)."""

    @pytest.mark.parametrize("qty_price, expected_shares", [(None, 100.0), ("fill_price", 20.0)])
    def test_money_sizing_clipped_at_fill_price(self, qty_price, expected_shares):
        """
        qty_type=money, quantity=1000.
        Signal at $10 → desired = 1000/10 = 100 shares (D11 default: the setup close).
        With qty_price="fill_price", desired recalc = 1000/50 = 20 shares × $50 = $1000.
        """
        df = _make_split_data_single(n_bars=30, split_bar=10)
        extra = {} if qty_price is None else {"qty_price": qty_price}

        strat = AdvancedStrategy(
            name="split_money",
            side="long",
            entry_setup="C < 15",  # fires on pre-split bars (close=$10)
            exit_rule="bars_held >= 3",
            max_positions=1,
            qty_type="money",
            quantity=1000,
            **extra,
        )

        result = run_backtest_advanced_fast(
            strat, df, initial_capital=10000,
            options={
                "use_prev_bar_for_entries": True,
                "use_arrays_single": True,
                "price_on_market": "open",
            },
        )

        trades = result.get("trades", [])
        assert len(trades) > 0, "Expected at least one trade"

        # Find trades that filled after the split (fill price near $50)
        split_trades = [t for t in trades if t["entry_price"] > 30]
        assert split_trades

        for t in split_trades:
            assert t["shares"] == pytest.approx(expected_shares), (
                f"shares={t['shares']:.2f}, entry_price={t['entry_price']:.2f}"
            )

    @pytest.mark.parametrize("qty_price, expected_shares", [(None, 100.0), ("fill_price", 20.0)])
    def test_percent_sizing_clipped_at_fill_price(self, qty_price, expected_shares):
        """
        qty_type=percent, quantity=0.10 (10%), equity $10000 (earlier trades are flat at $10).
        Signal at $10 → desired = 0.10 * 10000 / 10 = 100 shares (D11 default: the setup close).
        With qty_price="fill_price", desired = 0.10 * 10000 / 50 = 20 shares × $50 = $1000.
        """
        df = _make_split_data_single(n_bars=30, split_bar=10)
        extra = {} if qty_price is None else {"qty_price": qty_price}

        strat = AdvancedStrategy(
            name="split_pct",
            side="long",
            entry_setup="C < 15",
            exit_rule="bars_held >= 3",
            max_positions=1,
            qty_type="percent",
            quantity=0.10,
            **extra,
        )

        result = run_backtest_advanced_fast(
            strat, df, initial_capital=10000,
            options={
                "use_prev_bar_for_entries": True,
                "use_arrays_single": True,
                "price_on_market": "open",
            },
        )

        trades = result.get("trades", [])
        split_trades = [t for t in trades if t["entry_price"] > 30]
        assert split_trades

        for t in split_trades:
            assert t["shares"] == pytest.approx(expected_shares), (
                f"shares={t['shares']:.2f}, entry_price={t['entry_price']:.2f}"
            )

    def test_equity_stays_sane_after_split(self):
        """Equity should never go catastrophically negative from a split artifact."""
        df = _make_split_data_single(n_bars=50, split_bar=15)

        strat = AdvancedStrategy(
            name="equity_sane",
            side="long",
            entry_setup="C < 15",
            exit_rule="bars_held >= 5",
            max_positions=5,
            qty_type="money",
            quantity=2000,
        )

        result = run_backtest_advanced_fast(
            strat, df, initial_capital=10000,
            options={
                "use_prev_bar_for_entries": True,
                "use_arrays_single": True,
                "price_on_market": "open",
            },
        )

        equity = result.get("equity_curve", [])
        if equity:
            min_eq = min(equity)
            assert min_eq > -5000, (
                f"Equity went to {min_eq:.0f} — catastrophic blowup from split."
            )

    def test_moc_path_unaffected(self):
        """
        MOC (use_prev_bar_for_entries=False) evaluates and fills at same close.
        No gap between signal and fill price → no issue.
        """
        df = _make_split_data_single(n_bars=30, split_bar=10)

        strat = AdvancedStrategy(
            name="moc",
            side="long",
            entry_setup="C < 15",
            entry_time="this_close",
            exit_rule="bars_held >= 3",
            max_positions=1,
            qty_type="money",
            quantity=1000,
        )

        result = run_backtest_advanced_fast(
            strat, df, initial_capital=10000,
            options={
                "use_prev_bar_for_entries": False,
                "use_arrays_single": True,
            },
        )

        trades = result.get("trades", [])
        for t in trades:
            invested = t["shares"] * t["entry_price"]
            assert invested <= 1100, (
                f"MOC trade invested ${invested:.0f} but should be ~$1000."
            )

    def test_normal_data_no_regression(self):
        """
        On normal data (no gaps), fill-time resizing should not materially
        change behavior because signal close ≈ next open.
        """
        n_bars = 30
        dates = pd.bdate_range("2020-01-01", periods=n_bars)
        # Stable price at $20 with tiny jitter
        np.random.seed(42)
        close = 20.0 + np.cumsum(np.random.randn(n_bars) * 0.02)
        open_ = close + np.random.randn(n_bars) * 0.01
        high = np.maximum(open_, close) + 0.1
        low = np.minimum(open_, close) - 0.1

        rows = []
        for i in range(n_bars):
            rows.append((dates[i], "SYM_A", open_[i], high[i], low[i], close[i], 1_000_000.0))

        df = (
            pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
            .set_index(["date", "symbol"])
            .sort_index()
        )

        strat = AdvancedStrategy(
            name="normal",
            side="long",
            entry_setup="C > 0",
            exit_rule="bars_held >= 5",
            max_positions=1,
            qty_type="money",
            quantity=1000,
        )

        result = run_backtest_advanced_fast(
            strat, df, initial_capital=10000,
            options={
                "use_prev_bar_for_entries": True,
                "use_arrays_single": True,
                "price_on_market": "open",
            },
        )

        trades = result.get("trades", [])
        assert len(trades) > 0, "Expected trades on normal data"

        for t in trades:
            invested = t["shares"] * t["entry_price"]
            # Should be close to $1000 (small deviation OK from open≠close)
            assert 800 <= invested <= 1200, (
                f"Normal trade invested ${invested:.0f}, expected ~$1000."
            )


# ---------------------------------------------------------------------------
# Multi-strategy paths (legacy + RT-parity allocators)
# ---------------------------------------------------------------------------

class TestFillPriceResizingMulti:
    """Multi-strategy allocator paths."""

    @pytest.mark.parametrize("qty_price, expected_shares", [(None, 100.0), ("fill_price", 20.0)])
    def test_legacy_allocator_money_sizing_clipped(self, qty_price, expected_shares):
        """Multi-strategy legacy allocator: D11 sizes at the setup close; FillPrice clips at the fill."""
        df = _make_split_data_two_symbols(n_bars=30, split_bar=10)
        extra = {} if qty_price is None else {"qty_price": qty_price}

        strat = AdvancedStrategy(
            name="multi_split",
            side="long",
            entry_setup="C < 15",
            exit_rule="bars_held >= 3",
            setup_score="-1 * C",
            max_positions=2,
            qty_type="money",
            quantity=1000,
            **extra,
        )

        result = run_backtest_advanced_fast(
            [strat], df, initial_capital=10000,
            options={
                "use_prev_bar_for_entries": True,
                "use_arrays_multi": True,
                "price_on_market": "open",
            },
        )

        # Multi returns a list of per-strategy results
        if isinstance(result, list):
            trades = result[0].get("trades", [])
        else:
            trades = result.get("trades", [])

        split_trades = [t for t in trades if t.get("entry_price", 0) > 30]
        assert split_trades

        for t in split_trades:
            assert t["shares"] == pytest.approx(expected_shares), (
                f"shares={t['shares']:.2f}, entry_price={t['entry_price']:.2f}"
            )

    @pytest.mark.parametrize("qty_price, expected_shares", [("order_price", 100.0), ("fill_price", 20.0)])
    def test_rt_allocator_money_sizing_uses_qty_price(self, qty_price, expected_shares):
        """Native default sizes at the order price; FillPrice opts into fill resizing."""
        df = _make_split_data_two_symbols(n_bars=30, split_bar=10)

        strat = AdvancedStrategy(
            name="rt_split",
            side="long",
            entry_setup="C < 15",
            exit_rule="bars_held >= 3",
            setup_score="-1 * C",
            max_positions=2,
            qty_type="money",
            quantity=1000,
            qty_price=qty_price,
        )

        result = run_backtest_advanced_fast(
            [strat], df, initial_capital=10000,
            options={
                "use_prev_bar_for_entries": True,
                "allocator_mode": "realtest",
                "shared_cash": True,
                "price_on_market": "open",
            },
        )

        if isinstance(result, list):
            trades = result[0].get("trades", [])
        else:
            trades = result.get("trades", [])

        split_trades = [t for t in trades if t.get("entry_price", 0) > 30]

        assert split_trades, "Expected the opening gap trade"
        assert [(t["shares"], t["entry_price"]) for t in split_trades] == [(expected_shares, 50.0)]
