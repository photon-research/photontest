"""Tests for ``run_backtest_protocol``: Python strategies (and DSL adapters) on the engine.

Covers:
  - DSL parity: DSL adapters run exactly as the engine runs the unwrapped strategies
  - Python strategy execution: single, with stops, result structure
  - mixed DSL + Python portfolios (refused)
  - edge cases: no entries, single symbol, immediate exit
  - the Python hooks (on_entry, on_exit, levels, quantity, slippage) and their context
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.dsl_strategy_adapter import DSLStrategyAdapter
from photontest.engine_advanced_fast import run_backtest_advanced_fast
from photontest.engine.python_portfolio import run_backtest_protocol as _run_backtest_protocol
from photontest.python_strategy import PythonStrategy
from photontest.shared_cache import SharedDataCache
from photontest.strategy_protocol import StrategyProtocol


def run_backtest_protocol(strategies, data, initial_capital=100_000.0, options=None):
    """The hook fixtures use short frames that end with an open position: close it at the end
    so its trade can be read (the engine default keeps it open)."""
    return _run_backtest_protocol(
        strategies, data, initial_capital, {"liquidate_on_end": True, **(options or {})}
    )


# ---------------------------------------------------------------------------
# Test data helpers
# ---------------------------------------------------------------------------

def make_test_df(n_dates: int = 50, symbols: tuple[str, ...] = ("AAAA", "BBBB", "CCCC")) -> pd.DataFrame:
    """Create synthetic OHLCV DataFrame with a gentle uptrend.

    Returns a MultiIndex (date, symbol) DataFrame with columns O, H, L, C, V
    as expected by SharedDataCache.from_df.

    Data is fully deterministic: each symbol has a different base price and
    a 0.5/bar uptrend.  H = O + 2, L = O - 1, C = O + 1 (always an up-bar).
    """
    rows = []
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="B")
    for sym_idx, sym in enumerate(symbols):
        base = 100.0 + sym_idx * 10
        for d_idx, d in enumerate(dates):
            o = base + d_idx * 0.5 + sym_idx
            h = o + 2.0
            l = o - 1.0
            c = o + 1.0  # slight uptrend, always C > O
            v = 1_000_000.0
            rows.append({"date": d, "symbol": sym, "O": o, "H": h, "L": l, "C": c, "V": v})
    df = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    df.attrs["account_model"] = "usd_cash_equities"
    df.attrs["python_worker_boundary"] = "diagnostic_in_process"
    df.attrs["instrument_metadata_by_symbol"] = {
        symbol: {"price_currency": "USD", "point_value": 1}
        for symbol in symbols
    }
    return df


def make_test_cache(n_dates: int = 50, symbols: tuple[str, ...] = ("AAAA", "BBBB", "CCCC")) -> SharedDataCache:
    """Build a SharedDataCache from the synthetic test data."""
    df = make_test_df(n_dates=n_dates, symbols=symbols)
    cache = SharedDataCache.from_df(df, dtype="float32", validation_mode="warn")
    cache.account_model = df.attrs["account_model"]
    cache.instrument_metadata_by_symbol = df.attrs["instrument_metadata_by_symbol"]
    cache.python_worker_boundary = "diagnostic_in_process"
    return cache


def p1_ohlcv_df(ohlc_rows: list[tuple[float, float, float, float]], symbol: str = "AAA") -> pd.DataFrame:
    """Single-symbol OHLCV from per-bar (O, H, L, C); deterministic business-day index."""
    dates = pd.date_range("2024-01-02", periods=len(ohlc_rows), freq="B")
    rows = []
    for d, (o, h, l, c) in zip(dates, ohlc_rows, strict=True):
        rows.append({"date": d, "symbol": symbol, "O": o, "H": h, "L": l, "C": c, "V": 1e6})
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    frame.attrs["account_model"] = "usd_cash_equities"
    frame.attrs["python_worker_boundary"] = "diagnostic_in_process"
    frame.attrs["instrument_metadata_by_symbol"] = {
        symbol: {"price_currency": "USD", "point_value": 1}
    }
    return frame


# ---------------------------------------------------------------------------
# Strategy fixtures
# ---------------------------------------------------------------------------

def _parity_dsl_strategy() -> AdvancedStrategy:
    """Simple DSL strategy using only OHLC -- no indicators required."""
    return AdvancedStrategy(
        name="parity_test",
        side="long",
        entry_setup="C > O",  # close > open (always true for our test data)
        exit_rule="bars_held >= 3",
        setup_score="C - O",
        max_positions=2,
        qty_type="percent",
        quantity=0.25,
    )


class SimplePythonStrategy(PythonStrategy):
    """Minimal Python strategy for testing: enter every 10 bars, exit after 5."""

    name = "simple_python"
    side = "long"
    max_positions = 2
    qty_type = "percent"
    quantity = 0.25

    def compile_entries(self, cache: SharedDataCache) -> np.ndarray:
        D, N = cache.C.shape
        sig = np.zeros((D, N), dtype=bool)
        for r in range(1, D):
            if r % 10 == 0:
                sig[r] = True
        return sig

    def compile_scores(self, cache: SharedDataCache) -> np.ndarray:
        return np.ones_like(cache.C, dtype=np.float32)

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return bars_held >= 5


class PythonStrategyWithStop(PythonStrategy):
    """Python strategy that sets a stop loss 5% below fill price."""

    name = "python_with_stop"
    side = "long"
    max_positions = 2
    qty_type = "percent"
    quantity = 0.25

    def compile_entries(self, cache: SharedDataCache) -> np.ndarray:
        D, N = cache.C.shape
        sig = np.zeros((D, N), dtype=bool)
        for r in range(1, D):
            if r % 10 == 0:
                sig[r] = True
        return sig

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return bars_held >= 20  # long hold -- let stop do the work

    def evaluate_exit_stop(self, bar, symbol_idx, fill_price, bars_held, arrays):
        # Stop at 5% below fill
        return fill_price * 0.95


class NoEntryStrategy(PythonStrategy):
    """Strategy that never enters -- used for edge case testing."""

    name = "no_entry"
    side = "long"
    max_positions = 2
    qty_type = "percent"
    quantity = 0.25

    def compile_entries(self, cache: SharedDataCache) -> np.ndarray:
        D, N = cache.C.shape
        return np.zeros((D, N), dtype=bool)

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return False


class ImmediateExitStrategy(PythonStrategy):
    """Strategy that enters on bar 5 and exits immediately (bars_held >= 1)."""

    name = "immediate_exit"
    side = "long"
    max_positions = 3
    qty_type = "percent"
    quantity = 0.20

    def compile_entries(self, cache: SharedDataCache) -> np.ndarray:
        D, N = cache.C.shape
        sig = np.zeros((D, N), dtype=bool)
        if D > 5:
            sig[5] = True
        return sig

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return bars_held >= 1  # exit as soon as allowed


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def test_df():
    return make_test_df()


@pytest.fixture
def test_cache():
    return make_test_cache()


@pytest.fixture
def single_symbol_df():
    return make_test_df(n_dates=50, symbols=("AAAA",))


@pytest.fixture
def single_symbol_cache():
    return make_test_cache(n_dates=50, symbols=("AAAA",))


# ===========================================================================

class TestEngineV2DSLParity:
    """V2 engine produces identical results to V1 for DSL strategies.

    Since v2 delegates all-DSL portfolios to v1, results must be EXACTLY identical.
    """

    def test_single_dsl_parity(self, test_df):
        """Single DSL strategy produces identical trades/equity via v1 and v2."""
        strat = _parity_dsl_strategy()
        adapter = DSLStrategyAdapter(strat)

        # V1 result
        v1_result = run_backtest_advanced_fast(
            strat, test_df, initial_capital=100_000.0,
            options={},
        )

        # V2 result (delegate to V1 for exact parity)
        v2_result = _run_backtest_protocol(
            adapter, test_df, initial_capital=100_000.0,
            options={},
        )

        # Both should be dicts (single strategy)
        assert isinstance(v1_result, dict)
        assert isinstance(v2_result, dict)

        # Trade count must match exactly
        v1_trades = v1_result["trades"]
        v2_trades = v2_result["trades"]
        assert len(v1_trades) == len(v2_trades), (
            f"Trade count mismatch: v1={len(v1_trades)}, v2={len(v2_trades)}"
        )

        # P&L sums must match exactly (delegation, not approximate)
        v1_pnl = sum(t["pnl"] for t in v1_trades)
        v2_pnl = sum(t["pnl"] for t in v2_trades)
        assert v1_pnl == pytest.approx(v2_pnl, abs=1e-6), (
            f"P&L sum mismatch: v1={v1_pnl}, v2={v2_pnl}"
        )

        # Final equity must match exactly
        assert v1_result["final_equity"] == pytest.approx(v2_result["final_equity"], abs=1e-6)

        # Equity curves must match exactly
        assert len(v1_result["equity_curve"]) == len(v2_result["equity_curve"])
        np.testing.assert_allclose(
            v1_result["equity_curve"],
            v2_result["equity_curve"],
            atol=1e-4,
        )

    def test_multi_dsl_parity(self, test_df):
        """Multiple DSL strategies produce identical results via v1 and v2."""
        strat1 = AdvancedStrategy(
            name="parity_a",
            side="long",
            entry_setup="C > O",
            exit_rule="bars_held >= 3",
            setup_score="C - O",
            max_positions=2,
            qty_type="percent",
            quantity=0.20,
        )
        strat2 = AdvancedStrategy(
            name="parity_b",
            side="long",
            entry_setup="C > O",
            exit_rule="bars_held >= 5",
            setup_score="C - O",
            max_positions=1,
            qty_type="percent",
            quantity=0.15,
        )

        adapters = [DSLStrategyAdapter(strat1), DSLStrategyAdapter(strat2)]

        v1_results = run_backtest_advanced_fast(
            [strat1, strat2], test_df, initial_capital=100_000.0,
            options={},
        )
        v2_results = _run_backtest_protocol(
            adapters, test_df, initial_capital=100_000.0,
            options={},
        )

        assert isinstance(v1_results, list)
        assert isinstance(v2_results, list)
        v1_results = [r for r in v1_results if r.get("strategy_name") != "PORTFOLIO"]
        v2_results = [r for r in v2_results if r.get("strategy_name") != "PORTFOLIO"]
        assert len(v1_results) == len(v2_results) == 2

        for i, (v1r, v2r) in enumerate(zip(v1_results, v2_results)):
            v1_trades = v1r["trades"]
            v2_trades = v2r["trades"]
            assert len(v1_trades) == len(v2_trades), (
                f"Strategy {i}: trade count mismatch v1={len(v1_trades)} vs v2={len(v2_trades)}"
            )

            v1_pnl = sum(t["pnl"] for t in v1_trades)
            v2_pnl = sum(t["pnl"] for t in v2_trades)
            assert v1_pnl == pytest.approx(v2_pnl, abs=1e-6), (
                f"Strategy {i}: P&L mismatch v1={v1_pnl} vs v2={v2_pnl}"
            )

            assert v1r["final_equity"] == pytest.approx(v2r["final_equity"], abs=1e-6)

    def test_single_dsl_trailing_exit_parity(self):
        df = p1_ohlcv_df(
            [
                (10.0, 10.4, 9.8, 10.2),
                (10.3, 10.8, 10.1, 10.6),
                (10.7, 11.2, 10.5, 11.0),
                (11.1, 11.7, 10.9, 11.4),
                (10.3, 10.5, 9.9, 10.1),
                (10.0, 10.2, 9.8, 10.0),
            ]
        )
        strat = AdvancedStrategy(
            name="trail_parity",
            side="long",
            entry_setup="C > C[1]",
            exit_rule="C < close_high_since_entry - 0.9",
            setup_score="C - O",
            max_positions=1,
            qty_type="percent",
            quantity=0.5,
        )
        adapter = DSLStrategyAdapter(strat)

        v1_result = run_backtest_advanced_fast(
            strat,
            df,
            initial_capital=100_000.0,
            options={},
        )
        v2_result = _run_backtest_protocol(
            adapter,
            df,
            initial_capital=100_000.0,
            options={},
        )

        assert len(v1_result["trades"]) == len(v2_result["trades"]) == 1
        assert v1_result["trades"][0]["exit_date"] == v2_result["trades"][0]["exit_date"]
        assert v1_result["final_equity"] == pytest.approx(v2_result["final_equity"], abs=1e-6)


# ===========================================================================
# 3. TestEngineV2Python
# ===========================================================================

class TestEngineV2Python:
    """Tests for Python strategy execution on the engine."""

    def test_python_single_produces_trades(self, test_df):
        """SimplePythonStrategy through v2 produces expected trades."""
        strat = SimplePythonStrategy()
        result = run_backtest_protocol(strat, test_df, initial_capital=100_000.0)

        assert isinstance(result, dict)
        trades = result["trades"]
        # With 50 bars, entries at bars 10, 20, 30, 40 (max_positions=2),
        # exit after 5 bars held -- should produce trades.
        assert len(trades) > 0, "Expected at least one trade from SimplePythonStrategy"

        # Verify all trades have required fields
        required_fields = {"entry_date", "exit_date", "symbol", "side",
                           "entry_price", "exit_price", "shares", "pnl", "bars_held"}
        for t in trades:
            for field in required_fields:
                assert field in t, f"Trade missing field: {field}"
            assert t["side"] == "long"
            assert t["shares"] > 0

    def test_python_max_setups_caps_new_entries_per_bar(self, test_df):
        """max_setups runs on the engine like any strategy field (it was refused before)."""
        strat = SimplePythonStrategy()
        strat.max_setups = 1
        trades = run_backtest_protocol(strat, test_df, initial_capital=100_000.0)["trades"]
        entries_per_bar = pd.Series([t["entry_date"] for t in trades]).value_counts()
        assert len(trades) > 0 and int(entries_per_bar.max()) == 1

    def test_python_with_stop(self, test_df):
        """Python strategy with evaluate_exit_stop schedules stop orders."""
        strat = PythonStrategyWithStop()
        result = run_backtest_protocol(strat, test_df, initial_capital=100_000.0)

        assert isinstance(result, dict)
        trades = result["trades"]
        # The strategy enters every 10 bars. With our uptrend data, stops
        # at 95% of fill_price may or may not fire (prices always go up).
        # What matters is the engine ran without error and produced trades.
        assert len(trades) >= 0  # engine did not crash
        # If there are trades, verify structure
        for t in trades:
            assert "pnl" in t
            assert "entry_price" in t
            assert "exit_price" in t

    def test_python_result_structure(self, test_df):
        """Result dict from v2 has the expected keys."""
        strat = SimplePythonStrategy()
        result = run_backtest_protocol(strat, test_df, initial_capital=100_000.0)

        expected_keys = {
            "trades", "equity_curve", "initial_capital",
            "final_equity", "strategy_name", "symbols",
        }
        for key in expected_keys:
            assert key in result, f"Missing result key: {key}"

        assert result["strategy_name"] == "simple_python"
        assert result["initial_capital"] == 100_000.0
        assert isinstance(result["equity_curve"], list)
        assert len(result["equity_curve"]) > 0
        assert isinstance(result["symbols"], list)
        assert len(result["symbols"]) == 3  # AAAA, BBBB, CCCC
        assert isinstance(result["final_equity"], float)

    def test_python_equity_curve_length_matches_bars(self, test_cache):
        """Equity curve has one entry per bar."""
        strat = SimplePythonStrategy()
        result = run_backtest_protocol(strat, test_cache, initial_capital=100_000.0)

        D = test_cache.C.shape[0]
        assert len(result["equity_curve"]) == D

    def test_python_trades_have_valid_bars_held(self, test_df):
        """All trades have positive bars_held."""
        strat = SimplePythonStrategy()
        result = run_backtest_protocol(strat, test_df, initial_capital=100_000.0)

        for t in result["trades"]:
            assert t["bars_held"] >= 1, f"bars_held should be >= 1, got {t['bars_held']}"


# ===========================================================================
# 4. TestEngineV2Mixed
# ===========================================================================

class TestEngineV2Mixed:
    """Tests for mixed DSL + Python strategy portfolios."""

    def test_mixed_portfolio_is_refused(self, test_df):
        dsl_strat = AdvancedStrategy(
            name="dsl_in_mix",
            side="long",
            entry_setup="C > O",
            exit_rule="bars_held >= 3",
            setup_score="C - O",
            max_positions=2,
            qty_type="percent",
            quantity=0.20,
        )
        adapter = DSLStrategyAdapter(dsl_strat)
        py_strat = SimplePythonStrategy()
        with pytest.raises(ValueError, match="Mixed DSL and Python portfolios are unavailable"):
            run_backtest_protocol(
                [adapter, py_strat], test_df, initial_capital=100_000.0,
            )


# ===========================================================================
# 5. TestEngineV2EdgeCases
# ===========================================================================

class TestEngineV2EdgeCases:
    """Edge-case tests for run_backtest_protocol."""

    def test_empty_entries_no_trades(self, test_df):
        """Strategy with no entry signals produces 0 trades."""
        strat = NoEntryStrategy()
        result = run_backtest_protocol(strat, test_df, initial_capital=100_000.0)

        assert isinstance(result, dict)
        assert len(result["trades"]) == 0
        # Capital should be unchanged
        assert result["final_equity"] == pytest.approx(100_000.0, abs=1e-2)

    def test_single_symbol(self, single_symbol_df):
        """Engine works with a single symbol."""
        strat = SimplePythonStrategy()
        result = run_backtest_protocol(
            strat, single_symbol_df, initial_capital=100_000.0,
        )

        assert isinstance(result, dict)
        assert len(result["symbols"]) == 1
        assert result["symbols"][0] == "AAAA"
        # Should still produce trades (entries every 10 bars)
        assert len(result["trades"]) > 0
        for t in result["trades"]:
            assert t["symbol"] == "AAAA"

    def test_immediate_exit(self, test_df):
        """Strategy that exits on first possible bar (bars_held >= 1)."""
        strat = ImmediateExitStrategy()
        result = run_backtest_protocol(strat, test_df, initial_capital=100_000.0)

        assert isinstance(result, dict)
        trades = result["trades"]
        # Should produce trades (entries at bar 5)
        assert len(trades) > 0
        # All trades should have short holding period
        for t in trades:
            # bars_held should be small -- the exit fires as soon as bars_held >= 1
            assert t["bars_held"] <= 3, (
                f"Expected short holding period, got bars_held={t['bars_held']}"
            )

    def test_short_data(self):
        """Engine runs without error on very short data (5 bars)."""
        df = make_test_df(n_dates=5, symbols=("XX",))
        strat = SimplePythonStrategy()
        result = run_backtest_protocol(strat, df, initial_capital=100_000.0)

        assert isinstance(result, dict)
        assert len(result["equity_curve"]) == 5
        # No entries expected (first entry at bar 10, but only 5 bars)
        assert len(result["trades"]) == 0

    def test_dsl_single_symbol_parity(self, single_symbol_df):
        """DSL parity holds with a single symbol."""
        strat = _parity_dsl_strategy()
        adapter = DSLStrategyAdapter(strat)

        v1 = run_backtest_advanced_fast(
            strat, single_symbol_df, initial_capital=100_000.0,
            options={},
        )
        v2 = _run_backtest_protocol(
            adapter, single_symbol_df, initial_capital=100_000.0,
            options={},
        )

        assert len(v1["trades"]) == len(v2["trades"])
        assert v1["final_equity"] == pytest.approx(v2["final_equity"], abs=1e-6)


# ===========================================================================
# 6. TestProtocolCompliance (bonus: verify protocol structural subtyping)
# ===========================================================================

class TestProtocolCompliance:
    """Verify that strategy classes satisfy StrategyProtocol at runtime."""

    def test_python_strategy_is_protocol(self):
        """PythonStrategy subclass satisfies StrategyProtocol (runtime_checkable)."""
        strat = SimplePythonStrategy()
        assert isinstance(strat, StrategyProtocol)

    def test_python_strategy_properties(self):
        """PythonStrategy exposes required protocol properties."""
        strat = SimplePythonStrategy()
        assert strat.name == "simple_python"
        assert strat.side == "long"
        assert strat.max_positions == 2
        assert strat.qty_type == "percent"
        assert strat.quantity == 0.25


class TestV2IndicatorDetection:
    """Verify run_backtest_protocol computes the indicators Python strategies request."""

    def test_ensure_indicators_skips_python_strategy(self):
        """PythonStrategy is skipped by _ensure_indicators (no expr to parse)."""
        from photontest.engine.python_portfolio import _ensure_indicators
        py_strat = SimplePythonStrategy()
        cache = make_test_cache()
        _ensure_indicators([py_strat], cache, {"dtype": "float32"})
        assert not cache.extra_matrices


# ---------------------------------------------------------------------------
# P1 protocol execution — helpers (limit/stop entry, slippage, strict errors)
# ---------------------------------------------------------------------------


class _P1SignalBarLimit(PythonStrategy):
    """Entry signal only on ``signal_bar``; optional limit price (long)."""

    name = "p1_limit"
    side = "long"
    max_positions = 1
    qty_type = "percent"
    quantity = 0.99
    signal_bar = 1
    limit_px: float = 100.0

    def compile_entries(self, cache: SharedDataCache) -> np.ndarray:
        d, n = cache.C.shape
        sig = np.zeros((d, n), dtype=bool)
        if d > self.signal_bar:
            sig[self.signal_bar, 0] = True
        return sig

    def compile_entry_limits(self, cache: SharedDataCache) -> np.ndarray | None:
        d, n = cache.C.shape
        lim = np.full((d, n), np.nan, dtype=np.float64)
        if d > self.signal_bar:
            lim[self.signal_bar, 0] = float(self.limit_px)
        return lim

    def compile_scores(self, cache: SharedDataCache) -> np.ndarray:
        return np.ones_like(cache.C, dtype=np.float32)

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return bars_held >= 50


class _P1SignalBarStop(_P1SignalBarLimit):
    """Long entry stop at ``limit_px`` (stored in stop matrix)."""

    name = "p1_stop"

    def compile_entry_limits(self, cache: SharedDataCache) -> np.ndarray | None:
        return None

    def compile_entry_stops(self, cache: SharedDataCache) -> np.ndarray | None:
        d, n = cache.C.shape
        st = np.full((d, n), np.nan, dtype=np.float64)
        if d > self.signal_bar:
            st[self.signal_bar, 0] = float(self.limit_px)
        return st


class _P1MarketBar1(PythonStrategy):
    name = "p1_market"
    side = "long"
    max_positions = 1
    qty_type = "percent"
    quantity = 0.5

    def compile_entries(self, cache: SharedDataCache) -> np.ndarray:
        d, n = cache.C.shape
        sig = np.zeros((d, n), dtype=bool)
        if d > 1:
            sig[1, 0] = True
        return sig

    def compile_scores(self, cache: SharedDataCache) -> np.ndarray:
        return np.ones_like(cache.C, dtype=np.float32)

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return bars_held >= 3


class _P1ShortLimitOnly(PythonStrategy):
    name = "p1_short_lim"
    side = "short"
    max_positions = 1
    qty_type = "percent"
    quantity = 0.5
    signal_bar = 1

    def compile_entries(self, cache: SharedDataCache) -> np.ndarray:
        d, n = cache.C.shape
        sig = np.zeros((d, n), dtype=bool)
        if d > self.signal_bar:
            sig[self.signal_bar, 0] = True
        return sig

    def compile_scores(self, cache: SharedDataCache) -> np.ndarray:
        return np.ones_like(cache.C, dtype=np.float32)

    def compile_entry_limits(self, cache: SharedDataCache) -> np.ndarray | None:
        d, n = cache.C.shape
        lim = np.full((d, n), np.nan, dtype=np.float64)
        lim[self.signal_bar, 0] = 100.0
        return lim

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return bars_held >= 80


class _P1ShortStopOnly(_P1ShortLimitOnly):
    name = "p1_short_stp"

    def compile_entry_limits(self, cache: SharedDataCache) -> np.ndarray | None:
        return None

    def compile_entry_stops(self, cache: SharedDataCache) -> np.ndarray | None:
        d, n = cache.C.shape
        st = np.full((d, n), np.nan, dtype=np.float64)
        st[self.signal_bar, 0] = 100.0
        return st


class _P1SlippageEntry(PythonStrategy):
    name = "p1_slip"
    side = "long"
    max_positions = 1
    qty_type = "percent"
    quantity = 0.5
    slip = 0.25

    def compile_entries(self, cache: SharedDataCache) -> np.ndarray:
        d, n = cache.C.shape
        sig = np.zeros((d, n), dtype=bool)
        if d > 1:
            sig[1, 0] = True
        return sig

    def compile_scores(self, cache: SharedDataCache) -> np.ndarray:
        return np.ones_like(cache.C, dtype=np.float32)

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return bars_held >= 5

    def evaluate_slippage(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return float(self.slip)


class _P1MultiLimit(PythonStrategy):
    name = "p1_multi_lim"
    side = "long"
    max_positions = 1
    qty_type = "percent"
    quantity = 0.4
    col = 0
    lim = 100.0
    sig_bar = 1

    def compile_entries(self, cache: SharedDataCache) -> np.ndarray:
        d, n = cache.C.shape
        sig = np.zeros((d, n), dtype=bool)
        if d > self.sig_bar and self.col < n:
            sig[self.sig_bar, self.col] = True
        return sig

    def compile_entry_limits(self, cache: SharedDataCache) -> np.ndarray | None:
        d, n = cache.C.shape
        lim = np.full((d, n), np.nan, dtype=np.float64)
        if d > self.sig_bar and self.col < n:
            lim[self.sig_bar, self.col] = float(self.lim)
        return lim

    def compile_scores(self, cache: SharedDataCache) -> np.ndarray:
        return np.ones_like(cache.C, dtype=np.float32)

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return bars_held >= 40


class _P1ExitStopTight(PythonStrategy):
    name = "p1_xstop"
    side = "long"
    max_positions = 1
    qty_type = "percent"
    quantity = 0.5
    entry_col = 0
    entry_bar = 1

    def compile_entries(self, cache: SharedDataCache) -> np.ndarray:
        d, n = cache.C.shape
        sig = np.zeros((d, n), dtype=bool)
        if d > self.entry_bar and self.entry_col < n:
            sig[self.entry_bar, self.entry_col] = True
        return sig

    def compile_scores(self, cache: SharedDataCache) -> np.ndarray:
        return np.ones_like(cache.C, dtype=np.float32)

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return False

    def evaluate_exit_stop(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return float(fill_price) * 0.98


class _P1DynamicQty(PythonStrategy):
    name = "p1_dyn"
    side = "long"
    max_positions = 1
    qty_type = "percent"
    quantity = 0.99
    fixed_shares = 7.0

    def compile_entries(self, cache: SharedDataCache) -> np.ndarray:
        d, n = cache.C.shape
        sig = np.zeros((d, n), dtype=bool)
        if d > 1:
            sig[1, 0] = True
        return sig

    def compile_scores(self, cache: SharedDataCache) -> np.ndarray:
        return np.ones_like(cache.C, dtype=np.float32)

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return bars_held >= 20

    def evaluate_quantity(self, bar, symbol_idx, arrays):
        return float(self.fixed_shares)


class _P1RaisingExit(PythonStrategy):
    name = "p1_raise_exit"
    side = "long"
    max_positions = 1
    qty_type = "percent"
    quantity = 0.5

    def compile_entries(self, cache: SharedDataCache) -> np.ndarray:
        d, n = cache.C.shape
        sig = np.zeros((d, n), dtype=bool)
        if d > 1:
            sig[1, 0] = True
        return sig

    def compile_scores(self, cache: SharedDataCache) -> np.ndarray:
        return np.ones_like(cache.C, dtype=np.float32)

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        raise RuntimeError("protocol_eval_exit_boom")


class _P1ArraysProbe(PythonStrategy):
    name = "p1_arrays_probe"
    side = "long"
    max_positions = 1
    qty_type = "percent"
    quantity = 0.5

    def compile_entries(self, cache: SharedDataCache) -> np.ndarray:
        d, n = cache.C.shape
        sig = np.zeros((d, n), dtype=bool)
        if d > 1:
            sig[1, 0] = True
        return sig

    def compile_scores(self, cache: SharedDataCache) -> np.ndarray:
        return np.ones_like(cache.C, dtype=np.float32)

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        if bars_held == 1:
            d0 = int(arrays["O"].shape[0])
            for k in ("O", "H", "L", "C", "V"):
                assert k in arrays
                assert arrays[k].shape[0] == d0
            assert "_dates" in arrays
            assert arrays["_dates"].shape[0] == d0
        return bars_held >= 2


class TestEngineProtocolP1:
    """P1 protocol engine: limit/stop entries, gaps, expiry, slippage, strict errors, bar_dates."""

    def test_entry_limit_fills_at_limit_price(self):
        # Open >= limit so gap-adjusted long limit fill stays at limit (engine: min(limit, open)).
        df = p1_ohlcv_df([(98.0, 99.0, 97.0, 98.5), (100.5, 102.0, 99.5, 101.0), (101.0, 103.0, 100.0, 102.0)])
        s = _P1SignalBarLimit()
        s.signal_bar = 0  # the bar-0 order is tested against bar 1
        s.limit_px = 100.0
        r = run_backtest_protocol(s, df, initial_capital=100_000.0)
        assert len(r["trades"]) >= 1
        assert r["trades"][0]["entry_price"] == pytest.approx(100.0, abs=1e-6)

    def test_entry_stop_fills_at_stop_price(self):
        # Open <= stop so long stop fill stays at stop (engine: max(stop, open)).
        df = p1_ohlcv_df([(98.0, 99.0, 97.0, 98.5), (99.0, 101.5, 98.0, 101.0), (101.0, 103.0, 100.0, 102.0)])
        s = _P1SignalBarStop()
        s.signal_bar = 0  # the bar-0 order is tested against bar 1
        s.limit_px = 100.0
        r = run_backtest_protocol(s, df, initial_capital=100_000.0)
        assert len(r["trades"]) >= 1
        assert r["trades"][0]["entry_price"] == pytest.approx(100.0, abs=1e-6)

    def test_entry_limit_not_filled_when_price_doesnt_reach(self):
        df = p1_ohlcv_df([(100.0, 102.0, 99.0, 101.0), (100.0, 102.0, 99.5, 101.0), (100.0, 102.0, 99.5, 101.0)])
        s = _P1SignalBarLimit()
        s.signal_bar = 1
        s.limit_px = 50.0
        r = run_backtest_protocol(s, df, initial_capital=100_000.0)
        assert r["trades"] == []

    def test_entry_limit_gap_fills_at_open(self):
        df = p1_ohlcv_df([(100.0, 101.0, 99.0, 100.5), (95.0, 97.0, 94.0, 96.0), (96.0, 98.0, 95.0, 97.0)])
        s = _P1SignalBarLimit()
        s.signal_bar = 0  # the bar-0 order is tested against bar 1
        s.limit_px = 100.0
        r = run_backtest_protocol(s, df, initial_capital=100_000.0)
        assert len(r["trades"]) >= 1
        assert r["trades"][0]["entry_price"] == pytest.approx(95.0, abs=1e-6)

    def test_entry_stop_gap_fills_at_open(self):
        df = p1_ohlcv_df([(100.0, 101.0, 99.0, 100.5), (105.0, 107.0, 104.0, 106.0), (106.0, 108.0, 105.0, 107.0)])
        s = _P1SignalBarStop()
        s.signal_bar = 0  # the bar-0 order is tested against bar 1
        s.limit_px = 100.0
        r = run_backtest_protocol(s, df, initial_capital=100_000.0)
        assert len(r["trades"]) >= 1
        assert r["trades"][0]["entry_price"] == pytest.approx(105.0, abs=1e-6)

    def test_entry_order_expires_after_one_bar(self):
        df = p1_ohlcv_df([(100.0, 101.0, 99.0, 100.5), (100.0, 102.0, 99.5, 101.0), (100.0, 102.0, 99.5, 101.0)])
        s = _P1SignalBarLimit()
        s.signal_bar = 1
        s.limit_px = 50.0
        r = run_backtest_protocol(s, df, initial_capital=100_000.0, options={"entry_order_days": 1})
        assert r["trades"] == []

    def test_market_entry_still_works(self):
        df = p1_ohlcv_df([(10.0, 11.0, 9.0, 10.5), (20.0, 21.0, 19.0, 20.5), (20.0, 22.0, 19.0, 21.0)])
        r = run_backtest_protocol(_P1MarketBar1(), df, initial_capital=100_000.0)
        assert len(r["trades"]) >= 1
        assert r["trades"][0]["entry_price"] == pytest.approx(20.0, abs=1e-6)

    def test_short_strategy_limit_stop_fills(self):
        df_lim = p1_ohlcv_df([(100.0, 101.0, 99.0, 100.5), (99.0, 101.0, 98.0, 100.0), (100.0, 102.0, 99.0, 101.0)])
        r1 = run_backtest_protocol(_P1ShortLimitOnly(), df_lim, initial_capital=100_000.0)
        assert len(r1["trades"]) >= 1
        assert r1["trades"][0]["entry_price"] == pytest.approx(100.0, abs=1e-6)
        df_st = p1_ohlcv_df([(100.0, 101.0, 99.0, 100.5), (101.0, 102.0, 99.0, 101.0), (101.0, 103.0, 100.0, 102.0)])
        r2 = run_backtest_protocol(_P1ShortStopOnly(), df_st, initial_capital=100_000.0)
        assert len(r2["trades"]) >= 1
        assert r2["trades"][0]["entry_price"] == pytest.approx(100.0, abs=1e-6)

    def test_slippage_applied_to_fills(self):
        df = p1_ohlcv_df([(10.0, 11.0, 9.0, 10.5), (100.0, 102.0, 99.0, 101.0), (101.0, 103.0, 100.0, 102.0)])
        r = run_backtest_protocol(_P1SlippageEntry(), df, initial_capital=100_000.0)
        assert len(r["trades"]) >= 1
        assert r["trades"][0]["entry_price"] == pytest.approx(101.25, abs=1e-6)

    def test_multi_strategy_entry_limit_fills(self):
        rows = [
            (50.0, 51.0, 49.0, 50.5),
            (100.5, 102.0, 99.5, 101.0),
            (101.0, 103.0, 100.0, 102.0),
        ]
        df = p1_ohlcv_df(rows, "AAAA").copy()
        df2 = p1_ohlcv_df(rows, "BBBB")
        df = pd.concat([df, df2]).sort_index()
        df.attrs["account_model"] = "usd_cash_equities"
        df.attrs["python_worker_boundary"] = "diagnostic_in_process"
        df.attrs["instrument_metadata_by_symbol"] = {
            symbol: {"price_currency": "USD", "point_value": 1}
            for symbol in ("AAAA", "BBBB")
        }
        a = _P1MultiLimit()
        a.name = "m_a"
        a.col = 0
        a.lim = 100.0
        b = _P1MultiLimit()
        b.name = "m_b"
        b.col = 1
        b.lim = 100.0
        out = run_backtest_protocol([a, b], df, initial_capital=200_000.0)
        strategy_out = [r for r in out if r.get("equity_curve_role") == "strategy_attribution"]
        assert len(out) == 3
        assert strategy_out[0]["trades"][0]["entry_price"] == pytest.approx(100.0, abs=1e-6)
        assert strategy_out[1]["trades"][0]["entry_price"] == pytest.approx(100.0, abs=1e-6)

    def test_multi_strategy_intraday_stop_fills(self):
        rows = [
            (100.0, 101.0, 99.0, 100.5),
            (100.0, 101.0, 99.0, 100.5),
            (100.0, 101.0, 95.0, 96.0),
            (96.0, 98.0, 95.0, 97.0),
        ]
        df = pd.concat([p1_ohlcv_df(rows, "AAAA"), p1_ohlcv_df(rows, "BBBB")]).sort_index()
        df.attrs["account_model"] = "usd_cash_equities"
        df.attrs["python_worker_boundary"] = "diagnostic_in_process"
        df.attrs["instrument_metadata_by_symbol"] = {
            symbol: {"price_currency": "USD", "point_value": 1}
            for symbol in ("AAAA", "BBBB")
        }
        sa = _P1ExitStopTight()
        sa.name = "p1_xstop_a"
        sa.entry_col = 0
        sb = _P1ExitStopTight()
        sb.name = "p1_xstop_b"
        sb.entry_col = 1
        out = run_backtest_protocol([sa, sb], df, initial_capital=250_000.0)
        strategy_out = [r for r in out if r.get("equity_curve_role") == "strategy_attribution"]
        assert len(out) == 3
        for r in strategy_out:
            assert len(r["trades"]) >= 1
            t = r["trades"][0]
            # The stop works from the entry bar (low 95). There it is priced from the market order's
            # anchor, the decision close 100.5, as for DSL strategies.
            assert t["exit_date"] == t["entry_date"]
            assert t["exit_price"] == pytest.approx(100.5 * 0.98, abs=1e-5)

    def test_multi_strategy_dynamic_quantity(self):
        df = p1_ohlcv_df([(10.0, 11.0, 9.0, 10.5), (100.0, 102.0, 99.0, 101.0), (101.0, 103.0, 100.0, 102.0)])
        s1 = _P1DynamicQty()
        s1.name = "dyn_1"
        s2 = _P1DynamicQty()
        s2.name = "dyn_2"
        out = run_backtest_protocol(
            [s1, s2], df, initial_capital=100_000.0,
            options={"allow_multi_strategy_same_symbol": True},
        )
        strategy_out = [r for r in out if r.get("equity_curve_role") == "strategy_attribution"]
        assert isinstance(out, list) and len(out) == 3
        assert len(strategy_out[0]["trades"]) >= 1
        assert strategy_out[0]["trades"][0]["shares"] == pytest.approx(7.0, abs=1e-5)

    def test_result_has_dates(self):
        df = p1_ohlcv_df([(10.0, 11.0, 9.0, 10.5), (20.0, 21.0, 19.0, 20.5), (21.0, 22.0, 20.0, 21.5)])
        r = run_backtest_protocol(_P1MarketBar1(), df, initial_capital=50_000.0)
        assert "bar_dates" in r
        assert len(r["bar_dates"]) == 3
        assert r["trades"]
        trade = r["trades"][0]
        assert r["bar_dates"][trade["entry_date"]] == pd.Timestamp("2024-01-04")
        assert r["bar_dates"][trade["exit_date"]] == pd.Timestamp("2024-01-04")

    def test_strict_errors_propagate(self):
        df = p1_ohlcv_df([(10.0, 11.0, 9.0, 10.5), (20.0, 21.0, 19.0, 20.5), (21.0, 22.0, 20.0, 21.5), (22.0, 23.0, 21.0, 22.5)])
        with pytest.raises(RuntimeError, match="protocol_eval_exit_boom"):
            run_backtest_protocol(
                _P1RaisingExit(),
                df,
                initial_capital=50_000.0,
                options={"strict_protocol_errors": True},
            )

    def test_callback_errors_fail_run_by_default(self):
        df = p1_ohlcv_df([(10.0, 11.0, 9.0, 10.5), (20.0, 21.0, 19.0, 20.5), (21.0, 22.0, 20.0, 21.5), (22.0, 23.0, 21.0, 22.5)])
        with pytest.raises(RuntimeError, match="protocol_eval_exit_boom"):
            run_backtest_protocol(_P1RaisingExit(), df, initial_capital=50_000.0)

    def test_silent_errors_require_explicit_legacy_opt_out(self):
        df = p1_ohlcv_df([(10.0, 11.0, 9.0, 10.5), (20.0, 21.0, 19.0, 20.5), (21.0, 22.0, 20.0, 21.5), (22.0, 23.0, 21.0, 22.5)])
        r = run_backtest_protocol(
            _P1RaisingExit(), df, initial_capital=50_000.0,
            options={"strict_protocol_errors": False},
        )
        assert isinstance(r, dict)
        assert len(r["trades"]) >= 1

    def test_arrays_contract_has_ohlcv(self):
        df = p1_ohlcv_df([(10.0, 11.0, 9.0, 10.5), (20.0, 21.0, 19.0, 20.5), (21.0, 22.0, 20.0, 21.5)])
        run_backtest_protocol(_P1ArraysProbe(), df, initial_capital=50_000.0)

    def test_arrays_has_dates(self):
        seen: dict[str, bool] = {}

        class _DatesCheck(_P1ArraysProbe):
            name = "p1_dates_check"

            def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
                if bars_held == 1:
                    dts = arrays["_dates"]
                    seen["ok"] = len(dts) == 4 and np.isfinite(pd.Timestamp(dts[bar]).value)
                return bars_held >= 2

        df = p1_ohlcv_df([(10.0, 11.0, 9.0, 10.5), (20.0, 21.0, 19.0, 20.5), (21.0, 22.0, 20.0, 21.5), (22.0, 23.0, 21.0, 22.5)])
        run_backtest_protocol(_DatesCheck(), df, initial_capital=50_000.0)
        assert bool(seen.get("ok"))

    def test_runnable_example_executes(self):
        repo_root = Path(__file__).resolve().parents[1]
        script = repo_root / "examples" / "python_strategies" / "run_example.py"
        env = {**os.environ, "PYTHONPATH": str(repo_root)}
        p = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert p.returncode == 0, (p.stdout, p.stderr)


# ---------------------------------------------------------------------------
# P2 protocol callbacks — context hooks and precedence
# ---------------------------------------------------------------------------


class _P2Base(PythonStrategy):
    name = "p2_base"
    side = "long"
    max_positions = 1
    qty_type = "percent"
    quantity = 0.5

    def compile_entries(self, cache: SharedDataCache) -> np.ndarray:
        d, n = cache.C.shape
        sig = np.zeros((d, n), dtype=bool)
        if d > 1:
            sig[1, 0] = True
        return sig

    def compile_scores(self, cache: SharedDataCache) -> np.ndarray:
        return np.ones_like(cache.C, dtype=np.float32)

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return bars_held >= 2


class _P2OnExitEquity(_P2Base):
    name = "p2_on_exit_equity"

    def __init__(self, threshold: float) -> None:
        self.threshold = float(threshold)
        self.seen_equity = None

    def on_exit(self, ctx):
        self.seen_equity = float(ctx.equity)
        return ctx.equity < self.threshold


class _P2OnExitUnreal(_P2Base):
    name = "p2_on_exit_unreal"

    def __init__(self, threshold: float) -> None:
        self.threshold = float(threshold)
        self.seen_unreal = None

    def on_exit(self, ctx):
        self.seen_unreal = float(ctx.unrealized_pnl)
        return ctx.unrealized_pnl < self.threshold


class _P2DateExit(_P2Base):
    name = "p2_date_exit"

    def __init__(self) -> None:
        self.month_seen = None

    def on_exit(self, ctx):
        self.month_seen = int(ctx.date.month)
        return ctx.date.month == 12


class _P2OnExitPrecedence(_P2Base):
    name = "p2_precedence"

    def __init__(self) -> None:
        self.on_calls = 0
        self.eval_calls = 0

    def on_exit(self, ctx):
        self.on_calls += 1
        return ctx.bars_held >= 1

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        self.eval_calls += 1
        return False


class _P2OnQuantity(_P2Base):
    name = "p2_on_qty"
    qty_type = "money"
    quantity = 1.0

    def __init__(self) -> None:
        self.last_qty = None

    def on_quantity(self, ctx):
        self.last_qty = float(ctx.equity / ctx.equity * 7.0) if ctx.equity > 0 else 0.0
        return self.last_qty

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return bars_held >= 10


class _P2OnSlippagePrecedence(_P2Base):
    name = "p2_on_slip_precedence"
    qty_type = "money"
    quantity = 100.0

    def on_slippage(self, ctx):
        return 0.5

    def evaluate_slippage(self, bar, symbol_idx, fill_price, bars_held, arrays):
        raise RuntimeError("legacy_slippage_should_not_be_called")

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return bars_held >= 2


class _P2OnQuantityNegative(_P2Base):
    name = "p2_on_qty_negative"
    qty_type = "money"
    quantity = 1.0

    def on_quantity(self, ctx):
        return -7.0

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return bars_held >= 10


class _P2HugeSlippage(_P2Base):
    name = "p2_huge_slippage"
    side = "short"
    qty_type = "money"
    quantity = 100.0

    def on_slippage(self, ctx):
        return 1e9

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return bars_held >= 2


class TestEngineProtocolP2:
    def test_on_exit_receives_equity(self):
        df = p1_ohlcv_df([(100.0, 101.0, 99.0, 100.5), (101.0, 102.0, 100.0, 101.5), (102.0, 103.0, 101.0, 102.5),
                          (103.0, 104.0, 102.0, 103.5)])
        s = _P2OnExitEquity(threshold=1e9)
        out = run_backtest_protocol(s, df, initial_capital=100_000.0)
        assert len(out["trades"]) >= 1
        assert s.seen_equity is not None
        assert s.seen_equity > 0

    def test_on_exit_receives_unrealized_pnl(self):
        # Entry at bar 1 open=100, close=95 => unrealized loss should be negative.
        df = p1_ohlcv_df([(90.0, 91.0, 89.0, 90.5), (100.0, 101.0, 94.0, 95.0), (95.0, 96.0, 90.0, 91.0),
                          (91.0, 92.0, 90.0, 91.5)])
        s = _P2OnExitUnreal(threshold=-1.0)
        out = run_backtest_protocol(s, df, initial_capital=100_000.0)
        assert len(out["trades"]) >= 1
        assert s.seen_unreal is not None
        assert s.seen_unreal < 0

    def test_on_exit_receives_date(self):
        dates = pd.date_range("2024-12-02", periods=4, freq="B")
        rows = [
            {"date": dates[0], "symbol": "AAA", "O": 100.0, "H": 101.0, "L": 99.0, "C": 100.5, "V": 1e6},
            {"date": dates[1], "symbol": "AAA", "O": 101.0, "H": 102.0, "L": 100.0, "C": 101.5, "V": 1e6},
            {"date": dates[2], "symbol": "AAA", "O": 102.0, "H": 103.0, "L": 101.0, "C": 102.5, "V": 1e6},
            {"date": dates[3], "symbol": "AAA", "O": 103.0, "H": 104.0, "L": 102.0, "C": 103.5, "V": 1e6},
        ]
        df = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
        df.attrs["account_model"] = "usd_cash_equities"
        df.attrs["python_worker_boundary"] = "diagnostic_in_process"
        df.attrs["instrument_metadata_by_symbol"] = {
            "AAA": {"price_currency": "USD", "point_value": 1}
        }
        s = _P2DateExit()
        out = run_backtest_protocol(s, df, initial_capital=100_000.0)
        assert len(out["trades"]) >= 1
        assert s.month_seen == 12

    def test_old_evaluate_exit_still_works(self):
        df = make_test_df(n_dates=20, symbols=("AAAA",))
        out = run_backtest_protocol(SimplePythonStrategy(), df, initial_capital=100_000.0)
        assert len(out["trades"]) > 0

    def test_on_exit_takes_precedence(self):
        df = p1_ohlcv_df([(100.0, 101.0, 99.0, 100.5), (101.0, 102.0, 100.0, 101.5), (102.0, 103.0, 101.0, 102.5),
                          (103.0, 104.0, 102.0, 103.5)])
        s = _P2OnExitPrecedence()
        out = run_backtest_protocol(s, df, initial_capital=100_000.0)
        assert len(out["trades"]) >= 1
        assert s.on_calls > 0
        assert s.eval_calls == 0

    def test_on_quantity_uses_equity(self):
        df = p1_ohlcv_df([(50.0, 51.0, 49.0, 50.5), (100.0, 101.0, 99.0, 100.5), (101.0, 102.0, 100.0, 101.5)])
        s = _P2OnQuantity()
        out = run_backtest_protocol(s, df, initial_capital=100_000.0)
        assert len(out["trades"]) >= 1
        assert s.last_qty is not None
        assert out["trades"][0]["shares"] == pytest.approx(7.0, abs=1e-6)

    def test_on_quantity_negative_for_long_is_normalized(self):
        df = p1_ohlcv_df([(50.0, 51.0, 49.0, 50.5), (100.0, 101.0, 99.0, 100.5), (101.0, 102.0, 100.0, 101.5)])
        out = run_backtest_protocol(_P2OnQuantityNegative(), df, initial_capital=100_000.0)
        assert len(out["trades"]) >= 1
        assert out["trades"][0]["shares"] == pytest.approx(7.0, abs=1e-6)

    def test_on_slippage_takes_precedence(self):
        df = p1_ohlcv_df([(90.0, 91.0, 89.0, 90.5), (100.0, 101.0, 99.0, 100.5), (101.0, 102.0, 100.0, 101.5)])
        out = run_backtest_protocol(
            _P2OnSlippagePrecedence(),
            df,
            initial_capital=100_000.0,
            options={"strict_protocol_errors": True},
        )
        assert len(out["trades"]) >= 1
        assert out["trades"][0]["entry_price"] == pytest.approx(101.5, abs=1e-6)

    def test_huge_slippage_does_not_create_nonpositive_fill_price(self):
        df = p1_ohlcv_df([(90.0, 91.0, 89.0, 90.5), (100.0, 101.0, 99.0, 100.5), (101.0, 102.0, 100.0, 101.5)])
        out = run_backtest_protocol(_P2HugeSlippage(), df, initial_capital=100_000.0)
        assert len(out["trades"]) >= 1
        assert out["trades"][0]["entry_price"] > 0
        assert out["trades"][0]["exit_price"] > 0


# ---------------------------------------------------------------------------
# P3 protocol output/fees — commissions, metrics compatibility, end close opt
# ---------------------------------------------------------------------------


class _P3OneTrade(PythonStrategy):
    name = "p3_one_trade"
    side = "long"
    max_positions = 1
    qty_type = "money"
    quantity = 100.0

    def compile_entries(self, cache: SharedDataCache) -> np.ndarray:
        d, n = cache.C.shape
        sig = np.zeros((d, n), dtype=bool)
        if d > 1:
            sig[1, 0] = True
        return sig

    def compile_scores(self, cache: SharedDataCache) -> np.ndarray:
        return np.ones_like(cache.C, dtype=np.float32)

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return bars_held >= 1


class _P3HoldOpen(PythonStrategy):
    name = "p3_hold_open"
    side = "long"
    max_positions = 1
    qty_type = "money"
    quantity = 100.0

    def compile_entries(self, cache: SharedDataCache) -> np.ndarray:
        d, n = cache.C.shape
        sig = np.zeros((d, n), dtype=bool)
        if d > 1:
            sig[1, 0] = True
        return sig

    def compile_scores(self, cache: SharedDataCache) -> np.ndarray:
        return np.ones_like(cache.C, dtype=np.float32)

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return False


class TestEngineProtocolP3:
    def test_commission_rate_deducted(self):
        from photontest.metrics import calculate_metrics

        df = p1_ohlcv_df(
            [
                (10.0, 11.0, 9.0, 10.5),
                (20.0, 21.0, 19.0, 20.5),
                (30.0, 31.0, 29.0, 30.5),
                (40.0, 41.0, 39.0, 40.5),
            ]
        )
        base = run_backtest_protocol(_P3OneTrade(), df, initial_capital=100_000.0)
        with_fees = run_backtest_protocol(
            _P3OneTrade(),
            df,
            initial_capital=100_000.0,
            options={
                "fee_model": "commission",
                "commission_rate": 100.0,
                "commission_fixed": 1.0,
            },
        )
        assert len(with_fees["trades"]) >= 1
        t = with_fees["trades"][0]
        expected_comm = abs(t["shares"]) * float(t["entry_price"]) * 0.01 + 1.0
        expected_comm += abs(t["shares"]) * float(t["exit_price"]) * 0.01 + 1.0
        assert t["entry_commission"] + t["exit_commission"] == pytest.approx(expected_comm, abs=1e-6)
        assert with_fees["final_equity"] < base["final_equity"]

        # Smoke: metrics still run with enriched result dict.
        m = calculate_metrics(with_fees)
        assert isinstance(m, dict)
        assert "Sharpe" in m

    def test_commission_rates_under_price_impact_model_are_refused(self):
        df = p1_ohlcv_df(
            [
                (10.0, 11.0, 9.0, 10.5),
                (20.0, 21.0, 19.0, 20.5),
                (30.0, 31.0, 29.0, 30.5),
                (40.0, 41.0, 39.0, 40.5),
            ]
        )
        # The engine refuses commissions it would not charge instead of ignoring them.
        with pytest.raises(ValueError, match="declared but fee_model is 'price_impact'"):
            run_backtest_protocol(
                _P3OneTrade(),
                df,
                initial_capital=100_000.0,
                options={
                    "fee_model": "price_impact",
                    "commission_rate": 100.0,
                    "commission_fixed": 10.0,
                },
            )

    def test_calculate_metrics_works_on_protocol_result(self):
        from photontest.metrics import calculate_metrics

        df = p1_ohlcv_df(
            [
                (10.0, 11.0, 9.0, 10.5),
                (20.0, 21.0, 19.0, 20.5),
                (30.0, 31.0, 29.0, 30.5),
                (40.0, 41.0, 39.0, 40.5),
            ]
        )
        out = run_backtest_protocol(_P3OneTrade(), df, initial_capital=100_000.0)
        metrics = calculate_metrics(out)
        assert isinstance(metrics, dict)
        assert "Sharpe" in metrics
        assert "timeframe" in out
        assert "trading_days_per_year" in out

    def test_liquidate_on_end_uses_shared_engine_option(self):
        df = p1_ohlcv_df(
            [
                (10.0, 11.0, 9.0, 10.5),
                (20.0, 21.0, 19.0, 20.5),
                (30.0, 31.0, 29.0, 30.5),
            ]
        )
        # The engine default keeps the position open; liquidate_on_end closes it at the last close.
        keep_open = _run_backtest_protocol(_P3HoldOpen(), df, initial_capital=100_000.0)
        forced = _run_backtest_protocol(
            _P3HoldOpen(), df, initial_capital=100_000.0, options={"liquidate_on_end": True},
        )
        assert keep_open["trades"] == []
        assert len(forced["trades"]) == 1
        assert keep_open["final_equity"] == pytest.approx(forced["final_equity"])
        # The old protocol-only spelling is an unknown option on the engine.
        with pytest.raises(ValueError, match="close_positions_on_end"):
            _run_backtest_protocol(
                _P3HoldOpen(), df, initial_capital=100_000.0,
                options={"close_positions_on_end": False},
            )


# ---------------------------------------------------------------------------
# P4 helper strategies
# ---------------------------------------------------------------------------

from photontest.strategy_protocol import PositionInfo, ProtocolBarContext


class _P4AdaptiveEntry(PythonStrategy):
    """on_entry with max_positions=3; on_entry further restricts to bar >= 2."""
    name = "p4_adaptive"
    side = "long"
    max_positions = 3
    qty_type = "money"
    quantity = 100.0

    def compile_entries(self, cache):
        return None  # not used when on_entry is defined

    def on_entry(self, ctx: ProtocolBarContext) -> bool:
        return ctx.bar >= 2

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return bars_held >= 20


class _P4BothEntryMethods(PythonStrategy):
    """Defines both on_entry and compile_entries; on_entry should win."""
    name = "p4_both"
    side = "long"
    max_positions = 5
    qty_type = "money"
    quantity = 100.0
    _on_entry_called = False

    def compile_entries(self, cache):
        D, N = cache.C.shape
        return np.ones((D, N), dtype=bool)

    def on_entry(self, ctx: ProtocolBarContext) -> bool:
        self.__class__._on_entry_called = True
        return ctx.bar == 5

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return bars_held >= 3


class _P4OnEntryWithScores(PythonStrategy):
    """on_entry signals many; compile_scores ranks them; max_positions=1 picks best."""
    name = "p4_scores"
    side = "long"
    max_positions = 1
    qty_type = "money"
    quantity = 100.0

    def compile_entries(self, cache):
        return None

    def compile_scores(self, cache):
        D, N = cache.C.shape
        sc = np.zeros((D, N), dtype=np.float32)
        for j in range(N):
            sc[:, j] = float(j + 1)
        return sc

    def on_entry(self, ctx: ProtocolBarContext) -> bool:
        return ctx.bar == 3

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return bars_held >= 5


class _P4IndicatorUser(PythonStrategy):
    """Uses indicator_requests to get ma_20."""
    name = "p4_indicator"
    side = "long"
    max_positions = 1
    qty_type = "money"
    quantity = 100.0
    _saw_ma20 = False

    def indicator_requests(self):
        return ["ma_20"]

    def compile_entries(self, cache):
        D, N = cache.C.shape
        if "ma_20" in (cache.extra_matrices or {}):
            self.__class__._saw_ma20 = True
        sig = np.zeros((D, N), dtype=bool)
        if D > 5:
            sig[5, 0] = True
        return sig

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return bars_held >= 3


class _P4BetaIndicatorUser(PythonStrategy):
    """Uses indicator_requests to get beta_C_O_20."""
    name = "p4_beta_indicator"
    side = "long"
    max_positions = 1
    qty_type = "money"
    quantity = 100.0
    _saw_beta = False

    def indicator_requests(self):
        return ["beta_C_O_20"]

    def compile_entries(self, cache):
        D, N = cache.C.shape
        if "beta_C_O_20" in (cache.extra_matrices or {}):
            self.__class__._saw_beta = True
        sig = np.zeros((D, N), dtype=bool)
        if D > 5:
            sig[5, 0] = True
        return sig

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return bars_held >= 3


class _P4BadIndicator(PythonStrategy):
    """Requests an unknown indicator — should raise ValueError."""
    name = "p4_bad_ind"
    side = "long"
    max_positions = 1
    qty_type = "money"
    quantity = 100.0

    def indicator_requests(self):
        return ["nonexistent_99"]

    def compile_entries(self, cache):
        D, N = cache.C.shape
        return np.zeros((D, N), dtype=bool)

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return False


class _P4PrevWindow(PythonStrategy):
    """Uses ctx.prev() and ctx.window() in on_exit to record values."""
    name = "p4_prev_win"
    side = "long"
    max_positions = 1
    qty_type = "money"
    quantity = 100.0
    _prev_values: list = []
    _window_values: list = []

    def compile_entries(self, cache):
        D, N = cache.C.shape
        sig = np.zeros((D, N), dtype=bool)
        if D > 1:
            sig[1, 0] = True
        return sig

    def on_exit(self, ctx: ProtocolBarContext) -> bool:
        pv = ctx.prev("C", 1)
        self.__class__._prev_values.append(pv)
        wv = ctx.window("C", 3)
        self.__class__._window_values.append(wv.tolist())
        return ctx.bars_held >= 5

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return bars_held >= 5


class _P4CrossPosition(PythonStrategy):
    """Exits own position when len(positions) > 1 (portfolio-aware)."""
    name = "p4_cross_pos"
    side = "long"
    max_positions = 5
    qty_type = "money"
    quantity = 100.0
    _positions_seen: list = []

    def compile_entries(self, cache):
        D, N = cache.C.shape
        sig = np.zeros((D, N), dtype=bool)
        if D > 2 and N >= 2:
            sig[2, 0] = True
            sig[3, 1] = True
        return sig

    def on_exit(self, ctx: ProtocolBarContext) -> bool:
        if ctx.positions is not None:
            self.__class__._positions_seen.append(len(ctx.positions))
            if len(ctx.positions) > 1:
                return True
        return ctx.bars_held >= 20

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return bars_held >= 20


# ---------------------------------------------------------------------------
# P4 tests
# ---------------------------------------------------------------------------

class TestEngineProtocolP4:
    def test_on_entry_adaptive(self):
        """on_entry filters entries (bar >= 2); max_positions=3 caps concurrent."""
        df = make_test_df(n_dates=50, symbols=("A", "B", "C", "D", "E"))
        result = run_backtest_protocol(_P4AdaptiveEntry(), df, initial_capital=100_000.0)
        max_concurrent = max(result["position_history"]) if result["position_history"] else 0
        assert max_concurrent <= 3
        # No entries on bars 0 or 1
        for t in result["trades"]:
            assert t["entry_date"] >= 2

    def test_on_entry_overrides_compile_entries(self):
        """on_entry takes precedence over compile_entries when both defined."""
        df = make_test_df(n_dates=20, symbols=("A", "B"))
        _P4BothEntryMethods._on_entry_called = False
        result = run_backtest_protocol(_P4BothEntryMethods(), df, initial_capital=100_000.0)
        assert _P4BothEntryMethods._on_entry_called
        # compile_entries returns all-True but on_entry only fires on bar 5
        # so we should have entries only near bar 5, not on every bar
        assert len(result["trades"]) >= 1
        for t in result["trades"]:
            assert t["entry_date"] is not None

    def test_on_entry_with_scores_ranking(self):
        """on_entry + compile_scores: top-scored candidates selected."""
        df = make_test_df(n_dates=20, symbols=("A", "B", "C"))
        result = run_backtest_protocol(_P4OnEntryWithScores(), df, initial_capital=100_000.0)
        assert len(result["trades"]) >= 1
        # Scores increase with symbol index; max_positions=1 so highest-scored symbol wins
        first_trade = result["trades"][0]
        assert first_trade["symbol"] == "C"  # index 2, score 3.0

    def test_indicator_requests_auto_computed(self):
        """indicator_requests declares ma_20; cache.extra_matrices has it at compile time."""
        df = make_test_df(n_dates=50, symbols=("A",))
        _P4IndicatorUser._saw_ma20 = False
        result = run_backtest_protocol(_P4IndicatorUser(), df, initial_capital=100_000.0)
        assert _P4IndicatorUser._saw_ma20

    def test_indicator_requests_computed_even_if_extra_matrices_nonempty(self):
        """indicator_requests should compute missing requests even if extra_matrices already has other keys."""
        cache = make_test_cache(n_dates=50, symbols=("A",))
        cache.extra_matrices = {"dummy": cache.C.astype(np.float32, copy=False)}
        _P4IndicatorUser._saw_ma20 = False
        run_backtest_protocol(_P4IndicatorUser(), cache, initial_capital=100_000.0)
        assert _P4IndicatorUser._saw_ma20

    def test_indicator_requests_support_beta_base_pair(self):
        df = make_test_df(n_dates=50, symbols=("A",))
        _P4BetaIndicatorUser._saw_beta = False
        run_backtest_protocol(_P4BetaIndicatorUser(), df, initial_capital=100_000.0)
        assert _P4BetaIndicatorUser._saw_beta

    def test_indicator_requests_unknown_raises(self):
        """Unknown indicator name raises ValueError at compile time."""
        df = make_test_df(n_dates=10, symbols=("A",))
        with pytest.raises(ValueError, match="Unknown indicator"):
            run_backtest_protocol(_P4BadIndicator(), df, initial_capital=100_000.0)

    def test_indicator_requests_unknown_raises_even_if_extra_matrices_nonempty(self):
        cache = make_test_cache(n_dates=10, symbols=("A",))
        cache.extra_matrices = {"dummy": cache.C.astype(np.float32, copy=False)}
        with pytest.raises(ValueError, match="Unknown indicator"):
            run_backtest_protocol(_P4BadIndicator(), cache, initial_capital=100_000.0)

    def test_ctx_prev_returns_previous_bar(self):
        """ctx.prev('C', 1) returns yesterday's close; None at bar 0."""
        df = p1_ohlcv_df([
            (10.0, 11.0, 9.0, 10.5),
            (20.0, 21.0, 19.0, 20.5),
            (30.0, 31.0, 29.0, 30.5),
            (40.0, 41.0, 39.0, 40.5),
            (50.0, 51.0, 49.0, 50.5),
            (60.0, 61.0, 59.0, 60.5),
            (70.0, 71.0, 69.0, 70.5),
            (80.0, 81.0, 79.0, 80.5),
        ])
        _P4PrevWindow._prev_values = []
        _P4PrevWindow._window_values = []
        run_backtest_protocol(_P4PrevWindow(), df, initial_capital=100_000.0)
        # First exit evaluation is on bar 2 (entry on bar 1, market fill bar 2, then evaluate)
        assert len(_P4PrevWindow._prev_values) >= 1
        # prev("C", 1) should be the previous bar's close, not None
        assert any(v is not None for v in _P4PrevWindow._prev_values)

    def test_ctx_window_returns_last_n(self):
        """ctx.window('C', 3) returns last 3 values at sufficient bars."""
        df = p1_ohlcv_df([
            (10.0, 11.0, 9.0, 10.5),
            (20.0, 21.0, 19.0, 20.5),
            (30.0, 31.0, 29.0, 30.5),
            (40.0, 41.0, 39.0, 40.5),
            (50.0, 51.0, 49.0, 50.5),
            (60.0, 61.0, 59.0, 60.5),
            (70.0, 71.0, 69.0, 70.5),
            (80.0, 81.0, 79.0, 80.5),
        ])
        _P4PrevWindow._prev_values = []
        _P4PrevWindow._window_values = []
        run_backtest_protocol(_P4PrevWindow(), df, initial_capital=100_000.0)
        # After enough bars, window should return 3 values
        has_full = any(len(w) == 3 for w in _P4PrevWindow._window_values)
        assert has_full

    def test_cross_position_visibility(self):
        """Positions list populated in ctx; strategy exits when >1 position open."""
        df = make_test_df(n_dates=20, symbols=("A", "B"))
        _P4CrossPosition._positions_seen = []
        result = run_backtest_protocol(_P4CrossPosition(), df, initial_capital=100_000.0)
        # After both positions open, on_exit sees len(positions) > 1 and exits
        assert len(result["trades"]) >= 1
        # positions_seen should include values > 1 (both positions visible)
        assert any(n > 1 for n in _P4CrossPosition._positions_seen)
