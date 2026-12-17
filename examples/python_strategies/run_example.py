"""Runnable examples: PythonStrategy with the protocol engine.

Demonstrates three patterns:
  1. Basic: compile_entries + evaluate_exit (vectorized entry, per-bar exit)
  2. Indicators: indicator_requests() for auto-computed indicators
  3. Context hooks: on_entry(ctx) + on_exit(ctx) for adaptive logic

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from photontest.engine.python_portfolio import run_backtest_protocol
from photontest.python_strategy import PythonStrategy
from photontest.shared_cache import SharedDataCache


def synthetic_ohlcv_df(
    n_dates: int = 100,
    symbols: tuple[str, ...] = ("AAA", "BBB", "CCC"),
) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="B")
    for s_idx, sym in enumerate(symbols):
        base = 50.0 + 10.0 * s_idx
        prices = base * np.exp(np.cumsum(rng.normal(0.0003, 0.02, n_dates)))
        for d_idx, d in enumerate(dates):
            c = prices[d_idx]
            o = c * (1 + rng.normal(0, 0.005))
            h = max(o, c) * (1 + abs(rng.normal(0, 0.008)))
            l = min(o, c) * (1 - abs(rng.normal(0, 0.008)))
            rows.append({"date": d, "symbol": sym, "O": o, "H": h, "L": l, "C": c, "V": 1e6})
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    frame.attrs["account_model"] = "usd_cash_equities"
    frame.attrs["instrument_metadata_by_symbol"] = {
        symbol: {"price_currency": "USD", "point_value": 1}
        for symbol in symbols
    }
    return frame


# ---------------------------------------------------------------------------
# Pattern 1: Basic (compile_entries + evaluate_exit)
# ---------------------------------------------------------------------------

class BasicLong(PythonStrategy):
    """Enter every 10 bars, exit after 5 bars or on 2% drawdown."""
    name = "basic_long"
    side = "long"
    max_positions = 2
    qty_type = "percent"
    quantity = 0.25

    def evaluate_slippage(self, bar, symbol_idx, fill_price, bars_held, arrays):
        """Charge the 1 bp per-fill equity discovery assumption."""
        return fill_price * 0.0001

    def compile_entries(self, cache: SharedDataCache) -> np.ndarray:
        D, N = cache.C.shape
        sig = np.zeros((D, N), dtype=bool)
        for r in range(1, D):
            if r % 10 == 0:
                sig[r] = True
        return sig

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        if bars_held >= 5:
            return True
        return arrays["C"][bar] < fill_price * 0.98


# ---------------------------------------------------------------------------
# Pattern 2: With indicator_requests
# ---------------------------------------------------------------------------

class IndicatorMomentum(PythonStrategy):
    """Buy when C > MA(20), exit when C < MA(20) or after 8 bars."""
    name = "indicator_momentum"
    side = "long"
    max_positions = 3
    qty_type = "percent"
    quantity = 0.2

    def evaluate_slippage(self, bar, symbol_idx, fill_price, bars_held, arrays):
        """Charge the 1 bp per-fill equity discovery assumption."""
        return fill_price * 0.0001

    def indicator_requests(self):
        return ["ma_20"]

    def compile_entries(self, cache: SharedDataCache) -> np.ndarray:
        C, ma = cache.C, cache.extra_matrices["ma_20"]
        D, N = C.shape
        sig = np.zeros((D, N), dtype=bool)
        for r in range(1, D):
            sig[r] = C[r-1] > ma[r-1]
        return sig

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        if bars_held >= 8:
            return True
        ma = arrays.get("ma_20")
        return ma is not None and arrays["C"][bar] < ma[bar]


# ---------------------------------------------------------------------------
# Pattern 3: Context hooks (on_entry + on_exit)
# ---------------------------------------------------------------------------

class AdaptiveContext(PythonStrategy):
    """Use on_entry/on_exit for adaptive per-bar decisions with full context."""
    name = "adaptive_context"
    side = "long"
    max_positions = 1
    qty_type = "percent"
    quantity = 0.5

    def evaluate_slippage(self, bar, symbol_idx, fill_price, bars_held, arrays):
        """Charge the 1 bp per-fill equity discovery assumption."""
        return fill_price * 0.0001

    def indicator_requests(self):
        return ["ma_20"]

    def compile_scores(self, cache: SharedDataCache) -> np.ndarray:
        return np.ones_like(cache.C, dtype=np.float32)

    def on_entry(self, ctx) -> bool:
        """Only enter when 3-bar window is rising and no open positions."""
        if ctx.bar < 3 or ctx.num_active_positions >= 1:
            return False
        window = ctx.window("C", 3)
        return len(window) == 3 and bool(np.all(np.diff(window) > 0))

    def on_exit(self, ctx) -> bool:
        """Exit after 10 bars, or if equity dropped below initial."""
        if ctx.bars_held >= 10:
            return True
        if ctx.equity < 90_000:
            return True
        prev_c = ctx.prev("C", 1)
        if prev_c is not None and ctx.arrays["C"][ctx.bar] < prev_c * 0.97:
            return True
        return False


def main():
    df = synthetic_ohlcv_df()
    capital = 100_000.0

    for strat in [BasicLong(), IndicatorMomentum(), AdaptiveContext()]:
        result = run_backtest_protocol(strat, df, initial_capital=capital)
        trades = result["trades"]
        eq = result["final_equity"]
        print(f"[{strat.name}] trades={len(trades)}, final_equity={eq:,.2f}, "
              f"return={((eq/capital)-1)*100:.2f}%")

    # Multi-strategy portfolio
    results = run_backtest_protocol(
        [BasicLong(), IndicatorMomentum()], df, initial_capital=capital,
    )
    for r in results:
        print(f"  [{r['strategy_name']}] trades={len(r['trades'])}")


if __name__ == "__main__":
    main()
