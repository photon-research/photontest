"""Does a formula have the same values on both engines? Asked by hand, on free Yahoo prices; no test runs it.

    python tools/compare_formula.py "Stoc(14, 3)" "HMA(C, 16)"

For daily and for hourly bars it prints the largest difference between the Python engine and the Rust core, as a part of the value (of
the symbol's usual value, where the value is near zero), and how many values stand on one engine only. Ask it before a formula moves to
the core (``photontest/engine/rust/pieces.py``): over 1 in 1,000, or a value on one engine only, is a fault to explain, and it exits 1.
(The single precision of the Python engine alone makes 1 in 10,000 in BBPct, on a symbol's second bar.)
Only dates on which every symbol has a bar are used: on the others the engines differ on purpose.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
SYMBOLS = ["SPY", "TLT", "GLD", "EEM", "AAPL", "NVDA"]
PRICES = {"daily": ("1d", {"start": "2010-01-01"}), "hourly": ("1h", {"period": "1y"})}


def prices(bars: str):
    from photontest import load_yfinance_multiple

    size, span = PRICES[bars]
    frame = load_yfinance_multiple(SYMBOLS, interval=size, **span)[list("OHLCV")].astype(float).dropna()
    traded = frame["C"].unstack().dropna().index
    frame = frame[frame.index.get_level_values(0).isin(traded)].copy()
    frame.index = frame.index.remove_unused_levels()
    return frame, size


def difference(formula: str, frame, size: str, early: bool) -> tuple[int, float, int]:
    """(values on both engines, the largest difference, values on one engine only)"""
    from photontest.engine.rust.evalcheck import expression_values

    python, rust = expression_values([formula], frame, options={"use_available_bars": early}, base_timeframe=size)[1][formula]
    python, rust = np.asarray(python, float), np.asarray(rust, float)
    both = np.isfinite(python) & np.isfinite(rust)
    usual = np.array([np.median(row[has]) if has.any() else 0.0 for row, has in zip(np.abs(python), both)])[:, None]
    scale = np.maximum(np.abs(python), usual)
    apart = np.abs(python - rust)[both] / np.where(scale > 0, scale, 1.0)[both]
    return int(both.sum()), float(apart.max(initial=0.0)), int((np.isnan(python) != np.isnan(rust)).sum())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("formulas", nargs="+", metavar="FORMULA")
    formulas, fault = parser.parse_args().formulas, False
    warnings.simplefilter("ignore")
    for bars in PRICES:
        frame, size = prices(bars)
        dates = frame.index.levels[0]
        print(f"{bars}: {len(SYMBOLS)} symbols, {len(dates):,} bars, {dates[0]:%Y-%m-%d} to {dates[-1]:%Y-%m-%d}")
        for formula in formulas:
            for early in (True, False):
                count, largest, alone = difference(formula, frame, size, early)
                bad = largest > 1e-3 or alone > 0 or not count
                fault |= bad
                print(f"  {formula:24} {'from the first bar' if early else 'full windows':18} {count:>8,} values, largest difference {largest:.1e}"
                      f"{f', {alone:,} on one engine only' if alone else ''}{'   <-- look at it' if bad else ''}")
    return int(fault)


if __name__ == "__main__":
    raise SystemExit(main())
