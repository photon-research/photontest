"""Leaves and a planted look-ahead for the script part tests (tests/test_script_parts.py).

Trusted through ``PHOTONTEST_TRUSTED_COLUMN_MODULES=tests.script_part_fixtures``.
"""
from __future__ import annotations

import pandas as pd

import photontest as pt


@pt.column
def fixed(bars, symbol="AAA", size=0.3):
    """``size`` on ``symbol`` every row (0 elsewhere)."""
    return pd.DataFrame({symbol: size}, index=bars.C.index)


@pt.column
def peek(bars):
    """A planted look-ahead: 1 where tomorrow's close is higher, else 0."""
    return (bars.C.shift(-1) > bars.C).astype(float)


@pt.column(warmup=5)
def trend(bars):
    """1 where the close is above its 5-bar average."""
    return (bars.C > bars.C.rolling(5).mean()).astype(float)


#: The sizes ``sized`` was called with (a sweep over a book parameter that reaches a nested weights script).
SEEN: list[float] = []


@pt.column
def sized(bars, size=0.3):
    """``size`` on AAA every row; records ``size`` in SEEN."""
    SEEN.append(size)
    return pd.DataFrame({"AAA": size}, index=bars.C.index)


@pt.column(inputs=("VolIdx",))
def calm(bars):
    """1 while the dated series ``VolIdx`` is below its own 20-row average, on every symbol; missing without a value."""
    index = bars["VolIdx"]
    calm_now = (index < index.rolling(20).mean()).astype(float).where(index.notna())
    return pd.DataFrame({symbol: calm_now.reindex(bars.C.index) for symbol in bars.C.columns})


@pt.column(inputs=("Liquidity",))
def liquid(bars, floor=5e6):
    """1 where the declared input ``Liquidity`` is at or above ``floor``."""
    return (bars["Liquidity"] >= floor).astype(float)
