"""Seeded synthetic panels for ``Learn`` tests: targets, fits, reports and engine runs.

A ``Panel`` holds business-day dates, symbols and (D, N) float64 ``O``, ``H``, ``L``, ``C``, ``V`` matrices, NaN where
a symbol has no bar. Prices are a seeded random walk in logs, and each symbol has its own volatility level, so a
trailing volatility predicts ``FwdVol``.

The planted feature is the bar's own return ``C / O - 1`` (``FEATURE``, readable by both cores). With ``edge > 0``
each bar's open-to-close log return carries ``edge`` times the previous one, so the feature on bar ``t`` moves the
open-to-open return from ``t + 1`` on: ``FwdRet(n)`` for every ``n``. With ``edge = 0`` (``no_edge``) it carries
nothing.

The modifiers return a new panel and record what they did in ``events`` (symbol index and rows): a late symbol, a
missing bar (validated data has whole bars or none, so its open is missing too), a halt that resumes, an ending with
a dated delisting in ``meta`` (``instrument_metadata_by_symbol``), an ending without one, and changed prices after a
row. ``awkward`` puts all of them in one planted-edge panel.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

FEATURE = "C / O - 1"
START = "2016-01-04"
_BARS = ("O", "H", "L", "C", "V")


@dataclass(frozen=True)
class Panel:
    dates: pd.DatetimeIndex
    symbols: list[str]
    O: np.ndarray
    H: np.ndarray
    L: np.ndarray
    C: np.ndarray
    V: np.ndarray
    meta: dict[str, dict[str, str]] = field(default_factory=dict)
    events: dict[str, tuple[int, ...]] = field(default_factory=dict)

    @property
    def feature(self) -> np.ndarray:
        """The planted feature ``C / O - 1`` (NaN where there is no bar)."""
        return self.C / self.O - 1.0

    @property
    def member(self) -> np.ndarray:
        """A bar on that row (the engine's default membership)."""
        return np.isfinite(self.C)

    def options(self) -> dict[str, Any]:
        """Engine options for the panel's dated delistings (empty without any)."""
        if not self.meta:
            return {}
        return {"instrument_metadata_by_symbol": {symbol: dict(info) for symbol, info in self.meta.items()}}

    def frame(self, **extra: np.ndarray) -> pd.DataFrame:
        """One row per bar, indexed by (date, symbol), with O, H, L, C, V and any extra (D, N) matrices."""
        rows, cols = np.nonzero(np.isfinite(self.C))
        data: dict[str, Any] = {"date": self.dates[rows], "symbol": np.asarray(self.symbols, dtype=object)[cols]}
        for key, values in {**{key: getattr(self, key) for key in _BARS}, **extra}.items():
            data[key] = np.asarray(values, dtype=np.float64)[rows, cols]
        return pd.DataFrame(data).set_index(["date", "symbol"]).sort_index()

    def cut(self, stop: int) -> Panel:
        """The first ``stop`` rows, as a run whose data ends there."""
        return replace(self, dates=self.dates[:stop], **{key: getattr(self, key)[:stop].copy() for key in _BARS})


def walk(seed: int = 1, days: int = 500, symbols: int = 8, edge: float = 0.0, start: str = START) -> Panel:
    """A complete panel: every symbol has a bar on every row."""
    rng = np.random.default_rng(seed)
    d, n = int(days), int(symbols)
    scale = rng.permutation(np.linspace(0.6, 1.6, n))      # each symbol's volatility level
    shock = rng.normal(0.0, 0.01, (d, n)) * scale           # open-to-close
    gap = rng.normal(0.0, 0.005, (d, n)) * scale            # close-to-next-open
    x = np.empty((d, n))                                    # log(C / O) of each bar
    x[0] = shock[0]
    for t in range(1, d):
        x[t] = edge * x[t - 1] + shock[t]
    log_open = np.empty((d, n))
    log_open[0] = np.log(50.0) + rng.normal(0.0, 0.3, n)
    log_open[1:] = log_open[0] + np.cumsum(x[:-1] + gap[1:], axis=0)   # next open = this close + gap
    wick = np.abs(rng.normal(0.0, 0.004, (2, d, n))) * scale
    o, c = np.exp(log_open), np.exp(log_open + x)
    return Panel(
        dates=pd.bdate_range(start, periods=d),
        symbols=[f"S{j:02d}" for j in range(n)],
        O=o, H=np.maximum(o, c) * np.exp(wick[0]), L=np.minimum(o, c) * np.exp(-wick[1]), C=c,
        V=np.round(1e6 * np.exp(rng.normal(0.0, 0.2, (d, n)))),
    )


def planted_edge(seed: int = 1, days: int = 500, symbols: int = 8, edge: float = 0.5) -> Panel:
    """``FEATURE`` on bar ``t`` predicts ``FwdRet(n)`` (rank correlation about 0.2 for n = 5)."""
    return walk(seed, days, symbols, edge)


def no_edge(seed: int = 1, days: int = 500, symbols: int = 8) -> Panel:
    """``FEATURE`` carries nothing about later returns."""
    return walk(seed, days, symbols, 0.0)


def _index(panel: Panel, symbol: int | str) -> int:
    return panel.symbols.index(symbol) if isinstance(symbol, str) else range(len(panel.symbols))[symbol]


def _without_bars(panel: Panel, j: int, rows: slice, event: str, record: tuple[int, ...],
                  meta: dict[str, dict[str, str]] | None = None) -> Panel:
    bars = {key: getattr(panel, key).copy() for key in _BARS}
    for values in bars.values():
        values[rows, j] = np.nan
    return replace(panel, **bars, meta=meta if meta is not None else dict(panel.meta),
                   events={**panel.events, event: (j, *record)})


def late_symbol(panel: Panel, symbol: int | str = -1, first_row: int | None = None) -> Panel:
    """The symbol's first bar is ``first_row`` (a quarter of the way in by default). Event ``late``: (j, first)."""
    j = _index(panel, symbol)
    first = len(panel.dates) // 4 if first_row is None else int(first_row)
    return _without_bars(panel, j, slice(0, first), "late", (first,))


def missing_open(panel: Panel, symbol: int | str, row: int) -> Panel:
    """The symbol has no bar on ``row``, so its open there is missing. Event ``missing_open``: (j, row)."""
    return _without_bars(panel, _index(panel, symbol), slice(row, row + 1), "missing_open", (int(row),))


def halt_then_resume(panel: Panel, symbol: int | str, start: int, stop: int) -> Panel:
    """No bars on rows ``start`` to ``stop - 1``, then trading resumes. Event ``halt``: (j, start, stop)."""
    return _without_bars(panel, _index(panel, symbol), slice(start, stop), "halt", (int(start), int(stop)))


def dated_delisting(panel: Panel, symbol: int | str, last_row: int) -> Panel:
    """No bars after ``last_row``, and ``meta`` dates the delisting on that bar's day. Event ``delisting``."""
    j = _index(panel, symbol)
    meta = {**panel.meta, panel.symbols[j]: {"delist_date": panel.dates[last_row].strftime("%Y-%m-%d"),
                                             "delisting_source": "fixture"}}
    return _without_bars(panel, j, slice(last_row + 1, None), "delisting", (int(last_row),), meta)


def unknown_ending(panel: Panel, symbol: int | str, last_row: int) -> Panel:
    """No bars after ``last_row`` and no dated delisting (any is removed). Event ``unknown_ending``: (j, last_row)."""
    j = _index(panel, symbol)
    meta = {name: info for name, info in panel.meta.items() if name != panel.symbols[j]}
    return _without_bars(panel, j, slice(last_row + 1, None), "unknown_ending", (int(last_row),), meta)


def future_changed(panel: Panel, after_row: int, seed: int = 99, scale: float = 0.05) -> Panel:
    """Every bar after ``after_row`` scaled by its own random factor (bars stay valid, gaps stay gaps)."""
    rng = np.random.default_rng(seed)
    factor = np.ones(panel.C.shape)
    factor[after_row + 1:] = np.exp(rng.normal(0.0, scale, factor[after_row + 1:].shape))
    return replace(panel, **{key: getattr(panel, key) * factor for key in ("O", "H", "L", "C")})


def awkward(seed: int = 1, days: int = 320, symbols: int = 8, edge: float = 0.5) -> Panel:
    """A planted-edge panel with one of each case on its own symbol, counted from the last symbol: a late symbol, a
    missing open, a halt that resumes, a dated delisting and an unknown ending."""
    d = int(days)
    panel = late_symbol(walk(seed, d, symbols, edge), -1, d // 4)
    panel = missing_open(panel, -2, d // 2)
    panel = halt_then_resume(panel, -3, d // 3, d // 3 + 8)
    panel = dated_delisting(panel, -4, 2 * d // 3)
    return unknown_ending(panel, -5, 3 * d // 4)


def final_close_provider():
    """A feature provider that reads ahead by mistake: ``FinalClose`` is the last close of whatever it is given on
    every bar (the Codex M4 audit probe)."""
    def compute(cache, matrices):
        close = matrices["C"]
        return {"FinalClose": np.full(close.shape, close[-1, 0])}

    return {"outputs": ["FinalClose"], "compute": compute}
