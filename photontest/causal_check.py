# SPDX-License-Identifier: MIT
"""Look-ahead checks for columns made outside the formula engine.

``check_column`` reruns a column on altered inputs and compares with the full run:
- cut test: inputs cut at three dates (the middle, near the end, the second-to-last bar); every value
  up to and including the cut date must match;
- future-change test: after a date, prices changed by a seeded factor and a seeded share of bars removed
  (always some on the next bar); earlier values must match;
- short-history test: only the declared warm-up plus a margin; the values past each symbol's
  own warm-up must match.
A column with several outputs is checked once: each rerun compares every output given (the column adapter gives the
outputs the run reads), each past its own warm-up; outputs
declared ``full_history`` skip only the short-history test.
Values match within a relative tolerance of 1e-9 (1e-6 in the short-history test, where rolling
statistics round differently because history starts later), and a missing value matches a missing value.
``tests`` picks the tests to run (``TESTS``, all by default); the Learn audit runs only the cut test, at its own
``cuts`` (rows; ``cut_rows`` by default).
A failure carries the changed cell in ``CausalCheckError.cell``.
Passes of every test are remembered in this process only (no files), keyed by ``key``. Failures are not.
The checks cannot see code that reads the clock or a changing outside file.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from photontest.feature_providers import FeatureProviderError

RTOL = 1e-9
SHORT_RTOL = 1e-6
ATOL = 1e-12
_BLANK_SHARE = 0.2
_SEED = 20261210
_OFF = 'Fix the column or set causal_check = "off".'
_PASSED: set[str] = set()
TESTS = ("cut", "future_change", "short_history")


class CausalCheckError(FeatureProviderError):
    """A column changed its past values when future or early data changed.

    ``cell`` is None when the check could not run; after a changed value it is a dict: ``test``, ``symbol``,
    ``date`` (text), ``full`` and ``got`` (the two values, NaN for missing) and ``how`` (the altered run).
    """

    cell: dict | None = None


def check_column(
    alias: str,
    run: Callable[[Mapping[str, pd.DataFrame]], Any],
    inputs: Mapping[str, pd.DataFrame],
    full: np.ndarray | Mapping[str, np.ndarray],
    warmup: int | Mapping[str, int],
    key: str,
    *,
    tests: tuple[str, ...] = TESTS,
    cuts: Sequence[int] | None = None,
    full_history: Sequence[str] = (),
) -> None:
    """Raise CausalCheckError when ``run`` peeks; return None on a pass.

    ``inputs`` maps "O", "H", "L", "C", optionally "V" and declared extra inputs to dates x symbols DataFrames
    (the rows the column saw). ``run(subset)`` recomputes the column for a dict of the same shape but possibly
    fewer rows or changed values, and returns a float array of shape (len(subset rows), n_symbols) aligned to
    those rows. ``full`` is the result for ``inputs``. ``warmup`` is the declared warm-up in each symbol's own bars.
    For a column with several outputs, ``full``, ``run``'s result and ``warmup`` are mappings by output name, and
    ``full_history`` names outputs the short-history test skips. An empty ``key`` is never remembered, and
    neither is a pass of only some ``tests``. ``cuts`` are the rows the cut test cuts at (default ``cut_rows``).
    """
    unknown = set(tests) - set(TESTS)
    if unknown:
        raise ValueError(f"causal check: unknown tests {sorted(unknown)}; choose from {list(TESTS)}")
    if key and key in _PASSED:
        return
    many = isinstance(full, Mapping)
    names = list(full) if many else [""]
    warmups = {name: int(warmup[name] if isinstance(warmup, Mapping) else warmup) for name in names}
    close = inputs["C"]
    dates, symbols = close.index, [str(symbol) for symbol in close.columns]
    n, warmup = len(dates), max(warmups.values(), default=0)
    full = {name: _matrix(alias, full[name] if many else full, close.shape, "for the full history") for name in names}
    margin = max(10, warmup // 4)
    need = 2 * (warmup + margin) + 2
    if n < need:
        raise CausalCheckError(
            f"Column {alias!r}: the look-ahead check needs at least {need} bars up to the test end "
            f"(warmup {warmup} plus a margin, twice), but has {n}: load more history or set causal_check = \"off\"."
        )

    def rerun(subset, how):
        try:
            values = run(subset)
        except Exception as exc:
            raise CausalCheckError(
                f"Column {alias!r}: the look-ahead check could not rerun the column {how}: {exc}. {_OFF}"
            ) from exc
        if many and not (isinstance(values, Mapping) and set(names) <= set(values)):
            raise CausalCheckError(f"Column {alias!r}: the column did not return every output {how}.")
        return {name: _matrix(alias, values[name] if many else values, subset["C"].shape, how) for name in names}

    def compare(test, subset, expected, mask, how, fix, row_offset=0, rtol=RTOL, skip=()):
        """Rerun on ``subset``; raise on the first cell in ``mask`` (None: all; a function of the output's warm-up)
        that differs from ``expected``, output by output (outputs in ``skip`` are not compared)."""
        got = rerun(subset, how)
        for name in names:
            if name in skip:
                continue
            where = mask(warmups[name]) if callable(mask) else mask
            hit = _first_change(expected[name], got[name], where, rtol)
            if hit is None:
                continue
            if _first_change(got[name], rerun(subset, how)[name], where, RTOL) is not None:
                fix = "Values differ on identical history: is the column random or reading the clock? Seed it."
            row, col = hit
            fix = fix.replace("{warmup}", str(warmups[name]))
            output = f" (output {name!r})" if many else ""
            error = CausalCheckError(
                f"Column {alias!r}{output}: look-ahead check failed ({test}). For {symbols[col]} on "
                f"{_day(dates[row + row_offset])} the value is {_show(expected[name][row, col])} in the full run "
                f"but {_show(got[name][row, col])} {how}. {fix} {_OFF}"
            )
            error.cell = {"test": test, "symbol": symbols[col], "date": _day(dates[row + row_offset]),
                          "full": float(expected[name][row, col]), "got": float(got[name][row, col]), "how": how}
            if many:
                error.cell["output"] = name
            raise error

    rows = cut_rows(n, warmup) if cuts is None else sorted({int(row) for row in cuts})
    for cut in rows if "cut" in tests else ():
        subset = {k: v.iloc[: cut + 1].copy() for k, v in inputs.items()}
        compare(
            "cut test", subset, {name: value[: cut + 1] for name, value in full.items()}, None,
            f"with history cut at {_day(dates[cut])}",
            "The column reads bars after the date it is computed for "
            "(for example shift(-1), bfill, or a statistic over all dates).",
        )

    t = n // 2
    if "future_change" in tests:
        compare(
            "future-change test", _changed_after(inputs, t), full, np.arange(n)[:, None] <= t,
            f"after prices after {_day(dates[t])} changed and some later bars were removed",
            "The column changes when later prices change or later bars go missing, so it reads bars after the "
            "date it is computed for.",
        )

    whole = set(full_history) if many else set(names) if full_history else set()
    if "short_history" in tests and set(names) - whole:
        start = n - (warmup + margin)
        subset = {k: v.iloc[start:].copy() for k, v in inputs.items()}
        compare(
            "short-history test", subset, {name: value[start:] for name, value in full.items()},
            lambda own: _past_own_warmup(subset, own), f"with only the last {n - start} bars (from {_day(dates[start])})",
            "The column depends on where history starts (warmup is {warmup}). If it reads further back, "
            "raise warmup, or declare full_history on the part that reads from the start on purpose. A value may "
            "not use the first bar of history as a baseline.",
            row_offset=start, rtol=SHORT_RTOL, skip=whole,
        )

    if key and set(tests) == set(TESTS):
        _PASSED.add(key)


def cut_rows(n: int, warmup: int) -> list[int]:
    """The rows the cut test cuts history at, for ``n`` rows and a warm-up of ``warmup`` bars."""
    return sorted({n // 2, n - 1 - max(10, int(warmup) // 4), n - 2})


def _matrix(alias, values, shape, how):
    array = np.asarray(values, dtype=float)
    if array.shape != tuple(shape):
        raise CausalCheckError(
            f"Column {alias!r}: the column returned shape {array.shape} {how}, expected {tuple(shape)}."
        )
    return array


def _first_change(expected, got, where, rtol):
    """(row, col) of the first cell that differs, by row then symbol, or None."""
    same = np.isclose(expected, got, rtol=rtol, atol=ATOL, equal_nan=True)
    if where is not None:
        same |= ~where
    rows = np.flatnonzero(~same.all(axis=1))
    if not rows.size:
        return None
    row = int(rows[0])
    return row, int(np.flatnonzero(~same[row])[0])


def _changed_after(inputs, t):
    """Copies of the inputs with every row after ``t`` changed.

    Each later cell is scaled (one factor per cell for O, H, L and C, another for V), and a seeded share of
    later cells is removed (missing in every field), always including the next bar of every other symbol.
    """
    first = inputs["C"]
    rng = np.random.default_rng(_SEED)
    later = (len(first) - t - 1, first.shape[1])
    price = np.exp(rng.normal(0.0, 0.25, size=later))
    volume = np.exp(rng.normal(0.0, 0.5, size=later))
    blank = rng.random(later) < _BLANK_SHARE
    blank[0, ::2] = True
    changed = {}
    for k, frame in inputs.items():
        values = frame.to_numpy(dtype=float, copy=True)
        values[t + 1:] *= volume if k == "V" else price
        values[t + 1:][blank] = np.nan
        changed[k] = pd.DataFrame(values, index=frame.index, columns=frame.columns)
    return changed


def _past_own_warmup(subset, warmup):
    """Cells after each symbol's first ``warmup`` own bars in ``subset``. A bar is a row with a close, as for BarNum."""
    return np.cumsum(np.isfinite(subset["C"].to_numpy(dtype=float)), axis=0) > warmup


def _day(value):
    stamp = pd.Timestamp(value)
    return stamp.strftime("%Y-%m-%d") if stamp == stamp.normalize() else str(stamp)


def _show(value):
    return "missing" if np.isnan(value) else f"{value:.10g}"


__all__ = ["TESTS", "CausalCheckError", "check_column", "cut_rows"]
