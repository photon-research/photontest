# SPDX-License-Identifier: MIT
"""Look-ahead checks for columns made outside the formula engine.

``check_column`` reruns a column on altered inputs and compares with the full run:
- cut test: inputs cut at three dates or a few more (``_test_rows``); every value up to and including the cut date must match;
- future-change test: after a date, prices changed by a seeded factor and a seeded share of bars removed
  (always some on the next bar); earlier values must match;
- short-history test: only the declared warm-up plus a margin; the values past each symbol's
  own warm-up must match. Bars missing between two bars of a symbol are filled for this test, in both runs.
  A column with ``decisions`` (a book with decision times) has it at those instead, twice at each: every later
  price of every other symbol far up and the others' far down, then the other way round. A rule that reads a later
  price flips in one of the two, at whatever row it is tested.
- open-time test (for inputs known before the next open: a series ``at: open``): their value on one row, one whose
  open targets trade, made missing, then far above and far below every value (three reruns); only that row's
  ``*_open`` outputs may change.

A one-column input (a series, ``photontest.series``) is cut and changed with the rows; the short-history test sees
it through the column adapter, which keeps the series' history before the shortened bars.
A column with several outputs is checked once: each rerun compares every output given (the column adapter gives the
outputs the run reads), each past its own warm-up; outputs
declared ``full_history`` skip only the short-history test.
Values match within a relative tolerance of 1e-9 (1e-6 in the short-history test, where rolling
statistics round differently because history starts later), and a missing value matches a missing value.
``tests`` picks the tests to run (``TESTS``, all by default); the Learn audit runs only the cut test, at its own
``cuts`` (rows; ``_test_rows`` by default).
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
TESTS = ("cut", "future_change", "open_time", "short_history")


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
    open_inputs: Sequence[str] = (),
    decisions: np.ndarray | None = None,
) -> None:
    """Raise CausalCheckError when ``run`` peeks; return None on a pass.

    ``inputs`` maps "O", "H", "L", "C", optionally "V" and declared extra inputs to dates x symbols DataFrames
    (the rows the column saw). ``run(subset)`` recomputes the column for a dict of the same shape but possibly
    fewer rows or changed values, and returns a float array of shape (len(subset rows), n_symbols) aligned to
    those rows. ``full`` is the result for ``inputs``. ``warmup`` is the declared warm-up in each symbol's own bars.
    For a column with several outputs, ``full``, ``run``'s result and ``warmup`` are mappings by output name, and
    ``full_history`` names outputs the short-history test skips. ``open_inputs`` name one-column inputs known before
    the next row's open (a series ``at: open``): the open-time test changes their value on row t (missing, far above, far
    below) and only the ``*_open`` outputs of row t may change; it needs no minimum history. An empty ``key``
    is never remembered, and neither is a pass of only some ``tests``. ``cuts`` are the rows the cut test cuts at (default ``_test_rows``).
    ``decisions``: the rows at which a book with decision times decides and history may be cut; None: every row.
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

    def value(values, name, shape, how):  # one output at a time: a book's nodes give hundreds, made when read
        return _matrix(alias, values[name] if many else values, shape, how)

    def whole_run(name):
        return value(full, name, close.shape, "for the full history")

    margin = max(10, warmup // 4)
    need = 2 * (warmup + margin) + 2
    if n < need and set(tests) != {"open_time"}:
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
        return values

    def compare(test, subset, mask, how, fix, row_offset=0, rtol=RTOL, skip=(), base=full):
        """Rerun on ``subset`` (the rows of the full run, ``base``, from ``row_offset`` on); raise on the first cell in ``mask`` (None:
        all; a function of the output's warm-up; a mapping by output) that differs from the full run's, output by output
        (outputs in ``skip`` are not compared)."""
        values, shape = rerun(subset, how), subset["C"].shape
        for name in names:
            if name in skip:
                continue
            where = mask[name] if isinstance(mask, Mapping) else mask(warmups[name]) if callable(mask) else mask
            expected = value(base, name, close.shape, "for the full history")[row_offset: row_offset + shape[0]]
            got = value(values, name, shape, how)
            hit = _first_change(expected, got, where, rtol)
            if hit is None:
                continue
            if _first_change(got, value(rerun(subset, how), name, shape, how), where, RTOL) is not None:
                fix = "Values differ on identical history: is the column random or reading the clock? Seed it."
            row, col = hit
            fix = fix.replace("{warmup}", str(warmups[name]))
            output = f" (output {name!r})" if many else ""
            error = CausalCheckError(
                f"Column {alias!r}{output}: look-ahead check failed ({test}). For {symbols[col]} on "
                f"{_day(dates[row + row_offset])} the value is {_show(expected[row, col])} in the full run "
                f"but {_show(got[row, col])} {how}. {fix} {_OFF}"
            )
            error.cell = {"test": test, "symbol": symbols[col], "date": _day(dates[row + row_offset]),
                          "full": float(expected[row, col]), "got": float(got[row, col]), "how": how}
            if many:
                error.cell["output"] = name
            raise error

    changes, open_row = None, 0
    if cuts is None and n:
        cuts, changes, open_row, margin = _test_rows(dates, warmup, margin, ((name, whole_run(name)) for name in names),
                                                     decisions)
    for cut in sorted({int(row) for row in cuts or ()}) if "cut" in tests else ():
        subset = {k: v.iloc[: cut + 1].copy() for k, v in inputs.items()}
        compare(
            "cut test", subset, None,
            f"with history cut at {_day(dates[cut])}",
            "The column reads bars after the date it is computed for "
            "(for example shift(-1), bfill, or a statistic over all dates).",
        )

    t = n // 2
    for row, stop in (changes or {}).items() if "future_change" in tests else ():
        for flip in (0, 1):
            compare(
                "future-change test", _moved_after({k: v.iloc[:stop] for k, v in inputs.items()}, row, flip),
                np.arange(stop)[:, None] <= row,
                f"after every price after {_day(dates[row])} moved far up or down",
                "The column changes when later prices change, so it reads bars after the one it is computed for (an "
                "unfinished coarser bar counts: read those with bars.tf).",
            )
    if "future_change" in tests and changes is None:
        compare(
            "future-change test", _changed_after(inputs, t), np.arange(n)[:, None] <= t,
            f"after prices after {_day(dates[t])} changed and some later bars were removed",
            "The column changes when later prices change or later bars go missing, so it reads bars after the "
            "date it is computed for.",
        )

    if "open_time" in tests and open_inputs and n:
        t = open_row  # a part that reads the input on some days only is tested on one of them
        rows = np.arange(n)[:, None]
        # missing, then far above and far below every value: any reading of row t (a threshold too) changes
        for change in ("missing", "large", "large negative"):
            subset = {k: v.copy() for k, v in inputs.items()}
            for k in open_inputs:
                values = subset[k].to_numpy(dtype=float, copy=True)
                big = 1e3 * (1.0 + np.nanmax(np.abs(values), initial=0.0, where=np.isfinite(values)))
                values[t] = np.nan if change == "missing" else big if change == "large" else -big
                subset[k] = pd.DataFrame(values, index=subset[k].index, columns=subset[k].columns)
            # this row's open outputs may read it (their open comes after it); every other value up to t may not
            compare(
                "open-time test", subset,
                {name: rows < t if name.endswith("_open") else rows <= t for name in names},
                f"after the open-time input on {_day(dates[t])} was made {change}",
                "A value known only before the next open (a series with at: open) reaches a target decided at or "
                "before this close. Read it only in a part whose targets trade at that open (the day slot), and cap each "
                "holding on its own (interval_cap separate=True).",
            )

    whole = set(full_history) if many else set(names) if full_history else set()
    if "short_history" in tests and set(names) - whole:
        start, shown, base = n - (warmup + margin), inputs, full
        missing = np.isnan(close.to_numpy(dtype=float))
        gaps = missing & ~np.isnan(close.ffill().to_numpy(dtype=float)) & ~np.isnan(close.bfill().to_numpy(dtype=float))
        if gaps[start:].any():
            # With a bar missing a symbol has too few of its own for the warm-up, and others may read it (a scale for the
            # whole row). So both runs get the last values there: every symbol has its warm-up at the same cut.
            shown = {k: v.ffill().where(gaps, v) if v.shape == close.shape else v for k, v in inputs.items()}
            base = rerun(shown, "with its missing bars filled")
        subset = {k: v.iloc[start:].copy() for k, v in shown.items()}
        compare(
            "short-history test", subset,
            lambda own: _past_own_warmup(subset, own), f"with only the last {n - start} bars (from {_day(dates[start])})",
            "The column depends on where history starts (warmup is {warmup}). If it reads further back, "
            "raise warmup, or declare full_history on the part that reads from the start on purpose. A value may "
            "not use the first bar of history as a baseline.",
            row_offset=start, rtol=SHORT_RTOL, skip=whole, base=base,
        )

    if key and set(tests) == set(TESTS):
        _PASSED.add(key)


def _test_rows(dates, warmup, margin, outputs, decisions):
    """The rows the tests look at: ``(cuts, changes, open row, margin)``. A row trades when some output changes there,
    to zero too: an exit is a trade. ``outputs`` gives (name, full values) one by one.

    Every row counts (``decisions`` None): the usual three cuts, at the middle, near the end and the second-to-last
    bar, and for each of them that does not trade the last row before it that does (each its own), so that a part that
    trades at month ends is tested at some.

    Decision times: per clock time (at most six, spread evenly, the first and the last included) a cut at its first
    decision from the middle on, whatever its target, and one at the last decision of all; ``changes``, its first
    decision from the middle on that trades (else that same one), with the row its rerun stops at, two sessions later;
    ``margin`` from the start of the last session that trades, so that the short-history test compares decisions.
    ``open row``: the first one from the middle on whose open targets trade."""
    n, trades, opens = len(dates), np.zeros(len(dates), dtype=bool), np.zeros(len(dates), dtype=bool)
    for name, values in outputs:
        held = np.nan_to_num(values)
        trades |= (np.diff(held, axis=0, prepend=0.0) != 0).any(axis=1)
        if name.endswith("_open"):
            opens |= (held != 0).any(axis=1)

    def first(rows, least):
        return next((int(row) for row in rows if row >= least), None)

    middle, cuts, changes = n // 2, set(), {}
    open_row = first(np.flatnonzero(opens), middle) or middle
    if decisions is None:
        usual = {n - 2, n - 1 - margin, middle}
        moved = np.flatnonzero(trades)[::-1]
        moved = moved[moved >= warmup + margin]  # a rerun gets at least its warm-up and a margin
        for quiet in sorted(usual - set(moved.tolist()), reverse=True):
            cuts.add(next((int(row) for row in moved if row < quiet and row not in cuts), quiet))
        return cuts | usual, None, open_row, margin
    if not decisions.size:
        return (), {}, open_row, margin
    clock, days = (dates.hour * 60 + dates.minute).to_numpy()[decisions], dates.normalize()
    times = np.unique(clock)
    cuts.add(int(decisions[-1]))
    for time in times[np.unique(np.linspace(0, len(times) - 1, 6).round().astype(int))]:
        mine = decisions[clock == time]
        cut = first(mine, middle) or int(mine[-1])
        cuts.add(cut)
        row = first(mine[trades[mine]], middle) or int(np.r_[cut, mine[trades[mine]]][-1])
        changes[row] = int(days.searchsorted(days[row] + np.timedelta64(3, "D")))
    session = n - int(days.searchsorted(days[int(np.r_[decisions[-1], np.flatnonzero(trades)][-1])]))
    return cuts, changes, open_row, max(margin, min(session, (n - 2) // 2 - warmup))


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
    later cells is removed (missing in every field), always including the next bar of every other symbol. A split
    ratio is not a price: it keeps its value (scaling 1.0 would invent a split).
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
        if frame.shape[1] == first.shape[1]:
            if k != "split_ratio":
                values[t + 1:] *= volume if k == "V" else price
            values[t + 1:][blank] = np.nan
        else:  # a series input (one column): its own factors, drawn after the price ones
            values[t + 1:] *= np.exp(rng.normal(0.0, 0.25, size=values[t + 1:].shape))
            values[t + 1:][rng.random(values[t + 1:].shape) < _BLANK_SHARE] = np.nan
        changed[k] = pd.DataFrame(values, index=frame.index, columns=frame.columns)
    return changed


def _moved_after(inputs, t, flip):
    """Copies of the inputs with every row after ``t`` moved far up for every other symbol and far down for the rest,
    each bar's open and close by their own factor (2 to 8 times, seeded), so that later prices change against each
    other too; the high and the low hold them. ``flip`` 1 the other way round: whatever two later prices a rule
    compares, their order turns in one of the two. A split ratio keeps its value (as in ``_changed_after``)."""
    rng = np.random.default_rng(_SEED)
    shape = (len(inputs["C"]) - t - 1, inputs["C"].shape[1])
    side = 1 - 2 * ((np.arange(shape[1]) + flip) % 2)
    own = {k: 4.0 ** (side * (1.0 + rng.uniform(-0.5, 0.5, size=shape))) for k in inputs}
    changed = {k: frame.to_numpy(dtype=float, copy=True) for k, frame in inputs.items()}
    for k, values in changed.items():
        if k != "split_ratio":
            values[t + 1:] *= own[k]
    body = (changed["O"][t + 1:], changed["C"][t + 1:])
    changed["H"][t + 1:] = np.maximum(changed["H"][t + 1:], np.fmax(*body))
    changed["L"][t + 1:] = np.minimum(changed["L"][t + 1:], np.fmin(*body))
    return {k: pd.DataFrame(changed[k], index=frame.index, columns=frame.columns) for k, frame in inputs.items()}


def _past_own_warmup(subset, warmup):
    """Cells after each symbol's first ``warmup`` own bars in ``subset``. A bar is a row with a close, as for BarNum."""
    return np.cumsum(np.isfinite(subset["C"].to_numpy(dtype=float)), axis=0) > warmup


def _day(value):
    stamp = pd.Timestamp(value)
    return stamp.strftime("%Y-%m-%d") if stamp == stamp.normalize() else str(stamp)


def _show(value):
    return "missing" if np.isnan(value) else f"{value:.10g}"


__all__ = ["TESTS", "CausalCheckError", "check_column"]
