# SPDX-License-Identifier: MIT
"""The ``result["learn"]`` block: forecast skill on later dates, baselines, calibration, notes.

``learn_block(items)`` builds the block once per run, ``learn_lines`` prints it and ``learn_table`` turns it into one
table (``learn.csv`` and the PhotonDesk table). Every non-finite number in the block is None, so the block passes
``json.dumps(block, allow_nan=False)``.

Each input item is a mapping with:

- ``settings``: the resolved settings of one Learn (``spec.resolve_settings``);
- ``fit``: what ``fit.walk_forward`` returned for it;
- ``labels``: the ``targets.Labels`` the fit used (``y``, ``k`` and ``counts``);
- ``dates``: the panel dates of those arrays, which are cut at the test end;
- ``options``: the run options; ``analysis_start`` (or ``start_date``) and ``analysis_end`` (or ``end_date``) give
  the test window, by the engine's rule (``bar_context.build_period_selected_mask``);
- ``nw_lag`` (optional): the Newey-West lag, ``k`` when absent. The placebo passes the original horizon: its labels
  complete ``k + shift`` bars later (which picks the scored rows), but shifted labels overlap only as the original
  ones do.

Scored cells: a forecast dated in the test window whose label is complete by the last bar of the window
(``t + k <= end``), where both the forecast and the label are finite (labels exist only for members). Forecasts
before the test start are training history and are not scored, and the last ``k`` bars of the window have no
complete label.

Skill is computed per date, and each date counts once:

- return, rank and yes/no targets: ``rank_corr``, the date's rank (Spearman) correlation between forecast and label,
  with ties sharing the average rank; a date needs at least 5 cells and some spread in both;
- ``FwdVol``: ``qlike``, the date's mean of ``r - log(r) - 1`` with ``r = label**2 / forecast**2``, both floored at
  ``targets.VOL_FLOOR``. 0 is a perfect forecast, and lower is better.

``value`` is the mean over dates and ``se`` its Newey-West standard error (Bartlett weights, lag ``k``, at most the
number of bars less one, over the number of scored dates), which allows for labels that overlap. Lags count bars,
so a date without a score keeps its place (deviation 0) and the dates on either side of it are not treated as
adjacent. ``se`` is None below 2 dates. ``by_year`` lists every calendar year with a bar in the test window; a year
with no scored date has 0 dates and None values.

Baselines are scored the same way, on the model's scored cells where they also have a forecast: the best single
feature, chosen on training dates only (for ``FwdVol``, the trailing realized volatility), and ridge (logistic for a
yes/no target) when the model is trees. Each baseline carries ``model_same_rows``, the model's score on those same
cells, so the two compare like with like. A yes/no target adds ``calibration``: 10 equal bins of the forecast
probability (the last one includes 1) over the scored cells, each with the mean forecast, the share of yes labels
and the number of cells. ``FwdVol`` adds ``error``: ``rmse``, the square root of the mean over dates of the date's
mean squared error, in return units, and ``qlike``, the skill value.

Audit (``options["learn_audit"]``, ``photontest learn audit``): each item also gets ``audit`` (built by
``learn.prepass``): ``placebo`` (``placebo_entry``: the skill of the same Learn trained and scored on labels
``shift`` bars later, one year of bars; ``errors`` is its value over its ``se``, and ``flag`` is ``warning`` when
the value is more than ``PLACEBO_ERRORS`` times ``se`` from zero (so also a nonzero value with ``se`` 0), ``note``
for ``FwdVol``, whose real persistence keeps a placebo skill), ``cut`` (``status`` pass, fail or not run, the cut
``dates``, ``first_change``: symbol, date, the full run's value and the cut run's, and ``reason`` when it did not
run). ``audit_lines`` prints it and ``audit_failed`` is True when a cut test failed or did not run.

Notes (``warnings``): a fit that hit the row cap, no forecast at all (with the numbers when the data is shorter than
the first refit needs) or a first forecast after the test start, labels still pending at the test end, rows without a
label because a Barrier level formula was bad (also ``rows.bad_level``, present only for a target with formula
levels), a horizon longer than the gap between refits, no scored date, and a learner the fit store does not keep.

With a row condition (``rows``) forecasts exist only where it holds, so only those cells are scored; the item then
has ``rows_filter`` (its text) and the first printed line names it.

With ``weights = unique`` the item has ``weights``: ``rule`` (unique) and ``mean_uniqueness``, the mean over the fits
with training cells of each fit's mean uniqueness (``fit._uniqueness``), printed as one ``weights:`` line.

Take or skip (``filter``), only for an item with a row condition or a Barrier target (the meta-labeling forms), never
for ``FwdVol``; other items have no such key. Input items may carry ``member`` and ``rows`` (boolean (D, N), as the
labels; absent: every cell is a member and there is no condition) and their labels an ``outcome`` (``targets.labels``:
the realized return of each labelled cell). ``coverage`` comes first: ``signals`` (member cells in the test window
where ``rows`` holds, or every member cell without ``rows``; ``rows`` says which), ``forecasts`` (signals with a
forecast), ``labels`` (signals with a label and an outcome complete by the window's end) and ``scored`` (both). The rest
uses the scored cells only: ``all``, ``take`` (forecast strictly above ``threshold``: 0.5 for a probability, 0 for a
return, 50 for a rank, as a strategy writes ``Odds > 0.5``) and ``skip`` (at or below it, so a tie skips), each with
``cells``, ``hit_rate`` (the share of yes labels for a yes/no target, else of outcomes above 0), ``mean`` outcome and
its ``se``; ``take_minus_all`` (``value`` and ``se``); and ``buckets``, ``FILTER_BUCKETS`` equal-count buckets of the
forecast (``low``, ``high`` and the same fields). The bucket edges are chosen from the whole window after the fact,
not a rule a strategy could have used. The ``se`` of a mean groups cells by date: the per-date sums of ``outcome -
mean`` get the Newey-West long-run variance (Bartlett weights, the skill's lag) and its square root is divided by the
cells, so overlapping trades do not count as independent; None when the cells lie on fewer than ``lag +
FILTER_SE_EXTRA_DATES`` distinct dates. Take is a subset of all, so the ``se`` of the difference is paired: each cell
adds ``taken * (outcome - mean_take) / n_take - (outcome - mean_all) / n_all``, and the per-date sums of that get the
same variance (0 when every cell is taken). With all cells, or the taken cells, on fewer dates than that, take minus
all has no ``value`` and no ``se``: a gain seen on a few dates is not evidence.

Trade targets (``TradeWon``, ``TradeRet``): a forecast is scored once its trade closed by the window's end (the
label's own completion row, ``labels.done``), the lag is the longest trade span, the take or skip table always shows
(its outcome is the trade's net return) and the item has ``primary``: ``name``, ``fallback`` (None: the first pass
runs on the run's own core, and one Rust cannot run sends the whole run to Python; a reason would be a note),
``trades``,
``labels``, ``pending``
(open at the test end, or closed only by the forced exit there), ``unknown_ending`` and ``not_member``. Sparse trades
rarely give the 5 cells a date the rank correlation needs; a note then points to the take or skip table.

Auto search (``budget = normal | thorough``): the item also has ``search`` (``budget``, ``candidates`` as
``learner (settings)`` texts, ``metric`` of the validation score, ``refits`` and ``changes``: how many trained refits
picked something other than the trained refit before) and ``picks``, one row per trained refit: ``cutoff``,
``learner``, ``settings`` (short text), ``score`` (the validation score, lower is better for log loss and QLIKE),
``runner_up`` and ``runner_up_score``, ``se`` (the standard error of the per-date score difference of the two) and
``why``: ``best``, ``kept previous`` (the best did not beat the last pick by more than one standard error), ``simpler
within noise`` or ``no validation score``. ``learner`` names every learner searched. A ladder learner left out
because its package is not installed is a note.
"""
from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

import numpy as np

from photontest.result_contract import LEARN_RESULT_SCHEMA_VERSION

CALIBRATION_BINS = 10
#: Equal-count forecast buckets of the take or skip table.
FILTER_BUCKETS = 5
#: The take or skip table's errors (and take minus all) need cells on at least lag + this many distinct dates.
FILTER_SE_EXTRA_DATES = 3
#: A placebo skill further than this many standard errors from zero is a warning in the audit.
PLACEBO_ERRORS = 3.0
TABLE_COLUMNS = ("learn", "period", "metric", "dates", "value", "se", "baselines", "pinned")
_OUTPUT = {"fwdret_open": "return", "fwdret_close": "return", "rank": "rank", "binary": "probability",
           "barrier": "probability", "fwdvol": "volatility", "trade_won": "probability", "trade_ret": "return"}
_METRIC_TEXT = {"rank_corr": "rank correlation", "qlike": "QLIKE (lower is better)",
                "log_loss": "log loss (lower is better)"}
_RET_PART = re.compile(r"FwdRet\((\d+)(, Close)?\)")
_THRESHOLD = {"probability": 0.5, "return": 0.0, "rank": 50.0}
_RANK_CELLS = 5   # fit._RANK_MIN_CELLS: the per-date rank correlation's minimum


def _num(value: Any) -> float | None:
    number = float(value)
    return number if math.isfinite(number) else None


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4g}"


# --- the target's clock ----------------------------------------------------------------------------------------------


def _ret_text(n: int, close: bool) -> str:
    return f"C[t+{n}] / C[t] - 1" if close else f"O[t+{n + 1}] / O[t+1] - 1"


def _known(k: int, close: bool) -> str:
    return f"known at the {'close' if close else 'open'} of bar t+{k}"


def _label_text(target: Any) -> str:
    """The label formula for a forecast on bar ``t`` and when it is known."""
    n = target.n
    if target.kind == "trade_won":
        return (f"1 when the {target.primary} trade decided on bar t (entered at the open of t+1) closed with a net "
                "profit, partial exits summed, else 0, known at its last exit fill")
    if target.kind == "trade_ret":
        return (f"the net return of the {target.primary} trade decided on bar t (entered at the open of t+1): net P&L, "
                "partial exits summed, over its entry notional, known at its last exit fill")
    if target.kind in ("fwdret_open", "fwdret_close"):
        close = target.kind == "fwdret_close"
        return f"{_ret_text(n, close)}, {_known(target.k, close)}"
    if target.kind == "rank":
        return f"#PercentRank of {_ret_text(n, False)} among members with a label (0 to 100), {_known(target.k, False)}"
    if target.kind == "fwdvol":
        return (f"standard deviation (ddof 1) of the {n} log returns log(C[t+1] / C[t]) to log(C[t+{n}] / "
                f"C[t+{n - 1}]), {_known(target.k, True)}")
    if target.kind == "barrier":
        from photontest.learn.targets import _parse

        _, up, down, _, side = _parse(target.canonical)
        last = "bar t+1" if n == 1 else f"bars t+1 to t+{n}"

        def level(value: Any, name: str, sign: str) -> str:
            if isinstance(value, tuple):
                return f"(1 {sign} {name})"
            return f"{(1 + value) if sign == '+' else (1 - value):g}"

        if side == "long":
            text = (f"1 when a High in {last} reaches O[t+1] * {level(up, 'up', '+')} before a Low reaches O[t+1] * "
                    f"{level(down, 'down', '-')}")
        else:
            text = (f"short: 1 when a Low in {last} reaches O[t+1] * {level(up, 'up', '-')} before a High reaches "
                    f"O[t+1] * {level(down, 'down', '+')}")
        formulas = " and ".join(f"{name} = {value[1]}" for name, value in (("up", up), ("down", down))
                                if isinstance(value, tuple))
        read = f", with {formulas} on bar t" if formulas else ""
        return f"{text} (a bar that touches both is decided by the engine's same-bar rule), else 0{read}, {_known(target.k, True)}"
    parts = sorted({(int(match.group(1)), bool(match.group(2))) for match in _RET_PART.finditer(target.canonical)},
                   key=lambda part: (part[1], part[0]))
    meaning = "; ".join(f"FwdRet({n}{', Close' if close else ''}) = {_ret_text(n, close)}" for n, close in parts)
    # The label is known when its last part is: the close of bar t+k comes after the open of the same bar.
    close = any(close and n == target.k for n, close in parts)
    return f"1 when {target.canonical}, else 0 ({meaning}), {_known(target.k, close)}"


# --- scoring ---------------------------------------------------------------------------------------------------------


def _date_mean(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    count = valid.sum(axis=1)
    out = np.full(count.shape, np.nan)
    np.divide(np.where(valid, values, 0.0).sum(axis=1), count, out=out, where=count > 0)
    return out


def _per_date(kind: str, forecast: np.ndarray, y: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """(D,) skill of each date on the ``valid`` cells; NaN for a date without one."""
    from photontest.learn.fit import _rank_ic
    from photontest.learn.targets import VOL_FLOOR

    if not valid.any():
        return np.full(valid.shape[0], np.nan)
    if kind == "fwdvol":
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = (np.fmax(y, VOL_FLOOR) / np.fmax(forecast, VOL_FLOOR)) ** 2
            return _date_mean(ratio - np.log(ratio) - 1.0, valid)
    return _rank_ic(forecast, y, valid)


def _newey_west(per_date: np.ndarray, lag: int) -> float:
    """Standard error of the mean of the finite values with Bartlett weights; NaN below 2 values. Lags count
    positions in ``per_date``, so a missing date (deviation 0) keeps the dates around it apart."""
    finite = np.isfinite(per_date)
    t = int(finite.sum())
    if t < 2:
        return math.nan
    e = np.where(finite, per_date - per_date[finite].mean(), 0.0)
    return _long_run(e, lag) / t


def _long_run(e: np.ndarray, lag: int) -> float:
    """Square root of the Bartlett-weighted sum of the autocovariance sums of ``e`` (already centered) up to
    ``lag`` positions, at most ``e.size - 1``."""
    lag = min(int(lag), e.size - 1)
    total = float(e @ e)
    for j in range(1, lag + 1):
        total += 2.0 * (1.0 - j / (lag + 1)) * float(e[j:] @ e[:-j])
    return math.sqrt(max(total, 0.0))


def _score(per_date: np.ndarray, lag: int) -> dict[str, Any]:
    kept = per_date[np.isfinite(per_date)]
    return {"dates": int(kept.size), "value": _num(kept.mean()) if kept.size else None,
            "se": _num(_newey_west(per_date, lag))}


def _calibration(pred: np.ndarray, y: np.ndarray, valid: np.ndarray) -> list[dict[str, Any]]:
    p, actual = pred[valid], y[valid]
    index = np.clip(np.floor(p * CALIBRATION_BINS), 0, CALIBRATION_BINS - 1).astype(np.int64)
    bins = []
    for i in range(CALIBRATION_BINS):
        inside = index == i
        rows = int(inside.sum())
        bins.append({"low": i / CALIBRATION_BINS, "high": (i + 1) / CALIBRATION_BINS,
                     "predicted": _num(p[inside].mean()) if rows else None,
                     "actual": _num(actual[inside].mean()) if rows else None, "rows": rows})
    return bins


def _outcome_text(target: Any) -> str:
    """What the take or skip table's outcome is for ``target``."""
    if target.kind in ("fwdret_open", "fwdret_close"):
        return "the label"
    if target.primary is not None:
        return f"the {target.primary} trade's net return (net P&L over its entry notional, costs included)"
    if target.kind == "rank":
        return f"the return under the rank, {_ret_text(target.n, False)}"
    if target.kind == "barrier":
        last = f"bar t+{target.n}"
        short = "short " if target.side == "short" else ""
        return (f"the {short}bracket order's return before costs, at the level (at the open when the bar opens beyond "
                f"it; a bar that touches both exits by the engine's same-bar rule); with neither level, at the close "
                f"of {last} (a delisting: its last close)")
    parts = {(int(match.group(1)), bool(match.group(2))) for match in _RET_PART.finditer(target.canonical)}
    n, close = max(parts, key=lambda part: (part[0] + (0 if part[1] else 1), part[1]))
    return f"the widest part, FwdRet({n}{', Close' if close else ''}) = {_ret_text(n, close)}"


def _group(cells: np.ndarray, outcome: np.ndarray, hit: np.ndarray, lag: int) -> dict[str, Any]:
    """Cells, hit rate, mean outcome and its date-grouped Newey-West ``se`` of the ``cells`` (a (D, N) mask)."""
    n = int(cells.sum())
    if not n:
        return {"cells": 0, "hit_rate": None, "mean": None, "se": None}
    mean = float(outcome[cells].mean())
    sums = np.where(cells, outcome - mean, 0.0).sum(axis=1)
    return {"cells": n, "hit_rate": _num(hit[cells].mean()), "mean": _num(mean),
            "se": _num(_long_run(sums, lag) / n) if _enough_dates(cells, lag) else None}


def _enough_dates(cells: np.ndarray, lag: int) -> bool:
    """Whether ``cells`` lie on enough distinct dates for a Newey-West error with ``lag``."""
    return int(cells.any(axis=1).sum()) >= lag + FILTER_SE_EXTRA_DATES


def _filter(pred: np.ndarray, y: np.ndarray, outcome: np.ndarray, valid: np.ndarray, signals: np.ndarray,
            labelled: np.ndarray, rows: bool, output: str, target: Any, lag: int) -> dict[str, Any]:
    """The ``filter`` entry (see the module docstring). ``valid`` are the skill's scored cells, ``signals`` the setup
    cells of the test window and ``labelled`` the cells whose label is complete by its end."""
    labelled = labelled & np.isfinite(outcome)
    cells = valid & signals & labelled
    threshold = _THRESHOLD[output]
    with np.errstate(invalid="ignore"):
        hit = y if target.binary else (outcome > 0).astype(np.float64)
        take = cells & (pred > threshold)
    table: dict[str, Any] = {
        "coverage": {"signals": int(signals.sum()), "forecasts": int((signals & np.isfinite(pred)).sum()),
                     "labels": int((signals & labelled).sum()), "scored": int(cells.sum()), "rows": rows},
        "outcome": _outcome_text(target),
        "hit": "share of yes labels" if target.binary else "share of outcomes above 0",
        "threshold": threshold,
        "rule": f"forecast > {threshold:g}",
        "all": _group(cells, outcome, hit, lag),
        "take": _group(take, outcome, hit, lag),
        "skip": _group(cells & ~take, outcome, hit, lag),
    }
    n_all, n_take = table["all"]["cells"], table["take"]["cells"]
    difference = {"value": None, "se": None}
    if n_take and _enough_dates(cells, lag) and _enough_dates(take, lag):
        m_all, m_take = float(outcome[cells].mean()), float(outcome[take].mean())
        e = (np.where(take, (outcome - m_take) / n_take, 0.0) - np.where(cells, (outcome - m_all) / n_all, 0.0))
        difference = {"value": _num(m_take - m_all), "se": _num(_long_run(e.sum(axis=1), lag))}
    table["take_minus_all"] = difference
    flat = np.flatnonzero(cells)
    order = flat[np.argsort(pred.ravel()[flat], kind="stable")]
    buckets = []
    for part in np.array_split(order, min(FILTER_BUCKETS, order.size)) if order.size else ():
        inside = np.zeros(cells.shape, dtype=bool)
        inside.ravel()[part] = True
        p = pred.ravel()[part]
        buckets.append({"low": _num(p.min()), "high": _num(p.max()), **_group(inside, outcome, hit, lag)})
    table["buckets"] = buckets
    return table


# --- one item --------------------------------------------------------------------------------------------------------


def _window(dates: Any, options: Mapping[str, Any]) -> tuple[int, int] | None:
    """First and last row of the test window, or None when no bar is in it."""
    from photontest.bar_context import build_period_selected_mask

    rows = np.flatnonzero(build_period_selected_mask(
        dates, analysis_start=options.get("analysis_start"), analysis_end=options.get("analysis_end"),
        start_date=options.get("start_date"), end_date=options.get("end_date")))
    return (int(rows[0]), int(rows[-1])) if rows.size else None


def _item(item: Mapping[str, Any]) -> dict[str, Any]:
    import pandas as pd

    from photontest.learn.fit import ROW_CAP
    from photontest.learn.learners import STORED, learner_versions, missing_note, model_name, settings_text
    from photontest.learn.spec import pinned_line
    from photontest.learn.targets import parse_target

    settings, fit, labels = item["settings"], item["fit"], item["labels"]
    target = parse_target(str(settings["target"]))
    model = settings["model"]
    search = fit.get("search")
    learners_used = ([model_name(model)] if search is None else
                     list(dict.fromkeys(name for name, _ in search["candidates"])))
    learner = learners_used[0]
    k = int(labels.k)
    lag = int(item.get("nw_lag", k))
    y = np.asarray(labels.y, dtype=np.float64)
    pred = np.asarray(fit["pred"], dtype=np.float64)
    dates = pd.DatetimeIndex(pd.to_datetime(item["dates"]))
    intraday = bool(len(dates)) and bool((dates != dates.normalize()).any())

    def day(row: int | None) -> str | None:
        return None if row is None else dates[int(row)].strftime("%Y-%m-%d %H:%M" if intraday else "%Y-%m-%d")

    window = _window(dates, item.get("options") or {})
    scored = np.zeros(y.shape[0], dtype=bool)
    in_window = np.zeros(y.shape[0], dtype=bool)
    years: list[int] = []
    if window is not None:
        first, last = window
        scored[first:max(first, last - k + 1)] = True
        in_window[first:last + 1] = True
        years = sorted({int(year) for year in dates.year[first:last + 1]})
    done = getattr(labels, "done", None)
    complete = scored[:, None] & np.isfinite(y)
    if done is not None and window is not None:
        # Labels known at different rows: a forecast in the window counts once its trade has closed by the end.
        complete = in_window[:, None] & np.isfinite(y) & (np.asarray(done) >= 0) & (np.asarray(done) <= window[1])
    valid = complete & np.isfinite(pred)
    metric = "qlike" if target.kind == "fwdvol" else "rank_corr"
    per_date = _per_date(target.kind, pred, y, valid)
    date_years = dates.year.to_numpy()
    skill = {"metric": metric, **_score(per_date, lag),
             "by_year": [{"year": year, **_score(per_date[date_years == year], lag)} for year in years]}

    baselines = []
    for name, values in (("trailing volatility" if target.kind == "fwdvol" else "best single feature",
                          fit["baseline_feature"]),
                         ("logistic" if target.binary else "ridge", fit.get("baseline_ridge"))):
        if values is not None:
            values = np.asarray(values, dtype=np.float64)
            both = valid & np.isfinite(values)
            baselines.append({"name": name, **_score(_per_date(target.kind, values, y, both), lag),
                              "model_same_rows": _score(_per_date(target.kind, pred, y, both), lag)})

    error = None
    if target.kind == "fwdvol":
        mse = _date_mean((pred - y) ** 2, valid)
        mse = mse[np.isfinite(mse)]
        error = {"rmse": _num(math.sqrt(mse.mean())) if mse.size else None, "qlike": skill["value"]}

    cutoffs = np.asarray(fit["cutoffs"], dtype=np.int64)
    trained = [int(c) for c, cells in zip(cutoffs, fit["rows_per_fit"]) if cells > 0]
    first_row = fit["first_forecast_row"]
    counts = labels.counts or {}
    pending = int(counts.get("pending", 0))
    notes = []
    if fit["row_cap_applied"]:
        notes.append(f"a fit had more than {ROW_CAP:,} training rows; it kept the same share of every date, drawn "
                     f"with seed {settings.get('seed')}")
    need = max(1, int(settings.get("min_history_bars") or 0))
    if first_row is None and not cutoffs.size and len(dates) <= need:
        notes.append(f"no forecast: the first refit needs {need} bars of history, and the data has {len(dates)} bars "
                     "up to the test end; load earlier bars or set a smaller window")
    elif first_row is None:
        notes.append("no forecast: no refit had training rows before the test end")
    elif window is not None and first_row > window[0]:
        notes.append(f"the first forecast is on {day(first_row)}, after the test start {day(window[0])}; earlier test "
                     "dates have no forecast")
    if pending and done is not None:
        notes.append(f"{pending} trades of {target.primary} were open at the test end (or closed only by the forced "
                     "exit at the end of the test) and have no label")
    elif pending:
        notes.append(f"{pending} rows in the last {k} bars complete after the test end and are not scored")
    if done is not None and counts.get("unknown_ending"):
        notes.append(f"{int(counts['unknown_ending'])} trades of {target.primary} closed because the symbol's data "
                     "ended without a dated delisting, so their result is not known; they have no label")
    if counts.get("bad_level"):
        notes.append(f"{int(counts['bad_level'])} rows have no label because a Barrier level formula was missing, not "
                     "above 0, or not below 1 where the side needs it below 1")
    if done is None and cutoffs.size > 1 and k > int(np.diff(cutoffs).min()):
        notes.append(f"the label completes {k} bars after the forecast, more than the {int(np.diff(cutoffs).min())} "
                     "bars between refits, so a refit has no complete label from the dates since the refit before it")
    if first_row is not None and not skill["dates"] and done is not None and valid.any():
        notes.append(f"the rank correlation needs {_RANK_CELLS} scored trades on one date and no test date has them, "
                     "so there is no skill to report; the take or skip table is the evidence for these trades")
    elif first_row is not None and not skill["dates"]:
        notes.append("no forecast in the test window has a complete label, so there is no skill to report")
    not_stored = [name for name in learners_used if name not in STORED]
    if search is None and not_stored:
        notes.append(f"model = {learner} fits are not stored (no safe saved format), so every run fits them again")
    elif not_stored:
        notes.append(f"{', '.join(not_stored)} fits are not stored (no safe saved format), so every run fits the "
                     "refits that pick them again; the search's validation scores are stored")
    if search is not None and search["skipped"]:
        notes.append(missing_note(search["skipped"], search["budget"], target.binary))

    table = None
    outcome = labels.outcome
    if ((settings.get("rows") or target.kind == "barrier" or target.primary is not None) and target.kind != "fwdvol"
            and outcome is not None):
        outcome = np.asarray(outcome, dtype=np.float64)
        signals = np.ones(y.shape, dtype=bool) if item.get("member") is None else np.asarray(item["member"], dtype=bool)
        if item.get("rows") is not None:
            signals = signals & np.asarray(item["rows"], dtype=bool)
        table = _filter(pred, y, outcome, valid, in_window[:, None] & signals, complete,
                        item.get("rows") is not None, _OUTPUT[target.kind], target, lag)

    found: dict[str, str] = {}
    for name in [model] if search is None else learners_used:
        found.update(learner_versions(name))
    versions = ", ".join(f"{package} {version}" for package, version in found.items())
    out = {
        "name": str(settings["alias"]),
        "pinned": pinned_line(settings),
        "target": target.canonical,
        "output": _OUTPUT[target.kind],
        "label_text": _label_text(target),
        "learner": (f"{learner} ({versions})" if search is None
                    else f"auto search over {', '.join(learners_used)} ({versions})"),
        "fits": len(trained),
        "first_forecast": day(first_row),
        "last_cutoff": day(trained[-1]) if trained else None,
        "rows": {"row_cap": bool(fit["row_cap_applied"]), "pending": pending,
                 "delisting_valued": int(counts.get("delisting_valued", 0)),
                 **({"bad_level": int(counts["bad_level"])} if "bad_level" in counts else {})},
        "skill": skill,
        "baselines": baselines,
        "calibration": _calibration(pred, y, valid) if target.binary else None,
        **({"filter": table} if table is not None else {}),
        "error": error,
        "warnings": notes,
    }
    if settings.get("rows"):
        out["rows_filter"] = settings.get("rows_text") or settings["rows"]
    if item.get("primary") is not None:
        first = item["primary"]
        out["primary"] = {"name": first["primary"], "fallback": first.get("fallback"),
                          **{key: int(counts.get(key, 0)) for key in ("trades", "labels", "pending", "unknown_ending",
                                                                       "not_member")}}
        if first.get("fallback"):
            notes.append(f"the first pass of {first['primary']} ran on the Python engine: {first['fallback']}")
    if settings.get("weights") == "unique":
        means = [value for value in fit.get("mean_uniqueness") or () if value is not None]
        out["weights"] = {"rule": "unique", "mean_uniqueness": _num(np.mean(means)) if means else None}
    if search is not None:
        cells = dict(zip((int(c) for c in cutoffs), fit["rows_per_fit"]))
        picks = [pick for pick in fit["picks"] if cells.get(int(pick["cutoff"]), 0) > 0]
        out["search"] = {"budget": search["budget"], "metric": search["metric"],
                         "candidates": [f"{name} ({settings_text(params)})" for name, params in search["candidates"]],
                         "refits": len(picks),
                         "changes": sum((a["learner"], a["settings"]) != (b["learner"], b["settings"])
                                        for a, b in zip(picks, picks[1:]))}
        out["picks"] = [{"cutoff": day(pick["cutoff"]), "learner": pick["learner"],
                         "settings": settings_text(pick["settings"]),
                         "score": None if pick["score"] is None else _num(pick["score"]),
                         "runner_up": (None if pick["runner_up"] is None else
                                       f"{pick['runner_up']} ({settings_text(pick['runner_up_settings'])})"),
                         "runner_up_score": None if pick["runner_up_score"] is None else _num(pick["runner_up_score"]),
                         "se": None if pick["se"] is None else _num(pick["se"]), "why": pick["why"]}
                        for pick in picks]
    return out


# --- the block, its lines and its table ------------------------------------------------------------------------------


def learn_block(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """{'schema_version': 'photontest.learn-result.v1', 'items': [...]}, one report item per input item (see the
    module docstring)."""
    return {"schema_version": LEARN_RESULT_SCHEMA_VERSION, "items": [_item(item) for item in items]}


def _baselines_text(item: Mapping[str, Any]) -> str:
    return "; ".join(f"{base['name']} {_fmt(base['value'])} (model {_fmt(base['model_same_rows']['value'])} on the "
                     "same rows)" for base in item.get("baselines") or ())


def _filter_lines(table: Mapping[str, Any]) -> list[str]:
    coverage = table["coverage"]
    where = "setup signals in the test window (rows holds)" if coverage["rows"] else \
        "member cells in the test window (no rows condition)"
    lines = [f"  take or skip: {coverage['signals']} {where}, {coverage['forecasts']} with a forecast, "
             f"{coverage['labels']} with a completed label, {coverage['scored']} scored (both); the lines below use "
             "the scored cells"]
    if not coverage["scored"]:
        return lines

    def group(entry: Mapping[str, Any]) -> str:
        return (f"{entry['cells']} cells, hit rate {_fmt(entry['hit_rate'])}, mean outcome {_fmt(entry['mean'])} "
                f"(se {_fmt(entry['se'])})")

    difference = table["take_minus_all"]
    lines += [f"  outcome: {table['outcome']}; hit rate: {table['hit']}",
              f"  all rows: {group(table['all'])}",
              f"  take ({table['rule']}): {group(table['take'])}",
              f"  skip (forecast <= {table['threshold']:g}): {group(table['skip'])}",
              f"  take minus all: mean outcome {_fmt(difference['value'])} (se {_fmt(difference['se'])})",
              "  buckets (forecast range: cells, hit rate, mean outcome (se)): " + "; ".join(
                  f"{_fmt(entry['low'])}-{_fmt(entry['high'])}: {entry['cells']}, {_fmt(entry['hit_rate'])}, "
                  f"{_fmt(entry['mean'])} ({_fmt(entry['se'])})" for entry in table["buckets"]),
              "  note: the bucket edges come from the whole test window after the fact; they are not a rule the "
              "strategy could have used"]
    return lines


def learn_lines(block: Mapping[str, Any]) -> list[str]:
    """Plain lines for the CLI summary."""
    lines: list[str] = []
    for item in block.get("items") or ():
        skill, rows = item["skill"], item["rows"]
        rows_filter = f" (rows: {item['rows_filter']})" if item.get("rows_filter") else ""
        lines.append(f"Learn {item['name']}{rows_filter}: {item['pinned']}")
        lines.append(f"  label ({item['output']}): {item['label_text']}")
        lines.append(f"  learner {item['learner']}; fits {item['fits']}, first forecast "
                     f"{item['first_forecast'] or 'none'}, last cutoff {item['last_cutoff'] or 'none'}")
        baselines = _baselines_text(item)
        lines.append(f"  skill: {_METRIC_TEXT.get(skill['metric'], skill['metric'])} {_fmt(skill['value'])} "
                     f"(se {_fmt(skill['se'])}) over {skill['dates']} dates"
                     + (f"; baselines: {baselines}" if baselines else ""))
        if skill["by_year"]:
            lines.append("  by year: " + ", ".join(f"{year['year']} {_fmt(year['value'])} ({year['dates']} dates)"
                                                   for year in skill["by_year"]))
        filled = [bin_ for bin_ in item.get("calibration") or () if bin_["rows"]]
        if filled:
            lines.append("  calibration (forecast range: mean forecast, share yes, rows): " + "; ".join(
                f"{bin_['low']:.1f}-{bin_['high']:.1f}: {_fmt(bin_['predicted'])}, {_fmt(bin_['actual'])}, "
                f"{bin_['rows']}" for bin_ in filled))
        if item.get("filter"):
            lines.extend(_filter_lines(item["filter"]))
        if item.get("error"):
            lines.append(f"  error: rmse {_fmt(item['error']['rmse'])}, qlike {_fmt(item['error']['qlike'])}")
        lines.append(f"  rows: {rows['pending']} pending, {rows['delisting_valued']} valued at a delisting"
                     + (", row cap applied" if rows["row_cap"] else ""))
        primary = item.get("primary")
        if primary:
            lines.append(f"  primary {primary['name']} (first pass): {primary['trades']} trades, "
                         f"{primary['labels']} labelled, {primary['pending']} open at the test end, "
                         f"{primary['unknown_ending']} ended without a dated delisting, {primary['not_member']} "
                         "decided outside the universe")
        if item.get("weights"):
            mean = item["weights"]["mean_uniqueness"]
            lines.append(f"  weights: {item['weights']['rule']} (mean uniqueness "
                         f"{'none' if mean is None else f'{mean:.2f}'})")
        search = item.get("search")
        if search:
            lines.append(f"  search: budget {search['budget']}, {len(search['candidates'])} candidates, scored by "
                         f"{_METRIC_TEXT.get(search['metric'], search['metric'])} on the last part of each window; "
                         f"the pick changed at {search['changes']} of {max(search['refits'] - 1, 0)} later refits")
            lines.append("  picks (cutoff: pick, validation score; runner-up, score; se of the difference; why):")
            lines.extend(f"    {pick['cutoff']}: {pick['learner']} ({pick['settings']}) {_fmt(pick['score'])}; "
                         f"{pick['runner_up'] or 'no runner-up'} {_fmt(pick['runner_up_score'])}; se "
                         f"{_fmt(pick['se'])}; {pick['why']}" for pick in item.get("picks") or ())
        lines.extend(f"  note: {note}" for note in item.get("warnings") or ())
    return lines


def learn_table(block: Mapping[str, Any]) -> Any:
    """A DataFrame: learn, period, metric, dates, value, se (baselines and pinned on the 'all' row)."""
    import pandas as pd

    rows: list[dict[str, Any]] = []
    for item in block.get("items") or ():
        skill = item["skill"]
        rows.append({"learn": item["name"], "period": "all", "metric": skill["metric"], "dates": skill["dates"],
                     "value": skill["value"], "se": skill["se"], "baselines": _baselines_text(item) or None,
                     "pinned": item["pinned"]})
        rows.extend({"learn": item["name"], "period": str(year["year"]), "metric": skill["metric"],
                     "dates": year["dates"], "value": year["value"], "se": year["se"], "baselines": None,
                     "pinned": None} for year in skill["by_year"])
    return pd.DataFrame(rows, columns=list(TABLE_COLUMNS))


# --- the audit -------------------------------------------------------------------------------------------------------


def placebo_skill(item: Mapping[str, Any]) -> dict[str, Any]:
    """The skill of an input item (see the module docstring) whose fit and labels are the placebo's."""
    return _item(item)["skill"]


def placebo_entry(skill: Mapping[str, Any], shift: int, kind: str) -> dict[str, Any]:
    """The audit's ``placebo`` entry from a placebo ``skill`` (``metric``, ``value``, ``se``, ``dates``)."""
    value, se = skill.get("value"), skill.get("se")
    errors = _num(value / se) if value is not None and se else None
    flag = None
    if value is not None and se is not None and abs(value) > PLACEBO_ERRORS * se:
        flag = "note" if kind == "fwdvol" else "warning"
    return {"shift": int(shift), "metric": skill["metric"], "value": value, "se": se, "dates": int(skill["dates"]),
            "errors": errors, "flag": flag}


def _score_text(score: Mapping[str, Any]) -> str:
    metric = _METRIC_TEXT.get(score["metric"], score["metric"])
    return f"{metric} {_fmt(score['value'])} (se {_fmt(score['se'])}) over {score['dates']} dates"


def _change_text(change: Mapping[str, Any]) -> str:
    def value(number: float | None) -> str:
        return "missing" if number is None else f"{number:.10g}"

    return (f"for {change['symbol']} on {change['date']} the forecast is {value(change['full'])} in the full run "
            f"but {value(change['got'])} {change['how']}")


def audit_lines(block: Mapping[str, Any]) -> list[str]:
    """Plain lines for ``photontest learn audit``: per item the real skill, the placebo and the cut test."""
    lines: list[str] = []
    for item in block.get("items") or ():
        audit = item.get("audit")
        if not audit:
            continue
        lines.append(f"Learn {item['name']}: audit")
        lines.append(f"  real skill: {_score_text(item['skill'])}")
        placebo = audit["placebo"]
        head = f"  placebo (labels {placebo['shift']} bars later): "
        if not placebo["dates"]:
            lines.append(head + "no scored date: the data needs more than a year of history after the first refit")
        else:
            lines.append(head + _score_text(placebo) + (f", {placebo['errors']:.1f} errors from zero"
                                                        if placebo["errors"] is not None else
                                                        ", error 0" if placebo["se"] == 0 else ""))
        if placebo["flag"] == "warning" and placebo["se"] == 0:
            lines.append(f"  warning: the placebo is {_fmt(placebo['value'])} with an error of 0: every scored date "
                         "has the same nonzero score. Forecasts of labels a year away should have no skill; check "
                         "the features")
        elif placebo["flag"] == "warning":
            lines.append(f"  warning: the placebo is more than {PLACEBO_ERRORS:g} errors from zero. Forecasts of "
                         "labels a year away should have no skill, so part of the real skill may come from lasting "
                         "differences between symbols or from a leak; check the features")
        elif placebo["flag"] == "note":
            lines.append("  note: volatility persists, so a FwdVol placebo keeps real skill; compare it with the "
                         "real skill, not with zero")
        cut = audit["cut"]
        if cut["status"] == "pass":
            lines.append(f"  cut test: PASS (history cut at {', '.join(cut['dates'])})")
        elif cut["status"] == "fail":
            lines.append(f"  cut test: FAIL: {_change_text(cut['first_change'])}. The forecasts use data after "
                         "their date")
        else:
            lines.append(f"  cut test: NOT RUN, so the audit fails: {cut['reason']}")
    return lines


def audit_failed(block: Mapping[str, Any]) -> bool:
    """True when the cut test of any item failed or could not run: an audit that checked nothing is no pass."""
    return any((item.get("audit") or {}).get("cut", {}).get("status") in ("fail", "not run")
               for item in block.get("items") or ())
