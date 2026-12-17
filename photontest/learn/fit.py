# SPDX-License-Identifier: MIT
"""Walk-forward refits: cutoffs, training rows, weights, predictions and baselines.

A fit with cutoff ``c`` (the close of panel bar ``c``) trains only on rows whose label is complete by ``c``
(``t + k <= c``) inside the rolling window (``t > c - window``), and predicts from the bar after ``c`` up to the next
cutoff: fit ``i`` predicts rows ``c_i + 1`` to ``c_{i+1}``, the last fit up to the last row. The arrays given to
``walk_forward`` are already cut at the test end, so nothing after it is used.

Refit cutoffs (``refit_cutoffs``): the first bar of each new session day, ISO week, month, quarter or year (session
days from ``bar_context.compute_session_ids``, the rule of ``rebalance_calendar``), or every N bars. Bar 0 is never a
cutoff, and a cutoff needs ``min_history_bars`` bars before it.

Training cells: a member with a finite label, where the row condition holds (``rows``, when given), and the
learner's feature rule (``trees``, ``xgboost`` and ``catboost`` need at least one feature, every other learner all of
them; ``learners.MISSING_OK``). Rows complete all at once, so the per-date parts are computed once:

- regression targets are clipped at the 1% and 99% levels of the date's labelled members (``FwdVol`` on the log of
  ``max(label, VOL_FLOOR)``; yes/no labels are not clipped);
- each date gets the same total weight (1 / its training cells), rescaled to mean 1 over the fit. With
  ``recency = h`` (a half-life in bars) a cell's weight is also multiplied by ``0.5 ** ((c - t) / h)``, ``t`` its row
  and ``c`` the cutoff row, before that rescale (computed from the newest training row, the same relative weights).
  With ``weights = unique`` it is also multiplied by the cell's average uniqueness (``_uniqueness``): a cell on row
  ``t`` spans bars ``t + 1`` to its completion row ``t + k``; the concurrency of symbol ``j`` on bar ``s`` is the number
  of this model's training cells of ``j`` that span ``s``; the uniqueness is the mean of ``1 / concurrency`` over the
  span. Only the fit's own training cells count (complete by its cutoff, in its window, where ``rows`` holds), so
  cells near the window start ignore earlier neighbours outside it. It is computed before the row-cap sample, a
  block of symbols at a time (``UNIQUE_BLOCK``), so its scratch memory never grows with bars times symbols. With
  ``label_shift = s`` a cell spans the outcome it holds, bars ``t + s + 1`` to its completion row.

A fit with more than ``ROW_CAP`` cells keeps the same share of every date, drawn with a generator seeded from the
seed and the cutoff date (in nanoseconds), so a rerun repeats it, also one whose data starts earlier. Features go
to the learner as float32, one slice per refit. ``trees`` fits use one thread each and every refit is one setup task
(``engine.setup_scheduler.run_tasks``): results come back in order and never depend on the number of workers.
The other learners in ``learners.PARALLEL`` do the same. ``ridge``, ``logistic`` and the other sk fits, the linear
baseline included, run one at a time in the calling thread, because NumPy's BLAS may already use several cores in
each.
``pool = symbol`` fits one model per symbol on that symbol's cells, with the same clip limits.

Forecasts go to every cell of the predicted rows that meets the feature rule and the row condition, members or not;
the others are missing. ``FwdVol`` forecasts are ``max(exp(forecast of the log), VOL_FLOOR)``. ``monotone`` goes to
the model (not to the linear baseline).

Fit store (``photontest.learn.store``): every refit of a learner in ``learners.STORED`` (the linear baseline too) is
saved under a key and loaded instead of fitted when a later run has the same key; other learners refit on every run.
The key is a sha256 of a header (store format, ``FIT_REVISION``, learner name, yes/no, the learner constants,
``learner_versions``, seed, pool, ``ROW_CAP``, feature count, ``k``, the cutoff date, and the row condition, recency
and monotone signs when set, ``weights = unique``, and with it a placebo's ``label_shift`` as ``span_shift``) and
the digests of the training rows ``lo`` to ``hi``. Each date row's digest covers its feature values (float64,
feature order), training values and labelled flags. So a new bar reuses every earlier fit, a changed value refits
only the windows that hold its row, and a run that starts earlier reuses the fits of a later start. A search's
scores read the observed labels too, so its key uses row digests of the observed labels in place of the training values (``search_digests``); the training values follow from them. An entry keeps its training cells (``used``), whether the cap applied (``capped``) and, for
``pool = symbol``, the column of each model (``symbols``). A hit is used only when it is what this refit saves: the
learner and yes/no flag, the feature count, one model (``pool = all``) or one per listed column, and training rows
that add up to ``used``; anything else is a miss (``store.load`` deletes it) and the refit runs. The store trims
itself once at the end of each walk-forward. The store never stops a run: when it cannot be opened, read, written or
trimmed (``OSError`` or ``ValueError``), the refits run fresh and one warning names the first problem. Bump
``FIT_REVISION`` whenever a change here or in ``learners`` changes what a fit gives.

Trade targets (``TradeWon``, ``TradeRet``): each label has its own completion row, its trade's last exit fill
(``labels.done``), and ``k`` is 1. Every step of a fit with cutoff ``c`` first keeps only the cells with ``done <=
c``: the training cells (rows up to ``c - 1``), the pooled feature baseline (the per-date rank correlation is not
built for them: it reads a date's labels all at once and needs 5 trades on a date) and, in a search, the candidates'
training cells (``done`` before the first validation row) and the validation cells (``done <= c``). Their training
values are the raw labels, never clipped per date. ``weights = unique`` spans each cell from ``t + 1`` to its
``done``. The Newey-West lag of a search's comparisons is the longest span ``done - t`` of its validation cells known
by the cutoff (``_search_lag``; at least ``k``), so a trade still open there, or decided later, never changes a pick
(Codex M4 review). The fit store key hashes each row's feature values and, for the cells known by the cutoff only,
the label value, the labelled flag and the exit offset ``done - t``; every other cell hashes as missing (NaN, 0, -1),
so an outcome still open at a cutoff never changes its keys. The header gets ``label_done``.

``settings["label_shift"] = s`` (default 0) trains on labels ``s`` bars later (``shift_labels``: ``y[t + s]`` on row
``t``, complete ``k + s`` bars after it), for the placebo audit. Forecasts and baselines then refer to the shifted
labels.

Baselines on the same rows: ``baseline_feature`` is the single feature, with its sign, that has the best mean
per-date rank correlation with the labels on the fit's training rows (dates with at least 5 cells; with none, the
rank correlation over all training cells), times that sign. For ``FwdVol`` it is the trailing realized volatility:
the label of the row ``k`` bars back, which is complete on the bar itself. ``baseline_ridge`` is ridge (logistic for
a yes/no target) on the same rows when the model is not ridge or logistic itself, else None.

Auto search (``settings["budget"]`` normal or thorough; fast or None searches nothing and takes none of this
path). The candidates are ``learners.candidates``: the budget's ladder when ``model`` is None, else that learner's
grid. Each refit with training rows ``lo`` to ``hi`` validates on its last ``VALIDATION_SHARE`` of rows (``_split``,
at least one) and trains each candidate on rows ``lo`` to ``first - k - 1``, so every training label completes before
the first validation row (the purge gap). Each candidate trains on its own cells (its feature rule); all are scored
on the same cells: labelled validation cells where every candidate can forecast. The per-date score is the report's
skill measure on the observed labels (training clips them, scoring does not): rank correlation for return and rank
targets, log loss for yes/no, QLIKE for ``FwdVol``; each date counts once, times the ``recency`` factor when set
(ages from the latest date with a score in each mean or comparison). Picks (``_pick``), in refit order: the best
candidate is found; the last pick stays when it has a score and the best does not beat it by more than one standard
error (or no standard error can be found); else the simplest candidate shown to be not more than one standard error
below the best wins (simpler within noise; without a standard error only the best qualifies). A standard error is
the Newey-West error (Bartlett weights, lag ``k``) of the date-weighted mean per-date difference of two candidates.
The pick is then fitted on the whole window as a fast run would fit it, under its learner's store key with its grid
entry. The validation scores of every candidate (not the pick, which depends on the refit before) are stored as
JSON under a key of the budget, the candidates in order and the same rows, so a warm run fits nothing a stored
learner needs and picks the same.
Validation fits and scores run as setup tasks side by side, then the picks in order, then the final fits side by side;
tasks run side by side when any candidate is in ``learners.PARALLEL``.

``walk_forward`` returns a dict with exactly these keys:
pred (D, N) float64, baseline_feature (D, N) float64, baseline_ridge (D, N) float64 or None, cutoffs (int array),
fit_of (D,) int array (-1 before the first forecast), first_forecast_row (int or None: the first row with a
forecast), rows_per_fit (list[int]: training cells of each fit, after the cap), row_cap_applied (bool); with
``weights = unique`` also mean_uniqueness (list: each fit's mean uniqueness over its training cells, before the cap;
None for a fit without cells); with a search also
search ({budget, candidates [(learner, grid entry)], skipped [learners not installed], metric}) and picks
(one per cutoff: cutoff row, learner, settings, score, runner_up, runner_up_settings, runner_up_score, se, why).
With ``last_fits = n`` (live publication, ``photontest.learn.publish``) it also has ``fits``: the last ``n`` refits,
oldest first, each ``{"cutoff_row", "cutoff" (Timestamp), "key" (fit store key or None), "learner" (the learner
fitted, with a search the refit's pick), "settings" (its grid entry, {} without a search), "models" (list of
``learners.Fitted``), "columns" (each model's column for ``pool = symbol``, else None)}``. ``predict_rows``
forecasts new rows with one of them exactly as the walk-forward does.
"""
from __future__ import annotations

import hashlib
import json
import math
import numbers
from types import SimpleNamespace
from typing import Any, Mapping
import warnings

import numpy as np

#: A fit with more training cells than this keeps the same share of each date.
ROW_CAP = 2_000_000
#: Part of every fit store key: bump it when a change in this module or in ``learners`` changes what a fit gives.
FIT_REVISION = 1
#: Part of every search score key only: bump it when a change here changes a search's validation scores, so scores
#: saved by an earlier build are never reused (2: scored on the observed labels, keyed by their row digests).
SEARCH_REVISION = 2
#: A search validates on this share of each training window's last rows.
VALIDATION_SHARE = 0.2
#: ``_uniqueness`` counts overlap on at most this many (bar, symbol) cells at a time (one symbol's span at least).
UNIQUE_BLOCK = 1 << 18
RETRAIN_WORDS = ("daily", "weekly", "monthly", "quarterly", "yearly")
_RANK_MIN_CELLS = 5   # the report's per-date rule (targets.RANK_MIN_SYMBOLS)


# --- cutoffs ---------------------------------------------------------------------------------------------------------


def _retrain_rule(retrain: Any) -> str | int:
    if isinstance(retrain, str) and retrain.strip().casefold() in RETRAIN_WORDS:
        return retrain.strip().casefold()
    if isinstance(retrain, numbers.Real) and not isinstance(retrain, (bool, np.bool_)):
        number = float(retrain)
        if np.isfinite(number) and number.is_integer() and number >= 1:
            return int(number)
    raise ValueError("Learn: retrain must be Daily, Weekly, Monthly, Quarterly, Yearly or a positive whole number of "
                     f"bars, not {retrain!r}")


def refit_cutoffs(dates: Any, retrain: Any, *, session_boundary_time: Any = None,
                  min_history_bars: int = 0) -> np.ndarray:
    """Cutoff rows: the first bar of each new period (word) or every N bars, from the first eligible row.

    A row ``c`` is eligible when ``c >= max(1, min_history_bars)``. Periods are counted on session days, so an
    intraday bar before ``session_boundary_time`` belongs to the previous day's session.
    """
    rule = _retrain_rule(retrain)
    d = len(dates)
    first = max(1, int(min_history_bars))
    if isinstance(rule, int):
        return np.arange(first, d, rule, dtype=np.int64)
    from photontest.bar_context import compute_session_ids

    session = np.asarray(compute_session_ids(dates, session_boundary_time), dtype=np.int64)
    if rule in ("weekly", "monthly", "quarterly"):
        import pandas as pd

        from photontest.rebalance_calendar import rebalance_boundary_mask

        new = rebalance_boundary_mask(pd.to_datetime(session.astype(str), format="%Y%m%d"), rule)
    else:
        key = session if rule == "daily" else session // 10000
        new = np.zeros(d, dtype=bool)
        new[1:] = key[1:] != key[:-1]
    rows = np.flatnonzero(new)
    return rows[rows >= first].astype(np.int64)


# --- per-date preparation --------------------------------------------------------------------------------------------


def _training_values(y: np.ndarray, labelled: np.ndarray, kind: str, binary: bool, floor: float) -> np.ndarray:
    """What the learner fits: the log of the floored label for FwdVol, clipped per date unless yes/no."""
    z = np.log(np.maximum(y, floor)) if kind == "fwdvol" else y
    if binary or not z.size:
        return z
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # dates without labels give NaN limits and no cells
        lo, hi = np.nanquantile(np.where(labelled, z, np.nan), [0.01, 0.99], axis=1)
    return np.clip(z, lo[:, None], hi[:, None])


def _rank_ic(x: np.ndarray, y: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Per-row Spearman correlation over the valid cells (ties averaged); NaN below 5 cells or without spread."""
    import bottleneck as bn

    rx = bn.nanrankdata(np.where(valid, x, np.nan), axis=1)
    ry = bn.nanrankdata(np.where(valid, y, np.nan), axis=1)
    count = valid.sum(axis=1)
    middle = ((count + 1) / 2.0)[:, None]
    dx, dy = np.where(valid, rx - middle, 0.0), np.where(valid, ry - middle, 0.0)
    num = (dx * dy).sum(axis=1)
    den = np.sqrt((dx * dx).sum(axis=1) * (dy * dy).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((count >= _RANK_MIN_CELLS) & (den > 0), num / den, np.nan)


def _pooled_ic(x: np.ndarray, y: np.ndarray) -> float:
    import bottleneck as bn

    if x.size < 2:
        return np.nan
    rx, ry = bn.rankdata(x) - (x.size + 1) / 2.0, bn.rankdata(y) - (y.size + 1) / 2.0
    den = np.sqrt((rx @ rx) * (ry @ ry))
    return float(rx @ ry / den) if den > 0 else np.nan


# --- one refit -------------------------------------------------------------------------------------------------------


def _sample(rows: np.ndarray, cap: int, rng: np.random.Generator) -> np.ndarray:
    """Positions of a date-stratified sample of about ``cap`` cells (``rows`` sorted): each date keeps the same
    share, at least one cell."""
    n = rows.size
    _, start, count = np.unique(rows, return_index=True, return_counts=True)
    quota = np.maximum(1, np.rint(count * (cap / n))).astype(np.int64)
    order = np.lexsort((rng.random(n), rows))           # by date, then a random key within the date
    position = np.arange(n) - np.repeat(start, count)
    return np.sort(order[position < np.repeat(quota, count)])


def _uniqueness(rows: np.ndarray, cols: np.ndarray, done: np.ndarray) -> np.ndarray:
    """Each cell's average uniqueness among the given cells: the mean of ``1 / c[s, j]`` over its span, bars
    ``rows + 1`` to ``done``, where ``c[s, j]`` counts the given cells of symbol ``j`` that span bar ``s``. ``rows``
    is the row of the outcome a cell holds (its own row plus the placebo's ``label_shift``).

    Symbols never share a count, so they are counted a block at a time: at most ``UNIQUE_BLOCK`` (bar, symbol)
    cells of scratch, or one symbol's span when that is longer. The numbers are those of one dense count."""
    if not rows.size:
        return np.zeros(0)
    _, col = np.unique(cols, return_inverse=True)
    per_block = max(1, UNIQUE_BLOCK // (int(done.max()) - int(rows.min()) + 1))
    if col.max() < per_block:
        return _dense_uniqueness(rows, col, done)
    out = np.empty(rows.size)
    block = col // per_block
    order = np.argsort(block, kind="stable")
    edges = np.searchsorted(block[order], np.arange(int(block.max()) + 2))
    for a, b in zip(edges[:-1], edges[1:]):
        if a < b:
            cells = order[a:b]
            out[cells] = _dense_uniqueness(rows[cells], col[cells], done[cells])
    return out


def _dense_uniqueness(rows: np.ndarray, cols: np.ndarray, done: np.ndarray) -> np.ndarray:
    """``_uniqueness`` on one (bars x symbols) matrix of the given cells' span."""
    _, col = np.unique(cols, return_inverse=True)
    width = int(col.max()) + 1
    first = int(rows.min()) + 1
    start, end = rows + 1 - first, done + 1 - first   # span [start, end) on bars counted from the first spanned bar
    size = (int(end.max()) + 1) * width
    change = (np.bincount(start * width + col, minlength=size)
              - np.bincount(end * width + col, minlength=size)).reshape(-1, width)
    concurrency = np.cumsum(change, axis=0)
    with np.errstate(divide="ignore"):
        inverse = np.where(concurrency > 0, 1.0 / concurrency, 0.0)
    total = np.vstack([np.zeros((1, width)), np.cumsum(inverse, axis=0)])   # total[i]: bars before i
    return (total[end, col] - total[start, col]) / (end - start)


def _known(p: SimpleNamespace, lo: int, hi: int, c: int) -> np.ndarray | bool:
    """Rows ``lo`` to ``hi``: the cells whose label is known by row ``c`` (labels that complete at different rows,
    ``Labels.done``); True for a fixed horizon, where the training rows already stop ``k`` rows before ``c``."""
    if p.label_done is None:
        return True
    return p.label_done[lo:hi + 1] <= c if hi >= lo else np.zeros((0, p.width), dtype=bool)


def _cell_uniqueness(p: SimpleNamespace, cells: np.ndarray, lo: int) -> tuple[np.ndarray, np.ndarray] | None:
    """The uniqueness of the training ``cells`` (rows counted from ``lo``), as (keys ``row * N + column`` in
    ``np.nonzero`` order, values; ``_unique_at`` reads it); None without ``weights = unique``. A placebo's cell spans
    the outcome it holds, bars ``t + shift + 1`` to its completion."""
    if p.done is None:
        return None
    r, j = np.nonzero(cells)
    return r * p.width + j, _uniqueness(r + lo + p.span_shift, j, p.done[r + lo, j])


def _unique_at(unique: tuple[np.ndarray, np.ndarray], r: np.ndarray, j: np.ndarray, width: int) -> np.ndarray:
    """The ``_cell_uniqueness`` values of cells (``r``, ``j``), all of them training cells."""
    keys, values = unique
    return values[np.searchsorted(keys, r * width + j)]


def _weights(rows: np.ndarray, cutoff: int = 0, recency: float | None = None,
             unique: np.ndarray | None = None) -> np.ndarray:
    """1 / the date's cells, times ``0.5 ** (age / recency)`` when ``recency`` is set and times each cell's
    uniqueness when ``unique`` is given, rescaled to mean 1. Ages count from the newest row, which gives the same
    relative weights as ages from ``cutoff`` without rounding them all to 0."""
    _, inverse, count = np.unique(rows, return_inverse=True, return_counts=True)
    w = 1.0 / count[inverse]
    if unique is not None:
        w = w * unique
    if recency is not None:
        w = w * 0.5 ** ((rows.max() - rows) / float(recency))   # from the newest row, so no weight underflows
    return w * (w.size / w.sum())


def _gather(columns: list[np.ndarray], rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    X = np.empty((rows.size, len(columns)), dtype=np.float32)
    for index, values in enumerate(columns):
        X[:, index] = values[rows, cols]
    return X


def _models(pool: str, cells: np.ndarray, targets: np.ndarray):
    """(sample key, training (rows, cols), forecast (rows, cols)) of each model: one, or one per symbol."""
    if pool == "all":
        yield [], np.nonzero(cells), np.nonzero(targets)
        return
    for j in range(cells.shape[1]):
        train, forecast = np.flatnonzero(cells[:, j]), np.flatnonzero(targets[:, j])
        yield [j], (train, np.full(train.size, j)), (forecast, np.full(forecast.size, j))


def _store_key(p: SimpleNamespace, model: str, c: int, lo: int, hi: int,
               params: Mapping[str, Any] | None = None) -> str | None:
    """The fit store key of one refit of learner ``model`` (``"search"``: a search's validation scores) with grid
    entry ``params``, or None when the store is off or does not keep it."""
    if p.digests is None or model not in p.headers:
        return None
    header = {**p.headers[model], "cutoff": str(p.stamps[c]), **({"params": dict(params)} if params else {})}
    digest = hashlib.sha256(json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    if hi >= lo:
        digest.update((p.search_digests if model == "search" else p.digests)[lo:hi + 1].tobytes())
        if p.label_done is not None:   # trade labels: only what the cutoff knows (the digests hold the features)
            done = p.label_done[lo:hi + 1]
            known = (done >= 0) & (done <= c)
            values = (p.y if model == "search" else p.z)[lo:hi + 1]
            for block in (np.where(known, values, np.nan), (p.labelled[lo:hi + 1] & known).astype(np.uint8),
                          np.where(known, done - np.arange(lo, hi + 1)[:, None], -1).astype(np.int64)):
                digest.update(np.ascontiguousarray(block).tobytes())
    return digest.hexdigest()


def _check_entry(p: SimpleNamespace, model: str, models: list, meta: Any) -> None:
    """Raise ValueError unless ``models`` and ``meta`` are what a refit of ``model`` saves on this panel."""
    used, capped = meta["used"], meta["capped"]
    if not isinstance(used, int) or isinstance(used, bool) or not isinstance(capped, bool):
        raise ValueError("a stored fit with another used or capped")
    if p.pool == "symbol":
        symbols = meta["symbols"]
        if (not isinstance(symbols, list) or len(symbols) != len(models)
                or not all(isinstance(j, int) and not isinstance(j, bool) and 0 <= j < p.width for j in symbols)
                or len(set(symbols)) != len(symbols)):
            raise ValueError("a stored fit with other symbols")
    elif len(models) > 1:
        raise ValueError("a stored fit with more than one model")
    from photontest.learn.learners import feature_count

    for fitted in models:
        features = feature_count(fitted)
        if fitted.model != model or fitted.binary != p.binary or fitted.rows < 1 or features != len(p.columns):
            raise ValueError("a stored fit of another learner or feature count")
    if sum(fitted.rows for fitted in models) != used:
        raise ValueError("a stored fit whose models do not add up to its training cells")


def _train(p: SimpleNamespace, model: Any, groups: list, c: int, lo: int, last: int, monotone: Any = None,
           params: Mapping[str, Any] | None = None, unique: np.ndarray | None = None) -> tuple[dict, int, bool]:
    """Fit ``model`` on the training cells of each group (rows counted from ``lo``), whose labels must be complete by
    row ``last``: ({group: fitted}, training cells, capped). ``unique`` (``_cell_uniqueness``) multiplies the
    weights."""
    from photontest.learn import learners

    extra = {} if monotone is None else {"monotone": monotone}
    if params:
        extra["params"] = params
    fitted_of, used, capped = {}, 0, False
    for group, (r, j), _ in groups:
        if r.size == 0:
            continue
        u = None if unique is None else _unique_at(unique, r, j, p.width)
        r = r + lo
        if r.size > ROW_CAP:
            keep = _sample(r, ROW_CAP, np.random.default_rng([p.seed, int(p.ns[c]) % 2**64, *group]))
            r, j = r[keep], j[keep]
            u = None if u is None else u[keep]
            capped = True
        latest = int(p.label_done[r, j].max()) if p.label_done is not None else int(r.max()) + p.k
        if latest > last or last > c or c >= p.d:
            raise AssertionError(f"Learn: a fit with cutoff row {c} would train on a label completing at row "
                                 f"{latest} of {p.d} (labels must complete by row {last})")
        fitted_of[tuple(group)] = learners.fit(model, _gather(p.columns, r, j), p.z[r, j],
                                               _weights(r, c, p.recency, u), binary=p.binary, seed=p.seed, **extra)
        used += r.size
    return fitted_of, used, capped


def _fit_predict(p: SimpleNamespace, model: Any, rule: np.ndarray, c: int, lo: int, hi: int, start: int,
                 stop: int, monotone: Any = None, params: Mapping[str, Any] | None = None
                 ) -> tuple[np.ndarray, int, bool, dict, str | None, float | None]:
    """Forecasts for rows ``start`` to ``stop - 1`` from ``model`` (with grid entry ``params``) fitted on rows ``lo``
    to ``hi`` (or loaded from the fit store): (block, training cells, capped, the models by group, the store key,
    the mean uniqueness of the training cells: None without ``weights = unique`` or without cells)."""
    from photontest.learn import learners, store

    name = learners.model_name(model)
    block = np.full((stop - start, p.width), np.nan)
    cells = p.labelled[lo:hi + 1] & rule[lo:hi + 1] & _known(p, lo, hi, c) if hi >= lo \
        else np.zeros((0, p.width), dtype=bool)
    groups = list(_models(p.pool, cells, rule[start:stop]))
    unique = _cell_uniqueness(p, cells, lo)
    mean = float(unique[1].mean()) if unique is not None and cells.any() else None
    key = _store_key(p, name, c, lo, hi, params)
    found = None
    if key is not None:
        try:
            found = store.load(key, check=lambda models, meta: _check_entry(p, name, models, meta))
        except (OSError, ValueError) as exc:
            p.problems.append(f"could not read a fit from the fit store ({exc})")
    if found is not None:
        models, meta = found
        used, capped = int(meta["used"]), bool(meta["capped"])
        names = [(j,) for j in meta["symbols"]] if p.pool == "symbol" else [()]
        fitted_of = dict(zip(names, models))
    else:
        fitted_of, used, capped = _train(p, model, groups, c, lo, c, monotone, params, unique)
        if key is not None:
            meta = {"used": used, "capped": capped}
            if p.pool == "symbol":
                meta["symbols"] = [group[0] for group in fitted_of]
            try:
                store.save(key, list(fitted_of.values()), meta)
            except (OSError, ValueError) as exc:   # a full or read-only folder costs a refit next time, never the run
                p.problems.append(f"could not save a fit to the fit store ({exc})")
    for group, _, (pr, pj) in groups:
        fitted = fitted_of.get(tuple(group))
        if fitted is not None and pr.size:   # a window where no row passes the row condition stays missing
            forecast = learners.predict(fitted, _gather(p.columns, pr + start, pj))
            block[pr, pj] = p.back(np.asarray(forecast, dtype=np.float64))
    return block, used, capped, fitted_of, key, mean


def _feature_baseline(p: SimpleNamespace, lo: int, hi: int, start: int, stop: int, c: int) -> np.ndarray:
    if p.kind == "fwdvol":
        return p.trailing[start:stop]
    # A plain mean over finite dates (np.nanmean would warn on an empty slice, and warning filters are not
    # thread-safe while refits run as parallel tasks).
    ic = p.ic[lo:hi + 1] if hi >= lo else p.ic[:0]
    count = np.isfinite(ic).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        scores = np.where(count > 0, np.nansum(ic, axis=0) / count, np.nan)
    if np.isnan(scores).all() and hi >= lo:
        scores = np.empty(len(p.columns))
        for index, (values, finite) in enumerate(zip(p.columns, p.finite)):
            cells = p.labelled[lo:hi + 1] & finite[lo:hi + 1] & _known(p, lo, hi, c)
            scores[index] = _pooled_ic(np.asarray(values[lo:hi + 1][cells], dtype=np.float64),
                                       p.y[lo:hi + 1][cells])
    if np.isnan(scores).all():
        return np.full((stop - start, p.width), np.nan)
    best = int(np.nanargmax(np.abs(scores)))
    sign = -1.0 if scores[best] < 0 else 1.0
    return sign * np.asarray(p.columns[best][start:stop], dtype=np.float64)


def _rows(p: SimpleNamespace, i: int) -> tuple[int, int, int, int, int]:
    """Refit ``i``: (cutoff, first and last training row, first and end forecast row)."""
    c = int(p.cutoffs[i])
    return c, max(0, c - p.window + 1), c - p.k, c + 1, (int(p.cutoffs[i + 1]) + 1 if i + 1 < len(p.cutoffs) else p.d)


def _refit(p: SimpleNamespace, i: int) -> dict[str, Any]:
    c, lo, hi, start, stop = _rows(p, i)
    model, params = (p.model, None) if p.choice is None else p.choice[i]
    rule = p.rule if p.choice is None else p.rules[model]
    pred, used, capped, fitted_of, key, mean = _fit_predict(p, model, rule, c, lo, hi, start, stop, p.monotone,
                                                            params)
    out = {"start": start, "stop": stop, "pred": pred, "used": used, "capped": capped, "mean_uniqueness": mean,
           "baseline_feature": _feature_baseline(p, lo, hi, start, stop, c)}
    if i >= p.keep_from:   # walk_forward(last_fits=n): the last n refits keep their models
        from photontest.learn.learners import model_name

        out["fit"] = {"cutoff_row": c, "cutoff": p.stamps[c], "key": key, "learner": model_name(model),
                      "settings": dict(params or {}), "models": list(fitted_of.values()),
                      "columns": [group[0] for group in fitted_of] if p.pool == "symbol" else None}
    return out


def _linear_refit(p: SimpleNamespace, i: int) -> tuple[np.ndarray, int, bool]:
    """The linear baseline of refit ``i`` (a model other than ridge and logistic only)."""
    c, lo, hi, start, stop = _rows(p, i)
    return _fit_predict(p, p.linear, p.all_present, c, lo, hi, start, stop)[:3]


# --- auto search -----------------------------------------------------------------------------------------------------


def _split(lo: int, hi: int, k: int) -> tuple[int, int]:
    """(last training row, first validation row) of a search on training rows ``lo`` to ``hi``: the last
    ``VALIDATION_SHARE`` of the rows (at least one) validate, and training stops ``k`` rows before them, so every
    training label completes before the first validation row."""
    if hi < lo:   # no training rows: no validation rows either
        return lo - 1, hi + 1
    first = hi - max(1, math.ceil(VALIDATION_SHARE * (hi - lo + 1))) + 1
    return first - k - 1, first


def _date_scores(p: SimpleNamespace, pred: np.ndarray, rows: slice, valid: np.ndarray) -> np.ndarray:
    """The per-date score of forecasts ``pred`` on the ``valid`` cells of ``rows``: rank correlation (return and rank
    targets), log loss (yes/no) or QLIKE (FwdVol), on the observed labels as the report scores them (training clips
    them, scoring does not); NaN for a date without one."""
    from photontest.learn.learners import PROBABILITY_FLOOR
    from photontest.learn.targets import VOL_FLOOR

    y = p.y[rows]
    if p.kind == "fwdvol" or p.binary:
        with np.errstate(invalid="ignore", divide="ignore"):
            if p.binary:
                q = np.clip(pred, PROBABILITY_FLOOR, 1 - PROBABILITY_FLOOR)
                loss = -(y * np.log(q) + (1 - y) * np.log1p(-q))
            else:
                ratio = (np.fmax(y, VOL_FLOOR) / np.maximum(np.exp(pred), VOL_FLOOR)) ** 2
                loss = ratio - np.log(ratio) - 1.0
        count = valid.sum(axis=1)
        out = np.full(count.shape, np.nan)
        np.divide(np.where(valid, loss, 0.0).sum(axis=1), count, out=out, where=count > 0)
        return out
    return _rank_ic(pred, y, valid)


def _validate(p: SimpleNamespace, i: int) -> np.ndarray:
    """(candidates, validation rows) per-date scores of refit ``i``'s search, each candidate fitted on the window's
    training part (or loaded from the fit store)."""
    from photontest.learn import learners, store

    c, lo, hi, _, _ = _rows(p, i)
    last, first = _split(lo, hi, p.k)
    m = len(p.candidates)
    if hi < lo:
        return np.full((m, 0), np.nan)
    key = _store_key(p, "search", c, lo, hi)
    if key is not None:
        def check(models: list, meta: Any) -> None:
            scores = meta["scores"]
            if models or not isinstance(scores, list) or len(scores) != m or any(
                    not isinstance(row, list) or len(row) != hi - first + 1
                    or not all(value is None or isinstance(value, float) for value in row) for row in scores):
                raise ValueError("a stored search with other candidates or dates")

        try:
            found = store.load(key, check=check)
        except (OSError, ValueError) as exc:
            p.problems.append(f"could not read a search from the fit store ({exc})")
            found = None
        if found is not None:
            return np.array([[np.nan if value is None else value for value in row] for row in found[1]["scores"]],
                            dtype=np.float64).reshape(m, hi - first + 1)
    rows = slice(first, hi + 1)
    valid = p.labelled[rows] & p.rules["validation"][rows] & _known(p, first, hi, c)
    scores = np.full((m, hi - first + 1), np.nan)
    for index, (name, params) in enumerate(p.candidates):
        rule = p.rules[name]
        cells = (p.labelled[lo:last + 1] & rule[lo:last + 1] & _known(p, lo, last, first - 1) if last >= lo
                 else np.zeros((0, p.width), dtype=bool))
        groups = list(_models(p.pool, cells, valid))
        fitted_of, _, _ = _train(p, name, groups, c, lo, first - 1, p.monotone, params,
                                 _cell_uniqueness(p, cells, lo))
        pred = np.full(valid.shape, np.nan)
        for group, _, (pr, pj) in groups:
            fitted = fitted_of.get(tuple(group))
            if fitted is not None and pr.size:
                pred[pr, pj] = learners.predict(fitted, _gather(p.columns, pr + first, pj))
        scores[index] = _date_scores(p, pred, rows, valid & np.isfinite(pred))
    if key is not None:
        meta = {"scores": [[None if not np.isfinite(value) else float(value) for value in row] for row in scores]}
        try:
            store.save(key, [], meta)
        except (OSError, ValueError) as exc:
            p.problems.append(f"could not save a search to the fit store ({exc})")
    return scores


def _date_weights(ok: np.ndarray, at: np.ndarray, recency: float | None) -> np.ndarray:
    """Each date's weight where ``ok`` (0 elsewhere; one set of weights per row of a 2-D ``ok``): 1, or with
    ``recency`` 0.5 ** (bars ``at`` before the latest ``ok`` date / ``recency``), so the latest scored date weighs 1
    and old scores cannot all round to 0."""
    if recency is None:
        return ok.astype(np.float64)
    latest = np.where(ok, at, -1).max(axis=-1, keepdims=True, initial=-1)
    return np.where(ok, 0.5 ** (np.maximum(latest - at, 0) / float(recency)), 0.0)


def _paired(gain: np.ndarray, at: np.ndarray, recency: float | None, a: int, b: int, lag: int) -> tuple[float, float]:
    """(weighted mean, Newey-West standard error with Bartlett weights and lag ``lag``) of the per-date gain of
    candidate ``a`` over ``b``, on the dates where both have a score; NaN below 2 such dates."""
    d = gain[a] - gain[b]
    weight = _date_weights(np.isfinite(d), at, recency)
    ok = weight > 0
    if ok.sum() < 2:
        return math.nan, math.nan
    total = weight.sum()
    mean = float(np.where(ok, weight * d, 0.0).sum() / total)
    e = np.where(ok, weight * (d - mean), 0.0)
    lag = min(int(lag), e.size - 1)
    var = float(e @ e)
    for j in range(1, lag + 1):
        var += 2.0 * (1.0 - j / (lag + 1)) * float(e[j:] @ e[:-j])
    return mean, math.sqrt(max(var, 0.0)) / total


def _mean_gain(gain: np.ndarray, at: np.ndarray, recency: float | None) -> np.ndarray:
    """Each candidate's date-weighted mean gain over its dates with a score (NaN without one)."""
    w = _date_weights(np.isfinite(gain), at, recency)
    total = w.sum(axis=1)
    out = np.full(gain.shape[0], np.nan)
    np.divide((w * np.nan_to_num(gain)).sum(axis=1), total, out=out, where=total > 0)
    return out


def _pick(scores: np.ndarray, at: np.ndarray, recency: float | None, sign: float, lag: int,
          incumbent: int | None) -> dict[str, Any]:
    """One refit's pick from its per-date ``scores`` (candidates in simplicity order, validation dates at rows ``at``,
    weighted by ``recency`` when set; ``sign`` +1 when higher is better, -1 when lower is): the incumbent rule, else
    the simplicity rule. Returns {winner, score, runner_up, runner_up_score, se, why}."""
    gain = sign * scores
    full = _mean_gain(gain, at, recency)
    scored = [j for j in range(gain.shape[0]) if np.isfinite(full[j])]
    if not scored:
        winner = incumbent if incumbent is not None else 0
        return {"winner": winner, "score": None, "runner_up": None, "runner_up_score": None, "se": None,
                "why": "no validation score"}
    best = min(scored, key=lambda j: (-full[j], j))

    def beaten(j: int) -> tuple[bool, bool]:   # (more than one standard error below the best, error known)
        mean, se = _paired(gain, at, recency, best, j, lag)
        return j != best and mean > se, j == best or math.isfinite(se)

    if incumbent in scored and not beaten(incumbent)[0]:   # the last pick stays unless the best clearly beats it
        winner = incumbent
    else:   # the simplest shown to be within one standard error of the best
        winner = min(j for j in scored if beaten(j) == (False, True))
    why = "best" if winner == best else "kept previous" if winner == incumbent else "simpler within noise"
    others = [j for j in scored if j != winner]
    runner = min(others, key=lambda j: (-full[j], j)) if others else None
    se = _paired(gain, at, recency, winner, runner, lag)[1] if runner is not None else math.nan
    return {"winner": winner, "score": float(sign * full[winner]) if np.isfinite(full[winner]) else None,
            "runner_up": runner, "runner_up_score": None if runner is None else float(sign * full[runner]),
            "se": se if math.isfinite(se) else None, "why": why}


def _search_lag(p: SimpleNamespace, first: int, hi: int, c: int) -> int:
    """The Newey-West lag of refit ``c``'s comparisons on validation rows ``first`` to ``hi``: ``k``, or with trade
    labels the longest span ``done - t`` of the validation cells known by ``c`` (at least ``k``)."""
    if p.label_done is None or hi < first:
        return p.k
    r, j = np.nonzero(p.labelled[first:hi + 1] & p.rules["validation"][first:hi + 1] & _known(p, first, hi, c))
    return max(p.k, int((p.label_done[r + first, j] - (r + first)).max())) if r.size else p.k


def _search(p: SimpleNamespace, run_tasks: Any, task: Any, nbytes: list[int], parallel: bool) -> list[dict]:
    """Every refit's pick: the candidates' validation scores (tasks, side by side when ``parallel``), then the picks
    in order, each starting from the one before."""
    tasks = [task(lambda i=i: _validate(p, i), nbytes=nbytes[i]) for i in range(len(p.cutoffs))]
    scores = run_tasks(tasks) if parallel else [item.run() for item in tasks]
    sign = 1.0 if p.kind != "fwdvol" and not p.binary else -1.0
    picks, incumbent = [], None
    for i, table in enumerate(scores):
        c, lo, hi, _, _ = _rows(p, i)
        first = _split(lo, hi, p.k)[1]
        pick = _pick(table, np.arange(first, hi + 1), p.recency, sign, _search_lag(p, first, hi, c), incumbent)
        incumbent = pick["winner"]
        picks.append(pick)
    return picks


# --- fit store keys and the label shift ------------------------------------------------------------------------------


def _row_digests(columns: list[np.ndarray], z: np.ndarray | None = None,
                 labelled: np.ndarray | None = None) -> np.ndarray:
    """(D, 32) uint8: the sha256 of each date row's feature values (float64, feature order) and, when given, label
    values ``z`` (training values, or the observed labels for a search) and labelled flags. Trade labels (labels
    that complete at different rows) are hashed per cutoff instead (``_store_key``): their exit offset ``done - t``,
    not the row, since the hashed rows of a fit end at its cutoff ``c``, so a row's place in them fixes ``t - c``;
    an absolute row would give two runs that start on different bars one key."""
    values = [np.ascontiguousarray(v, dtype=np.float64) for v in (*columns, *(() if z is None else (z,)))]
    flags = None if labelled is None else np.ascontiguousarray(labelled, dtype=np.uint8)
    rows = values[0].shape[0]
    out = np.empty((rows, 32), dtype=np.uint8)
    for t in range(rows):
        digest = hashlib.sha256()
        for v in values:
            digest.update(v[t])
        if flags is not None:
            digest.update(flags[t])
        out[t] = np.frombuffer(digest.digest(), dtype=np.uint8)
    return out


def _header(model: str, binary: bool, seed: int, pool: str, features: int, k: int,
            extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Everything besides the training rows and the cutoff date that a fit of ``model`` depends on. ``extra`` holds
    the row condition, recency and monotone signs that are set (none of them: the header of earlier versions)."""
    from photontest.learn import learners, store

    constants = {"trees_params": learners.TREES_PARAMS, "trees_rounds": learners.TREES_ROUNDS,
                 "ridge_l2": learners.RIDGE_L2, "logistic_l2": learners.LOGISTIC_L2,
                 "logistic_tol": learners.LOGISTIC_TOL, "logistic_steps": learners.LOGISTIC_STEPS,
                 "probability_floor": learners.PROBABILITY_FLOOR}
    if model == "xgboost":
        constants.update(xgboost_params=learners.XGBOOST_PARAMS, xgboost_rounds=learners.XGBOOST_ROUNDS)
    return {"store_format": store.FORMAT, "fit_revision": FIT_REVISION, "learner": model, "binary": bool(binary),
            "constants": constants, "versions": learners.learner_versions(model), "seed": int(seed), "pool": pool,
            "row_cap": int(ROW_CAP), "features": int(features), "k": int(k), **(extra or {})}


def _search_header(budget: str, candidates: list, kind: str, binary: bool, seed: int, pool: str, features: int,
                   k: int, extra: Mapping[str, Any]) -> dict[str, Any]:
    """Everything besides the training rows and the cutoff date that a search's validation scores depend on."""
    from photontest.learn import learners, store

    names = sorted({name for name, _ in candidates})
    constants = {"trees_params": learners.TREES_PARAMS, "trees_rounds": learners.TREES_ROUNDS,
                 "ridge_l2": learners.RIDGE_L2, "logistic_l2": learners.LOGISTIC_L2,
                 "logistic_tol": learners.LOGISTIC_TOL, "logistic_steps": learners.LOGISTIC_STEPS,
                 "probability_floor": learners.PROBABILITY_FLOOR, "xgboost_params": learners.XGBOOST_PARAMS,
                 "xgboost_rounds": learners.XGBOOST_ROUNDS, "catboost_params": learners.CATBOOST_PARAMS,
                 "sk_short": learners.SK_SHORT}
    versions = {}
    for name in names:
        versions.update(learners.learner_versions(name))
    return {"store_format": store.FORMAT, "fit_revision": FIT_REVISION, "search": budget,
            "search_revision": SEARCH_REVISION,
            "candidates": [[name, dict(params)] for name, params in candidates], "kind": kind, "binary": bool(binary),
            "validation_share": VALIDATION_SHARE, "constants": constants, "versions": versions, "seed": int(seed),
            "pool": pool, "row_cap": int(ROW_CAP), "features": int(features), "k": int(k), **extra}


def shift_labels(labels: Any, shift: int) -> Any:
    """``labels`` moved ``shift`` bars earlier: row ``t`` holds the label (and the outcome) of row ``t + shift``
    (missing on the last ``shift`` rows) and completes ``k + shift`` bars after its row."""
    from dataclasses import replace

    def moved(values: Any) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        out = np.full(values.shape, np.nan)
        if shift < values.shape[0]:
            out[:values.shape[0] - shift] = values[shift:]
        return out

    done = getattr(labels, "done", None)
    if done is not None:   # each cell keeps the completion row of the label it now holds
        done = np.asarray(done, dtype=np.int64)
        moved_done = np.full(done.shape, -1, dtype=np.int64)
        if shift < done.shape[0]:
            moved_done[:done.shape[0] - shift] = done[shift:]
        return replace(labels, y=moved(labels.y), k=int(labels.k) + int(shift), done=moved_done,
                       outcome=None if labels.outcome is None else moved(labels.outcome))
    return replace(labels, y=moved(labels.y), k=int(labels.k) + int(shift),
                   outcome=None if labels.outcome is None else moved(labels.outcome))


def label_lag(labels: Any) -> int:
    """The Newey-West lag for ``labels``: ``k``, or with labels that complete at different rows (``done``) the
    longest span ``done - t`` of a label, the cautious choice."""
    done = getattr(labels, "done", None)
    if done is None:
        return int(labels.k)
    done = np.asarray(done, dtype=np.int64)
    rows, cols = np.nonzero(done >= 0)
    return max(int(labels.k), int((done[rows, cols] - rows).max())) if rows.size else int(labels.k)


# --- the walk-forward ------------------------------------------------------------------------------------------------


def walk_forward(features: Mapping[str, np.ndarray], labels: Any, member: np.ndarray, dates: Any,
                 settings: Mapping[str, Any], *, model: Any, seed: int, rows: np.ndarray | None = None,
                 last_fits: int = 0) -> dict[str, Any]:
    """Run every refit and return the dict described in the module docstring.

    ``features`` maps keys to (D, N) matrices (any float dtype), in the learner's column order. ``labels`` is a
    ``targets.Labels`` on the same grid; ``member`` a boolean (D, N) matrix; ``dates`` the D panel dates; ``rows``
    the boolean (D, N) row condition (None: every row). All are cut at the test end. ``settings`` are the resolved
    Learn settings (``spec.resolve_settings``): ``target``, ``retrain``, ``window``, ``min_history_bars``, ``pool``,
    and optionally ``rows_text``, ``recency``, ``monotone``, ``weights``, ``session_boundary_time`` and ``label_shift``
    (``labels`` are then the target's own; the shift is applied here).
    """
    import pandas as pd

    from photontest.engine.setup_scheduler import SetupTask, matrix_bytes, run_tasks
    from photontest.learn import learners, store
    from photontest.learn.targets import VOL_FLOOR, parse_target

    target = parse_target(str(settings["target"]))
    budget = settings.get("budget") or "fast"
    if budget == "fast":
        learners.check_learner(model, target.binary)
        candidates, skipped = None, []
    else:
        learners.check_budget(budget, model, settings.get("monotone"))
        candidates, skipped = learners.candidates(budget, model, target.binary, target.kind == "fwdvol")
    if model is not None:
        learners.check_kind(model, target.binary, settings.get("monotone"))
    if not features:
        raise ValueError("Learn: walk_forward needs at least one feature")
    y = np.asarray(labels.y, dtype=np.float64)
    if y.ndim != 2:
        raise ValueError(f"Learn: labels must be a (dates, symbols) matrix, not shape {y.shape}")
    d, width = y.shape
    member = np.asarray(member)
    if member.shape != y.shape or member.dtype != np.bool_:
        raise ValueError(f"Learn: member must be a boolean matrix of the labels' shape {y.shape}, not "
                         f"{member.dtype} {member.shape}")
    if len(dates) != d:
        raise ValueError(f"Learn: {len(dates)} dates for {d} label rows")
    columns = [np.asarray(values) for values in features.values()]
    for key, values in zip(features, columns):
        if values.shape != y.shape:
            raise ValueError(f"Learn: feature {key!r} has shape {values.shape}, the labels {y.shape}")
    if rows is not None:
        rows = np.asarray(rows)
        if rows.shape != y.shape or rows.dtype != np.bool_:
            raise ValueError(f"Learn: rows must be a boolean matrix of the labels' shape {y.shape}, not "
                             f"{rows.dtype} {rows.shape}")
    name = None if model is None else learners.model_name(model)
    monotone = settings.get("monotone")
    recency = settings.get("recency")
    k = int(labels.k)
    if k != target.k:
        raise ValueError(f"Learn: the labels complete {k} bars after their row, but {target.canonical} completes "
                         f"{target.k} bars after it")
    shift = settings.get("label_shift") or 0
    if isinstance(shift, (bool, np.bool_)) or not isinstance(shift, numbers.Integral) or shift < 0:
        raise ValueError(f"Learn: label_shift must be a whole number of bars from 0 up, not {shift!r}")
    if shift:
        labels = shift_labels(labels, int(shift))
        y, k = labels.y, labels.k
    pool = settings.get("pool") or "all"
    if pool not in ("all", "symbol"):
        raise ValueError(f"Learn: pool must be all or symbol, not {pool!r}")
    unique = (settings.get("weights") or "dates") == "unique"
    if not unique and (settings.get("weights") or "dates") != "dates":
        raise ValueError(f"Learn: weights must be dates or unique, not {settings.get('weights')!r}")
    window = int(settings["window"])
    cutoffs = refit_cutoffs(dates, settings["retrain"], session_boundary_time=settings.get("session_boundary_time"),
                            min_history_bars=int(settings.get("min_history_bars") or 0))
    fit_of = np.searchsorted(cutoffs, np.arange(d), side="left") - 1

    label_done = getattr(labels, "done", None)   # trade targets: each label's own completion row
    if label_done is not None:
        label_done = np.asarray(label_done, dtype=np.int64)
        if label_done.shape != y.shape:
            raise ValueError(f"Learn: labels.done has shape {label_done.shape}, the labels {y.shape}")
    finite = [np.isfinite(values) for values in columns]
    all_present = np.logical_and.reduce(finite)
    labelled = member & np.isfinite(y)
    rule = np.logical_or.reduce(finite) if name in learners.MISSING_OK else all_present
    if rows is not None:   # training cells and forecasts only where the row condition holds
        labelled, rule, all_present = labelled & rows, rule & rows, all_present & rows
    kind = target.kind

    def back(forecast: np.ndarray) -> np.ndarray:
        return np.maximum(np.exp(forecast), VOL_FLOOR) if kind == "fwdvol" else forecast

    trailing = ic = None
    if kind == "fwdvol":
        trailing = np.full(y.shape, np.nan)
        if d > k:
            trailing[k:] = np.maximum(y[:d - k], VOL_FLOOR)
    else:   # each date's rank correlation of each feature with the labels, for the feature baseline
        ic = np.full((d, len(columns)), np.nan)
        # Labels known at different rows: no per-date correlation, which would read a date's labels all at once
        # (and needs 5 trades on a date); the baseline takes its pooled path on the cells known by each cutoff.
        for index, (values, present) in enumerate(zip(columns, finite) if y.size and label_done is None else ()):
            ic[:, index] = _rank_ic(np.asarray(values, dtype=np.float64), y, labelled & present)
    stamps = pd.DatetimeIndex(dates)
    linear = ("logistic" if target.binary else "ridge") if name not in ("ridge", "logistic") else None
    # Trade targets are never clipped per date: the limits would read labels still open at a cutoff.
    z = _training_values(y, labelled, kind, target.binary or label_done is not None, VOL_FLOOR)
    problems: list[str] = []   # store failures (appended from refit tasks), one warning at the end
    try:   # settings["use_store"] = False: the audit's cut reruns always fit afresh, so a stored fit cannot hide a peek
        use_store = settings.get("use_store", True) is not False and store.store_dir() is not None
    except (OSError, ValueError) as exc:
        use_store = False
        problems.append(f"could not open the fit store ({exc})")
    shown = (settings.get("rows_text") or settings.get("rows") or "") if rows is not None else None
    extra = {key: value for key, value in (("rows", shown), ("recency", recency), ("monotone", monotone),
                                           ("weights", "unique" if unique else None),
                                           # a placebo's spans start at its shifted outcome (Codex M3 review)
                                           ("span_shift", int(shift) if unique and shift else None),
                                           ("label_done", True if label_done is not None else None))
             if value is not None}
    rules: dict[str, np.ndarray] | None = None
    fitted_names = [name] if candidates is None else sorted({item for item, _ in candidates})
    if candidates is not None:   # each learner's own cells; every candidate is scored on the cells all of them have
        any_present = np.logical_or.reduce(finite) & (True if rows is None else rows)
        rules = {item: any_present if item in learners.MISSING_OK else all_present for item in fitted_names}
        rules["validation"] = (any_present if all(item in learners.MISSING_OK for item in fitted_names)
                               else all_present)
    hashed = use_store and bool(cutoffs.size)
    # Trade labels: the rows' feature digests here, the labels known by each cutoff in _store_key.
    feature_digests = _row_digests(columns) if hashed and label_done is not None else None
    panel = SimpleNamespace(  # everything a refit reads, shared read-only by the setup tasks
        d=d, width=width, k=k, window=window, pool=pool, seed=int(seed), model=model, binary=target.binary,
        kind=kind, cutoffs=cutoffs, columns=columns, finite=finite, y=y, labelled=labelled, back=back, z=z,
        all_present=all_present, rule=rule, monotone=monotone, recency=recency,
        linear=linear, trailing=trailing, ic=ic, stamps=stamps, ns=stamps.as_unit("ns").asi8, problems=problems,
        digests=(None if not hashed else feature_digests if label_done is not None
                 else _row_digests(columns, z, labelled)),
        headers={item: _header(item, target.binary, seed, pool, len(columns), k, extra)
                 for item in (*fitted_names, linear) if item in learners.STORED and use_store},
        candidates=candidates, rules=rules, choice=None,
        # The completion row of each cell (its span's last bar), for weights = unique.
        done=(None if not unique else label_done if label_done is not None
              else np.broadcast_to(np.arange(d, dtype=np.int64)[:, None] + k, (d, width))),
        span_shift=int(shift), label_done=label_done,
        keep_from=len(cutoffs) - int(last_fits) if last_fits else len(cutoffs),
        search_digests=(None if not hashed or candidates is None else feature_digests if label_done is not None
                        else _row_digests(columns, y, labelled)),
    )
    if candidates is not None and use_store:
        panel.headers["search"] = _search_header(budget, candidates, kind, target.binary, seed, pool, len(columns), k,
                                                 extra)

    sizes = []
    for i, c in enumerate(cutoffs):
        stop = int(cutoffs[i + 1]) + 1 if i + 1 < len(cutoffs) else d
        cells = min(min(window, int(c) + 1) * width, ROW_CAP) + (stop - int(c) - 1) * width
        sizes.append(matrix_bytes((cells, len(columns)), np.float32, count=3) + (
            # weights = unique: the cells' keys and values before the cap, and one block of _uniqueness scratch
            matrix_bytes((min(window, int(c) + 1) * width,), np.int64, count=2)
            + matrix_bytes((max(UNIQUE_BLOCK, min(window, int(c) + 1) + k),), np.float64, count=6) if unique else 0))
    # Only fits of one thread each run as parallel tasks: BLAS may use several cores in each linear fit.
    parallel = any(item in learners.PARALLEL for item in fitted_names)
    picks = None
    if candidates is not None:
        picks = _search(panel, run_tasks, SetupTask, sizes, parallel)
        panel.choice = [candidates[pick["winner"]] for pick in picks]
    tasks = [SetupTask(lambda i=i: _refit(panel, i), nbytes=sizes[i]) for i in range(len(cutoffs))]
    results = run_tasks(tasks) if parallel else [task.run() for task in tasks]

    pred = np.full(y.shape, np.nan)
    baseline_feature = np.full(y.shape, np.nan)
    baseline_ridge = np.full(y.shape, np.nan) if panel.linear is not None else None
    for i, result in enumerate(results):
        rows = slice(result["start"], result["stop"])
        pred[rows] = result["pred"]
        baseline_feature[rows] = result["baseline_feature"]
        if baseline_ridge is not None:
            baseline_ridge[rows], _, linear_capped = _linear_refit(panel, i)
            result["capped"] = result["capped"] or linear_capped
    if use_store:
        try:
            store.evict()   # its warnings (one run bigger than the cap, a bad cap) reach the caller as UserWarnings
        except (OSError, ValueError) as exc:
            problems.append(f"could not trim the fit store ({exc})")
    if problems:
        more = f" and {len(problems) - 1} more" if len(problems) > 1 else ""
        warnings.warn(f"Learn: {problems[0]}{more}; the run goes on with fresh fits", UserWarning, stacklevel=2)
    forecast_rows = np.flatnonzero(np.isfinite(pred).any(axis=1))
    kept = {"fits": [result["fit"] for result in results if "fit" in result]} if last_fits else {}
    found = {} if candidates is None else {
        "search": {"budget": budget, "candidates": [(item, dict(params)) for item, params in candidates],
                   "skipped": list(skipped), "metric": ("log_loss" if target.binary else "qlike" if kind == "fwdvol"
                                                         else "rank_corr")},
        "picks": [{"cutoff": int(c), "learner": candidates[pick["winner"]][0],
                   "settings": dict(candidates[pick["winner"]][1]), "score": pick["score"],
                   "runner_up": None if pick["runner_up"] is None else candidates[pick["runner_up"]][0],
                   "runner_up_settings": None if pick["runner_up"] is None else dict(candidates[pick["runner_up"]][1]),
                   "runner_up_score": pick["runner_up_score"], "se": pick["se"], "why": pick["why"]}
                  for c, pick in zip(cutoffs, picks)],
    }
    return {
        **kept,
        "pred": pred,
        "baseline_feature": baseline_feature,
        "baseline_ridge": baseline_ridge,
        "cutoffs": cutoffs,
        "fit_of": fit_of,
        "first_forecast_row": int(forecast_rows[0]) if forecast_rows.size else None,
        "rows_per_fit": [int(result["used"]) for result in results],
        "row_cap_applied": any(result["capped"] for result in results),
        **({"mean_uniqueness": [result["mean_uniqueness"] for result in results]} if unique else {}),
        **found,
    }


# --- live: forecasts of new rows from a published refit --------------------------------------------------------------


def predict_rows(features: list[np.ndarray], fit: Mapping[str, Any], *, kind: str,
                 rows: np.ndarray | None = None) -> np.ndarray:
    """Forecasts of every cell of ``features`` (a list of (R, N) matrices in the learner's column order, any float
    dtype) from one refit, as ``walk_forward`` forecasts the rows it predicts: a cell gets a forecast when it meets
    the fitted learner's feature rule (every feature, or at least one for ``learners.MISSING_OK``) and the row
    condition ``rows`` (a (R, N) matrix, finite and not 0 holds; None: every cell), features go to the learner as
    float32, ``FwdVol`` forecasts are ``max(exp(forecast), VOL_FLOOR)``. ``fit["models"]`` is one model (``pool =
    all``, ``fit["columns"]`` None) or one per column of ``fit["columns"]``; the learner is the models' own, so a
    refit a search picked predicts with its pick. Never fits.
    """
    from photontest.learn import learners
    from photontest.learn.targets import VOL_FLOOR

    columns = [np.asarray(values) for values in features]
    shape = columns[0].shape
    finite = [np.isfinite(values) for values in columns]
    models = list(fit["models"])
    missing_ok = bool(models) and models[0].model in learners.MISSING_OK
    rule = np.logical_or.reduce(finite) if missing_ok else np.logical_and.reduce(finite)
    if rows is not None:
        held = np.asarray(rows, dtype=np.float64)
        rule = rule & np.isfinite(held) & (held != 0)
    out = np.full(shape, np.nan)
    targets = ([(models[0], np.nonzero(rule))] if fit.get("columns") is None and models else
               [(fitted, (np.flatnonzero(rule[:, j]), np.full(int(rule[:, j].sum()), j)))
                for fitted, j in zip(models, fit.get("columns") or ()) if 0 <= j < shape[1]])
    for fitted, (cells, cols) in targets:
        if cells.size:
            forecast = np.asarray(learners.predict(fitted, _gather(columns, cells, cols)), dtype=np.float64)
            out[cells, cols] = np.maximum(np.exp(forecast), VOL_FLOOR) if kind == "fwdvol" else forecast
    return out
