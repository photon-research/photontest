"""Risk-budget weights per sleeve for RTS books (B6, cheap route). Research tool, no engine change.

1. ``risk_budget_weights(script, sleeves=[...], hedge=[...])`` runs each sleeve alone
   (``rts_variants.prepare_alone``), takes its daily returns and returns a weights frame: one row
   per session, one column per sleeve, plus ``decision_date`` and ``effective_date``.
2. ``weight_columns(weights, panel.index)`` turns it into ``rb_<sleeve>`` columns on the
   ``(date, symbol)`` index of the ``Settings: DataFile`` panel. Merge them into the parquet and
   multiply each sleeve's ``Quantity`` by its column.

Rule (fixed up front, not tuned): on the last session of each month the weights are set to equal
risk contribution (ERC) over the sleeves' last ``window`` daily returns (sample covariance), scaled
to mean 1. They move from the previous weights by one common factor
``alpha = min(1, max_change / max(abs(target - previous)))``, so the mean stays 1 and no weight moves
more than ``max_change`` per month. With fewer than ``min_window`` returns, or a sleeve whose
returns do not vary (it has not traded yet), the previous weights stay (1.0 at the start).

Timing: row t holds the weights computed from returns dated t and earlier, known after t's close
(``decision_date`` = t). They first fill on the next session (``effective_date``): a ``NextOpen``
order reads ``rb_X`` on its setup bar t and fills at t+1's open; a ``ThisClose`` order must read
``rb_X[1]``, so on bar t+1 it sees row t and fills at t+1's close. Reading ``rb_X`` without ``[1]``
in a ``ThisClose`` order uses that bar's own close: look-ahead.

Limits: the weights scale new entries only (open positions keep their size); the hedge sleeve stays
outside the budget and keeps its own size; a live book would need the file refreshed each month.
"""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

DATE_COLUMNS = ("decision_date", "effective_date")


def erc_weights(cov, *, tol=1e-14, max_iter=100_000) -> np.ndarray:
    """Equal risk contribution weights (sum 1) for a covariance matrix with a positive diagonal.

    Fixed-point iteration over the sleeves: each step solves ``w_i * (cov @ w)_i = 1/n`` exactly for
    ``w_i`` with the others held (cyclical coordinate descent on a convex problem, so it converges).
    """
    cov = np.asarray(cov, dtype=float)
    cov = cov / np.mean(np.diag(cov))  # ERC does not depend on the scale; keep numbers near 1
    n = len(cov)
    diag = np.diag(cov)
    w = 1 / np.sqrt(diag)
    w /= w.sum()
    for _ in range(max_iter):
        before = w.copy()
        for i in range(n):
            other = cov[i] @ w - diag[i] * w[i]
            w[i] = (-other + np.sqrt(other * other + 4 * diag[i] / n)) / (2 * diag[i])
        if np.abs(w - before).max() <= tol * w.max():
            return w / w.sum()
    raise RuntimeError("Equal risk contribution weights did not converge")


def weights_from_returns(returns: pd.DataFrame, *, window=252, min_window=126, max_change=0.25) -> pd.DataFrame:
    """Monthly ERC weights from daily sleeve returns (dates x sleeves); see the module docstring.

    Rows with a missing return are left out of the covariance. Returns a frame with the sleeve
    columns plus ``decision_date`` and ``effective_date`` (NaT before the first decision).
    """
    if not 2 <= min_window <= window:
        raise ValueError("Need 2 <= min_window <= window")
    if not max_change > 0:
        raise ValueError("max_change must be positive")
    frame = returns.astype(float)
    dates = pd.DatetimeIndex(frame.index)
    if not dates.is_monotonic_increasing or dates.has_duplicates:
        raise ValueError("returns must have increasing unique dates")
    values = frame.to_numpy()
    month = dates.to_period("M")
    out = np.ones(values.shape)
    decided = np.full(len(dates), np.datetime64("NaT"), dtype="datetime64[ns]")
    effective = decided.copy()
    current = np.ones(values.shape[1])
    stamp = (np.datetime64("NaT"), np.datetime64("NaT"))
    for i in range(len(dates)):
        if i + 1 < len(dates) and month[i] != month[i + 1]:
            block = values[max(0, i + 1 - window): i + 1]
            block = block[np.isfinite(block).all(axis=1)]
            if len(block) >= min_window:
                cov = np.atleast_2d(np.cov(block, rowvar=False))
                if np.all(np.diag(cov) > 0):
                    target = erc_weights(cov)
                    target /= target.mean()
                    gap = np.abs(target - current).max()
                    alpha = 1.0 if gap <= max_change else max_change / gap
                    current = current + alpha * (target - current)
                    stamp = (dates[i].to_datetime64(), dates[i + 1].to_datetime64())
        out[i] = current
        decided[i], effective[i] = stamp
    weights = pd.DataFrame(out, index=frame.index, columns=frame.columns)
    weights["decision_date"] = decided
    weights["effective_date"] = effective
    return weights


def risk_budget_weights(script, *, sleeves: Iterable[str] | None = None, hedge: Iterable[str] = (), window=252,
                        min_window=126, max_change=0.25, workers=2, **kw) -> pd.DataFrame:
    """Weights per sleeve from sleeve-alone runs of ``script`` (the fixed-size book).

    ``sleeves`` are StatsGroup or Strategy names (default: every StatsGroup except Combined);
    ``hedge`` names sleeves left out of the budget (no column). Sleeves must not share strategies.
    ``kw`` goes to ``rts_variants.prepare_alone`` (``source_text``, ``data``, ``engine_options``).
    """
    from photontest.rts_variants import _snapshot, _strategy_groups, execute_plan, prepare_alone

    _, parsed, _, _ = _snapshot(script, kw.get("source_text"))
    names, groups = _strategy_groups(parsed)
    groups = {name: members for name, members in groups.items() if name.casefold() != "combined" and members}
    units = {name.casefold(): ("strategy", name, [name]) for name in names}
    units.update({name.casefold(): ("statsgroup", name, members) for name, members in groups.items()})
    chosen = list(groups) if sleeves is None else [str(s) for s in sleeves]
    hedge = [str(h) for h in hedge]
    for name in chosen + hedge:
        if name.casefold() not in units:
            raise KeyError(f"Unknown sleeve {name!r}; valid names: {sorted(groups) + names}")
    left_out = {h.casefold() for h in hedge}
    budget = [units[name.casefold()] for name in dict.fromkeys(chosen) if name.casefold() not in left_out]
    if not budget:
        raise ValueError("No sleeves left in the budget")
    owner = {}
    for _, sleeve, members in budget:
        for member in members:
            if member in owner:
                raise ValueError(f"Strategy {member} is in sleeves {owner[member]} and {sleeve}; "
                                 "each strategy can follow one weight column")
            owner[member] = sleeve
    plan = prepare_alone(script, workers=workers, **kw)
    wanted = {(kind, name) for kind, name, _ in budget}
    plan["jobs"] = [job for job in plan["jobs"] if (job["unit"]["kind"], job["unit"]["name"]) in wanted]
    rows = {row["unit"]["name"]: row for row in execute_plan(plan)["units"]}
    returns = {}
    for _, sleeve, _ in budget:
        row = rows[sleeve]
        if row.get("status") != "completed":
            raise RuntimeError(f"Sleeve {sleeve} alone run failed: {row.get('error')}")
        equity = pd.Series(row["equity"]["values"], index=pd.to_datetime(row["equity"]["dates"]), dtype=float)
        returns[sleeve] = equity.pct_change()
    return weights_from_returns(pd.DataFrame(returns), window=window, min_window=min_window, max_change=max_change)


def weight_columns(weights: pd.DataFrame, panel_index: pd.MultiIndex, prefix="rb_") -> pd.DataFrame:
    """``rb_<sleeve>`` columns on a daily ``(date, symbol)`` panel index.

    Each date gets the weights row of the latest session on or before it (1.0 before the first).
    """
    dates = pd.DatetimeIndex(panel_index.get_level_values("date"))
    if (dates != dates.normalize()).any():
        raise ValueError("weight_columns needs a daily panel: an intraday bar would see its own day's weights")
    table = weights.drop(columns=[c for c in DATE_COLUMNS if c in weights.columns]).sort_index()
    position = table.index.searchsorted(dates, side="right") - 1
    values = np.where((position >= 0)[:, None], table.to_numpy(dtype=float)[np.maximum(position, 0)], 1.0)
    return pd.DataFrame(values, index=panel_index, columns=[prefix + str(c) for c in table.columns])
