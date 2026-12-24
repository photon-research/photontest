"""Sensitivity map over named Parameters and bootstrap ranges for RTS scripts (B20 part 1).

Research tool only: it runs the ordinary engine through the script sweep
(``rts_variants.prepare_sweep`` / ``execute_plan``) and resamples a return series with the
same circular block bootstrap as ``monte_carlo_returns``. Nothing here changes the engine.

``sensitivity_map(script, ["Len", "Size"], pct=20, n=5)`` runs one percentage sweep per
``Parameters:`` name (base value -pct% to +pct% in n even steps) and reports Sharpe, CAGR and
MaxDD (the run's ordinary metrics) per point, plus a recency-weighted Sharpe (4-year half-life)
when the run spans at least four years. ``pair=("Len", "Size")`` adds one n x n grid. Every
point is an ordinary sweep trial and is counted in the trial registry like any other sweep.

``bootstrap_ranges(returns)`` gives p5/p50/p95 of Sharpe, max drawdown, final return and the longest wait for a new high over
block-bootstrap resamples of a per-period (daily) return series. Max drawdown and final return
use the ``monte_carlo_returns`` conventions (equity starts at 1.0, drawdown is a positive
fraction) and the same draws for the same seed, so they equal its percentiles.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from photontest.metrics.calculator import calendar_periods_per_year
from photontest.research.monte_carlo import (
    _as_return_array, _block_bootstrap_indices, _equity_curve, _max_drawdown)

HALF_LIFE_YEARS = 4.0


def added_curve(returns: np.ndarray) -> np.ndarray:
    """The curve of a book that does not compound: its returns added up on a start of 1."""
    return 1.0 + np.r_[0.0, np.cumsum(returns)]


def worst_fall(curve: np.ndarray, of_start: bool = False) -> float:
    """The deepest fall of a curve that starts at 1, as a part of the high before it or, ``of_start``, of the 1 it started from."""
    high = np.maximum.accumulate(curve)
    return float(np.max((high - curve) / (1.0 if of_start else high)))


def longest_wait(curve: np.ndarray) -> int:
    """The most periods a curve stayed below an earlier high, the end of the run included."""
    highs = np.flatnonzero(curve >= np.maximum.accumulate(curve))
    return int(np.diff(np.r_[highs, len(curve)]).max() - 1)


_POINT_METRICS = ("Sharpe", "CAGR", "MaxDD")


def _sharpe(rets: np.ndarray, periods_per_year: int) -> float:
    """Annualized mean / population deviation of daily returns; 0.0 when the deviation is 0."""
    deviation = float(np.std(rets)) if rets.size else 0.0
    return float(np.mean(rets) / deviation * math.sqrt(periods_per_year)) if deviation else 0.0


def _hl_sharpe(dates: Sequence[str], values: Sequence[float]) -> float | None:
    """Sharpe of daily equity returns weighted 0.5 ** (age_years / 4), age measured to the last date.

    None when the equity spans less than one half-life (four years) or the weighted deviation is 0.
    """
    import pandas as pd

    if len(values) < 3:
        return None
    index = pd.to_datetime(list(dates))
    if (index[-1] - index[0]).days / 365.25 < HALF_LIFE_YEARS:
        return None
    equity = np.asarray(values, dtype=float)
    rets = equity[1:] / equity[:-1] - 1.0
    age = (index[-1] - index[1:]).days.to_numpy() / 365.25
    weights = 0.5 ** (age / HALF_LIFE_YEARS)
    mean = np.average(rets, weights=weights)
    deviation = math.sqrt(float(np.average((rets - mean) ** 2, weights=weights)))
    return float(mean / deviation * math.sqrt(calendar_periods_per_year(index))) if deviation else None


def _parameter_numbers(script, names, source_text=None):
    """Map each Parameters name (case-insensitive) to its one ``list_numbers`` row."""
    from photontest.rts_variants import _numbers, _snapshot

    path, _, index, _ = _snapshot(script, source_text)
    keys = sorted({e.key for e in index.entries if e.section == "parameters" and e.key is not None})
    rows = _numbers(index, path)
    found = {}
    for name in names:
        key = str(name).casefold()
        if key not in keys:
            raise KeyError(f"Unknown parameter {name!r}. Valid parameters: {', '.join(keys) or 'none'}")
        matches = [r for r in rows if r["name"].split("::")[-1].rsplit("@", 1)[0] == key]
        if len(matches) != 1:
            raise ValueError(f"Parameter {name!r} must be set to a single number to map its sensitivity "
                             f"(found {len(matches)} numbers in its value)")
        found[name] = matches[0]
    return found


def _point(row, numbers):
    point = {"status": row["status"]}
    point.update({label: row["numbers"][number] for label, number in numbers.items()})
    metrics = row.get("metrics") or {}
    point.update({key: metrics.get(key) for key in _POINT_METRICS})
    equity = row.get("equity")
    point["hl4y_sharpe"] = _hl_sharpe(equity["dates"], np.cumprod(1.0 + np.array(equity["returns"]))) if equity else None
    if row["status"] != "completed":
        point["error"] = row.get("error")
    return point


def sensitivity_map(script, params: Sequence[str], *, pct=20, n=5, pair=None, workers=2, **kw) -> dict:
    """Sweep each named Parameter by +-pct% in n steps (whole numbers stay whole); optional 2-D ``pair`` grid.

    Other keyword arguments go to ``prepare_sweep`` (``data``, ``engine_options``,
    ``source_text``), except ``registry_path`` which goes to ``execute_plan``.
    Returns ``{"params": {name: {"number", "base", "points", "registry_key", "n_trials"}},
    "pair": None | {"x", "y", "points", "registry_key", "n_trials"}}``; each point has the
    swept value(s), ``status``, Sharpe, CAGR, MaxDD and ``hl4y_sharpe`` (None when the run
    is shorter than four years). Failed points keep their ``error``.
    """
    from photontest.rts_variants import execute_plan, prepare_sweep

    registry_path = kw.pop("registry_path", None)
    names = list(params)
    if pair is not None:
        pair = tuple(pair)
        if len(pair) != 2 or str(pair[0]).casefold() == str(pair[1]).casefold():
            raise ValueError("pair must name two different parameters")
    rows = _parameter_numbers(script, names + list(pair or ()), kw.get("source_text"))

    def run(labels):
        numbers = {label: rows[label]["name"] for label in labels}
        plan = prepare_sweep(script, list(numbers.values()), mode="pct", pct=pct, n=n, workers=workers, **kw)
        result = execute_plan(plan, registry_path=registry_path)
        return result, [_point(row, numbers) for row in result["variants"]]

    out: dict[str, Any] = {"params": {}, "pair": None}
    for name in names:
        result, points = run([name])
        for p in points:
            p["value"] = p.pop(name)
        out["params"][name] = {"number": rows[name]["name"], "base": rows[name]["value"], "points": points,
                               "registry_key": result.get("registry_key"), "n_trials": result.get("n_trials")}
    if pair is not None:
        x, y = pair
        result, points = run([x, y])
        for p in points:
            p["x"], p["y"] = p.pop(x), p.pop(y)
        out["pair"] = {"x": x, "y": y, "base": {x: rows[x]["value"], y: rows[y]["value"]}, "points": points,
                       "registry_key": result.get("registry_key"), "n_trials": result.get("n_trials")}
    return out


def bootstrap_ranges(returns, *, block_size=None, n_sims=1000, seed=0, compounded=True, fall_of_start=False) -> dict:
    """p5/p50/p95 of Sharpe, max drawdown and final return over circular block-bootstrap resamples.

    ``returns`` are per-period (daily) returns. ``block_size=None`` uses round(sqrt(len)) like
    ``monte_carlo_returns``; the draws are identical to it for the same seed. Sharpe uses the
    population deviation (0.0 for a flat resample), annualized on 365 periods when ``returns`` is a
    dated Series that trades on weekends, else 252. ``compounded=False`` adds the returns up, for a book on fixed capital;
    ``fall_of_start`` counts its falls in parts of the starting money.
    """
    import pandas as pd

    periods = calendar_periods_per_year(returns.index if isinstance(returns, pd.Series) else None)
    rets = _as_return_array(returns)
    size = rets.size
    if block_size is None:
        block_size = int(round(math.sqrt(size))) if size > 0 else 1
    rng = np.random.default_rng(seed)
    sharpes, max_dds, finals, waits = [], [], [], []
    for _ in range(int(n_sims)):
        sample = rets[_block_bootstrap_indices(rng, size, block_size)] if size else rets
        curve = _equity_curve(sample) if compounded else added_curve(sample)
        sharpes.append(_sharpe(sample, periods))
        max_dds.append(worst_fall(curve, True) if fall_of_start else _max_drawdown(curve))
        finals.append(float(curve[-1] - 1.0))
        waits.append(longest_wait(curve))

    def ranges(values):
        if not values:
            return {"p5": 0.0, "p50": 0.0, "p95": 0.0}
        p5, p50, p95 = np.percentile(np.asarray(values, dtype=float), (5.0, 50.0, 95.0))
        return {"p5": float(p5), "p50": float(p50), "p95": float(p95)}

    return {"block_size": int(block_size), "n_sims": int(n_sims), "seed": seed,
            "sharpe": ranges(sharpes), "max_dd": ranges(max_dds), "final_return": ranges(finals),
            "wait": ranges(waits), "own_wait": longest_wait(_equity_curve(rets) if compounded else added_curve(rets))}
