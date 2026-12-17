"""Size calibration for RTS books (B7, research tool).

``calibrate_sizes`` sets each unit's size Parameter so the unit's stand-alone
volatility on a window equals a target. A unit is a Strategy or a StatsGroup, run
alone as in ``rts_variants.alone``. Volatility is the standard deviation of the
unit's daily returns (percent of its own book) times sqrt(252), or sqrt(365) on data that trades on weekends. Each pass scales
every size by target / measured and re-measures through
``variant_source(params=...)``; the returned volatility is a final run at the
returned (rounded) sizes. The script on disk is never written.
"""
from __future__ import annotations

from collections.abc import Mapping
import math
from pathlib import Path

from photontest.metrics.calculator import calendar_periods_per_year


def _daily_returns(result, start, end):
    import pandas as pd

    row = next((r for r in result.results if r.get("strategy_name") == "PORTFOLIO"), result.results[0])
    if row.get("is_intraday"):
        from photontest.metrics.intraday_aggregation import aggregate_results_to_daily
        row = aggregate_results_to_daily(row)
    dates = pd.to_datetime(row.get("daily_dates", row["bar_dates"]))
    equity = pd.Series(row["equity_curve"], index=dates).groupby(dates.normalize()).last()
    return equity.pct_change().loc[start:end].dropna()


def calibrate_sizes(script, targets: Mapping[str, float], *, size_params: Mapping[str, str], start=None, end=None,
                    iterations=2, round_to=0.1, out_path=None, **run_kwargs) -> dict:
    """Return ``{"params": {name: value}, "achieved_vol": {unit: pct}}``.

    ``targets`` maps unit names (Strategy or StatsGroup) to annualized volatility in
    percent; ``size_params`` maps the same units to the Parameters name that scales
    each one (for example a Quantity or a StatsGroup ``Budget:``). ``start``/``end``
    bound the measuring window (dates of the daily returns). ``round_to`` rounds each
    new size to that step (None keeps it exact). ``out_path`` writes the effective
    script (Includes inlined) at the calibrated sizes. ``run_kwargs`` go to
    ``run_script`` (``data``, ``engine_options``, ``source_text``, ...).
    """
    from photontest.rts_variants import _snapshot, _strategy_groups, run_script, variant_source

    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    _, parsed, _, _ = _snapshot(script, run_kwargs.get("source_text"))
    names, groups = _strategy_groups(parsed)
    units = {n.casefold(): (n, [n]) for n in names}
    for group, members in groups.items():
        if members:
            units.setdefault(group.casefold(), (group, members))
    lookup = {str(k).casefold(): v for k, v in size_params.items()}
    defined = {k.casefold(): (k, v) for k, v in parsed.parameters.items()}
    plan, values = {}, {}
    for unit, target in targets.items():
        if str(unit).casefold() not in units:
            raise KeyError(f"Unknown unit {unit!r}; valid strategies and StatsGroups: {[u for u, _ in units.values()]}")
        if isinstance(target, bool) or not isinstance(target, (int, float)) or not math.isfinite(target) or target <= 0:
            raise ValueError(f"The target for {unit!r} must be a positive volatility in percent")
        param = lookup.get(str(unit).casefold())
        if param is None:
            raise ValueError(f"No size parameter given for unit {unit!r}")
        if str(param).casefold() not in defined:
            raise KeyError(f"Unknown parameter {param!r}; valid names: {sorted(k for k, _ in defined.values())}")
        if str(param).casefold() in {str(p).casefold() for p in values}:
            raise ValueError(f"Units cannot share the size parameter {param!r}")
        try:
            values[param] = float(defined[str(param).casefold()][1])
        except ValueError:
            raise ValueError(f"Parameter {param!r} must be a plain number to calibrate") from None
        plan[unit] = (units[str(unit).casefold()][1], param, float(target))
    extra = set(lookup) - {str(u).casefold() for u in targets}
    if extra:
        raise ValueError(f"Size parameters given for units without a target: {sorted(extra)}")

    def measure():
        vols = {}
        for unit, (members, _, _) in plan.items():
            result = run_script(script, params=values, keep=members, **run_kwargs)
            returns = _daily_returns(result, start, end)
            vol = float(returns.std() * math.sqrt(calendar_periods_per_year(returns.index)) * 100)
            if not math.isfinite(vol) or vol == 0:
                raise ValueError(f"Unit {unit!r} has zero or no measured volatility on the window, so its size "
                                 f"cannot be scaled (size {values[plan[unit][1]]:g})")
            vols[unit] = vol
        return vols

    for _ in range(iterations):
        vols = measure()
        for unit, (_, param, target) in plan.items():
            size = values[param] * target / vols[unit]
            values[param] = round(round(size / round_to) * round_to, 10) if round_to else size
    achieved = measure()
    if out_path is not None:
        Path(out_path).write_text(variant_source(script, params=values, source_text=run_kwargs.get("source_text")))
    return {"params": dict(values), "achieved_vol": achieved}
