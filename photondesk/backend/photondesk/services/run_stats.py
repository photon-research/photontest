"""Period statistics for stored runs (comparison workbench).

Metrics for a date window are recomputed from the run's stored equity curve,
exposure and trades with the same engine function the run path uses
(``photontest_adapter.calculate_metrics_safe``) and the same exceptional-value
contract (``result_contract.normalize_metric_values``). For the full window the
result equals the metrics stored at run time.

Window rules (RealTest style, one run sliced, no rerun):
- bars with ``start <= date <= end`` (date part compared, inclusive);
- when the window starts after the first bar, the previous bar's equity is the
  opening capital, so the first bar's return is counted;
- a trade belongs to the window when it exits inside it;
- periods per year are the whole run's (its calendar), never the window's;
- an RTS Test run keeps RealTest's accounting (per-bar profit and allocation): every window uses
  the testlist's definitions on the window's bars, opening with the run's RealTest equity before
  it and counting from the run's first entry, or from the window's opening bar when a position is
  already held (Wave D2); intraday periods roll up to sessions with their intraday peaks, as the
  testlist does.
"""

from __future__ import annotations

from collections import OrderedDict
import threading
from typing import Any

import pandas as pd

_PRIMARY_KEYS = ("Combined", "Portfolio")
_CACHE_MAX = 1024
_cache: OrderedDict[tuple, tuple[dict, dict]] = OrderedDict()
_cache_lock = threading.Lock()


class StatsInputError(ValueError):
    """The run cannot provide the requested statistics."""


def primary_curve_key(curves: dict[str, Any]) -> str | None:
    for key in _PRIMARY_KEYS:
        if key in curves:
            return key
    for key in curves:
        if not str(key).lower().startswith(("benchmark", "strategy:")):
            return key
    return next(iter(curves), None)


def _day(value: Any) -> str:
    return str(value)[:10]


def intraday_bar_fields(series: dict, start: int = 0, stop: int | None = None) -> dict[str, Any]:
    """Bar timestamps, session labels and policy of stored bars ``[start:stop]``.

    Stored intraday dates are ISO strings whose UTC offset changes with daylight
    saving time; the aggregation needs them as timestamps in the session's
    timezone, as the run path passes them. Session labels are sliced alongside.
    """
    dates = list(series.get("dates") or [])[start:stop]
    policy = series.get("session_policy")
    timezone = policy.get("timezone") if isinstance(policy, dict) else None
    stamps = pd.to_datetime(list(dates), format="ISO8601", utc=True)
    if pd.Timestamp(dates[0]).tzinfo is None:
        stamps = stamps.tz_localize(None)
    elif timezone and timezone != "naive":
        stamps = stamps.tz_convert(timezone)
    fields: dict[str, Any] = {"bar_dates": list(stamps)}
    if policy is not None:
        fields["session_policy"] = policy
    labels = series.get("session_labels")
    if labels is not None:
        fields["session_labels"] = list(labels)[start:stop]
    return fields


def window_indices(dates: list[str], start: str | None, end: str | None) -> tuple[int, int] | None:
    """Inclusive bar index range for ``[start, end]`` or None when empty."""
    days = [_day(d) for d in dates]
    i0 = 0
    if start:
        while i0 < len(days) and days[i0] < start:
            i0 += 1
    i1 = len(days) - 1
    if end:
        while i1 >= 0 and days[i1] > end:
            i1 -= 1
    if i0 > i1:
        return None
    return i0, i1


def _trade_exit_index(trade: dict) -> int | None:
    for key in ("exit_date_idx", "exit_bar_idx", "exit_date"):
        value = trade.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return int(value)
    return None


def _rebased_trade(trade: dict, offset: int) -> dict:
    out = dict(trade)
    for key in ("entry_date_idx", "entry_bar_idx", "entry_date", "exit_date_idx", "exit_bar_idx", "exit_date"):
        value = out.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            out[key] = max(int(value) - offset, 0)
    return out


def compute_window_metrics(run: Any, start: str | None = None, end: str | None = None) -> dict[str, Any]:
    """Return ``{start, end, bars, metrics, metric_states}`` for one run window."""
    series = run.equity_series or {}
    dates = list(series.get("dates") or [])
    curves = series.get("curves") or {}
    key = primary_curve_key(curves)
    if not dates or key is None:
        raise StatsInputError(f"run {run.id} has no stored equity curve")
    curve = list(curves[key])
    window = window_indices(dates, start, end)
    if window is None:
        return {"start": start, "end": end, "bars": 0, "metrics": None, "metric_states": {}}
    i0, i1 = window
    cache_key = (run.id, getattr(run, "finished_at", None), i0, i1)
    with _cache_lock:
        cached = _cache.get(cache_key)
        if cached is not None:
            _cache.move_to_end(cache_key)
    if cached is None:
        cached = _calculate(run, dates, curve, series, i0, i1)
        with _cache_lock:
            _cache[cache_key] = cached
            while len(_cache) > _CACHE_MAX:
                _cache.popitem(last=False)
    metrics, states = cached
    return {
        "start": _day(dates[i0]),
        "end": _day(dates[i1]),
        "bars": i1 - i0 + 1,
        "metrics": metrics,
        "metric_states": states,
    }


def _calculate(run: Any, dates: list, curve: list, series: dict, i0: int, i1: int) -> tuple[dict, dict]:
    from photontest.app_services.adapters.photontest_adapter import calculate_metrics_safe
    from photontest.result_contract import normalize_metric_values

    stored_initial = (run.metrics or {}).get("Initial Capital")
    # Opening capital: the bar before the window, or the run's own capital.
    offset = i0 - 1 if i0 > 0 else 0
    if i0 > 0:
        initial = float(curve[i0 - 1])
        equity = [float(v) for v in curve[i0 - 1:i1 + 1]]
    else:
        initial = float(stored_initial if stored_initial is not None else curve[0])
        equity = [float(v) for v in curve[: i1 + 1]]

    trades = []
    for trade in run.trades or []:
        exit_idx = _trade_exit_index(trade)
        if exit_idx is None or i0 <= exit_idx <= i1:
            trades.append(_rebased_trade(trade, offset) if offset else trade)

    results = {
        "equity_curve": equity,
        "initial_capital": initial,
        "final_equity": equity[-1],
        "trades": trades,
        "is_intraday": series.get("is_intraday"),
        "bars_per_session": series.get("bars_per_session"),
        "timeframe": series.get("timeframe"),
        "trading_days_per_year": series.get("trading_days_per_year") or 252,
    }
    timeframe = str(series.get("timeframe") or "").strip().lower()
    if series.get("is_intraday") or timeframe in ("", "1d"):
        # Periods per year are the run's: the engine's calendar rule over every stored bar (and
        # session label), so each window annualizes like the run itself (Wave D2).
        from photontest.metrics.calculator import calendar_periods_per_year

        run_bars = intraday_bar_fields(series) if series.get("is_intraday") else {"bar_dates": dates}
        results["annualization_periods_per_year"] = calendar_periods_per_year(
            run_bars["bar_dates"], results["trading_days_per_year"], run_bars.get("session_labels"))
    if series.get("is_intraday"):
        results.update(intraday_bar_fields(series, offset, i1 + 1))
    accounting = series.get("realtest_accounting")
    if accounting:
        profit = list(accounting["realtest_period_profit"])
        first = accounting.get("realtest_first_entry_date")
        if first is not None and not series.get("is_intraday"):
            first = _day(first)  # daily bars are stored by date; the entry may keep its time and zone
        if first is not None and i0 > 0 and pd.Timestamp(first) < pd.Timestamp(dates[i0]):
            # Held when the window opens: it compounds from the opening-capital bar before it.
            first = dates[i0 - 1]
        results.update(
            accounting,
            realtest_start_equity=float(accounting["realtest_start_equity"]) + float(sum(profit[:i0])),
            realtest_first_entry_date=first,
            realtest_period_profit=profit[i0:i1 + 1],
            realtest_period_allocation=list(accounting["realtest_period_allocation"])[i0:i1 + 1],
        )
        if not series.get("is_intraday"):
            # Intraday bars keep the equity's timestamps; the calculator rolls the periods up to sessions.
            results["bar_dates"] = list(dates[i0:i1 + 1])
    metrics = calculate_metrics_safe(results, initial_capital=initial)
    stored_exposure = series.get("exposure") or {}
    if stored_exposure.get("Combined"):
        # Use only window observations for exposure; the previous equity bar
        # above supplies opening capital for returns, not another holding bar.
        exposure_results = {
            **results,
            "equity_curve": curve[i0:i1 + 1],
            "bar_dates": dates[i0:i1 + 1],
            "gross_exposure_frac": stored_exposure["Combined"][i0:i1 + 1],
        }
        if series.get("is_intraday"):
            exposure_results.update(intraday_bar_fields(series, i0, i1 + 1))
        exposure_metrics = calculate_metrics_safe(exposure_results, initial_capital=initial)
        for key in ("AvgExposure", "AvgExposure_1y", "MaxExposure"):
            if key in exposure_metrics:
                metrics[key] = exposure_metrics[key]
    return normalize_metric_values(metrics, trade_pnls=[t.get("pnl") for t in trades])


def exposure_values(
    curve: list[float],
    initial: float,
    trades: list[dict],
    series: dict,
    dates: list,
    position_history: list | None = None,
    gross_exposure_frac: list | None = None,
) -> tuple[list[str], list[float]]:
    """Gross exposure per bar (percent) from ``MetricsCalculator.exposure``."""
    from photontest.metrics.calculator import MetricsCalculator

    results = {
        "equity_curve": curve,
        "initial_capital": initial,
        "final_equity": curve[-1],
        "trades": list(trades),
        "trading_days_per_year": series.get("trading_days_per_year") or 252,
    }
    if position_history:
        results["position_history"] = list(position_history)
    if gross_exposure_frac:
        results["gross_exposure_frac"] = list(gross_exposure_frac)
    if series.get("is_intraday"):
        # Intraday curves are aggregated to daily inside the calculator; keep
        # the bar dates so its exposure aligns with the daily dates it returns.
        results.update({"is_intraday": True, "bars_per_session": series.get("bars_per_session"),
                        **intraday_bar_fields(series)})
    calc = MetricsCalculator(results)
    values = [round(float(v) * 100.0, 6) for v in calc.exposure]
    if len(values) == len(dates):
        out_dates = list(dates)
    else:
        out_dates = [_day(d) for d in calc.results.get("bar_dates", dates)][: len(values)]
    return out_dates, values


def exposure_series(run: Any) -> dict[str, Any]:
    """Gross exposure per bar (percent of equity), as the engine metrics see it.

    Uses ``MetricsCalculator.exposure`` on the stored curve and trades, so its
    mean equals the run's AvgExposure.
    """
    series = run.equity_series or {}
    dates = list(series.get("dates") or [])
    curves = series.get("curves") or {}
    key = primary_curve_key(curves)
    if not dates or key is None:
        raise StatsInputError(f"run {run.id} has no stored equity curve")
    curve = [float(v) for v in curves[key]]
    stored_initial = (run.metrics or {}).get("Initial Capital")
    stored_exposure = series.get("exposure") or {}
    out_dates, values = exposure_values(
        curve,
        float(stored_initial if stored_initial is not None else curve[0]),
        list(run.trades or []),
        series,
        dates,
        gross_exposure_frac=stored_exposure.get("Combined"),
    )
    return {"dates": out_dates, "exposure": values}


def resolve_windows(
    period: str,
    dates: list[str],
    *,
    split_date: str | None = None,
    start: str | None = None,
    end: str | None = None,
) -> list[tuple[str, str | None, str | None]]:
    """Return ``[(label, start, end)]`` windows for one run's dates."""
    if period == "full":
        return [("Full", None, None)]
    if period == "is":
        if not split_date:
            raise StatsInputError("split_date is required for IS")
        prior = (pd.Timestamp(split_date) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        return [("IS", None, prior)]
    if period == "oos":
        if not split_date:
            raise StatsInputError("split_date is required for OOS")
        return [("OOS", split_date, None)]
    if period == "custom":
        if not start and not end:
            raise StatsInputError("custom period needs start or end")
        return [("Custom", start, end)]
    if period == "year":
        years = sorted({_day(d)[:4] for d in dates})
        return [(year, f"{year}-01-01", f"{year}-12-31") for year in years]
    raise StatsInputError(f"unknown period {period!r}")


_FREQ_RULES = {"M": "ME", "Q": "QE", "Y": "YE"}


def period_returns(run: Any, freq: str, openings: dict[str, float] | None = None) -> dict[str, Any]:
    """Non-cumulative period returns (percent) per stored curve.

    Each period's return is its last equity over the previous period's last
    equity (the first period uses the run's initial capital, or the curve's
    entry in ``openings``), minus one.
    """
    rule = _FREQ_RULES.get(freq)
    if rule is None:
        raise StatsInputError("freq must be one of M, Q, Y")
    series = run.equity_series or {}
    dates = series.get("dates") or []
    curves = series.get("curves") or {}
    if not dates or not curves:
        raise StatsInputError(f"run {run.id} has no stored equity curve")
    index = pd.to_datetime([_day(d) for d in dates])
    stored_initial = (run.metrics or {}).get("Initial Capital")
    labels: list[str] | None = None
    out: dict[str, list[float | None]] = {}
    for name, values in curves.items():
        frame = pd.Series([float(v) if v is not None else float("nan") for v in values], index=index)
        last = frame.groupby(frame.index.to_period(freq)).last()
        is_primary = name == primary_curve_key(curves)
        if is_primary and stored_initial:
            opening = float(stored_initial)
        elif openings and name in openings:
            opening = float(openings[name])
        else:
            opening = float(frame.iloc[0])
        previous = last.shift(1)
        previous.iloc[0] = opening
        returns = (last / previous - 1.0) * 100.0
        if labels is None:
            labels = [_period_label(p, freq) for p in last.index]
        out[name] = [None if pd.isna(v) else round(float(v), 6) for v in returns.tolist()]
    return {"freq": freq, "periods": labels or [], "curves": out, "primary": primary_curve_key(curves)}


def _period_label(period: pd.Period, freq: str) -> str:
    if freq == "Y":
        return str(period.year)
    if freq == "Q":
        return f"{period.year}-Q{period.quarter}"
    return f"{period.year}-{period.month:02d}"
