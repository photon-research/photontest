"""Daily mark-to-market aggregation for intraday backtest results.

Intraday equity curves have one value per bar. Risk metrics (Sharpe, Vol, MaxDD)
must be computed on daily returns to be meaningful and comparable across timeframes.
This module aggregates intraday results to daily by taking the LAST bar value per
**economic session** — preserving the end-of-session snapshot semantics used in daily
backtests.

Grouping is by ``session_labels``, not by calendar date. Calendar date is used only as
an explicit fallback when the result declares a ``calendar_day`` session policy; an
intraday result carrying neither ``session_labels`` nor that policy is rejected rather
than silently grouped by date, because an overnight session would otherwise be split
across two days.

Per-trade metrics (Expectancy, PctWins, ProfitFactor) remain per-trade since
intraday round-trips are distinct trades.
"""
from __future__ import annotations

import json
import operator
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


def _reporting_session_key(value: Any) -> str:
    """Normalize an economic-session label without changing its timezone semantics."""
    if isinstance(value, (int, np.integer)):
        text = str(int(value))
        if len(text) == 8 and text.isdigit():
            return pd.Timestamp(text).strftime("%Y-%m-%d")
    timestamp = pd.Timestamp(value)
    return timestamp.strftime("%Y-%m-%d")


def _engine_session_dates(labels: Sequence[Any]) -> pd.DatetimeIndex | None:
    # Engine session ids already have the YYYYMMDD spelling. Parse them in one
    # call, while retaining the scalar interpretation of legacy labels.
    values = np.asarray(labels, dtype=object)
    inferred = pd.api.types.infer_dtype(values, skipna=False)
    if (inferred == "integer" and values.ndim == 1 and len(values)
            and min(values) >= 10_000_000 and max(values) <= 99_999_999):
        try:
            return pd.DatetimeIndex(pd.to_datetime(values.astype(np.int64), format="%Y%m%d"))
        except (ValueError, OverflowError):
            pass  # Preserve the scalar error for malformed session labels.
    return None


def reporting_session_frame(
    results: Mapping[str, Any],
    *,
    values: Sequence[float] | np.ndarray | None = None,
) -> pd.DataFrame:
    """Return reporting-session observations on their actual keys.

    Intraday inputs use the final available bar of each economic session, including
    partial edge sessions, just like headline metrics. Date-only legacy inputs remain
    a valid Daily contract. Timestamped legacy inputs without intraday metadata
    are ambiguous and rejected.
    """
    raw_values = results.get("equity_curve") if values is None else values
    equity = np.asarray(raw_values if raw_values is not None else [], dtype=np.float64)
    raw_dates = results.get("bar_dates")
    if raw_dates is None:
        raw_dates = results.get("dates")
    if raw_dates is None:
        raise ValueError("reporting comparison requires actual bar_dates or Daily dates")
    dates = list(raw_dates)
    if equity.ndim != 1 or len(equity) != len(dates):
        raise ValueError("reporting values must align one-to-one with their timestamps")
    if len(equity) == 0 or not np.isfinite(equity).all():
        raise ValueError("reporting comparison requires finite observations")
    timestamps = pd.DatetimeIndex(pd.to_datetime(dates))
    if not timestamps.is_monotonic_increasing:
        raise ValueError("reporting timestamps must be monotonic")

    explicit_intraday = results.get("is_intraday")
    timeframe = str(results.get("timeframe") or "").strip().lower()
    if explicit_intraday is None:
        date_only = all(
            isinstance(value, str)
            and len(value.strip()) == 10
            and value.strip()[4:5] == "-"
            and value.strip()[7:8] == "-"
            for value in dates
        )
        if timeframe == "1d" or date_only:
            is_intraday = False
        else:
            raise ValueError(
                "timestamped legacy result is missing intraday reporting metadata"
            )
    else:
        is_intraday = bool(explicit_intraday)

    if not is_intraday:
        keys = [_reporting_session_key(value) for value in timestamps]
        if len(set(keys)) != len(keys):
            raise ValueError("Daily reporting dates must identify one observation per session")
        return pd.DataFrame(
            {
                "session_key": keys,
                "available_at": list(timestamps),
                "value": equity,
                "bar_index": np.arange(len(equity), dtype=int),
            }
        )

    aligned = _aligned_session_labels(dict(results), dates)
    rows: list[dict[str, Any]] = []
    start = 0
    while start < len(aligned):
        label = aligned[start]
        end = start + 1
        while end < len(aligned) and aligned[end] == label:
            end += 1
        last = end - 1
        rows.append(
            {
                "session_key": _reporting_session_key(label),
                "available_at": timestamps[last],
                "value": float(equity[last]),
                "bar_index": last,
            }
        )
        start = end
    return pd.DataFrame(
        rows,
        columns=["session_key", "available_at", "value", "bar_index"],
    )


def _validate_portfolio_session_policy(results: dict[str, Any]) -> None:
    symbol_policies = results.get("symbol_session_policies")
    if not isinstance(symbol_policies, dict) or len(symbol_policies) < 2:
        return
    distinct = {
        json.dumps(policy, sort_keys=True, default=str)
        for policy in symbol_policies.values()
    }
    if len(distinct) > 1 and not isinstance(
        results.get("portfolio_session_policy"), dict
    ):
        raise ValueError(
            "mixed symbol sessions require an explicit portfolio session policy"
        )


def _aligned_session_labels(
    results: dict[str, Any], aligned_dates: list[Any], timestamps: pd.DatetimeIndex | None = None,
) -> list[Any]:
    policy = results.get("session_policy")
    declared_timezone = (
        str(policy.get("timezone") or "").strip()
        if isinstance(policy, dict)
        else ""
    )
    if timestamps is None:
        timestamps = pd.DatetimeIndex(aligned_dates)
    actual_timezone = timestamps.tz
    if declared_timezone and declared_timezone != "naive" and actual_timezone is None:
        raise ValueError(
            "timezone-naive bar_dates cannot satisfy the declared session timezone"
        )
    if (
        declared_timezone
        and declared_timezone != "naive"
        and actual_timezone is not None
        and str(actual_timezone) != declared_timezone
    ):
        raise ValueError("bar_dates timezone does not match the session policy")
    labels = results.get("session_labels")
    if labels is None:
        if results.get("is_intraday"):
            policy_kind = (
                str(policy.get("kind") or "").strip()
                if isinstance(policy, dict)
                else ""
            )
            if policy_kind != "calendar_day":
                raise ValueError(
                    "intraday result is missing session_labels; regenerate the artifact "
                    "with session metadata or declare an explicit calendar_day policy"
                )
        return [pd.Timestamp(value).date() for value in aligned_dates]
    if not isinstance(labels, (list, tuple, np.ndarray, pd.Index)):
        raise ValueError("session_labels must be a bar-aligned sequence")
    bar_dates = results.get("bar_dates")
    if len(labels) != len(bar_dates):
        raise ValueError("session_labels must be aligned one-to-one with bar_dates")
    aligned = list(labels[-len(aligned_dates):])
    # Checks are vectorized: they run once per strategy on every bar of a run.
    label_array = pd.Series(aligned, dtype=object).to_numpy()
    if pd.isna(label_array).any():
        raise ValueError("session_labels cannot contain null values")
    if not timestamps.is_monotonic_increasing:
        raise ValueError("bar_dates must be monotonic for session aggregation")
    # Monotonic timestamps put duplicates next to each other.
    duplicate = timestamps[1:] == timestamps[:-1]
    if (duplicate & (label_array[1:] != label_array[:-1])).any():
        raise ValueError(
            "duplicate bar timestamps cannot have conflicting session labels"
        )
    try:
        set(aligned)
    except TypeError as exc:
        raise ValueError("session_labels must contain scalar hashable values") from exc
    if len(label_array):
        run_starts = label_array[
            np.r_[True, label_array[1:] != label_array[:-1]]
        ].tolist()
        if len(set(run_starts)) != len(run_starts):
            raise ValueError("session_labels must form contiguous sessions")
    return aligned


class _ReportSessionCache:
    """Share one alignment across rows of a report with the same engine calendar."""

    def __init__(self) -> None:
        self.last = None
        self.layout = None
        self.periods = None
        self.ppy = None

    def periods_per_year(self, bar_dates: Any, declared: int | None, session_labels: Any,
                         compute: Any) -> int:
        """Cache calendar_periods_per_year across rows sharing identical immutable date/session lists."""
        fallback = int(declared or 252)
        if fallback not in (252, 365) or bar_dates is None or len(bar_dates) == 0:
            return fallback
        if self.ppy is not None:
            old_dates, old_labels, old_decl, value = self.ppy
            if old_decl == fallback:
                if (session_labels is not None and old_labels is not None
                        and type(session_labels) is list and type(old_labels) is list
                        and len(session_labels) == len(old_labels)
                        and (session_labels is old_labels or all(map(operator.is_, session_labels, old_labels)))):
                    return value
                if (session_labels is None and old_labels is None
                        and type(bar_dates) is list and type(old_dates) is list
                        and len(bar_dates) == len(old_dates)
                        and (bar_dates is old_dates or all(map(operator.is_, bar_dates, old_dates)))):
                    return value
        value = compute(bar_dates, declared, session_labels)
        if (type(bar_dates) is list
                and (session_labels is None or type(session_labels) is list)):
            self.ppy = (bar_dates, session_labels, fallback, value)
        return value

    def align(self, results: dict[str, Any], dates: list[Any]) -> tuple[pd.DatetimeIndex, list[Any]]:
        labels = results.get("session_labels")
        policy = results.get("session_policy")
        timezone = str(policy.get("timezone") or "").strip() if isinstance(policy, dict) else ""
        # Engine rows have separate lists holding the same immutable date and label
        # objects. Identity also keeps equal instants in different zones separate.
        share = (type(dates) is list and type(labels) is list
                 and len(dates) == len(labels) == len(results["bar_dates"]))
        if share and self.last is not None:
            old_dates, old_labels, old_timezone, alignment = self.last
            if (timezone == old_timezone and len(dates) == len(old_dates)
                    and all(map(operator.is_, dates, old_dates))
                    and all(map(operator.is_, labels, old_labels))):
                return alignment
        timestamps = pd.DatetimeIndex(dates)
        alignment = timestamps, _aligned_session_labels(results, dates, timestamps)
        if (share and all(type(date) is pd.Timestamp for date in dates)
                and all(type(label) is int for label in labels)):
            self.last = dates, alignment[1], timezone, alignment
        return alignment

    def session_layout(self, aligned_labels: list[Any]) -> tuple[np.ndarray, np.ndarray, list[Any]]:
        """The label array, its session ends and the session list, once per shared alignment."""
        if self.layout is not None and self.layout[0] is aligned_labels:
            return self.layout[1]
        layout = _session_layout(aligned_labels)
        self.layout = aligned_labels, layout
        self.periods = None
        return layout

    def session_periods(self, label_values: np.ndarray, count: int) -> tuple[np.ndarray, list[Any]]:
        """``_session_periods`` of the last ``count`` labels, once per shared layout and count."""
        if self.periods is not None and self.periods[0] is label_values and self.periods[1] == count:
            return self.periods[2]
        periods = _session_periods(label_values[-count:])
        self.periods = label_values, count, periods
        return periods


def _session_periods(labels: np.ndarray) -> tuple[np.ndarray, list[Any]]:
    """The first bar of each session in ``labels`` and the session dates."""
    starts = np.flatnonzero(np.r_[True, labels[1:] != labels[:-1]])
    session_dates = _engine_session_dates(labels[starts])
    days = (session_dates.tolist() if session_dates is not None else
            [pd.Timestamp(_reporting_session_key(label)) for label in labels[starts]])
    return starts, days


def _session_layout(aligned_labels: list[Any]) -> tuple[np.ndarray, np.ndarray, list[Any]]:
    label_values = pd.Series(aligned_labels, dtype=object).to_numpy()
    changes = label_values[1:] != label_values[:-1]
    return label_values, np.r_[changes, True], list(dict.fromkeys(label_values[np.r_[True, changes]]))


def aggregate_results_to_daily(results: dict[str, Any], *,
                               _session_cache: _ReportSessionCache | None = None) -> dict[str, Any]:
    """Transform intraday results into daily-equivalent for risk metrics.

    Returns a NEW dict — never mutates the input.

    Transforms (last value per economic session; see the module docstring):
    - equity_curve and all equity_curve_* variants
    - portfolio_equity
    - position_history (end-of-day snapshot)
    - exposure series (gross/net/long/short) when present

    Preserves unchanged:
    - trades list (trade metrics use actual per-trade data)
    - initial_capital, final_equity (scalars)

    Adds:
    - equity_curve_bars: original bar-level equity curve
    - position_history_bars: original bar-level position history
    - daily_dates: list of datetime.date, one per daily aggregated bar
    - MaxDD_bars: bar-level max drawdown % (true worst-case intraday drawdown)
    """
    out = dict(results)  # shallow copy; we replace list/array values below
    _validate_portfolio_session_policy(results)
    # Idempotence guard: already-aggregated results should pass through unchanged.
    equity_curve = results.get("equity_curve")
    eq_now = np.asarray(equity_curve if equity_curve is not None else [], dtype=float)
    daily_now = results.get("daily_dates")
    if (
        isinstance(daily_now, (list, tuple, np.ndarray, pd.Index))
        and "equity_curve_bars" in results
        and len(daily_now) == len(eq_now)
    ):
        return out
    bar_dates = results.get("bar_dates")
    if bar_dates is None or len(bar_dates) < 2:
        return out
    eq_bars = eq_now
    n_aligned = min(len(eq_bars), len(bar_dates))
    if n_aligned < 2:
        return out
    aligned_dates = list(bar_dates[-n_aligned:])
    out["bar_dates"] = aligned_dates
    if _session_cache is None:
        timestamps = pd.DatetimeIndex(aligned_dates)
        aligned_labels = _aligned_session_labels(results, aligned_dates, timestamps)
    else:
        timestamps, aligned_labels = _session_cache.align(results, aligned_dates)
    # Compute MaxDD_bars BEFORE replacing equity_curve (use bar-level curve)
    eq_aligned = eq_bars[-n_aligned:]
    if len(eq_aligned) > 1:
        peak = np.maximum.accumulate(eq_aligned)
        with np.errstate(divide="ignore", invalid="ignore"):
            dd_pct = np.nan_to_num((eq_aligned - peak) / peak * 100.0)
        out["MaxDD_bars"] = float(-np.min(dd_pct))
        out["equity_curve_bars"] = eq_aligned.tolist()

    pos_hist = results.get("position_history")
    if pos_hist is not None:
        out["position_history_bars"] = list(pos_hist)

    label_values, session_ends, daily_dates = (_session_layout(aligned_labels) if _session_cache is None
                                                  else _session_cache.session_layout(aligned_labels))
    out["daily_dates"] = list(daily_dates)

    def _aggregate_curve(curve: list | np.ndarray) -> list:
        """Slice to align with bar_dates, then take the last value per session label."""
        arr = np.asarray(curve, dtype=float)
        if len(arr) == 0:
            return []
        n = min(len(arr), len(aligned_dates))
        # Sessions are contiguous (validated), so each session's final bar is
        # the last bar of its run.
        return arr[-n:][session_ends[-n:]].tolist()

    # Aggregate all equity-curve variants
    for key in list(out.keys()):
        if key.startswith("equity_curve") and key != "equity_curve_bars":
            val = out[key]
            if isinstance(val, (list, np.ndarray)) and len(val) > 0:
                out[key] = _aggregate_curve(val)

    # Aggregate exposure series (fractions) if present. Keep bar-level copies too.
    for key in ("gross_exposure_frac", "net_exposure_frac", "long_exposure_frac", "short_exposure_frac"):
        val = out.get(key)
        if isinstance(val, (list, np.ndarray)) and len(val) > 0:
            n = min(len(val), len(aligned_dates))
            arr = np.asarray(val, dtype=float)[-n:]
            out[f"{key}_bars"] = arr.tolist()
            out[key] = arr[session_ends[-n:]].tolist()

    if "portfolio_equity" in out and isinstance(out["portfolio_equity"], (list, np.ndarray)):
        if len(out["portfolio_equity"]) > 0:
            out["portfolio_equity"] = _aggregate_curve(out["portfolio_equity"])

    if pos_hist is not None and isinstance(pos_hist, (list, np.ndarray)):
        out["position_history"] = _aggregate_curve(pos_hist)

    profit = results.get("realtest_period_profit")
    if results.get("realtest_compounded") is not None and profit is not None and len(profit):
        # RealTest accounting reports per session (RTS reports, realtest_execution._rts_session_days):
        # a session's profit is its bars' sum, its allocation the one its first bar used, and its
        # highest within-session profit raises the drawdown peak. Dates are the session dates.
        profit = np.asarray(profit, dtype=float)
        count = len(profit)
        labels = label_values[-count:]
        if len(labels) != count:
            raise ValueError("RealTest period accounting must align with the session labels")
        starts, days = (_session_periods(labels) if _session_cache is None
                        else _session_cache.session_periods(label_values, count))
        cumulative = np.cumsum(profit)
        within = cumulative - np.repeat(np.r_[0.0, cumulative[starts[1:] - 1]], np.diff(np.r_[starts, count]))
        out["realtest_period_profit"] = np.add.reduceat(profit, starts).tolist()
        out["realtest_period_allocation"] = np.asarray(
            results["realtest_period_allocation"], dtype=float)[-count:][starts].tolist()
        out["realtest_session_high"] = np.maximum.reduceat(within, starts).tolist()
        days = list(days)
        out["realtest_period_dates"] = days
        first = results.get("realtest_first_entry_date")
        if first is not None:
            bars = timestamps[-count:]
            stamp = pd.Timestamp(first)
            if bars.tz is not None and stamp.tzinfo is None:
                stamp = stamp.tz_localize(bars.tz)
            elif bars.tz is None and stamp.tzinfo is not None:
                stamp = stamp.tz_localize(None)
            index = int(bars.searchsorted(stamp))
            # A first entry before these bars (a window opening on a held position) stays before them.
            out["realtest_first_entry_date"] = (
                days[int(np.searchsorted(starts, index, side="right")) - 1] if index < count and stamp >= bars[0]
                else min(stamp.tz_localize(None).normalize() if stamp.tzinfo is not None else stamp.normalize(),
                         days[0] - pd.Timedelta(days=1)))

    # After aggregation, metrics should annualize using trading_days_per_year
    # (not periods_per_year = days × bars_per_session)
    out["trading_days_per_year"] = results.get("trading_days_per_year", 252)

    return out
