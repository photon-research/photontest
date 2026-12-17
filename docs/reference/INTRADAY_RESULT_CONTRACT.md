# Intraday Result Contract (Photon + legacy V1 + metrics)

This document defines the expected result-schema guarantees for intraday-capable runs and metric aggregation behavior.

The canonical persisted/account and phase-semantics authority is
`CANONICAL_RESULT_AND_ACCOUNT_CONTRACT.md`. Current Photon and protocol results retain
full ISO timestamps plus explicit session labels/policy through engine, adapter, GUI,
worker, and persisted-result boundaries. Legacy V1 fields remain bounded by the
legacy sections below and must not be promoted to current v2 evidence when absent.

## Aggregation and annualization boundary

Verified 2026-07-26 against `photontest/metrics/intraday_aggregation.py` and
`photontest/metrics/calculator.py`. Stated here because docstrings previously described
calendar-date grouping, which is not what the code does.

| Behaviour | Guarantee |
|---|---|
| Daily aggregation grouping | By **economic session** via `session_labels`, taking the last bar value per session — not by calendar date |
| Calendar-date grouping | Used **only** when the result declares an explicit `calendar_day` session policy |
| Missing `session_labels` on an intraday result | **Rejected** with a migration diagnostic, never silently grouped by date, because an overnight session would otherwise split across two days |
| `session_labels` validation | Must be bar-aligned one-to-one, non-null, scalar hashable, and form contiguous sessions |
| Risk-metric annualization | Intraday results aggregate to session-daily returns **first**, then annualize by trading days per year — not by a bar count |
| `metrics/exposure.py: aggregate_exposure_to_daily` | Unused, **not** session-aware, groups by calendar date. Do not build on it; use the canonical path |

Not stated here, and therefore not claimed: a comprehensive account of which
portfolio-wide intraday behaviours are supported. That needs a code survey rather than a
documentation pass, and remains open work.

## Scope

- Canonical Photon output from `photontest.engine.run.run_backtest(...)`
- Legacy V1 output from explicitly selected `run_backtest_advanced_fast(...)`
- Metric preprocessing in `MetricsCalculator` for intraday runs

## Engine result metadata guarantees

For each normal, sparse-selector, strategy, and portfolio result dict, the
canonical Photon engine guarantees:

- `timeframe`: normalized timeframe string used by the engine (for example, `"1d"`, `"1h"`, `"15m"`).
- `is_intraday`: `True` when the effective timeframe has `bars_per_session > 1`, else `False`.
- `trading_days_per_year`: annualization basis for daily metrics (for example, `252` equities, `365` crypto).
- `bars_per_session`: expected bars per session from timeframe config (or explicit override).
- `bar_dates`: 1D array-like timeline aligned to the bar-level equity curve used by the engine output.

Options resolve in this order: explicit engine option, input data/cache
attribute, then the documented defaults (`1d`, `equity`, 252 sessions/year and
the corresponding expected bars/session). Unknown timeframe/market pairs warn
and fall back only in permissive mode. Strict mode requires a supported pair or
an explicit positive `bars_per_session`.

### Alignment expectation

- `bar_dates` is aligned to bar-level engine outputs for the same result dict.
- When `analysis_start` is used, `bar_dates` begins at the first bar on/after that timestamp.
  A date without a time zone means that date in the bars' own time zone.
- Every bar-aligned curve is sliced at the same point. Integer trade bar fields
  are rebased to the returned timeline, and `source_bar_offset` records the
  offset into the original input. Only trades are rebased: target fills,
  target decisions and other records keep bar indices into the original input,
  so subtract `source_bar_offset` before joining them to `bar_dates`.
- Session-aware variables (`EndOfDay`, `SessionOpen`, `SessionHigh`, `SessionLow`, `BarTime`, `SessionBarNum`) are evaluated from the same bar timeline and are available in arrays expression contexts (entry/exit/setup/order formulas).

## Intraday metric aggregation contract

When all of the following are true:

- `results["is_intraday"] is True`
- `results` contains `bar_dates`

`MetricsCalculator` applies intraday-to-daily preprocessing before risk metrics:

- Aggregate equity-like bar curves to one end-of-session snapshot per economic `session_label`; overnight sessions are not split at calendar midnight.
- Compute risk metrics (for example, Sharpe/Vol/MaxDD) on the daily aggregated curve.
- Preserve per-trade metrics from the original `trades` list.

### Added/derived fields during aggregation

The aggregation step may add:

- `daily_dates`: one date per aggregated daily point
- `equity_curve_bars`: original bar-level equity curve
- `position_history_bars`: original bar-level position history (if present)
- `MaxDD_bars`: bar-level max drawdown (worst-case intraday drawdown)

### Preserved fields

- `trades` remains unchanged
- Scalar fields such as `initial_capital` / `final_equity` are preserved

### Mutation rule

- Aggregation is non-mutating: it returns a new dict and does not modify the input object.

## Input-shape assumptions and guards

Backtest alignment assumes:

- Chronologically sorted timestamps
- No duplicate timestamp/symbol index rows
- Intraday session bar counts roughly consistent with expected `bars_per_session`

Use `engine_options["time_index_guard"]` to control behavior:

- `"warn"`: warn and continue
- `"strict"`: raise `ValueError`
- `"off"`: disable guard checks

### Notes on irregular sessions

- The default intraday check compares observed bars/session against expected `bars_per_session`.
- Expected values come from timeframe defaults (or explicit `bars_per_session` override).
- If you intentionally run custom sessions (for example half-days, custom exchange calendars),
  set `bars_per_session` accordingly and choose the appropriate `time_index_guard` mode.
- `bars_per_session` is the expected normal-session size. It is not rewritten
  from an observed early close or truncated final input session.
- `session_boundary_time="HH:MM"` changes session rollover for both:
  - `EndOfDay`/session-aware expression variables
  - irregular-session guard counting (`time_index_guard`)
