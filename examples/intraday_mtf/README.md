# Daily, daily, and hourly clocks

The examples in this folder generate their own inputs, including the two CSV
files used in the managed daily history example. Use the environment from the
[source install](../../README.md#quick-start).

This example uses one nine-row, end-labelled hourly source for three strategies in
one shared account:

- `DailyLimit` evaluates once per day and leaves a fixed-share `C - 5` limit
  working through the next session. The 2025-01-07 10:00 bar touches 98,
  after the first source bar of that session.
- `DailyNextOpen` evaluates at the 2025-01-07 daily close and enters at the
  next session open, 106 on 2025-01-08.
- `Hourly` enters and exits on the first session's 09:00/10:00 hourly bars.

The two daily strategies use the same `DailySetup: V > 0` filter. Every strategy
uses one fixed share, a 0.50 commission per side, zero slippage, and a
`Combined` `MaxSameSym: 2` cap. The synthetic session convention is three
end-labelled UTC-naive hourly rows per date; `bars_per_session: 3` is passed
explicitly to the Photon run. No provider, broker, native executable, or
credentials are needed.

## Run

From the PhotonTest checkout with your virtual environment active:

```bash
python -m examples.intraday_mtf.daily_daily_hourly
```

The Python and imported RTS forms should produce the same three strategy trades:

| strategy | entry | entry price | exit | exit price | kind | net PnL |
| --- | --- | ---: | --- | ---: | --- | ---: |
| Hourly | 2025-01-06 09:00 | 100 | 2025-01-06 10:00 | 101 | market | 0 |
| DailyLimit | 2025-01-07 09:00 | 98 | 2025-01-07 11:00 | 106 | limit | 7 |
| DailyNextOpen | 2025-01-08 08:00 | 106 | 2025-01-08 11:00 | 109 | market | 2 |

The shared portfolio closes at 100,009.00 after three round trips and six
0.50 commissions. This is an execution and clock example, not a profitability
claim. The `.rts` file expresses the same strategy fields and cap; the test
imports it, adapts it through `PortfolioConfig`, and runs it against the exact
same synthetic source.

## Minute source, hourly test

[`minute_source_hourly.py`](minute_source_hourly.py) keeps the same three
strategy intents and hourly test clock, but supplies 540 one-minute source bars.
The source contains three synthetic 60-minute periods per date, uses naive
timestamps, and declares `bars_per_session: 3`; it intentionally has no
provider, calendar, or timezone dependency.

```bash
.venv/bin/python examples/intraday_mtf/minute_source_hourly.py
```

The finer source changes the observable fill timestamps while preserving the
hourly decision boundaries, prices, and net PnL: `DailyLimit` fills at
2025-01-07 10:30 for 98 and exits at 106 for 7, `DailyNextOpen` enters at
2025-01-08 09:00 at 106 and exits at 109 for 2, and `Hourly` trades 100 to 101
for 0. The portfolio remains 100,009.00 after the same 0.50-per-side costs.
The source recipe is a timing demonstration, not a provider or performance
claim.

## Named session: Bar versus Day

Run `.venv/bin/python examples/intraday_mtf/named_session_day.py`.
The corresponding strategy syntax is in `named_session_day.rts`.

The hourly strategy uses a split session, 08:00–10:00 and 12:00–14:00,
on 30-minute source bars. Its 09:00 signal creates a limit at 90.
With Bar lifetime it expires without a fill. With `{TIF: Day}` it survives
the lunch break and fills in the 13:30–14:00 source bar at 90.
A price touch during the lunch break cannot fill either order.

The reported 13:30 entry is the source interval start used for the modeled
range fill; it does not claim an observed tick at that instant. Day expires
at the final window of the logical session, rather than the lunch boundary.

## Managed daily history from CSV

[`managed_daily_history.py`](managed_daily_history.py) is an offline managed
run using the canonical `run_full_backtest` adapter. It writes a short hourly
CSV and a separate daily CSV in a temporary directory. The Daily strategy's
`C[1] > 500` condition reads the Jan 3 daily warmup row and enters one share at
the Jan 7 first hourly next open, 102. The descriptor keeps the daily source's
Jan 3–7 dates independent from the fine Jan 6–7 execution window.

```bash
.venv/bin/python examples/intraday_mtf/managed_daily_history.py
.venv/bin/pytest -q tests/test_managed_daily_history_example.py
```

The example binds explicit USD point-value-one economics and two naive,
end-labelled hourly bars per session. Its result manifest records the daily
source coverage and content identity. This demonstrates authoring, source
transport, and warmup behavior; it is not performance evidence.

## Mixed fine and Daily-only sources

[`mixed_source.py`](mixed_source.py) runs a fine `FINE` symbol and a
Daily-only `COARSE` symbol through one shared ledger. The known-open control
enters and exits `COARSE` at its known Daily session boundaries, then admits
the fine candidate. The second run gives `COARSE` a Daily high crossing an
exit limit. Daily OHLC does not identify the intraday touch, so the result
labels the first eligible fine event as
`modeled_daily_range_first_fine_event`. That timestamp is a modeled ordering
point, not an observed quote or a native chronology claim.

```bash
.venv/bin/python examples/intraday_mtf/mixed_source.py
```

The known-open control reports `COARSE` at 101 to 103 for 100 shares and a
fine entry at 2025-01-08 08:30 UTC. The modeled-range run reports the coarse
105 limit at 2025-01-08 08:30 UTC and a final account equity of 100,400.00.
These are deterministic mechanics checks over in-memory synthetic data.

## Session Data, RelVol and SameBar

[`session_data.py`](session_data.py) supplies four complete three-bar
sessions. `SessionClose` is a named Data item scoped to `rth`; the strategy
combines `RelVol(2)` with `SameBarAvg(SessionClose, 2)`. The first two sessions
are history, so the first eligible trade is on 2025-01-08 09:00 UTC at 301,
and the run exits at the final 2025-01-09 11:00 UTC bar at 403. The final
account equity is 100,102.00. This demonstrates adequate history and
elapsed-session sampling; it is not performance evidence.

```bash
.venv/bin/python examples/intraday_mtf/session_data.py
.venv/bin/pytest -q tests/test_mtf_completion_examples.py
```

## Mixed-clock tracker and account isolation

[`mixed_trackers.py`](mixed_trackers.py) runs two real strategies, one Daily and
one Hourly, together with a Daily buy-and-hold strategy marked
`is_tracker=True`. All three use the same synthetic hourly source and V3
lifecycle. The tracker keeps its position, costs, trade record, and analytic
net performance, while the real account excludes it from cash, constraints,
equity, and portfolio trades.

```bash
.venv/bin/python examples/intraday_mtf/mixed_trackers.py
```

The script runs a real-only baseline and asserts exact equality of the real
portfolio equity curve and portfolio trade records after adding the tracker.
It prints the two distinct measures as `realaccount netperformance` and
`analytictracker netperformance`. They use each result's declared capital basis;
the tracker is an analytic comparison series, not an independently compounded
broker account.

This is a bounded synthetic mechanics example, not a profitability claim. In
native RealTest authoring, `Tracker: Visible` is a convenience that retains the
original strategy and creates one visible tracker clone named `Name_track`.
`Tracker: Hidden` uses `_Name_track`; Python/config `is_tracker=True` describes
an already-existing standalone tracker and does not create another clone.
