# Mixed-timeframe backtests

This guide describes the implemented and tested V3 mixed-clock backtest workflow.
See the progress record for final
verification and the specification
for the behavior contract. Compatibility limits are stated below.

Tracker and benchmark follow-up is implemented and verified. The limitations below describe current runtime support.

## Three clocks, one account

- **Source clock:** the actual bars supplied, for example five-minute OHLCV.
- **Test clock:** `options['timeframe']`, for example Hourly.
- **Strategy clock:** `decision_timeframe`, for example Daily or Hourly.

Source bars determine observable execution prices. Test and strategy clocks determine
when decisions occur. All strategies share the existing chronological account, caps,
fees and corporate-action processing. Supplying minute bars does not turn a Daily
strategy into a strategy that decides every minute.

```python
from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest

strategies = [
    AdvancedStrategy(name='Daily', side='long', decision_timeframe='1d',
        entry_setup='C > MA(C, 20)', entry_time='next_open',
        exit_rule='BarsHeld >= 3', qty_type='percent', quantity=0.10),
    AdvancedStrategy(name='Hourly', side='long', decision_timeframe='1h',
        entry_setup='C > C[1]', entry_time='next_open',
        exit_rule='BarsHeld >= 2', qty_type='percent', quantity=0.05),
]
# data: (date, symbol) MultiIndex with O/H/L/C/V columns.
data.attrs.update(timeframe='5m', bar_label='end')
results = run_backtest(strategies, data, options={'timeframe': '1h'})
```

Python percent quantities are fractions (`0.10` means 10%). Imported RealTest
`QtyType: Percent` / `Quantity: 10` is converted to that fraction.

Declare the actual source label convention (`start` or `end`), timezone and calendar
when known. A declared calendar preserves missing bars and short sessions. Without
one, the engine uses its documented observed-session convention; it cannot infer
that an arbitrary final partial period is complete. It rejects boundaries that
would require splitting an observed candle. Supply finer source data instead.

The corresponding imported RealTest fields are `Settings: BarSize` and each
`Strategy: BarSize`. Python `bar_size` remains an alias; conflicting clock fields
are errors. Omitting both (`bar_size` not set, the default) runs the strategy on the
test clock, the data's timeframe. Since 2026-11-17 `bar_size: daily` is a Daily clock
(stored as `decision_timeframe: 1d`), also on intraday data; before, it was the default
and meant the data's timeframe.

Ordinary `C`, indicators and `[n]` offsets use the strategy clock. `BarsHeld` also
counts strategy bars. Imported Data producers and `Extern` retain their own declared
clocks and completed-value availability. The pre-existing `Daily(...)` / `TF(...)`
expression wrappers remain a separate interface with their documented lag rules.

## Sessions and orders

Named sessions can contain split windows and symbol/list rules. A strategy selects
one with `session`; Data producers can select a session independently. Without a
calendar, a named-session Daily bar is built from the bars observed inside its
windows, as in RealTest: a missing opening bar makes the next bar the open and
days without bars are skipped. A day decides at its last bar when that bar reaches
the session's declared end; a day missing its tail (or a session wider than the
data) is known complete only when the next session starts and decides on its first
bar (RealTest decides at the last observed bar, a look-ahead). Session
forecasts (`BarsLeft`, `EndOfWeek`, ...) on that Daily clock need a calendar. Order
lifetimes and intraday bars still follow the declared session times. Naive
timestamps without a calendar or timezone are read as UTC wall clock. `DailySetup`
is an entry filter based on prior completed Daily information. It does not switch
off management of an existing position.

`NextOpen`, `ThisClose`, and `NextClose` bind to the owning strategy's boundaries.
NextClose sizes from its decision bar's close (account equity and cash, as RealTest),
while shared-capacity admission occurs at execution. It does not reserve a slot in advance.

`{TIF: Day}` keeps a working order through the final window of its logical session,
including a lunch break. Closed windows cannot fill it. Accepted orders retain their
frozen values; a later false setup does not create a replacement or cancel one.

## Independent Daily history and Daily-only instruments

Direct Python accepts an actual Daily frame through `options['tf_data']['1d']`.
Managed runs use a JSON-safe descriptor and resolve it through the same data loader:

```json
{
  "tf_data": {
    "1d": {
      "data_source": "/absolute/path/daily.csv",
      "start_date": "2024-01-01",
      "end_date": "2025-01-31",
      "options": {"bar_label": "end"}
    }
  }
}
```

Daily history has its own dates, so it can warm indicators before fine execution
history starts. Saved configuration keeps the descriptor; runtime uses resolved
frames and records their content identity. PTS stores the same object as `TfData: { ... }` on one line under its
`Settings:` section.

Extra Daily symbols do not automatically enlarge a Python trading universe. Scope
them explicitly with strategy `symbols` or the existing global `symbols_include`.
A supported imported CSV Daily-parent/fine-child recipe declares its parent universe.
A symbol known to the fine source remains fine even if its analysis window has no
bars; it is never silently replaced by Daily data.

For a Daily-only instrument, known session open/close prices execute at those
boundaries. A Daily range can support a **modeled** intraday fill at the N5-defined
fine event. Its reported timing basis distinguishes this assumption from an observed
fine quote. No range is invented when there is no eligible fine event. Daily market
formulas still cannot see the full candle before completion. Marks carry causally
between published prices; a carried mark is not an executable quote.

## Compatibility and results

Native comparisons use pinned RealTest 2.0.99.22 receipts. Two intentional differences
preserve completed-value behavior: Photon admits each symbol at its own completed
session boundary, and does not publish an unfinished supplied Daily candle. Native
may delay heterogeneous admission or expose Daily information earlier.

The native held-coarse marking control crashes in .22; its parity is unverified.
Local marking and accounting tests do not substitute for that native evidence.
Quarterly/yearly strategy clocks, nonzero scheduled
fill latency, vendor import services/RTD storage and live OrderClerk integration are
outside this backtest feature. Existing target-mode price-order and cross-symbol
`Extern` in `LimitExtra` restrictions also remain. Existing legacy support remains
unchanged. Live and all-Python protocol runners
reject new mixed clocks, named-session/DailySetup behavior and Day order duration;
equivalent explicit clocks retain the existing single-clock path. Nonempty Data
definitions and supplied timeframe sources are rejected as backtest-source requests,
including at the live saved-portfolio loading boundary. All-DSL protocol
wrappers delegate to V3 and can use its backtest support.

Trade timestamps describe the execution model's resolution. Portfolio session returns
use a common reporting boundary and annual session count; bar-level equity remains
available separately. Coarse input cannot establish tick-accurate intraday drawdown.

## Runnable examples

See [examples/intraday_mtf](../../examples/intraday_mtf/README.md):

1. Two Daily strategies and one Hourly strategy, Python and imported RTS.
2. Minute source with Hourly test decisions.
3. Named split session with Bar versus Day order duration.
4. Managed CSV Daily warmup through the canonical adapter.
5. Mixed fine/Daily-only symbols with known-open and modeled-range execution labels.
6. Session-specific Data with RelVol and SameBar history.

All are offline synthetic mechanics examples, not strategy profitability evidence.


### Tracker identity when saving

RTS `Tracker: Visible` or `Tracker: Hidden` retains the original strategy and adds
its tracker copy (`Name_track` or `_Name_track`). Python/config `is_tracker=True`
identifies an already-existing standalone tracker. PTS saves that identity as
`IsTracker: True`; loading it does not create another copy. `Tracker: True` in RTS
is retained as a Photon extension with a warning, not native RealTest syntax.
Mixed-clock trackers use the same V3 clock and order lifecycle. Their trades and
net performance remain visible, while real-account cash, exposure and portfolio
trade statistics exclude them. Strategy-local limits still apply. Percent sizing
uses tracker-own equity; a tracker is not an additional funded portfolio account.
A tracker trading a Daily-only symbol can add session-boundary event rows after the
last fine bar; real strategies' `liquidate_on_end` and `liquidate_on_symbol_end`
effects still run on the last row with real prices, so only grid row indices differ
from the run without the tracker. Orders mode is unaffected.
The standalone [mixed tracker example](../../examples/intraday_mtf/mixed_trackers.py)
checks that adding a Daily tracker leaves the Daily/Hourly real account unchanged.
Verification results and documented compatibility exceptions are recorded in the progress record linked above.
