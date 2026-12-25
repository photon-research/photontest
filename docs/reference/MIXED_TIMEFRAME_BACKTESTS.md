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

Example: a 4-hour strategy on hourly bars of US stocks. The day's second period, 13:30 to 16:00, is short but decides, because the
day holds its usual seven bars. On a half day the only period, 09:30 to 13:00, does not decide: at 13:00 nothing in the bars says
that the day is over. With `calendar: "NYSE"` and the timezone it decides there too.

The corresponding imported RealTest fields are `Settings: BarSize` and each
`Strategy: BarSize`. Python `bar_size` remains an alias; conflicting clock fields
are errors. Omitting both (`bar_size` not set, the default) runs the strategy on the
test clock, the data's timeframe. Since 2026-11-17 `bar_size: daily` is a Daily clock
(stored as `decision_timeframe: 1d`), also on intraday data; before, it was the default
and meant the data's timeframe.

Ordinary `C`, indicators and `[n]` offsets use the strategy clock. `BarsHeld` also
counts strategy bars: the bar the exit fills in less the bar the entry filled in, whatever
time of the bar either fills at. A Daily strategy that buys on Tuesday and sells with
`BarsHeld >= 1` sells on Wednesday, at the open or the close as `exit_time` says; a day
without a bar of the symbol does not count. Imported Data producers and `Extern` retain their own declared
clocks and completed-value availability. The pre-existing `Daily(...)` / `TF(...)`
expression wrappers remain a separate interface with their documented lag rules.

## Sessions and orders

Named sessions can contain split windows and symbol/list rules. A strategy selects
one with `session`; Data producers can select a session independently. Without a
calendar, a named-session Daily bar is built from the bars observed inside its
windows: a missing opening bar makes the next bar the open and
days without bars are skipped. Without a calendar and a session, hours in which no
earlier day had a bar (a lunch break) belong to no day; a bar missing where an earlier
day had one leaves that day without a decision, and so does any such hole in the first
day, which has no earlier day to tell a break by. A day decides at its last bar when that bar reaches
the session's declared end; a day missing its tail (or a session wider than the
data) is known complete only when the next session starts and decides on its first
bar (deciding at the last observed bar would be look-ahead). Session
forecasts (`BarsLeft`, `EndOfWeek`, ...) on that Daily clock need a calendar. Order
lifetimes and intraday bars still follow the declared session times. Naive
timestamps without a calendar or timezone are read as UTC wall clock. `DailySetup`
is an entry filter based on prior completed Daily information. It does not switch
off management of an existing position.

`NextOpen`, `ThisClose`, and `NextClose` bind to the owning strategy's boundaries.
NextClose sizes from its decision bar's close (account equity and cash),
while shared-capacity admission occurs at execution. It does not reserve a slot in advance.

`{TIF: Day}` keeps a working order through the final window of its logical session,
including a lunch break. Closed windows cannot fill it. (With bars in the break, such a book runs
on the Python engine.) Accepted orders retain their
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

Two rules preserve completed-value behavior: PhotonTest admits each symbol at its own
completed session boundary, and does not publish an unfinished supplied Daily candle.

Quarterly/yearly strategy clocks, nonzero scheduled
fill latency, vendor import services/RTD storage and live OrderClerk integration are
outside this backtest feature. Existing target-mode price-order and cross-symbol
`Extern` in `LimitExtra` restrictions also remain. Existing legacy support remains
unchanged. All-Python protocol runners
reject new mixed clocks, named-session/DailySetup behavior and Day order duration;
equivalent explicit clocks retain the existing single-clock path. Live and paper trading
(PhotonLive Pro) refuse, at activation and deploy, a strategy whose decision clock
(`decision_timeframe`) is an intraday clock coarser than the deployment's intraday bar clock,
for example `5m` over `1m` bars, for target and rule strategies alike: a live step that
catches up over a missed or late event would lose that period's decision. Run such a
strategy as its own deployment on its own bars (two deployments on the account). A Daily
clock over intraday bars and a Weekly or Monthly clock over daily bars stay allowed. Live
does not refuse a named session, `DailySetup` or Day order duration by name, but their live
behaviour is not yet proven: treat them as backtest features until the live reference says
otherwise. Nonempty Data
definitions are rejected at the live saved-portfolio loading boundary, and so are supplied
timeframe sources except one daily input read by `Daily()` (below). All-DSL protocol
wrappers delegate to V3 and can use its backtest support.

## A daily input beside minute bars

A minute book can read the official daily bars (auction opens and closes that minute bars
miss) through the same `tf_data: {"1d": ...}` input, on both cores and live:

- `Daily(x)` at lag 1 or more reads the supplied rows, with their own history before the first
  minute bar (a 100-day z-score is ready on the first minute session). `Daily(x, 0)`, the
  forming day, is still built from the minute bars; a column only the daily bars have is
  missing there (static metadata stays known).
- Extra columns of the daily frame are data columns of the daily evaluation:
  `Daily(AtrZ)` reads a precomputed column.
- The Rust core runs the plain form: one Daily frame holding exactly the run's symbols, no
  strategy clock, named Session or Data clock. Other supplied forms fall back to (or, with
  `rust_only`, are refused for) the Python engine.
- A session after the supplied source's last row reads missing values, so a stale source
  shows. Live, where the file ends yesterday, adds an empty row for every session of the
  minute bars the file has no row for: lag 1 then reads yesterday's row and `Daily(x, 0)` is
  built from the minutes, as in a backtest over the full file; a file two sessions late, or one
  missing yesterday inside it, reads missing, never an older day. A row dated on the session
  itself (a partial live row) is its own period, so lag 1 stays yesterday.
- Live: name the file in `portfolio_options.tf_data: {"1d": {"data_source":
  "/absolute/path/daily.parquet"}}`; each event reads it. A symbol without the previous
  session's row is reported `symbol_data_stale` and enters nothing from `Daily()`. Details:
  `docs/live/REFERENCE.md`, "Intraday equity books", "Daily inputs".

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
7. A minute book reading official daily bars beside its minutes (`daily_input.py`).

All are offline synthetic mechanics examples, not strategy profitability evidence.


### Tracker identity when saving

RTS `Tracker: Visible` or `Tracker: Hidden` retains the original strategy and adds
its tracker copy (`Name_track` or `_Name_track`). Python/config `is_tracker=True`
identifies an already-existing standalone tracker. PTS saves that identity as
`IsTracker: True`; loading it does not create another copy. `Tracker: True` in RTS
is retained as a PhotonTest extension with a warning.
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
