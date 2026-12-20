# PhotonTest limitations

PhotonTest is a reproducible multi-strategy research engine with bounded
RealTest migration support. It is not a drop-in RealTest replacement and is not
a generally certified live-trading product.

**Backtest beta (2026-11).** The beta covers backtesting only. Live and paper trading are not part
of it. The supported installs are Windows 10/11 (x64), macOS (Apple Silicon and Intel) and Linux x86-64,
with Python 3.12 and the prebuilt Rust core. Each is checked on real machines in CI through its one-line
installer (doctor, the sample book, a PhotonDesk run, the MCP server). Live trading stays on Linux servers.
Backtests run on the Rust core by default
and fall back to the Python engine, with a `CoreFallbackWarning`, when the Rust core cannot run them.
Python-engine runs compile on first use (several minutes, more than 6 GB in our check).

The bundled demo is deterministic synthetic data. It is redistributable and
works offline, but it is not market history, point-in-time evidence, a current
quote, or evidence of strategy performance. User-supplied market data must carry
its own adjustment, membership, session, currency, and instrument metadata.

RealTest imports retain unsupported constructs in diagnostics. Saved Windows-native
RealTest 2.0.99.22 settlements support the named language, data, account and
execution cases in the compatibility reference; local tests exercise their bounded
Photon mappings. Neither the settlements nor the generated ledger establish
whole-script source or numerical parity. The [compatibility guide](reference/REALTEST_COMPATIBILITY.md)
describes the remaining numerical, timing and data-admission differences.

Research results do not authorize broker submission. Live execution uses the
scheduled-batch contract with either a dedicated broker account per deployment or
one named PhotonOMS book per deployment; several books can share one broker account
through PhotonOMS, which owns the cross-book coordination. Local
adapter coverage does not activate a deployment: each one starts on paper or
demo, and real money is the operator's own decision, with a commercial license
and the live terms accepted.

The live engine path steps completed bars and sends NextOpen market orders and
Intraday stop/limit orders. Equity entries use DAY time in force. On auction-capable
PhotonOMS equities books, pre-open reductions use MOO until open minus 3:30
(09:26:30 New York); pre-close reductions use MOC until close minus 11:30 (15:48:30,
half days from their real close). Later reductions use ordinary market orders.
PhotonOMS equity targets and stops use book reduce-only protection, including
fill-time targets and daily re-pricing.

US-equity books on 1 to 30-minute bars run live on Alpaca (direct or a PhotonOMS book): one event per completed bar,
Alpaca bars, resting entries kept working at the broker across events, and `session_close` exits as MOC orders on
PhotonOMS books only (live README, "Intraday equity books"). Broker stops and targets (`exit_stop`, `exit_limit`)
also need a PhotonOMS book: the direct Alpaca adapter has no protective order capability, so such a deployment is
disabled at load. Not live yet: 20-minute and hourly equity bars,
extended-hours bars, events triggered by a fill, MOC or OPG orders on the direct Alpaca adapter, close entries
on intraday books, scale-out targets and partial stops (an intraday `exit_stop` or `exit_limit` sized by `exit_stop_qty`,
`exit_limit_qty` or `exit_qty`: activation refuses it on every live book, daily ones too; use a rule exit with
`exit_qty`), and stop-limit entries (entry stop with entry limit: activation refuses two literal prices; a
bar whose formulas price both drops that entry by name, `stop_limit_entry_unsupported`).
A one-bar order re-issued every bar is cancelled and sent again at each event.

Each live step runs on the Python engine by default. `portfolio_options.core: rust`
makes a deployment step on the Rust core instead (not pinned). A Rust book never reruns
an event on Python (DECISIONS 576): enable and deploy refuse a book the Rust core cannot
run (a book that enters at the close is tried in its close-event shape too), and an
event the Rust core still refuses or fails on fails its step (`engine_cycle_failed`,
reduce-only, nothing sent), except two missed-open refusals (an exit fill beyond
the model, or an addition, while an exit waits): those halt the book as
`engine_core_ambiguous_fill` (H-68 ruling (c)). Its opening (warm-up, seed) runs on
Rust too. Target-mode owners step on Rust as on Python (FIFO legs, lots and planner maps in the
seed, live fill feedback). A book that enters at the close steps on Rust too: its close decision
step, close settlements and deferred exit fills run there as on Python. Previews stay on Python. Script memory is not
usable live yet: `AtEntry`, `BarsSinceEntry` and `BarsSinceExit` are refused in Orders
mode, and `ValueWhen`, `HighestSince`, `LowestSince` and `BarsSince(cond)` need the Rust
core, while previews and fallback events run on Python.

A split PhotonOMS books on a held equities symbol holds that symbol (`split_pending`,
Degraded, paged once per hold): PhotonTest sends and cancels nothing on it, so the
position has no protective order and no model exit until the operator flattens the
deployment or re-warms it once it holds none of the symbol. No stop is rescaled to
post-split units yet. The rest of the book trades.

Known live sizing difference: a NextOpen entry sized from `OwnEquity` or RTDD can get a different
share count in live than in the backtest. An extra filled share stays at the
broker, outside the model, until the exit.

ThisClose and NextClose market exits require an auction-capable adapter and a
pre-close schedule trigger. That close event applies actual fills to a provisional
step over today's forming bar and discards the step without committing the session
or its fill feedback. It retains today's resting exit prices. A book whose strategies
enter ThisClose with a market order also decides its entries on the forming row and
sends one net MOC per symbol (it needs the forming-data contract; see the live
README). Still refused at activation: limit-on-close entries, NextClose entries,
and close-timed stop/limit exits. A resting limit or stop entry keeps working through the
pre-close event until the close; other ordinary orders are canceled there. In a book that
also enters at the close, the close event cancels its resting entries first (they work from
the open to about 15:47; a level touched only after that is a backtest fill and a live miss). A
provisional close that differs from the final close can leave model/broker drift:
it is reported and never bought back. Fills after the MOC cutoff are exited at the
next open.

Short sleeves run the same way: a DAY sell-limit entry and, for a same-day exit, a
MOC buy-to-cover from the close event. Easy-to-borrow and venue short-sale rules are
the broker's (PhotonOMS refuses new shorts in names Alpaca can't borrow easily; the
batch skips that entry and continues). PhotonTest itself checks neither shortability
nor the short-sale restriction (Rule 201).

A dynamic complete-panel strategy (for example one selecting the daily top 30 by
25-day traded notional) resolves its event-local Binance universe on the scheduled
path; a simultaneous static symbol list for it is rejected. Missing or stale
optional point-in-time market-cap enrichment narrows affected entry eligibility
but must not block reductions or protection. Installed-host and ordinary-run
evidence is operational state, not a code claim.

See the [beta install guide](guides/BETA_INSTALL.md) for supported platforms.
For diagnostics, run `photontest support support.zip` or use **Settings → Support**
in PhotonDesk. It creates a bounded, redacted local archive and never uploads it
automatically. `photontest-support` remains an equivalent direct entry point.

PhotonDesk runs user-submitted backtests in isolated local worker processes, so
cancel and timeout stop the owned process tree. It retains the newest 1,000
disposable terminal runs by default (`PHOTONDESK_MAX_RETAINED_RUNS` changes the
limit). Active, favorited, journaled, annotated, analyzed, sweep, and optimization
runs are protected. Operators can preview or perform conservative cleanup with
`POST /api/runs/reclaim?keep_latest=N&dry_run=true|false`.
## Backtest beta known limits

**Known differences from RealTest:**

- Funding: RealTest reads the Daily rate with a lag of days on these hourly formulas.
  PhotonTest reads it hour by hour.
- Hedge sizes from the whole portfolio, so small differences earlier in the run can move later hedge trades.
- An ExitRule reading portfolio state across a symbol gap uses the symbol's last close.
- Stored ATR warm-up starts one bar later than a native literal count.
- An hourly order at a symbol's last bar before a gap: RealTest fills it at the first bar back.
  PhotonTest drops it.
- If the whole data grid lacks a day's last hour, a Daily strategy's limit or stop exit Commission reads
  the previous day's value for that fill.

**Known issues**

- A `FillPrice` commission on an entry that fills on a split bar differs between the two Python cores
  (driver and Numba).
- A missing supplied Daily bar runs on the Rust core but stops with an error on the Python cores.
- After a static same-close exit, the slot is freed but the exit cash is not spendable at that close. On a
  Margin account with a cash floor such as `MinFreeCash`, a same-close re-entry can be skipped where
  RealTest takes it. After a position-dependent ExitRule such as `BarsHeld >= 2`, the re-entry waits one
  bar.
- Target (DynamicSizing) books with a group net band (MinNetExp with MaxNetExp) and lot rounding can trade
  less than the band allows, on both cores. The cash-factor search can miss a factor that fits.
  It never breaches a cap.
- In target books on the Python engine, a working remainder may fail to hold its StatsGroup slot.
- Event-timed targets (`target_events`, one target owner trading at the open and at the close) run on the
  Rust core only: the Python engine and previews refuse them by name, and a run the Rust core cannot take stops
  instead of falling back. Orders runs take them on Rust; live and paper trading take them through the close route
  with `portfolio_options.core: rust` (the close decided on the forming bar, one MOC per symbol); open flips of
  target owners (the new side at the open) are not supported live yet. No StatsGroup `MaxNewPositions` over such an
  owner. RTS spells it `TargetNextOpen` and `TargetThisClose`. A backtest's close event decides on the bar's final
  close (`docs/reference/TARGET_POSITION_MODE.md`).
- On the Rust core a StatsGroup with caps cannot hold a target sleeve and an ordinary (order-mode, rules) sleeve
  together, nor a target tracker; such a run is refused by name. Give each kind its own group, or cap the account.
- On the Rust core a target tracker's formula cannot read the book (its position, equity or the account); a universe
  membership column (`is_in_universe`) gates target owners only, so it is refused beside an ordinary strategy.
- `event_realism` runs on both cores for its fill blocks (halts, LULD pauses, no shares to borrow, SSR). The Rust
  core refuses its costs by name (`event_realism_participation_bps` above 0, which is the default, a nonzero
  `SpreadBps` with `event_realism_spread_slippage_factor` above 0, a nonzero `BorrowFee` on a short book) and
  target-mode books; those run on the Python engine.

**Malformed bars.** With `data_validation_mode` set to `warn` or `off`, a malformed bar (partial or
non-positive prices, high below low, open or close outside the range) is still read by formulas on every core.
Since 11-25 no core fills at it, and held positions are valued at the last valid close. `strict` (the default)
refuses such data.

**Negative prices** (for example oil futures in April 2020) are treated as malformed bars on every core.

**Sharpe basis.** Sharpe uses a 365-day basis for crypto.

**Paper and live trading** are not part of this beta.

## Calendar values without a declared calendar

Period ends (`EndOfWeek`/`Month`/`Quarter`/`Year`) never read later rows. Without a
`calendar` they follow a Monday-to-Friday schedule (every day with `market: crypto`), so
a weekday holiday at a period's end (Good Friday, Memorial Day on the 31st) shows no flag
for that period. Intraday `EndOfDay`/`BarsLeft` with only `bars_per_session` count the
observed bars, so a session missing any bar shows no `EndOfDay`; a declared `calendar`
with `bar_label` places bars by timestamp instead. Declare `calendar` (and `bar_label`
for intraday data) to get holidays, early closes and missing bars right. An RTS script can
declare it with `Settings Calendar: NYSE` (a PhotonTest extension).

## Bounded portfolio-context limitations

`GreedyScoring` remains unsupported. Cross-universe correlation functions support
prepared data filters, but runtime `SetupScore` filters such as
`CorrelAvg(IsOrder or Shares > 0, ROC(C, 1), 20)` are explicitly refused.
The static correlation implementation cannot observe selected orders or positions.

Runtime `Extern` is static and scoped to a strategy, StatsGroup or Combined.
Dynamic scope names, nested context switching, arbitrary trade-lot mutation and
historical offsets of PositionSum/SetupSum/OrderSum remain rejected. In SetupSkip,
OrderSum includes accepted orders of the current pass and the candidate; carried
reservations are represented separately by pending/working-order state. A candidate's
bare Side/FillFraction outside PositionSum/OrderSum remains an import error because
its native meaning differs from the cumulative order reducer.

Benchmark beta is a single-benchmark first version with optional explicit symbol overrides. It is not a multi-factor optimizer, covariance optimizer, or turnover optimizer. Missing required beta blocks risk increases. Live support means deterministic planning and risk evaluation from broker truth; it does not expand the separately documented broker authorization boundary.

## RTS language boundaries

Reduce accepts a Boolean or finite non-negative dollar floor and requires
`selector_mode="realtest"` for any enabled value; sequential, turns and global
selection reject it. False/0 disables Reduce. A numeric floor applies only when
a capacity cap actually shrinks an entry, after existing lot/QtyRound rounding,
using shares × constraint price × point value. Equality passes; entries that fit
at full size bypass the floor. True means a $1 floor, as the manual defines it.
Account `max_symbol_exposure` now shrinks entries through the existing Reduce
path, retaining signed account netting. RTS/StatsGroup symbol caps retain gross
notional semantics. Numeric RTS literals/resolved parameters are supported;
floor semantics and the binding strategy-scope symbol-cap shrink control have
native evidence pending in `tests/fixtures/realtest_costs_caps/reduce_floor/`
because the Windows service was offline. No new native parity is claimed.

The imported LANG1 subset adds effective-source composition, dotted/reserved item
rules, bounded context and symbol constants, static SymRef, callable Library
arguments and selected available-bar forms. Library arguments retain caller
values; unsupported captured nonlinear/window/item-scope forms refuse. Missing
SymRef is NaN, and unavailable comparisons/Boolean conditions refuse. General
runtime strings and dynamic selectors remain unsupported.

Include-once and per-file ScriptName/Standalone/Namespace behavior are guide-based
and native-unverified because the service inlines Includes. Calendar Week values
and Notes/false-branch native ordering remain unsettled. GUI-formatted dates require
DateDisplay and otherwise refuse. The saved RSI startup/seeding mismatch is retained
as an explicit expected failure. PhotonTest supports
ordered `InList`/`ListNum`/`#ByListNum` via the shared supplied membership payload;
dynamic/noninteger selectors remain refused. Unsettled native shapes retain explicit refusals.

### Imported StratData (native evidence pending)

Imported RTS `StratData` has bounded, research-only support through the loop.
With `bar_core="auto"`, the compiled core uses its existing Unsupported route;
no new execution mode or live support is added. Native parsing and timing
remain unverified. See the [full StratData contract](reference/REALTEST_COMPATIBILITY.md#stratdata-f2-native-evidence-pending).

### Catalog datasets (`StoreValue`)

`StoreValue(name, field)` binds a PhotonData catalog dataset on the data's own bars, which must be the test clock:
a test clock coarser than the data's bars (`Settings BarSize: Daily` on hourly data) is refused at import and
`-check`, since the engine does not build that test clock from finer bars. Coarser strategy, Session, DailySetup
and Data clocks, `Extern(~clock, ...)` and `Daily/Weekly/Hourly/TF(..., lag >= 1)` read each completed period (an
interval value at the period's last bar, an event sum over its bars). A read of the forming period
(`Daily(x, 0)`) is refused: it has no read cutoff yet. On the Rust core an event dataset read on a Daily, Session
or other strategy clock falls back to Python (the core reads a data column at the period's last bar only), as do
`Weekly(...)`, `TF(h4, ...)`, a Data item on another clock and a data column in DailySetup for any column.
`Daily/Weekly/Hourly/TF(...)` wrapper periods follow the engine's existing grouping (the same as their O H L C), which
can differ from the source-clock period at CME Sunday opens (grouped with the week before), uncalendared midnight
bars and missing intraday bars in `TF` (it counts bars); strategy clocks use source-clock periods. A read never
uses a record published after the decision bar's close. A symbol missing a whole day reads its last own day
through `Extern(~Daily, ...)` and a Daily strategy, as its `C` does. A wrapper read beside a supplied timeframe
source (a CSV Parent recipe or `tf_data`) is refused at import, `-check` and the run, since the supplied bars have no
StoreValue columns. A Daily test clock on hourly data with StoreValue stays refused (use a strategy `BarSize`). In
the Python API a forming or fractional wrapper lag on an `sv__` column is not refused: a forming read is masked to
NaN and a fractional lag truncates, as for any column (RTS import refuses both). A Scan column with
`TF(h4, StoreValue(...), 1)` passes import but stops at the run.
`Funding: StoreValue(name, field)` reads an `event` dataset only, and only as a direct call in the `Funding` formula
(arithmetic around it is fine): it is summed at the cash cutoff, every settlement in the bar's `(start, end]`, while a
`StoreValue` read through a Data or Library item keeps the signal cutoff and is refused in `Funding`. The run refuses,
naming the symbol and the dates, when a bar from a symbol's first to its last real bar is not on a covered day (the
provider's coverage is read as whole UTC days, so a test through a month whose settlements are not stored yet
refuses), when a settlement has no value (a missing mark record) or when a settlement falls between two of the
symbol's bars; each would otherwise be charged as zero. The amount is valued as `Funding: <formula>` always is: the
cash is shares times the formula, so `rate_x_mark` charges at the settlement mark; on a bar without a close (a
missing price bar) the formula, and a `FundingFee` beside it, use the last close, the price the engine values the
position at, and nothing is charged outside the symbol's first to last real trade bar, constants included. A
supplied timeframe source (a CSV Parent recipe, `tf_data`) is refused with `Funding: StoreValue`, as with `Prices:`:
its bars and symbols are never bound. The frozen-fixture runner refuses it too. On Daily
bars the settlement at 00:00 UTC belongs to the day that ends then (the dataset's `(start, end]` rule), while
`FundingFee` on daily Binance Vision data keeps its calendar-date grouping. An event dataset is 0 only inside the provider's stored coverage per symbol; a provider
without `dataset_coverage` falls back to the first and last event it returns. A run that reads `StoreValue`
has no stored-data identity yet, so PhotonDesk never reuses its result. On data without a declared bar
label (the default PhotonData crypto dataset, for one) StoreValue and `Prices:` bind Binance's start-labelled bars
and record that label on the data, so the engine reads the bars with the same label. Live and paper trading
refuse a portfolio that reads `StoreValue` (in `Funding:` too) at
activation and at a version switch; live use is a separate decision. See
[RTS_LANGUAGE.md](RTS_LANGUAGE.md#datasets-photontest).

`Prices: <dataset>` (for example `Prices: mark_1h`) swaps the bars' `O H L C` only on bars of the dataset's own
size: there is no aggregation (an hourly dataset on 10-minute or daily bars is refused), the data's bars must be
the test clock, and a supplied timeframe source (a CSV Parent recipe, `tf_data`) is refused. A bar without a
record covering exactly that bar becomes a missing price bar (no fill, held at its last price, the 5-session
`data_ended` close); a shortened session-tail bar is always one. This deliberately differs from a bar absent from
the data: the market bar existed, so its volume, funding rate and other columns stay on that row (volume formulas
read it, and a held position's funding is charged at the carried price). `-check` reads no bars, so it cannot
count the missing bars; Test, Optimize and PhotonDesk runs report them. A frame bound once is reused only on the
same source clock. The frozen-fixture runner refuses `Prices:` (its manifest data is trade bars only). Live and
paper trading refuse a portfolio with `Prices:` or `StoreValue` at activation and at a version switch, from the
portfolio file's binding as well as from the deployment options. In the Python API the checks run inside the
binder only: a frame already priced by `load_flexdata(prices=...)` and then passed to `run_backtest` with `tf_data` or
a different `bar_label` is not refused there, so keep the frame's own clock and add no secondary source. Test and
Optimize cut a sealed holdout before binding `StoreValue`, `Prices:` and `Funding:` datasets, so the binding, its
refusals and the missing-bar count cover only the kept bars (a start-labelled last kept bar ends at the holdout's
first midnight and charges that settlement, so it needs that day stored). Dataset reads take a Daily label as the
session date, so Daily bars labelled at their end or stamped at a time of day are refused for `StoreValue`, `Prices:`
and `Funding:` (an offset-daily export stamped at its close would read past that close): an authored `BarTimes: End`
on a Daily import at import and `-check`, a non-midnight Daily stamp without a known offset and the offset-daily
loader's offset-0 frames (`load_binance_vision_offset_daily`, `aggregate_offset_daily`, stamped at the next midnight)
at the binder. A Daily file whose session-date stamps are really close stamps at midnight cannot be told apart; label
Daily bars by session date. Calendared Daily bars and known negative offsets bind their own session. In Optimize the
symbol's trade lifetime is taken over the whole loaded sample: a trial that ends on a missing-price row of a symbol
that trades again after the trial window can charge a constant in the `Funding` formula on that row (`Test` ending
there charges nothing).

`MinOrder: specs` checks the minimum only: it refuses an entry or pyramid add below the specs `min_qty`
(`market_min_qty` for a market order when present) or `min_notional`, and never rounds a quantity to the exchange's
lot step (`lot_step`, `market_lot_step`); `QtyRound` stays the script's. Exchange specs are forward-only: Binance
publishes no specs history, so the store's history before its first daily exchangeInfo snapshot is the team CSV's
last known values stamped at each listing date (a minimum that changed earlier is not known), and a bar without a
minimum is not checked (one warning names the symbols). MinOrder assumes no splits in the symbol (Binance perps have
none): a split between an order's decision and its fill is not taken into account. DynamicSizing (target) strategies
and same-bar open entries (`use_prev_bar_for_entries=False` without an entry time) are refused with it in this
release, the frozen-fixture runner cannot supply its specs columns, and live and paper trading refuse it at
activation and at a version switch. `StoreValue(specs, ...)` values are now exact float64 on both cores, with or
without MinOrder (a step such as 0.001 is exact).

- MinOrder details: a field missing from a newer specs snapshot keeps that field's last known value; when a volume
  cap and the fee clip both cut an order, the minimum is checked before the cap only; a Python latent order
  (`fill_latency_bars`) is checked at submission before its fee clip and again at its fill; on Python a cancelled
  working order frees its StatsGroup slot at once but its symbol, category and cash caps only at the bar's end.
- Funding history: the `funding` dataset comes from Binance Vision's monthly files only, so the current month is
  missing until its monthly file appears; a `Funding: StoreValue(funding, ...)` test into that month stops, naming
  the symbol and dates, and a `StoreValue(funding, ...)` signal reads missing there.
- Metrics: some coins have sparse days in Binance Vision's `metrics` files (far fewer than 288 five-minute readings,
  for example quarterly delivery contracts and some new listings), and a missing reading reads missing.
  `metrics_1h` keeps only the whole-hour readings: a missing 11:00 reading stays missing (11:05 is not moved onto it).
- Every catalog dataset with its kind, cadence, `max_age`, fields and freshness:
  [DATASETS.generated.md](reference/DATASETS.generated.md).

### 10-minute crypto panels: memory and time

Measured on 2026-11-26 on the laptop PhotonData store (Binance USD-M perpetuals, bars from 2019-12-31 to 2026-09-11,
the coins with the most 5m rows, read with `sync: False`): an RTS `BarSize: 10-Minute` test on the PhotonData default
data, reading `StoreValue(premium_1h, close)` and `StoreValue(mark_1h, close)`, on the Rust core (`core_path` rust).
Peak memory is the process peak (`/usr/bin/time -v`, in GiB); times varied by about a third with the machine's
other load.

| Coins | 10m rows | Load and bind | Run | Peak memory |
|---|---:|---:|---:|---:|
| 50 | 16.6 M | 2.2 min | 13 s | 7.7 GiB |
| 100 | 30.7 M | 4.1 min | 22 s | 13.1 GiB |
| 100, no StoreValue | 30.7 M | 3.5 min | 21 s | 12.8 GiB |
| 200 | 49.6 M | 6.7 min | 37 s | 19.5 GiB |

- The two StoreValue columns cost about 0.3 GiB of peak and 35 s of binding at 100 coins.
- The peak grows by about 0.34 GiB per million 10m rows, so the whole store (878 coins, about 86 million 10m rows)
  would need about 32 GiB, too much for a shared 62 GB laptop; about 120 coins fit in 15 GiB.
- Two parts set the peak, about equally at 200 coins. The PhotonData read builds the whole long panel at once and
  holds it up to three times (its per-symbol parts, their join and the sort): this is the peak at 50 and 100 coins.
  The run: at 100 coins the engine's own inputs and Rust core state are about half of the run's peak and the loaded
  frame, which stays in memory during the run, about a quarter.
- For a full-store 10m run: use a host with at least 35 GiB free and no other large job, or run the coins in
  liquidity-ranked groups (for example the top 120 by 5m rows) and state the group in the run. A smaller peak needs
  engine work (building the engine's inputs without keeping the whole long frame) and a PhotonData read that does not
  join and sort the whole panel at once.

## Mixed-clock RTS research additions

Named templates, supported Allocation and shared Compounded sizing, OrderPrice
and FillPrice sizing, per-strategy rounding/bar policies and group MaxEntries
use the shared research engine. Daily BarDate, base-path Symbol/$SYM tests,
script-defined PeriodSelected and selected available-bar window forms now import.
See [the compatibility reference](reference/REALTEST_COMPATIBILITY.md) for exact
forms and evidence. Research mappings do not automatically become live/protocol
features. Live-cycle seed, fill corrections, account value, staleness and Orders
output are explicit engine interfaces; they do not submit broker orders or
establish deployed execution parity. Outside live use, the Python Orders seed
leaves a held Daily-only symbol, or a held symbol declared stale on the newest
row, out of `account_value` and owner equity when `rt_source_lifecycle` is off
(live requires it on). The Rust core refuses the Daily-only setup by name and
exports the stale holding at its last close instead of copying the gap.

With `slippage_model='sqrt_impact'`, a frozen RealTest order keeps its size and
is clipped again to the cash (or the buying power under leverage) at its
impacted fill price, floored to the quantity grid. Both cores price an entry
with one size-priced reprice, so the impact can be slightly overstated when that
clip cuts the size; a fill pays no impact on a symbol's first bar or after a bar
that did not trade (the previous completed bar's volume is used).

Every placed order reserves applicable limits until fill, confirmed cancellation
or expiry. A candidate with an unavailable price places no order. Expired orders
now release capacity for the same bar's ThisClose entries. Ordinary price orders
are ranked before same-bar ThisClose entries, as native does; the former
tc_rank_first_filled and tc_dead_and_filled strict xfails pass on both engines.
Volume spill is Photon-only: native controls provide no partial-fill/remainder model.

Native trade times and input bar labels can differ by one interval; compare the
actual source/fill interval before treating them as different fills. Omitted
per-strategy missing-bar/zero-volume policies preserve existing Photon behavior;
author both explicitly for the tested RTS subset. Native controls cover selected
semantics, not whole-script parity.

DataValueFile behavior is settled for the supported numeric subset. CSVs containing
both raw and aligned field names still have unresolved native column/file coupling:
Photon refuses aligned reads across a symbol gap from such files, including
separate-file bindings that retain both column types; raw exact-date reads and
verified uniform alignment remain supported. Timed Date fields and subminute Time
records are refused. Intraday date-only values wait for a proven completed day;
an arbitrary final mid-day bar is not proof of completion. Supplied Daily parents
likewise expose completed periods; an incomplete terminal session keeps the prior
parent value, and its unlagged imported MA consumer remains refused where native
warmup differs.

Photon preserves causal execution rather than native beta look-ahead. Recorded
exceptions include a later same-day open pricing a derived Daily NextOpen trade,
morning release of an untouched Daily order based on its later prices, intraday
equity reads and intraday Benchmark entry-close sizing. The compatibility reference
records each bounded difference or refusal. General intraday Benchmark import,
cash-account RTS settlement, S.FreeCash in strategy formulas, S.FreeCash reports
outside futures economics, S.FreeCash/S.Interest reports for StatsGroup rows or a compounded Benchmark, dynamic partial-exit QtyRound and unsupported
statistic/group/history forms remain refused. TWEQ thresholds amplified beyond
the saved six-decimal observations are not validated.

Mixed Daily/Hourly tests additionally retain Combined MaxExposure until a Daily
ExitLimit/ExitStop actually fills and exclude unfilled Daily entries from
Combined/StatsGroup PositionSum. Both engine paths keep these causal results.
Confirmation of the reported look-ahead cases in RealTest is pending.

`RiskFreeRateSym` is supported as imported rate data, and Python accepts one dated
annual-percent series via `risk_free_rate_series`. It is removed from trading
symbols. Imported PhotonData reference-rate loading is refused because provider
inputs do not supply pre-start history; use complete CSV inputs or the Python
series option. Provider behavior without a reference rate is unchanged. Python
observations are grouped by calendar date in the run timezone (`timezone`, default
UTC); each date's last observation is its close. For account date D, use only the
latest rate date strictly before D, frozen for all of D. Start labels keep their
calendar dates without availability conversion. The existing `balances_v1`
model uses prior-date rates and prior-close balances,
forward-carries missing dates after the first known rate, and does not accrue on
the first test date. Existing shared-cash, no-StartPercent and stock
`Compounded: True` constraints still apply. Nonzero cash interest uses
`max(0, reference rate + CashIntPct)`; a zero or omitted cash spread disables it.
Margin interest applies only to borrowed cash; omitted or zero margin spread
still charges at the reference rate. A negative effective margin rate and
nonzero short-proceeds interest with a reference series are refused. Signed
spreads require a reference series. These new reference-rate choices are causal
implementation decisions with native evidence pending. `S.RiskFreeRate` runtime
statistics and dated excess-return Sharpe remain unsupported.

WS_LANG L5 supports bounded Daily native flag inference/override, dollar-valued False
TWEQ, factor-valued True TWEQ, and the separately proven allocation-driven percentage
drawdown rule. Daily reports and metrics use native calendar CAR/AAR; report groups combine
profit before calculating DD. This does not add multi-member runtime TWEQ/DD history,
drawdown `[1]` history, or native intraday compounding metrics. Intraday results retain
Photon metric definitions with an explicit `realtest_reporting_status` note. Owner-fee
`S.DDDlr`/`S.MaxDDDlr` remains refused because the native fee control disagrees with
net-equity dollar DD; percentage DD and TWEQ remain supported. Unsupported arbitrary
Allocation and dynamic explicit Allocation trade/position exports retain their refusals.
See [runtime statistics and holding time](reference/REALTEST_COMPATIBILITY.md#source-specific-runtime-statistics-and-holding-time-2026-10-04).

With several Import recipes, Settings DataFile must name the intended recipe's
SaveAs; without it, or when it names no single SaveAs, the import is rejected with
an error. Photon keeps recipes separate. The native service did not settle
several-Import precedence. Bound SymInfoFile metadata supports homogeneous and
mixed futures/stock PointValue, load-time PriceMult, TickSize defaults and
entry-frozen FuturesMargin collateral. Literal/parameter MinFreeCash and
CashIntPct have a bounded native-settled futures cash view. Native Reduce
enlargement or residual cash-floor breaches refuse. Pyramid adds that mix zero
and nonzero collateral units or cancel the weighted signed unit to zero refuse. Authored RollCost requires
validated observed transition evidence and uses existing Photon recognition;
native provider roll timing is unproved. CSI exports remain refused without a
real futuresinfo.txt/export pair. New imported economics and authored formulas refuse live; Python
scalar futures support is unchanged. DelistDate is
imported as evidence for the observed source ending: an ending on that date settles at
its last bar; it creates no other exit.
Weekly/Monthly BarDate, undefined PeriodSelected, referenced string Data items,
general #OnePerDate/#SlowCalc and unimplemented dynamic window counts remain refused.
Only #OnePerDate Extern($SYM, f) has the documented lowering. An omitted ExitRule
holds to test end outside DynamicSizing. The imported Days(EntryDate, BarDate)
holding-time recipe remains refused despite support for ordinary Daily BarDate.

Orders mode uses explicit per-bar stale_symbols to retain positions through a
reported data failure. It generates no orders for a stale symbol. Every result lists
early endings and explicit delisting confirmation. An ending without a delisting
record for its last date (Q5, owner default 2026-11-16) is not an exit: the engine
cannot know at that bar that no later bar comes, so the position stays open at its
last close (keeping its cash, exposure and slot), no exit or stop can fill after it,
and it closes at the test's end like every other open position. It warns “data ended
early, not a known delisting”; the held position's exit-rule, level and Slippage warnings
on the empty rows after it are reported once each, not per row. A `schedule_conservative` maintenance exit queued on
such a position stays queued (blocking new exposure) to the test's end (G3). Without `rt_source_lifecycle` a wholly missing bar
inside the data (a gap) carries the last close too (G4): a held position is valued at it,
nothing fills there, and one `DataCoverageWarning` names the symbol and the gap's first and
last date; a partly missing bar (a missing close on a bar with prices) still fails closed.
Data that stops (an ending or a gap, with or without the lifecycle) does not hold a position
forever (1d, 2026-11-17): once a held symbol has had no bar for 5 consecutive sessions, the
position closes at its carried last close with exit reason `data_ended`, freeing cash, slot,
category and exposure caps; commission and close slippage apply as at end of data (T.Reason 5).
A bar before the 5th session keeps it an ordinary gap. Sessions are counted as they pass: on
daily (and longer) bars each grid row is a session and the close is on the 5th row without a
bar; on intraday bars each row's calendar SessionId, a session is known complete when the next
one starts, and the close is on the next session's first row unless the symbol has a bar there.
Every grid session counts, so on a mixed calendar (a stock beside crypto or a foreign market on
one daily grid) a market closure of 5 grid sessions also closes it. Working entry orders stay;
a Daily-only symbol on an intraday test is not counted, a declared live feed gap (Orders
`stale_symbols`) lives through its row, and the synthetic Orders bar closes nothing. The Rust
core closes it the same way, from the same session table (P7-Y).
A DelistDate equal to the last data date makes the ending known: it
settles on that bar's close with `end_of_data` (a date-mismatched DelistDate does
not). RealTest closes at the ending (hourly: the first eligible bar on its last
source date); Photon's hold is a documented native difference. The Python and Rust
cores apply the same rule.
`accrue_funding=True` requires a funding matrix when the portfolio declares linear
perpetual instruments (asset class, account model or per-symbol metadata). An
equity, spot or futures portfolio without perpetual instruments has no funding
requirement; ticker spelling alone does not infer instrument type.
Eligible StepSession continuation uses the core, but live-input replay tails,
target-program continuation, diagnostics and unsupported shapes keep the loop.

The mixed Daily/Hourly F2 capture also reports midnight Daily market fills using
the same day's 22:00 source open. Photon deliberately keeps the available-open
fill. A native event trace is still needed to distinguish future-data reads from
mislabelled late executions; Photon will not reproduce non-causal exported fills.
The former open Photon defects in attached entry-day Daily stop history and
managed same-cadence Hourly holding-period NextOpen exits are fixed. See the
[changelog](../CHANGELOG.md).

F6 speed variants, oracle selector inputs, dead controls and old spellings are
removed; use the [migration table](reference/ENGINE_OPTIONS_QUICK_REF.md#removed-in-0100).
BETA-7's explicit RealTest-selector refusal applies to direct simulation calls
as well as the public run path. F2 recon Commission, MA normalization and decimal
price-step fixes are merged, but full numerical parity remains unresolved.

## Local RTS CSV imports

Local CSV recipes support positional/headerless input, decimal/delimiter options,
ordered literal/TXT/CSV lists, nonrecursive folders, weekend filtering, daily
RemoveLatest and authored MDY/DMY date spellings. Settings windows preserve admitted
warmup; the bounded parent/child path retains independent clocks. These features
use the managed research path; no new PhotonDesk/Agent/MCP workflow UI is added.

Malformed numeric coercions, interleaved file/folder groups and unsettled inherited
DMY Import parsing fail clearly. Native RTD/provider context and extreme-year
Import Earliest/Latest defaults are not emulated. Tagged file-list membership is
native-settled for the supplied ordinal/tagged subset in DATA2/L6; native
Include/Namespace transport remains qualified separately. Full support and
provenance are in the compatibility reference and current workstream reports.

## RTS research workflow boundaries

Imported RTS **Test**, **Optimize**, regular **Scan**, **Orders** and authored CSV
exports run through the Python `run_rts` API, the `photontest -test` / `-scan` /
`-optimize` / `-orders` CLI and the PhotonDesk RTS session buttons, which call the
same `run_rts` in the managed worker. AgentSession and MCP managed backtest APIs
continue to load and execute imported backtest configurations only. Python
optimizer, scan, and walk-forward APIs remain separate research interfaces. The
bounded direct and managed backtest comparisons are recorded in the program
acceptance report.

Continuous RTS walk-forward with native portfolio/capital carry remains refused;
the existing Python walk-forward implementation is unchanged. TradeList playback
is also unsupported because it requires a different replay path. PhotonTest live
orders continue to use the dedicated scheduled-batch product contract.

RTS Orders (`-orders`) writes tomorrow's text order list and, with
`OrdersMode: Template`, a CSV basket for Daily US equities. Its files are
byte-identical to RealTest 2.0.99.22 on 47 native controls: market, limit, stop
and stop-limit entries and exits at the next open, intraday and next close (MOC,
LOC, GAT/GTD times), same-day children of market, limit and stop entries, the
day-trade MOC pattern, held price exits and OCA groups, order ids, HolidayList
files and `us_auto` with early closes, OrderNote/OrderExtra/OrdersComment,
OrdersMktAsLmtPct, OrdersUseQtyIn without splits, custom ExchangeMap and
SymInfo exchange/currency, the `dlr`/`frac`/`allhours` tokens, Text, IB,
Chartist and custom templates. A ThisClose entry prints RealTest's
cannot-foresee line. Refused before any file is written: ThisClose exits,
OrdersNetLiq, OrdersFreeCash, strategy-level OrdersFile/OrdersTemplate,
Rebalance and OrderClerk modes, OrdersLiveData, futures and non-US mappings,
SymChangeList, the `nocomma` token, OrderNote/OrderExtra values with commas,
market-as-limit prices beyond 4 decimals and OrdersFile path macros. It does not
submit orders.

`SaveTradesAs` Full rows for resting-order timing and excursions remain refused
until those native semantics are settled. FUT2
removes the futures-margin acceptance-case pending marker; the explicit CSV
RollCost case remains a refusal because observed roll evidence is absent.

`ExcludeIf` remains refused: RealTest evaluates it at each symbol's final
imported bar and removes that symbol's whole history, so future prices determine
earlier eligibility. A future-perturbation regression preserves this refusal.
PhotonTest also refuses to reproduce native beta fills whose recorded timing
depends on later prices; the compatibility reference names the bounded causal
differences and refusals.

CSI provider exports remain unsupported without a real `futuresinfo.txt` and
matching export pair. Supplied-file futures metadata and supported authored
futures economics do not establish CSI acquisition or export parity.

## Offset sets (RTS `Offsets:` and `run_offset_set`)

- **Two combine conventions.** `photontest.sleeves.run_sleeves` (daily Binance Vision sleeves) adds account marks
  per shifted session date; `run_offset_set` and the RTS `Offsets:` section combine on the real UTC clock with a
  midnight rebalance (`Continuous`) or separate accounts (`None`). Their numbers differ by design; `run_sleeves`
  keeps its published results.
- **Trades do not reconcile to the portfolio curve** under `Continuous`: they are each offset's own trades at its
  `AccountSize × Weight` account, while the curve moves money between offsets at every UTC midnight.
- **Funding** is the engine's existing bar-level accrual: a funding value rides on the fine bar that holds the
  settlement and folds into the same bar as that fine bar's prices; a position closed inside that folded bar escapes
  an earlier event in it, because funding is not charged from the fine bars at the exact settlement time.
- **Two metric sets.** `result["metrics"]` has the usual keys (`calculate_metrics`) computed on a daily view of the
  portfolio curve (its last point of each UTC day, 365 days a year, trades dated by day index), so `summary()` reads
  it like any result. `result["offset_set"]["portfolio"]` holds the exact real-clock numbers (CAGR from elapsed time,
  max drawdown over every point); the CLI book row uses those. Each offset and the Compare run are measured on the
  portfolio window, each held at its last mark at or before the window's start and end; one with no mark in the
  window reports no statistics, with a note. Returns are between day ends of consecutive UTC days, and a curve
  shorter than one day annualizes its CAGR as one day.
- **The offset is a label.** Each offset runs ordinary bars stamped at their real close. Neither simulator reads
  `bar_offset_minutes` to place a bar: both take the timestamps they are given, and the value is recorded (the
  result's temporal contract, and a direct run's input manifest). Children therefore run with `0` and the offset is
  recorded on each result. A bar of a nonzero hourly phase never ends on the default UTC midnight boundary, so a
  shifted hourly session is known complete only from a declaration: `market: crypto` (24 bars an hour-session) or an
  explicit `bars_per_session`. An m00 run, the default Compare included, still ends at midnight.
- **Refused in v1, in an RTS offset run** (`-test SCRIPT` with `Offsets:` or `--offset`): DataValueFile,
  `Calendar`, named `Sessions`, a second clock (`BarSize` or `Session` inside Data or a strategy, a `Parent:` child or
  other secondary data, `Extern(~...)`, and a caller's `tf_data` override as well as the script's own), authored
  `Save*As` exports (the
  per-offset folders hold each offset's standard summary, trades and equity files), the trial log and holdout options,
  data columns other than O/H/L/C/V and one funding column (`funding_rate` or `funding`, any case), any mode but
  Test, and an Import coarser than 5 or 10 minutes. These are run-time refusals: `photontest -check` and `rt-audit`
  check an offset script as an ordinary Test script and do not make them. `run_offset_set` (the Python API) refuses
  only supplied timeframe bars (`tf_data`): the rest of that list is authored RTS syntax it never sees, and a clock
  derived from the folded bars (a strategy's `decision_timeframe`, a `Daily(...)` read) is supported there, on the
  shifted day the folded hours make.
- **Data reads and memory.** The runner loads the fine bars once to fold them, but each offset and the Compare run is
  an ordinary run that reads, imports and scans the script's data file again; only the folded bars are traded. A fold
  needs the whole fine panel in memory plus about 32 bytes per fine row of working arrays (timestamps, symbol
  references, symbol codes and sort order: about 12.5 GiB for 800 symbols over five years of 5-minute bars); each
  offset holds its own folded copy of the bars, and offsets run one after another. The fold aggregates 50 symbols at a
  time.

## Supplied stock data and new runtime economics

Explicit SymInfo/EventList files and ordered lists have native controls for the
bounded numeric/text/group subsets. They do not establish historical PIT
metadata or automatic Norgate watchlists, classifications, adjustments, dividend
acquisition or F.xxx fundamentals. A supplied Current & Past union needs
independent identities and expected bar keys; provider names alone are insufficient.
After-close announcements move to the next physical bar despite native same-day
visibility. Conflicting events, missing group semantics and unsafe event clocks
remain refused.

Daily `S.Invested`, `S.LongInv` and `S.ShortInv` are completed-owner snapshots;
`S.Dividends` is signed current-date cash. Native rejects `T.Dividends`. Fill-value
producers, previous exits, signed futures collateral, authored roll costs and new
simulation costs/caps are not promoted to live and refuse before allocation on
both flat and held books. Assert provides a headless Stop boundary; native
interactive dialogs and the timed-out native Data assertion are not certified.

## Script columns (`Column`)

`Column(...)` Data items and `pt.Column(...)` let trusted outside code make a named column before the bar loop
([guide](guides/COLUMNS_AND_LEARN.md)).

- **Live and paper.** A script column runs in live and paper like any feature provider: each step computes it
  again from the logged bars, and replay does the same. Activation refuses a column with `causal_check = "off"`.
  The column's module and the local modules it imports run from the deployment version's saved copy, so an edit
  to them takes effect only through a new deploy. Compiled code cannot be saved as source: the version records
  the file hash of every native extension file in the column's top-level package (local or installed, for
  example a Python wrapper with a native helper), and a changed or moved file stops that deployment
  (`engine_version_refused`) until the approved build is back or the change is deployed. After a restart, that
  deploy needs the running version's session checkpoint (saved at each step): without it the deploy is refused
  and names the way out (put the approved files back from the version's saved copy, restart, let one event step,
  install the change again, restart, deploy). Columns from an
  installed package are also pinned by the package version. A portfolio file's own `engine_options` are not run options: declare the columns in the
  deployment's options, as for any feature provider.
- **Refused, with a message that names the column:** a `Column` item under a `BarSize` or `Session` other than
  the test's own, or whose name starts with a clock word (`Daily`, `Weekly` and so on); in a script whose Data
  section uses clocks, another Data item that reads a column; a strategy on another clock that reads a column;
  `-scan` with a column; `Column(` anywhere but a whole Data item.
- **Trusted local code.** Column code runs in the backtest's own process, with no sandbox and no separate
  worker. Trust comes only from a `photontest.columns` entry point or the `PHOTONTEST_TRUSTED_COLUMN_MODULES`
  environment variable of that process. See the
  [Python strategy contract](reference/PYTHON_STRATEGY_PRODUCT_CONTRACT.md#script-columns).
- **Look-ahead checks have blind spots.** They cannot see code that reads the clock, or a file or service that
  changes over time. They look at a few dates only, so a peek that happens only on some dates (for example
  only on Fridays or at month ends) can pass. A pass is remembered until the process exits and follows the
  column's own module file and its parameters, defaults included. An edit to that file runs only after a module
  reload or a restart. A changed helper module that it imports, or a rebuilt compiled library, is not noticed
  until a restart. The checks run the function about five more times for each new code, settings and data, so
  each `-optimize` parameter set and each walk-forward end date pays for them again.
- **Warm-up.** A column never moves the test start, so its first `warmup` bars per symbol are missing. Load more
  history before `StartDate` when the column must be ready on the first test day.
- **Orders runs.** A column stops at the last real bar. Its value on the made-up order bar of `-orders` is
  missing.
- **Cores.** The column is always computed in Python; the bars then run on either core. Script columns lift the
  Rust core's provider refusal for SymInfo files. Scripts that read imported lists (`InList`, `ListNum`) or
  PhotonData timeframe sources still fall back to Python for other reasons. Existing `feature_providers` configs
  keep their old refusal. Intraday selector snapshots with any feature provider or column run on Python. When
  every provider is a script column, a column's own error stops a Rust run with its own message; the run does not
  fall back to Python to repeat it.
- **Examples.** The example packages in `examples/columns/` are in the source checkout only.

## Learn forecasts (`Learn`)

`Learn(...)` Data items and `pt.Learn(...)` train a model walk-forward on a script's own formulas and make a column
of its forecasts before the bar loop ([guide](guides/COLUMNS_AND_LEARN.md#11-learn-a-forecast-as-a-column)).

- **Live and paper.** Daily scripts only: activation refuses a `Learn` item under an intraday test clock, a
  spec the engine refuses (for example `trees` without LightGBM), and a spec that may fit a model other than
  `ridge`, `logistic` and `trees` (its `model`, or with a `budget` and no `model` any model of the budget's list,
  so `budget = thorough` without a model). The deployment's version pins the learner
  library versions (NumPy, and LightGBM for `trees`); a changed one stops that deployment
  (`engine_version_refused`). Activation and a deploy refuse a strategy whose read of a Learn item has no fixed
  number of bars (`EMA(Pred, 5)`, `Pred[BarsHeld]`, a Data item with a clock). An owner that reads a stale fit
  (`learn_fit_stale`) gets no new entries, at the
  next open or in the closing auction; the engine chose its entries before that block, so in a shared slot the
  other owner is not chosen again on that bar (fewer trades, never an unapproved one). Owners are found by a name
  scan of their formulas, so an owner that only mentions an alias is blocked too. A version switch is refused
  while a kept owner with a position or orders reads a Learn item whose spec changes, and while the new version
  has no published fit (the fit is started; deploy again when it is written). An engine upgrade of a Learn book
  makes a new version, so it needs its own fit first. A symbol that joins the panel mid-run has no Learn values
  before its join bar, and pooled fits leave out its history until the next refit; the parity tool reports these
  cells.
- **Refused, with a message that names the item:** `-scan`, `-orders` and offset sets (`Offsets:`); a `Learn` under a
  `BarSize` or `Session` other than the test's own, or whose name starts with a clock word; a feature that reads,
  directly or through other items, `FwdRet`, `FwdVol`, `Barrier`, `UntilTrue`, `#OnePerSym`, another `Learn`, `Extern(...)`, a
  position or trade value, an item on another clock, or an Ensemble axis (the `rows` condition follows the same rules); `Ensemble(...)` inside `Learn(...)`; in a script whose
  Data section uses clocks, another Data item that reads a `Learn`; a strategy on another clock that reads one;
  daily-only symbols from a daily data source beside intraday data; `Learn(` anywhere but a whole Data item.
- **Twelve keywords.** `target`, `features`, `rows`, `model`, `retrain`, `window`, `pool`, `seed`, `weights`,
  `recency`, `monotone` and `budget`. `budget` searches only fixed ladders and short grids, scored on one held-out part at the
  end of each training window; there is no other tuning, and `sk(...)` has no grid.
  `monotone` with a budget needs a `model` that takes it. With a budget and no `model`, forecasts of a refit that
  picks `ridge` or `logistic` are missing where a feature is missing, while one that picks a tree model fills them.
  A `Barrier` target is the whole target (it is not
  joined with `and`, `or` or `not`), and a bar that touches both levels is decided by the engine's default
  same-bar rule (an open beyond a level, else the bar's shape), not by the real order of the two touches. Its
  levels are rounded to the tick as a bracket without its own `PriceRound` is (the SymInfo `TickSize`, else
  RealTest's default tick); a strategy with its own `PriceRound` may trade different levels than the label.
  With `rows`, the skill
  still needs 5 scored rows on a date, so a narrow condition leaves few scored dates.
- **Stored fits.** A fit is reused only when everything it used is the same: model, settings, library versions,
  seed, cutoff and every training value. A first run, or one after `photontest learn clean`, trains every model; a
  large panel with monthly refits then takes minutes (see the benchmark below). The store keeps at most 2 GB by
  default (`PHOTONTEST_LEARN_STORE_MAX_GB`) and drops the fits used longest ago first.
- **Trade targets.** `TradeWon` and `TradeRet` label a primary's trades on the bar before the entry fill, so the
  primary must enter with daily next-open market orders: refused are other clocks, limit and stop entries, another
  entry time (the strategy's or the run's), `AllowMissingBar: True`, `entry_order_days` above 1, a fill on the
  decision bar (`use_prev_bar_for_entries=False` without an entry time or the RealTest defaults,
  `live_entry_row_is_decision_bar`) or later (`fill_latency_bars`), target positions, `Pyramiding`, a Benchmark and a
  primary that reads a `Learn`. The outcome includes funding when the run accrues it. When Rust cannot run the
  primary, the whole run goes to Python.
- **Targets.** Horizons count bars on the shared date grid. A symbol missing a needed price has no label on that
  row. A data ending without a dated delisting leaves the last rows without labels, and a halt that resumes is never
  treated as a delisting. A dated delisting values only rows whose outcome is known after the delisting day, so on
  intraday bars a row known on the delisting day itself has no label. `FwdVol` gets no value at a delisting.
- **Ranks.** `#PercentRank FwdRet(n)` averages tied ranks; a script's own `#PercentRank` breaks ties by symbol name.
- **More learners.** `lasso`, `elastic_net`, `random_forest`, `extra_trees` and `sk(...)` need scikit-learn
  (`photontest[ml]`); `xgboost` and `catboost` need `photontest[ml_more]`. Only `ridge`, `logistic`, `trees` and
  `xgboost` fits are stored; the others (no safe saved format) train again on every run. `monotone` works with
  `trees`, `xgboost` and `catboost` only. An `sk(...)` model needs `fit(X, y, sample_weight=...)`, and outside
  `sklearn.` the trust of a column module. Forest and `sk(...)` models use only rows where every feature is present.
- **Learners.** `trees` needs the `photontest[ml]` extra (LightGBM) and the OpenMP runtime. Each fit uses one thread,
  with fixed settings and seed, so results repeat on one machine; across machines and LightGBM versions they can
  differ in the last digits. `trees` refits run side by side on up to four cores. `ridge` and `logistic` refits run
  one at a time, and NumPy's math library (BLAS) may use several cores in each. `ridge` and `logistic` give a
  missing forecast on a row with any missing feature; `trees` forecasts when at least one feature is present. A
  `logistic` fit that cannot be solved, or does not settle within 50 steps, stops the run with a message that
  names the item.
- **Cores.** The forecasts are computed in Python, then the bars run on either core. Most Rust refusals are checked
  before the models train, so a run that falls back to Python trains them once. A few rare ones come after
  training (an error inside the Rust core), and then the Python run trains every model again.
- **Audit.** The placebo and the cut test run only in `photontest learn audit`, not in every `-test`. The cut test
  trains the models again on cut data but does not compute the features again; the feature rules and a
  `Column`'s own checks cover them. A `Learn` with `Barrier` level formulas or a trade target is the exception: its
  cut runs compute the features again, and backtest a trade target's primary again, on the run's data cut there.
  It trains every compared run afresh, without stored fits. There is no short-history test yet: the engine computes
  indicator features once on the full history, so a check that cut those values would pass even when it should
  fail. The placebo needs a year more history than the first refit. Only a failed cut test changes the exit code.
- **Report.** The skill is measured on forecasts in the test window whose outcome is known by the test end. Neither the report nor `-check` warns yet about a feature that is
  constant on the training rows or a model too big for its training rows. When the data is too short for the
  first refit, the report says how many bars it needs and how many the data has.

**Benchmark.** `tools/perf_learn_bench.py` runs 500 synthetic symbols over 2,520 daily bars with one
`Learn(target = FwdRet(5))` of four features and the default monthly refits and window (81 refits), each run in a
fresh process after `photontest warmup`. Measured 2026-12-11 on a laptop (Intel Core Ultra 9 285H, 16 logical cores, Linux, Python
3.12, NumPy 2.2.6, LightGBM 4.7.0) while other jobs kept the load near 10, so times on a quiet machine are lower.
Peak memory is the whole process, including about 330 MB to build the panel.

| Run | Core | Wall time | Of which the Learn step | CPU time | Peak memory |
|---|---|---|---|---|---|
| no Learn (baseline) | python | 3.6 s | | 4.6 s | 1,075 MB |
| no Learn (baseline) | rust_only | 0.9 s | | 2.2 s | 661 MB |
| `model = trees` | python | 123 s | 119 s | 585 s | 1,357 MB |
| `model = trees` | rust_only | 119 s | 118 s | 568 s | 1,418 MB |
| `model = ridge` | python | 21 s | 18 s | 207 s | 1,097 MB |
| `model = ridge` | rust_only | 18 s | 17 s | 202 s | 828 MB |
| `model = trees`, fits already stored | python | 5.0 s | 1.7 s | | |
| `model = trees`, fits already stored | rust_only | 2.7 s | 1.8 s | | |

The stored-fit rows are a second run with the fit store warm (no model trained). Both cores use the same forecasts and make the same trades: the benchmark compares a digest of each and fails when
they differ. The Learn step runs in Python on both cores, so the faster Rust bar loop saves little here. The
`ridge` refits run one at a time, and NumPy's math library uses several cores in each, so its CPU time is about ten
times its wall time.
