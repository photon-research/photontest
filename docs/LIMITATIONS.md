# PhotonTest limitations

## Can I trade my style with this?

"Good" means you can research it well today. "Usable" means it works, but you do part of the work yourself.

| Style | Today | What to know |
|---|---|---|
| Stocks, held for days or weeks | **Good** | Free Yahoo prices leave out companies that disappeared, so old results look too good. Bring data that includes them |
| ETF rotation and allocation | **Good** | Ready weighting by equal risk, results after tax with `TaxRates`. No other portfolio optimiser |
| Crypto, spot and perpetuals | **Good** | Ready data is from Binance. No coin-margined contracts and no cross margin |
| Machine learning | **Good** | Models train walk-forward inside a script. No view of which inputs matter |
| Futures trend | **Good** | Uses continuous contracts and can charge a cost at each roll. It does not simulate the two trades of a roll |
| Long/short stocks and ranking | Usable | One borrow rate for all shorts on the fast engine. No report by rank group or by factor |
| Stocks during the day | Usable | Bars of 1 minute or longer. Some rules run only on the slower Python engine |
| Earnings and other events | Usable | You supply the event dates. `photontest signal` shows [the days around them](guides/IMPORT_REALTEST_SCRIPT.md#the-days-around-earnings-news-or-any-dated-event-photontest-extension) |
| Pairs | Usable | You write each pair by hand. Nothing links the two orders, so one side can fill alone |
| Quick tests without code | Usable | You write a short script. There is no point-and-click rule builder |
| Futures carry and spreads | Weak | Prices below zero are refused, and there is no ready next-contract data |
| Non-US stocks and currencies | Usable in tests | `Currency: EUR` converts at daily rates. Order sheets and live trading are for US stocks in dollars |
| Bonds | No | Bond ETFs work like any ETF |
| Options | No | No option chains, expiry or assignment |
| Ticks and order books | No | The shortest bar is 1 minute |

**Live and paper trading** needs PhotonLive Pro, a separate paid product. It trades US stocks and ETFs on Alpaca,
Binance USD-M perpetuals and, through PhotonOMS, Interactive Brokers. It does not trade crypto spot. Futures go through
Interactive Brokers, for strategies that hold target positions in US index futures and trade at the next open. On paper a book rolls its contracts
itself, with real money when you set `futures_roll: auto`. All live limits are in the documentation that comes with PhotonLive Pro.

**A backtest is only as good as its data and costs.** Your data must be right about splits, dividends, index membership
and trading hours. PhotonTest is not a drop-in RealTest replacement: it runs a [documented part](PHOTONTEST_AND_REALTEST.md) of that script language by its own rules.

**Computers and Python versions** are in [Supported platforms](SUPPORTED_PLATFORMS.md).

## The detailed limits

For people who need the exact rule. Search this page for the setting or function you use.

Backtests run on the Rust core. When it cannot run something, PhotonTest uses the slower Python engine and says so
with a `CoreFallbackWarning`. With `core="rust_only"` the run stops instead.

- **Indicators that Python computes once before the run.** `SuperTrend`, `KCTop`, `KCBot`, `SAR`, `CRSI`, `StochRSI`, `TSI`, `TRIX`,
  `HVol(n, periods)`, `RMA`, `ZLEMA`, `ESD`, `ChaikinVol`, `ChaikinOsc`, `ADL`, `PVT`, `OBV(n)`, `EOM`, `VO`, `KER(C, n)`, `ATHC`,
  `Product`, `Rank(x, n)`, `VolRank`, `RankN`, `StdErr`, `Kurtosis`, `Skewness`, `Spearman`, `SigSpike`, `Week`, `#DenseRank`, `#ZScore`, `#Median`,
  `#StdDev`, `#BySect`, `#ByIndu`, `#ByGroup` and the other `#By...` tags, and `Slope`, `LinReg`, `RSquared` and `Correl` of a formula. The Rust core reads their values and runs the rest.
  - All strategies, Data items and `Extern` of the test must use the test's own bar size. With one weekly strategy beside them, or
    `Extern(~Weekly, ...)`, the whole test runs on Python.
  - What they read must be prices, columns of the data, numbers or items made of those, not the position or the account.
  - Live and paper trading takes them too, except `ADL`, `PVT` and `ATHC`, which count from the first day of the history.

The bundled demo is deterministic synthetic data. It is redistributable and
works offline, but it is not market history, point-in-time evidence, a current
quote, or evidence of strategy performance. User-supplied market data must carry
its own adjustment, membership, session, currency, and instrument metadata.

RTS imports retain unsupported constructs in diagnostics. PhotonTest runs a bounded
subset of the RealTest script language with its own rules, listed in
[PhotonTest and RealTest-style scripts](PHOTONTEST_AND_REALTEST.md). It makes no claim
that a script gives the same numbers in any other tool.

For diagnostics, run `photontest support support.zip` or use **Settings → Support**
in PhotonDesk. It creates a bounded, redacted local archive and never uploads it
automatically. `photontest-support` remains an equivalent direct entry point.

PhotonDesk runs user-submitted backtests in isolated local worker processes, so
cancel and timeout stop the owned process tree. It retains the newest 1,000
disposable terminal runs by default (`PHOTONDESK_MAX_RETAINED_RUNS` changes the
limit). Active, favorited, journaled, annotated, analyzed, sweep, and optimization
runs are protected. Operators can preview or perform conservative cleanup with
`POST /api/runs/reclaim?keep_latest=N&dry_run=true|false`.

### Known limits and issues

**Known limits:**

- A stock that misses a day between its first and its last bar sends a test of a `Weekly` or `Monthly` strategy that trades at the close to the slower
  Python engine, which sells at the stock's last close where it has no bar on the day of the decision. A daily strategy with `EndOfMonth` or
  `EndOfWeek` has no such limit.
- On a clock slower than the test's (a `Weekly` strategy, a `Daily` one on hourly bars, `Extern(~Weekly, ...)`) these need the Python engine or
  are refused: `ValueWhen`, `BarsSince`, `HighestSince`, `LowestSince`, a window as long as the position such as `HighestBars(H, BarsHeld)`, and on
  `Weekly` and `Monthly` the calendar words such as `EndOfMonth`. After a day or week that a stock missed, most functions go on over
  the stock's own bars. `KER`, `HVol`, `DCTop`, `DCBot` and `DCMid` have no value until their window is full again, and `PDI`, `MDI`,
  `SinceHigh` and `SinceLow` count the missed one, on the test's own bars too.
- `MaxNewPos` that reads `S.DDPct` in a strategy with its own `BarSize` runs in tests only, not live or on paper.
- Funding on hourly formulas reads the rate hour by hour.
- Hedge sizes from the whole portfolio, so small differences earlier in the run can move later hedge trades.
- An ExitRule reading portfolio state across a symbol gap uses the symbol's last close.
- An `ExitRule` that sells at the next open and reads the account (`S.Equity`, `OwnEquity`, an exposure, a drawdown) sees the account
  at that open, after the sales before it, not at the close when the rule decided.
- An `ExitRule` with `ExitTime: NextClose` that reads the position (`HighSinceEntry`, `ExitNum`, shares, cash) counts the day of the sale up to its
  close. Use `ExitTime: NextOpen` or `ThisClose` for such a rule.
- A stop or limit exit inside a bar does not free its slot for a `ThisClose` entry on the same bar. When `MaxPositions` of the strategy
  or its StatsGroup is reached, that entry is skipped; RealTest takes it. This happens in every script and in Python runs with
  `selector_mode` or `allocator_mode: "realtest"`, on both engines. To see it, run with `include_refused_entries: true`: the skipped entry
  is listed with `max_positions` and is not among the trades. Entries at the next open are not affected, and one more position in `MaxPositions` also takes the entry.
- Stored ATR warm-up starts one bar later than a literal count of the window.
- An hourly order at a symbol's last bar before a gap is dropped.
- If the whole data grid lacks a day's last hour, a Daily strategy's limit or stop exit Commission reads
  the previous day's value for that fill.

- A `session_close` exit rule decided on a bar where a close-qualified partial `exit_stop` or `exit_limit` also
  fills reads the position as it stood before that fill (`ExitNum`, shares), on both cores: the rule is evaluated
  first. A partial close-qualified level on the session's last bar sells its part and the
  queued session close sells the rest at the same close. A target whose quantity formula fails is dropped
  with a warning (the stop stays); a leg sized to 0 never takes the bar from the other leg. With a lot
  step a part leg sells whole lots rounded down, so a half stop on 1 lot sizes 0 and never fires: the last lot
  stays until another exit.

**Known issues**

- A `FillPrice` commission on an entry that fills on a split bar differs between the two Python cores
  (driver and Numba).
- A missing supplied Daily bar runs on the Rust core but stops with an error on the Python cores.
- After a static same-close exit, the slot is freed but the exit cash is not spendable at that close. On a
  Margin account with a cash floor such as `MinFreeCash`, a same-close re-entry can be skipped. After a position-dependent ExitRule such as `BarsHeld >= 2`, the re-entry waits one
  bar.
- Target (DynamicSizing) books with a group net band (MinNetExp with MaxNetExp) and lot rounding can trade
  less than the band allows, on both cores. The cash-factor search can miss a factor that fits.
  It never breaches a cap.
- In target books on the Python engine, a working remainder may fail to hold its StatsGroup slot.
- Event-timed targets (`target_events`, one target owner trading at the open and at the close) run on the
  Rust core only: the Python engine refuses them by name, and a run the Rust core cannot take stops
  instead of falling back. Orders runs take them on Rust; live and paper trading take them through the close route
  with `portfolio_options.core: rust` (the close decided on the forming bar, one MOC per symbol), open flips of
  target owners (the new side at the open) included. No StatsGroup `MaxNewPositions` over such an
  owner. RTS spells it `TargetNextOpen` and `TargetThisClose` (`Weights:` for a `Node:`). A backtest's close event decides on the bar's final
  close (`docs/reference/TARGET_POSITION_MODE.md`).
- A weights sleeve (`pt.weights`) takes daily bars, or finer ones with decision times (backtests only;
  `docs/reference/WEIGHT_BOOKS_REFERENCE.md`, "Decision times", with what is refused there). The slot `next_open` is for
  all parts of a book or none, and for backtests only ("Next open" on the same page).
- A whole script as a part of a weights book (`Script(...)`, `t.script`) is a model valued at each close: its stop and
  limit orders and intraday exits act in the book only at the next open or close (run the script side by side to
  trade them as orders). It stands at the book's level only, runs on the Rust core on daily bars, and refuses
  Offsets, Learn, run-time data files and list membership formulas (`InList`, `ListNum`, `#ByListNum`). `DynamicSizing`
  (target) scripts run as models like any other; their target at the next open is planned at the decision close and
  valued there. A pure weights script (Nodes and one strategy that trades its root unmodified) nests as its Nodes
  instead of running; its `StartDate` and `AccountSize` are not used. A weights script with its own strategy settings
  (costs, caps, `MaxPerTurn`, drift bands, other strategies) runs as a model, and then may not hold `Script(...)` parts
  in its own Nodes (`docs/RTS_LANGUAGE.md`, "Scripts as parts").
  One edge stays: when the book's data ends exactly on a known delisting's last bar, the next-session row the last
  row's open is computed on copies the delisted symbol too, so its settlement on that last bar does not show in the
  last row's holdings until a later row loads.
- On the Rust core a StatsGroup with caps cannot hold a target sleeve and an ordinary (order-mode, rules) sleeve
  together, nor a target tracker; such a run is refused by name. Give each kind its own group, or cap the account.
- A group's `MaxSameSym` holds for target strategies in tests, live and on paper.
- Target books with FuturesMargin run on the Rust core only: the Python engine refuses FuturesMargin on a target
  strategy (and beside a rules sleeve with collateral its target cash check reads the plain cash, not the futures
  free cash), and Orders runs and live trading refuse it.
  A supplied roll-cost matrix charges target slots on every core; an authored `RollCost` on a target strategy runs on
  the Rust core only (the Python engine refuses it). Roll costs are not added to the target trade episodes
  (`docs/reference/TARGET_POSITION_MODE.md`, "Futures").
- On the Rust core a target tracker's formula cannot read the book (its position, equity or the account).
- A universe membership column (`is_in_universe`): on the Rust core a symbol is entered only when it is a member on the decision row,
  by a rule strategy as by a target, and `#Rank`, `#Avg` and the like count members only, unless they have a filter of their own. Two
  differences to the Python engine, on purpose: it also enters a symbol that is a member on the fill row alone, which nobody
  knows at the decision, and it gives a symbol outside no indicator, so an exit that reads one waits. An entry spread over several
  bars (`volume_overflow: spill`) goes on after the symbol has left, on the Rust core; Python stops it.
  - The column holds numbers or true/false: 0 is outside. A blank is outside on the Rust core and counts as a member on Python. Text
    ("0", "1") makes every symbol a member, on both engines; a word stops a test on the Rust core. A symbol that has daily bars only (`tf_data`) counts as a member always,
    also when its own file says 0.
  - Do not give a Library or Data item the name `is_in_universe` beside such a column. The Rust core then refuses the test and it runs on
    Python, where the item takes the place of the column; a live book on the Rust core decides nothing while a coin it holds is
    off the exchange's list.
  - On a slower clock a symbol is a member when it is one on the last bar of the period. So a daily strategy on hourly bars can still
    buy a symbol that left during the day, until its next decision. In live trading the exchange's market list stops such an order.
  - `#Avg`, `#Rank` and the like inside `Daily(...)` count every symbol in the file when the daily bars come from a file of your own (`tf_data`).
  - Daily bars from such a file do not work beside a changing membership column when a strategy clock, a daily Data item or a `DailySetup`
    with `#Rank` or the like reads them: the Rust core refuses the test, and a live book whose `DailySetup` does so decides
    nothing while it holds a coin that has left the exchange's list.
- `event_realism` runs on both cores, with its fill blocks (halts, LULD pauses, no shares to borrow, SSR) and its costs
  (`SpreadBps`, `event_realism_participation_bps`, `BorrowFee`). Target-mode books, a missing `SpreadBps` or `BorrowFee`
  value and event columns that are computed run on the Python engine. The costs are for tests only, not live or paper.

**Malformed bars.** With `data_validation_mode` set to `warn` or `off`, a malformed bar (partial or
non-positive prices, high below low, open or close outside the range) is still read by formulas on every core.
No core fills at it, and held positions are valued at the last valid close. `strict` (the default)
refuses such data.

**Negative prices** (for example oil futures in April 2020) are treated as malformed bars on every core.

**Sharpe basis.** Sharpe uses a 365-day basis for crypto.

### Calendar values without a declared calendar

Period ends (`EndOfWeek`/`Month`/`Quarter`/`Year`) never read later rows. Without a
`calendar` they follow a Monday-to-Friday schedule (every day with `market: crypto`), so
a weekday holiday at a period's end (Good Friday, Memorial Day on the 31st) shows no flag
for that period. Intraday `EndOfDay`/`BarsLeft` with only `bars_per_session` count the
observed bars, so a session missing any bar shows no `EndOfDay`; a declared `calendar`
with `bar_label` places bars by timestamp instead. Declare `calendar` (and `bar_label`
for intraday data) to get holidays, early closes and missing bars right. An RTS script can
declare it with `Settings Calendar: NYSE` (a PhotonTest extension).

Three words have two meanings, one alone and one beside a formula that needs a clock (`Hour`, `Extern(~Daily, ...)`, a Data item of another size):

- `SessionBarNum` on bars around the clock stamped at their end, without a calendar: alone, the bar that ends at midnight counts to the
  next day; beside a clock it counts to the day it closes. `EndOfDay` and `BarsLeft` place that bar like `SessionBarNum` alone. Way
  around: declare `calendar: "24/7"` and `timezone: "UTC"`, or stamp the bars at their start.
- `TradingDayOfMonth` in the data's first, partial month: alone it counts from the first bar, beside a clock from the month's start. Way
  around: start the data at a month's beginning.
- `NthOfMonth(n)`: the same first month, the same way around.

`BarTime` inside a wrapper (`Hourly(BarTime)`, `Daily(BarTime)`) is not the end of that hour or day but the stamp of its first bar. Way
around: `Extern(~Hourly, BarTime)`.

### Bounded portfolio-context limitations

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
its meaning differs from the cumulative order reducer.

Benchmark beta is a single-benchmark first version with optional explicit symbol overrides. It is not a multi-factor optimizer, covariance optimizer, or turnover optimizer. Missing required beta blocks risk increases. Live support means deterministic planning and risk evaluation from broker truth; it does not expand the separately documented broker authorization boundary.

### RTS language boundaries

Reduce accepts a Boolean or finite non-negative dollar floor and requires
`selector_mode="realtest"` for any enabled value; sequential, turns and global
selection reject it. False/0 disables Reduce. A numeric floor applies only when
a capacity cap actually shrinks an entry, after existing lot/QtyRound rounding,
using shares × constraint price × point value. Equality passes; entries that fit
at full size bypass the floor. True means a $1 floor, as the manual defines it.
Account `max_symbol_exposure` now shrinks entries through the existing Reduce
path, retaining signed account netting. RTS/StatsGroup symbol caps retain gross
notional semantics. Numeric RTS literals/resolved parameters are supported;
Reduce never makes an order bigger.

RTS import adds effective-source composition, dotted/reserved item
rules, bounded context and symbol constants, static SymRef, callable Library
arguments and selected available-bar forms. Library arguments retain caller
values; unsupported captured nonlinear/window/item-scope forms refuse. Missing
SymRef is NaN, and unavailable comparisons/Boolean conditions refuse. General
runtime strings and dynamic selectors remain unsupported.

Include-once and per-file ScriptName/Standalone/Namespace behavior follow the
published guide. GUI-formatted dates require
DateDisplay and otherwise refuse. PhotonTest supports
ordered `InList`/`ListNum`/`#ByListNum` via the shared supplied membership payload;
dynamic/noninteger selectors remain refused. Other unsupported shapes are refused.

#### Imported StratData

Imported RTS `StratData` has bounded, research-only support on the Python engine; there is no live support.

#### Catalog datasets (`StoreValue`)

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
read it, and a held position's funding is charged at the carried price). `-check` reads no dataset, so it cannot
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

#### 10-minute crypto panels: memory and time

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

### Mixed-clock RTS research additions

Named templates, supported Allocation and shared Compounded sizing, OrderPrice
and FillPrice sizing, per-strategy rounding/bar policies and group MaxEntries
use the shared research engine. Daily BarDate, base-path Symbol/$SYM tests,
script-defined PeriodSelected and selected available-bar window forms now import.
See [PhotonTest and RealTest-style scripts](PHOTONTEST_AND_REALTEST.md) for the
exact forms. Research mappings do not automatically become live/protocol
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
are ranked before same-bar ThisClose entries, on both engines.
Volume spill is a PhotonTest addition.

Trade times and input bar labels can differ by one interval; compare the
actual source/fill interval before treating them as different fills. Omitted
per-strategy missing-bar/zero-volume policies keep PhotonTest's defaults;
write both explicitly to set them.

DataValueFile behavior is settled for the supported numeric subset. CSVs containing
both raw and aligned field names are not fully supported:
PhotonTest refuses aligned reads across a symbol gap from such files, including
separate-file bindings that retain both column types; raw exact-date reads and
verified uniform alignment remain supported. Timed Date fields and subminute Time
records are refused. Intraday date-only values wait for a proven completed day;
an arbitrary final mid-day bar is not proof of completion. Supplied Daily parents
likewise expose completed periods; an incomplete terminal session keeps the prior
parent value, and its unlagged imported MA consumer remains refused.

PhotonTest keeps every run causal: a decision never uses a value that was not known
when it was made. Its rules for intraday and mixed-clock scripts are listed under
"PhotonTest's own rules" in [PhotonTest and RealTest-style scripts](PHOTONTEST_AND_REALTEST.md#3-photontests-own-rules). General intraday Benchmark import,
cash-account RTS settlement, S.FreeCash in strategy formulas, S.FreeCash reports
outside futures economics, S.FreeCash/S.Interest reports for StatsGroup rows or a compounded Benchmark, dynamic partial-exit QtyRound and unsupported
statistic/group/history forms remain refused. TWEQ thresholds amplified beyond
the saved six-decimal observations are not validated.

Mixed Daily/Hourly tests additionally retain Combined MaxExposure until a Daily
ExitLimit/ExitStop actually fills and exclude unfilled Daily entries from
Combined/StatsGroup PositionSum. Both engine paths keep these causal results.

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
spreads require a reference series. These reference-rate choices are causal
implementation decisions. `S.RiskFreeRate` runtime
statistics and dated excess-return Sharpe remain unsupported.

Daily compounding flags are inferred or set by the script, with dollar-valued False
TWEQ, factor-valued True TWEQ, and an allocation-driven percentage drawdown rule.
Daily reports and metrics use calendar CAR/AAR; report groups combine profit before
calculating DD. This does not add multi-member runtime TWEQ/DD history or drawdown
`[1]` history. Intraday results keep PhotonTest metric definitions with an explicit
`realtest_reporting_status` note. Owner-fee `S.DDDlr`/`S.MaxDDDlr` remains refused;
percentage DD and TWEQ remain supported. Unsupported arbitrary Allocation and
dynamic explicit Allocation trade/position exports retain their refusals.

With several Import recipes, Settings DataFile must name the intended recipe's
SaveAs; without it, or when it names no single SaveAs, the import is rejected with
an error. PhotonTest keeps recipes separate. Bound SymInfoFile metadata supports homogeneous and
mixed futures/stock PointValue, load-time PriceMult, TickSize defaults and
entry-frozen FuturesMargin collateral. Literal/parameter MinFreeCash and
CashIntPct have a bounded futures cash view. A Reduce that would enlarge an order,
or a residual cash-floor breach, is refused. Pyramid adds that mix zero
and nonzero collateral units or cancel the weighted signed unit to zero refuse. Authored RollCost requires
validated observed transition evidence and uses existing PhotonTest recognition;
provider roll timing is not modelled. CSI exports remain refused without a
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
record for its last date is not an exit: the engine
cannot know at that bar that no later bar comes, so the position stays open at its
last close (keeping its cash, exposure and slot), no exit or stop can fill after it,
and it closes at the test's end like every other open position. It warns “data ended
early, not a known delisting”; the held position's exit-rule, level and Slippage warnings
on the empty rows after it are reported once each, not per row. A `schedule_conservative` maintenance exit queued on
such a position stays queued (blocking new exposure) to the test's end. Without `rt_source_lifecycle` a wholly missing bar
inside the data (a gap) carries the last close too: a held position is valued at it,
nothing fills there, and one `DataCoverageWarning` names the symbol and the gap's first and
last date; a partly missing bar (a missing close on a bar with prices) still fails closed.
Data that stops (an ending or a gap, with or without the lifecycle) does not hold a position
forever: once a held symbol has had no bar for 5 consecutive sessions, the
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
core closes it the same way, from the same session table.
A DelistDate equal to the last data date makes the ending known: it
settles on that bar's close with `end_of_data` (a date-mismatched DelistDate does
not). The Python and Rust cores apply the same rule.
`accrue_funding=True` requires a funding matrix when the portfolio declares linear
perpetual instruments (asset class, account model or per-symbol metadata). An
equity, spot or futures portfolio without perpetual instruments has no funding
requirement; ticker spelling alone does not infer instrument type.
Eligible StepSession continuation uses the core, but live-input replay tails,
target-program continuation, diagnostics and unsupported shapes keep the loop.

A Daily market fill on hourly data uses the open that is available when the order
executes, never a later open of the same day.

Some old options and spellings were removed in 0.10.0; use the [migration table](reference/ENGINE_OPTIONS_QUICK_REF.md#removed-in-0100).
The explicit RTS-selector refusal applies to direct simulation calls as well as the
public run path.

### Local RTS CSV imports

Local CSV recipes support positional/headerless input, decimal/delimiter options,
ordered literal/TXT/CSV lists, nonrecursive folders, weekend filtering, daily
RemoveLatest and authored MDY/DMY date spellings. Settings windows preserve admitted
warmup; the bounded parent/child path retains independent clocks. These features
use the managed research path; no new PhotonDesk/Agent/MCP workflow UI is added.

Malformed numeric coercions, interleaved file/folder groups and unsettled inherited
DMY Import parsing fail clearly. RTD/provider context and extreme-year
Import Earliest/Latest defaults are not emulated. Tagged file-list membership is
supported for the ordinal/tagged subset. Full support is in
[PhotonTest and RealTest-style scripts](PHOTONTEST_AND_REALTEST.md).

### RTS research workflow boundaries

Imported RTS **Test**, **Optimize**, regular **Scan**, **Orders** and authored CSV
exports run through the Python `run_rts` API, the `photontest -test` / `-scan` /
`-optimize` / `-orders` CLI and the PhotonDesk RTS session buttons, which call the
same `run_rts` in the managed worker. AgentSession and MCP managed backtest APIs
continue to load and execute imported backtest configurations only. Python
optimizer, scan, and walk-forward APIs remain separate research interfaces.

Continuous RTS walk-forward with portfolio/capital carry remains refused;
the existing Python walk-forward implementation is unchanged. TradeList playback
is also unsupported because it requires a different replay path. PhotonTest live
orders continue to use the dedicated scheduled-batch product contract.

RTS Orders (`-orders`) writes tomorrow's text order list and, with
`OrdersMode: Template`, a CSV basket for Daily US equities. It covers market, limit, stop
and stop-limit entries and exits at the next open, intraday and next close (MOC,
LOC, GAT/GTD times), same-day children of market, limit and stop entries, the
day-trade MOC pattern, held price exits and OCA groups, order ids, HolidayList
files and `us_auto` with early closes, OrderNote/OrderExtra/OrdersComment,
OrdersMktAsLmtPct, OrdersUseQtyIn without splits, custom ExchangeMap and
SymInfo exchange/currency, the `dlr`/`frac`/`allhours` tokens, Text, IB,
Chartist and custom templates. What a strategy decides at the coming close (a ThisClose
entry or exit, a target set at ThisClose) is not known when the sheet is written: the
sheet starts with an INCOMPLETE line, prints a cannot-foresee line and ends with
a list of those strategies, symbols and held shares. No CSV basket is written for an
incomplete sheet, nor for one on old prices (Yahoo prices, or a script with a `Calendar`,
that lack the last session). Without a HolidayList the sheet is for the next NYSE session, or with your own price file the next one of the script's `Calendar`.
Refused before any file is written: orders in Yahoo symbols that are no US stock or ETF,
OrdersNetLiq, OrdersFreeCash, strategy-level OrdersFile/OrdersTemplate,
Rebalance and OrderClerk modes, OrdersLiveData, futures and non-US mappings,
SymChangeList, the `nocomma` token, OrderNote/OrderExtra values with commas,
market-as-limit prices beyond 4 decimals and OrdersFile path macros. It does not
submit orders.

`SaveTradesAs` Full rows for resting-order timing and excursions remain refused.
The explicit CSV RollCost case remains a refusal because observed roll evidence is absent.

`ExcludeIf` remains refused: evaluated at each symbol's final imported bar, it
would remove that symbol's whole history, so future prices would determine earlier
eligibility.

CSI provider exports remain unsupported without a real `futuresinfo.txt` and
matching export pair. Supplied-file futures metadata and supported authored
futures economics do not establish CSI acquisition or export parity.

### Offset sets (RTS `Offsets:` and `run_offset_set`)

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

### Supplied stock data and new runtime economics

Explicit SymInfo/EventList files and ordered lists are supported for the
bounded numeric/text/group subsets. They do not establish historical PIT
metadata or automatic Norgate watchlists, classifications, adjustments, dividend
acquisition or F.xxx fundamentals. A supplied Current & Past union needs
independent identities and expected bar keys; provider names alone are insufficient.
After-close announcements move to the next physical bar. Conflicting events, missing group semantics and unsafe event clocks
remain refused.

Daily `S.Invested`, `S.LongInv` and `S.ShortInv` are completed-owner snapshots;
`S.Dividends` is signed current-date cash. `T.Dividends` is refused. Assert provides a headless Stop boundary;
interactive dialogs and a Data assertion are not supported.

### Script columns (`Column`)

`Column(...)` Data items and `pt.Column(...)` let trusted outside code make a named column before the bar loop
([guide](guides/COLUMNS_AND_LEARN.md)).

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
  Rust core's provider refusal for SymInfo files. Scripts that read PhotonData timeframe sources still fall back to
  Python for other reasons. Existing `feature_providers` configs
  keep their old refusal. Intraday selector snapshots with any feature provider or column run on Python. When
  every provider is a script column, a column's own error stops a Rust run with its own message; the run does not
  fall back to Python to repeat it.
- **Examples.** The example packages in `examples/columns/` are in the source checkout only.

### Learn forecasts (`Learn`)

`Learn(...)` Data items and `pt.Learn(...)` train a model walk-forward on a script's own formulas and make a column
of its forecasts before the bar loop ([guide](guides/COLUMNS_AND_LEARN.md#11-learn-a-forecast-as-a-column)).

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
  the default tick); a strategy with its own `PriceRound` may trade different levels than the label.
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
fresh process. Measured 2026-12-11 on a laptop (Intel Core Ultra 9 285H, 16 logical cores, Linux, Python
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
