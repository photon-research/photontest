# DSL Field Context Matrix

Date: 2026-04-17
Status: Complete shipped runtime contract on this branch
Code authorities: `photontest/dsl_field_contract.py` and
`photontest/dsl_special_forms.py`

This matrix is the public contract for the shipped runtime-only identifier surface.

Plain OHLCV columns, indicators, calendar identifiers, and normal matrix-backed variables remain generally available unless another spec says otherwise. This file covers the field-specific runtime state such as `fill_price`, `NetExp`, `StrategyM2M`, `TradeStatSum`, and the trailing-watermark identifiers.

Unless a runtime-only identifier or aggregate helper is listed here, it is not part of the shipped contract on this branch.

## Field Shorthand

- `allocator fields` means `setup_score`, `max_setups`, `quantity_expr`, `setup_skip`, and `entry_skip`.
- `exit_*` means `exit_rule`, `exit_stop`, and `exit_limit`.
- `runtime-evaluated fields` means `allocator fields` plus `exit_*` and `slippage` where the specific helper row says it is legal.

## Imported RTS Library and aliases

Callable Library expansion preserves the caller value of `Arg1`–`Arg9` and then
uses this same field/context contract. A Library wrapper does not make a runtime
identifier legal in an otherwise forbidden field. Unsupported captured window or
item-scope forms refuse explicitly. Imported `Contracts` aliases `Shares` and has
the same active-position/target-sizing limits; no new runtime state is added.
Imported `Month`, `Year`, and `Week` resolve on the expression's owning clock;
native Week values remain unverified. `Range`/`R` aliases `H-L`, `WAvg` aliases
WMA, and `PctChg` aliases ROC. These aliases use ordinary market-series field
legality and do not grant runtime or active-position access. Native symbol and
calendar constants are prepared expression inputs. See
[the LANG1 subset](../REALTEST_COMPATIBILITY.md#lang1-imported-language-subset-2026-10-11).

## Prepared rounding fields

`qty_round` and `price_round` accept constants or prepared market/Data
expressions, including producer-clock external values. They do not accept
allocator or active-position identifiers. Quantity steps use the setup row;
final fill-price steps use the fill row. Explicit zero disables strategy
rounding; omission preserves the global fallback. These fields are
research-only. Their implementation authority is `dsl_field_contract.py`.

## Entry formula timing

Bar data in every entry field (`entry_setup`, `setup_score`, `setup_skip`,
`max_setups`, `quantity_expr`, `entry_skip`, `entry_score`, `qty_final`,
`strategy_score`) reads the setup row, whether the field compiles to a matrix
or is evaluated at runtime: the bar before the entry bar for `next_open`,
`intraday` and `next_close`, the entry bar for `this_close`, and the decision
row on clocked or carried strategies. This is RealTest's rule that all
entry-related formulas use EntrySetup's current bar. A resting order keeps the
setup row of the bar that created it. Runtime account and position identifiers
read their values when the entry is processed. `entry_quantity_expr_timing="fill_bar"`
is an opt-in that moves only `quantity_expr` to the fill row. A `max_setups`
formula that reads bar data runs on the runtime path (the compiled core falls
back to the loop for it).

## Imported RTS StratData Consumers (native evidence pending)

StratData consumers are exactly `entry_setup`, `setup_score`, `setup_skip`,
`max_setups`, `quantity_expr`, `exit_rule`, `exit_limit`, `exit_stop`,
`futures_margin` and `roll_cost`. Other consumer fields refuse these references.
Bare item names read the owning strategy; cross-scope reads use fixed
strategy/Benchmark, StatsGroup or Combined `Extern`.

This is a research loop path; `bar_core="auto"` uses the core's existing
Unsupported route. Native parsing and timing remain pending. See the [full
formula and timing contract](../REALTEST_COMPATIBILITY.md#stratdata-f2-native-evidence-pending).

## Runtime Identifier Groups

Imported RealTest statistics use source-specific runtime identifiers:
`RTNumber`, `RTStartEquity`, `RTWinAmt`, `RTLossAmt`, `RTExposure`,
`RTEntries`, `RTExits`, `RTWins`, `RTLosses`, `RTWinPct`, `RTLossPct`,
`RTWinPctAlloc`, `RTLossPctAlloc`, `RTNetPct`, `RTTWEQ`, `RTDDPct`,
`RTDDDlr`, `RTDDBars`, `RTMaxDDPct`, `RTMaxDDDlr`, `RTMaxDDBars`,
`RTCompounded`, `RTInvested`, `RTLongInv`, `RTShortInv`, `RTDividends`,
`RTFuturesMargin`, and `RTRollCosts`.
Bare source `[1]` forms lower to `RTPrevWinAmt`, `RTPrevWinPct`, `RTPrevExits`,
`RTPrevEntries`, `RTPrevNetPct`, and `RTPrevTWEQ`. They reuse existing prior daily
records, counts and completed statistic slots; TWEQ uses the imported native
compounding metadata, including the settled dollar-valued default/False scope.
They are available in allocator and exit fields through the existing runtime
path. Their daily period, scope, offset and intraday restrictions are described
in [RealTest compatibility](../REALTEST_COMPATIBILITY.md#source-specific-runtime-statistics-and-holding-time-2026-10-04).
Photon-authored aliases keep their existing meanings.

Daily imported `S.Invested`, `S.LongInv`, and `S.ShortInv` alias the corresponding
RT statistic values from the previous completed close in trading formulas,
including exit producers. `S.Dividends` is signed current-date dividend cash
and is visible to entry/exit formulas on that date. Owner, static `Extern`,
`Combined`, and StatsGroup scopes sum their owner snapshots. `T.Dividends` is not
available. These are imported RTS aliases; they do not change Photon-native
identifier meanings.

`PrevExitStop` and `PrevExitLimit` expose the held position's last calculated
exit levels in `exit_*` and `exit_trade_value`. Native beta 2.0.99.22 starts them
undefined; `Max`/`Min` can supply an initial level. Each family commits its rounded
level once per formula row, retains it on a partial exit, and resets on full close
or re-entry. Scoped `Extern`, target/pyramid lots and seeded positions refuse
until their lifecycle/evaluation order is settled.

`entry_trade_value` and `exit_trade_value` save one numeric value at each entry
and closed trade piece. `T.ValueIn`, `T.ValueOut`, and `T.Reason` read the saved
record; producer `T.*` defaults differ from the closed record. These fields and
prior-exit/statistic state are refused by the shared live pre-allocation validator.

`EntryDate` and `RTBarDate` are active-position exit identifiers used by the
imported calendar recipe `Days(EntryDate, BarDate)`. They read the original
fill date and the current completion date; partial exits retain the fill date.
Independent pyramid lots and dynamic target lot dates remain unsupported.

| Group | Identifiers |
| --- | --- |
| Allocator core | `NetExp`, `LongExp`, `ShortExp`, `GrossExp`, `PosCount`, `PendingCount`, `Equity`, `Cash`, `CorePnL` plus audited additive aliases `S.NetExp`, `S.LongExp`, `S.ShortExp`, `S.GrossExp`, `S.Positions`, `S.Pending`, `S.Equity`, and `S.Cash` |
| Strategy stat-period | `StrategyBarsPerYear`, `StrategyBarsPerQuarter`, `StrategyBarsPerMonth`, `StrategyBarsPerWeek`, `StrategyEntries`, `StrategyExits`, `StrategyWins`, `StrategyLosses`, `StrategyWinPct`, `StrategyLossPct`, `StrategyWinPctAlloc`, `StrategyLossPctAlloc` plus audited aliases `S.BPY`, `S.BPQ`, `S.BPM`, `S.BPW`, `S.Entries`, `S.Exits`, `S.Wins`, `S.Losses`, `S.WinPct`, `S.LossPct`, `S.WinPctAlloc`, and `S.LossPctAlloc` |
| Fill / position | `bars_held`, `fill_price`, `fill_shares`, `fill_value`, `is_exit`, `position_shares` |
| Trailing watermark | `high_since_entry`, `low_since_entry`, `close_high_since_entry`, `close_low_since_entry` plus additive aliases such as `highest_since_entry`, `trailing_high`, `trail_low` |
| Exit lifecycle | `StrategyEquity`, `StrategyDrawdown`, `StrategyDrawdownPct`, `StrategyM2M`, `StrategyMAE`, `StrategyMFE`, `StrategyDrawdownDlr`, `StrategyDrawdownBars`, `t_profit`, `t_bars_held`, `exit_num`, `fill_qty`, `unrealized_pnl`, `unrealized_pct`, `mae`, `mfe` plus audited aliases `S.DDPct`, `S.M2M`, `S.MAE`, `S.MFE`, `S.DDDlr`, and `S.DDBars` |
| Runtime aggregate helpers | `PositionSum(expr[, symbol])`, `SetupSum(expr[, symbol])`, `OrderSum([expr[, symbol]])`, `TradeStatAvg`, `TradeStatMin`, `TradeStatMax`, `TradeStatSum` |

Unsupported but commonly invented names on this branch:

- `entry_price` is not a formula-visible identifier. Use `fill_price` only where the field matrix says it is legal.
- `positions` is not a supported identifier. Use `PosCount` where allocator context is legal.
- `pending_orders` is not a supported identifier. Use `PendingCount` where allocator context is legal.
- `OrderSum(...)` uses the context-specific order view described below. `PendingCount` exposes the current pending-entry count.
- `Extern(@name, expression)` supports static strategy, StatsGroup, and `@combined` scopes only in the audited fields below. Dynamic and nested contexts remain rejected.

## Scoped portfolio formulas

`PositionSum` iterates filled open positions only. `SetupSum` iterates setups materialized so far in the current decision phase. `OrderSum` uses the order view supplied by its allocator context: `SetupSkip` includes the candidate's provisional order and accepted orders; quantity and setup-score evaluation include carried working orders, while entry quantity excludes its candidate. `EntrySkip` runs after selection and price eligibility, sees its own frozen selected item, and never gives the consumed slot to another candidate.

Static `Extern(@Strategy, ...)`, `Extern(@StatsGroup, ...)`, and `Extern(@combined, ...)` switch the owner scope for the audited state catalog and these aggregates. They are legal in `entry_setup`, `setup_score`, `setup_skip`, `max_setups`, `quantity_expr`, `entry_skip`, `exit_rule`, `exit_limit`, and `exit_stop`. Entry-price, slippage, commission, and other fields do not gain runtime-scope access.

## Complete Runtime Identifier Catalog

| Catalog family | Canonical identifiers | Audited aliases | Legal fields | Semantics / inactive policy |
| --- | --- | --- | --- | --- |
| Commission fill state | `fill_shares`, `fill_value`, `fill_price`, `is_exit`, `side`, `bars_held`, `position_shares` | `fillshares`, `fillvalue` | `commission` | Current fill quantity and absolute notional are available to the commission formula. `side` is 1 for a long strategy and -1 for a short strategy. The result is a signed account-currency amount. |
| Fill kind | `is_stop_limit_fill` | `isstoplimitfill`, `IsStopLimitFill` | `commission`, `slippage` | 1 for a fill of a stop, limit or stop-limit order (entry or exit; a pyramid trailing stop counts as a stop), 0 for a market fill. A PhotonTest addition, not RealTest; the Rust core refuses it (Python fallback). |
| Exposure, counts, and allocator state | `NetExp`, `LongExp`, `ShortExp`, `GrossExp`, `PosCount`, `PendingCount`, `Equity`, `Cash`, `CorePnL` | `S.NetExp`, `S.LongExp`, `S.ShortExp`, `S.GrossExp`, `S.Positions`, `S.Pending`, `S.Equity`, `S.Cash` | `allocator fields`, `exit_*` | Live allocator snapshot. No active-position requirement. `PendingCount` uses the live pending-entry view during allocator scheduling. `slippage` only inherits the exposure/count/cash subset here (`NetExp`, `LongExp`, `ShortExp`, `GrossExp`, `PosCount`, `PendingCount`, `Equity`, `Cash`), not `CorePnL`. |
| Test-stat period constants | `StrategyBarsPerYear`, `StrategyBarsPerQuarter`, `StrategyBarsPerMonth`, `StrategyBarsPerWeek` | `S.BPY`, `S.BPQ`, `S.BPM`, `S.BPW` | `allocator fields`, `exit_*` | Current strategy-clock constants: daily uses the configured trading-days basis, weekly uses 52, and monthly uses 12. Available anywhere the runtime contract allows allocator state. |
| Strategy stat-period counts | `StrategyEntries`, `StrategyExits`, `StrategyWins`, `StrategyLosses` | `S.Entries`, `S.Exits`, `S.Wins`, `S.Losses` | `allocator fields`, `exit_*` | In `allocator fields`, these use prior completed stat-period values. In `exit_*`, they use live current stat-period values. |
| Strategy stat-period ratios | `StrategyWinPct`, `StrategyLossPct`, `StrategyWinPctAlloc`, `StrategyLossPctAlloc` | `S.WinPct`, `S.LossPct`, `S.WinPctAlloc`, `S.LossPctAlloc` | `allocator fields`, `exit_*` | Same prior-period vs live-current split as the stat-period counts. `*Alloc` uses strategy allocation at trade entry as the denominator. |
| Fill / position state | `bars_held`, `fill_price`, `fill_shares`, `fill_value`, `is_exit`, `side`, `position_shares` | `fillprice`, `fillshares`, `fillvalue`, `isexit`, `positionshares`, `barsheld` | `slippage`, `exit_*`, or `commission` as listed above; `side` is also legal in `quantity_expr`, `qty_final`, `futures_margin`, and `roll_cost`, and `fill_price` is also legal inside `PositionSum(expr)` item scope in audited entry-side runtime fields | Entry-fill `slippage` uses `bars_held = 0`, `position_shares = 0`, `is_exit = 0`, and `fill_price` as the raw entry price. Exit-side contexts use the live active trade snapshot with `is_exit = 1`. |
| Trailing watermark state | `high_since_entry`, `low_since_entry`, `close_high_since_entry`, `close_low_since_entry` | `highest_since_entry`, `trailing_high`, `trail_high`, `lowest_since_entry`, `trailing_low`, `trail_low` | `slippage`, `exit_*` | Entry-fill `slippage` sees watermark identifiers as `NaN`. Exit-side contexts see the live active-position watermark state. |
| Exit mark-to-market and drawdown | `StrategyEquity`, `StrategyDrawdown`, `StrategyDrawdownPct`, `StrategyM2M`, `StrategyMAE`, `StrategyMFE`, `StrategyDrawdownDlr`, `StrategyDrawdownBars` | `S.DDPct`, `S.M2M`, `S.MAE`, `S.MFE`, `S.DDDlr`, `S.DDBars` | `exit_*`; `StrategyEquity`, `StrategyDrawdown`, and `StrategyDrawdownPct` also in `strategy_score` | Active-position exit contract, except that `strategy_score` also reads the live per-strategy equity and drawdown. These use the live per-strategy mark-to-market and drawdown snapshot; they are not legal in other `allocator fields` or `entry_*` fields. |
| Own and account equity | `OwnEquity`, `AccountEquity` | `own_equity`, `account_equity` | `exit_*`, `quantity_expr`, `qty_final`, `strategy_score`, `entry_skip`, `entry_score` | RealTest's `S.Equity` (outside `Allocation`) and `Combined(S.Equity)` in a formula, read live: open positions at the formula bar's close, realized P&L and cash as they stand. `OwnEquity` is the strategy's own equity net of its commission from AccountSize (one account without strategy allocations) or its sleeve start; `AccountEquity` is the account. The RTS import maps the two RealTest forms to them on daily data. |
| Exit trade lifecycle | `t_profit`, `t_bars_held`, `exit_num`, `fill_qty`, `mae`, `mfe` | `tprofit`, `tbarsheld`, `last_trade_profit`, `last_trade_bars_held`, `exitnum`, `fillqty` | `exit_*` | Active-position exit contract only. These are not populated in `slippage` or `allocator fields`. |
| Exit unrealized trade mark | `unrealized_pnl`, `unrealized_pct` | `unrealizedpnl`, `unrealizedpct` | `exit_*` | Active-position exit contract only. Uses the formula-bar close mark against the formula-visible `fill_price` basis. |

## Runtime Aggregate Helpers

| Helper | Legal fields | Audited semantics |
| --- | --- | --- |
| `PositionSum(expr)` | `allocator fields` | Evaluates the inner expression over live open positions. `fill_price` is legal inside the item scope even though it is not legal at top level in these fields. |
| `SetupSum(expr)` | `allocator fields` | Evaluates the inner expression over the current setup set during allocator-stage runtime evaluation. |
| `TradeStatAvg(stat, ...)`, `TradeStatMin(stat, ...)`, `TradeStatMax(stat, ...)`, `TradeStatSum(stat, ...)` | audited `runtime-evaluated fields` | Closed-trade subset only via fallback AST evaluation. These helpers are shipped for the audited stat fields documented in the complete-product spec and gap matrix; broader trade-history families remain out of contract unless documented separately. |

## Context-sensitive special forms

| Form | Legal fields | Contract |
| --- | --- | --- |
| `Extern(strategy_name)` | `entry_setup`, `setup_score`, `setup_skip`, `quantity_expr` | Allocator dependency marker; it is not a runtime state read. |
| `Extern(@scope, expression)` | promoted entry/allocator and exit fields | Static strategy, StatsGroup, or `@combined` scope over the audited state catalog and aggregate helpers. Dynamic refs, nested context switching, and trade-lot state outside the field contract are rejected. |
| `Combined(PositionSum/OrderSum/SetupSum(...))` | promoted allocator fields | Combined-scope aggregate shorthand. It uses the same bounded item/state catalog as scoped `Extern`. |
| `Top`, `WhenTrue`, `SumSince`, `UntilTrue`, `Peak`, `PeakBars`, `Trough`, `TroughBars` | `exit_rule`, `exit_limit`, `exit_stop` | Bounded scalar exit evaluator. Series inputs must be simple matrix-backed variables; inline condition/value expressions are rejected. `UntilTrue` remains backtest-only. |

Cross-symbol `Extern($SYMBOL, expr)` is prepared once into a read-only date series and
is legal in every canonical field that permits ordinary matrix-backed market data.
Quoted static symbols and the existing bare static-symbol spelling are accepted too.
The inner expression is pure market data only: nested Extern, runtime/account/trade
state, cross-sectional aggregates, timeframe wrappers, missing symbols, and dynamic
symbol expressions fail before execution. Missing foreign dates remain `NaN`; no
forward fill or ordinal-row alignment is used. This research path is Photon-native
unless a frozen RealTest fixture proves the exact expression semantics.

## Field Matrix

| Field | Evaluation basis | Legal runtime identifiers | Placeholder / default semantics |
| --- | --- | --- | --- |
| `entry_setup` | Signal-stage base-bar context before any fill exists. Matrix-backed unless a static scoped `Extern` or authored `S.RollCosts` read requires the bounded runtime path; shifted by entry timing when applicable. | Scoped audited state through `Extern(@scope, ...)`; authored closed-piece `S.RollCosts` | No current candidate or fill state exists. Dynamic and nested scope references are rejected. |
| `setup_score` | Signal-stage ranking context before fills. Matrix-backed unless scoped state or current-cycle aggregates require the bounded runtime path; shifted with entry timing when applicable. | Allocator aggregates and static scoped `Extern` | `SetupSum` sees setups materialized through the current candidate; no fill state exists. |
| `category` | Signal-stage pure category context after setup eligibility. Static integer-valued matrix; shifted with entry timing when applicable. | None | No runtime identifiers. Zero is uncategorized; negative integers are valid categories. Invalid eligible values fail before execution. |
| `entry_limit` | Signal-stage entry-price context before fills. Static matrix; shifted with entry timing. | None | Entry prices must come from bar data or other static matrices. |
| `entry_stop` | Signal-stage entry-price context before fills. Static matrix; shifted with entry timing. | None | Entry prices must come from bar data or other static matrices. |
| `entry_score` | Post-allocation priority among selected fills. | Allocator + `OwnEquity`, `AccountEquity` | No fill or active-position state exists. Higher scores materialize first; a non-finite formula result keeps the prior score. Imported runtime `EntryScore` remains on the loop through its eligibility gate. |
| `qty_final` | Post-allocation entry-quantity context before the new fill exists. | Sizing identifiers, including `Side` and `Shares` | No fill or active-position snapshot exists. `Shares` is the current attributed position quantity; other fill/lot state is unsupported. |
| `limit_extra` | Signal-stage auxiliary entry-limit excursion context before fills. Static matrix; shifted with entry timing. | None | No runtime-only identifiers are legal here. |
| `exit_rule` | Active-position exit context using the live formula bar and current trade snapshot. Non-daily strategies evaluate conditional exits only on proven strategy decision rows. | Allocator + Fill / position + Trailing watermark + Exit lifecycle | Only evaluated with an active position. `fill_price` is finite; daily `bars_held` retains the base-bar contract, while weekly/monthly `bars_held` counts strategy decision bars. `is_exit = 1`, `position_shares` is live, trailing watermark identifiers reflect the current trade state, and `unrealized_*` use the formula-bar close mark basis over the formula-visible `fill_price` entry basis. Dynamic `Highest` / `Lowest`, `SinceHigh` / `SinceLow`, `SinceTrue`, `CountTrue`, `TrueInRow`, `Avg` / `SMA` / `MA`, `StdDev`, and `Ref` expressions are supported here when their source series is matrix-backed. `Ref` offsets must evaluate to non-negative integers. |
| `exit_stop` | Active-position exit-order context using the same snapshot as `exit_rule`. | Allocator + Fill / position + Trailing watermark + Exit lifecycle | Same runtime semantics as `exit_rule`, including the `unrealized_*` mark basis. Dynamic `Highest` / `Lowest` period expressions are supported here when the source is a matrix-backed series. |
| `exit_limit` | Active-position exit-order context using the same snapshot as `exit_rule`. | Allocator + Fill / position + Trailing watermark + Exit lifecycle | Same runtime semantics as `exit_rule`, including the `unrealized_*` mark basis. Dynamic `Highest` / `Lowest` period expressions are supported here when the source is a matrix-backed series. |
| `exit_qty`, `exit_limit_qty`, `exit_stop_qty` | Active-position quantity context on the current exit formula bar. | Same identifiers as the corresponding rule/limit/stop exit field | Imported RTS quantities are absolute shares translated to fractions using current `position_shares`; Photon-authored quantities are fractions. |
| `open_slip`, `close_slip`, `limit_slip`, `stop_slip` | RTS per-fill price-point context on the execution bar. | Slippage identifiers plus `fill_shares` | `fill_price` is the entry order anchor or raw exit price; `fill_shares` is absolute fill quantity and `is_exit` distinguishes entry/exit. These are imported RTS fields; generic `slippage` retains its existing contract. |
| `entry_trade_value`, `exit_trade_value` | Successful fill producer on its settled causal formula row. | Active trade and exit lifecycle identifiers | Omitted producers return zero. Entry values persist across partial closes; exit values are saved per closed piece. |
| `max_setups` | Per-strategy allocator-turn context before scheduling the current bar. | Allocator | No fill or active-position identifiers are legal at top level. `PositionSum(expr)` and `SetupSum(expr)` are audited exceptions that evaluate their inner expression over live open positions or the current setup set. |
| `quantity_expr` | Order mode uses pre-entry sizing context. Target mode uses the current attributed strategy/symbol position at the decision boundary. | Allocator; target mode additionally permits `Shares`, `Side`, and `FillPrice` | In order mode no fill or active-position identifiers are legal at top level. In target mode `Shares` is signed attributed quantity, `Side` is its sign, and `FillPrice` is its aggregate basis (`NaN` while flat); other lot/trade identifiers remain rejected. `PositionSum(expr)` and `SetupSum(expr)` remain the audited order-mode aggregate exceptions. |
| `target_events` (`next_open`, `this_close`) | Target mode only, Rust core (backtests, Orders runs, and live through the close route with `core: rust`): each event's formula is a target `quantity_expr` decided at that event (`next_open` on the previous row from the previous close's book, `this_close` on this row from the live book). | Same as target-mode `quantity_expr` | Replaces `quantity_expr`, `entry_time` and `exit_time`; both keys required. NaN holds the position at that event. See `docs/reference/TARGET_POSITION_MODE.md`. |
| `slippage` | Per-fill context. Entry fills use the raw entry price with `is_exit = 0`; exit fills use the active trade snapshot with `is_exit = 1`. | Exposure / counts / cash + Fill / position + Trailing watermark | Entry fills use `bars_held = 0`, `position_shares = 0`, and trailing watermark identifiers as `NaN`. Exit fills use active-position values with `bars_held` measured as fill bar minus entry bar. Exit lifecycle metrics such as `t_profit`, `unrealized_pnl`, `unrealized_pct`, `exit_num`, `mae`, and `mfe` are not populated here, and the broader allocator/performance cohort such as `CorePnL` and strategy stat-period metrics is intentionally not promoted on the live slippage path. |
| `commission` | Per-fill account-currency cost context. Entry fills use `is_exit = 0`; exit fills use `is_exit = 1`. | Exposure / counts / cash + Commission fill state | `fill_shares` and `fill_value` are absolute current-fill quantity and notional; `fill_price` is the execution price; `side` is 1 for long and -1 for short. One `Sum(expr, BarsHeld)` is supported and sums the last `BarsHeld` completed owning-strategy rows using the current fill quantity and side. Other dynamic periods, nested sums, and multiple dynamic sums are rejected. The formula result is a signed account-currency amount. |
| `setup_skip` | Allocator-stage skip gate during live scheduling and scheduled-fill rechecks. | Allocator | No fill or active-position identifiers are legal at top level. `PendingCount` reflects the live pending-entry view used by the allocator path. `PositionSum(expr)` and `SetupSum(expr)` are audited exceptions that evaluate their inner expression over live open positions or the current setup set. |
| `entry_skip` | Post-selection entry-stage gate for each selected candidate, after price eligibility. Market values use the strategy clock like the other entry-side fields. | Allocator + `OwnEquity`, `AccountEquity` | No fill or active-position identifiers are legal at top level (they read 0 and are refused); `Extern(@Strategy, Shares)` reads that strategy's live position. A non-finite result skips the entry. A skipped candidate keeps its consumed slot. |
| `strategy_score` | Allocator-turn cross-strategy priority. A formula score reads market values on the strategy clock. | Allocator + `StrategyEquity`, `OwnEquity`, `AccountEquity`, `StrategyDrawdown`, `StrategyDrawdownPct` | No fill or active-position state exists. A numeric value is a fixed score. A non-finite formula result counts as 0 (RealTest). |

## Imported RTS admission fields

These names are imported strategy/StatsGroup controls, not expression fields;
they do not add runtime identifiers to any row above. Strategy caps use the
same one-member group admission path as StatsGroup caps. `MaxPositions` and
`MaxPerTurn` resolve finite values and round fractional counts half up;
`MaxPerTurn: 0` means unlimited and an omitted value retains the native default
of one. `MaxEntries` is a distinct fill-count limit. Exposure and investment
limits use the RTS percentage scale where applicable. Other supported values
must be static finite numbers or resolved parameters; unsupported dynamic
formulas and target/pyramid/futures-cash contexts refuse at import.

| RTS source name(s) | Imported setting | Scope and legality |
| --- | --- | --- |
| `MaxPositions` | `max_positions` | Strategy, StatsGroup, or Combined position count. |
| `MaxNewPos`, `MaxNewPositions` | `max_new_positions` | Strategy or group new-position count. |
| `MaxInvested`; `MaxLongInv`, `MaxLongInvested`; `MaxShortInv`, `MaxShortInvested` | `max_invested`; `max_long_invested`; `max_short_invested` | Strategy/group gross or directional invested limits. |
| `MaxLongExp`; `MaxShortExp`; `MinNetExp`, `MinNetExposure`; `MaxNetExp`, `MaxNetExposure` | `max_long_exposure`; `max_short_exposure`; `min_net_exposure`; `max_net_exposure` | Strategy/group directional or signed net exposure bounds. |
| `MaxExposure`, `MaxGrossExp` | `max_gross_exposure` | Strategy/group gross exposure limit. |
| `MaxNetInv`; `MinNetInv` | `max_net_invested`; `min_net_invested` | Strategy/group signed net invested bounds. |
| `MaxNewExp`; `MaxNewInv` | `max_new_exposure`; `max_new_invested` | Strategy/group selected-addition budgets per execution bar; reservations count even when unfilled or reduced by `QtyFinal`. |
| `MinFreeCash` | `min_free_cash` | Strategy/group minimum; Benchmark use is refused. |
| `MaxSymExp` | `max_symbol_exposure` | Strategy/group gross logical symbol investment; Combined includes opposing logical intentions. |
| `MaxCatExp`; `MaxCatInv` | `max_category_exposure`; `max_category_invested` | Gross strategy/group limit by frozen entry category, including category `0`. |

The importer preserves distinct scope rules: Benchmark currently accepts only
static `MaxInvested`; Combined `MaxSymExp` is a static non-negative percentage;
ordinary futures `MinFreeCash` uses signed collateral and candidate commission,
while other `MinFreeCash` forms retain the account-type and cash/reservation restrictions in the
[RTS field reference](../DSL_REFERENCE.md#imported-rts-strategy-and-statsgroup-limits).

## Authored futures fields

`futures_margin` uses the completed setup row and the sizing runtime context,
including `Side`. Its result is signed account-currency dollars per contract;
held and pending positions retain that frozen unit. `RTFuturesMargin` exposes
the scoped held total through imported `S.FuturesMargin`.

`roll_cost` uses the held-position exit context, including `Side`, watermarks
and held Shares/Contracts, at a proved roll boundary. Market and completed
statistics read the preceding actual completed source row. The result is total
position dollars, posted once without another quantity or PointValue scale.
`RTRollCosts` exposes authored closed-piece costs through imported `S.RollCosts`.
These fields retain the bounded core eligibility and live refusals documented
in [RealTest compatibility](../REALTEST_COMPATIBILITY.md).

## Notes

- This matrix now explicitly includes the bounded Phase-3 runtime-function slices: `HHV` / `LLV` normalize to `Highest` / `Lowest`, and `Highest` / `Lowest`, `SinceHigh` / `SinceLow`, `SinceTrue`, `CountTrue`, `TrueInRow`, `Avg` / `SMA` / `MA`, `StdDev`, and `Ref` may use runtime expressions in audited exit fallback contexts when the first argument is a matrix-backed series.
- `Ref` in this bounded slice is lookback-only. Negative offsets remain explicit rejects so fallback evaluation cannot introduce lookahead.
- No broader claim is implied for other dynamic runtime function families. Unsupported runtime function calls outside this audited slice should continue to fail explicitly rather than degrade into partial behavior.

- `fill_price` is field-specific. It is legal in active-position exit fields and `slippage`, and it is also legal inside `PositionSum(expr)` item scopes in audited pre-entry runtime fields. It remains illegal at top level in `entry_limit`, `quantity_expr`, `setup_skip`, and `max_setups`.
- The audited `S.*` subset is alias-only, not a second semantic family. `S.Equity`, `S.Cash`, `S.Positions`, `S.Pending`, `S.NetExp`, `S.LongExp`, `S.ShortExp`, and `S.GrossExp` inherit the meaning and field legality of `Equity`, `Cash`, `PosCount`, `PendingCount`, `NetExp`, `LongExp`, `ShortExp`, and `GrossExp` respectively. In active-position exit fields, `S.M2M`, `S.MAE`, `S.MFE`, `S.DDPct`, `S.DDDlr`, and `S.DDBars` likewise inherit the audited semantics of `StrategyM2M`, `StrategyMAE`, `StrategyMFE`, `StrategyDrawdownPct`, `StrategyDrawdownDlr`, and `StrategyDrawdownBars`. In runtime-evaluated fields, `S.BPY`, `S.BPQ`, `S.BPM`, and `S.BPW` inherit the audited semantics of the current test-stat period constants, while `S.Entries`, `S.Exits`, `S.Wins`, `S.Losses`, `S.WinPct`, `S.LossPct`, `S.WinPctAlloc`, and `S.LossPctAlloc` use prior completed stat-period values in allocator and other entry-related runtime fields and live current stat-period values in exit fields. `S.WinPct` and `S.LossPct` are summed net win/loss percentages over closed trades against trade position size, while `S.WinPctAlloc` and `S.LossPctAlloc` use strategy allocation at trade entry as the denominator.
- The trailing-watermark identifiers follow the audited exit-context contract only. They are not widened into allocator or pre-entry fields.
- `slippage` intentionally has a narrower contract than the exit fields. It gets fill context plus the exposure/count/cash subset of allocator state, but not `CorePnL`, strategy stat-period metrics, or the exit lifecycle metrics.
- `PositionSum(expr[, symbol])`, `SetupSum(expr[, symbol])`, and `OrderSum([expr[, symbol]])` have audited bounded contracts in the promoted entry fields. `TradeStatAvg/Min/Max/Sum` likewise have an audited closed-trade subset in runtime-evaluated fields via fallback AST evaluation.
- `Extern()` retains the one-argument dependency marker and typed flat-position gate. The additive two-argument runtime form resolves only static `@strategy`, `@StatsGroup`, or `@combined` scopes and only in the promoted field cohort; dynamic refs, nested contexts, and unsupported trade-lot state fail explicitly.
- No additional shipped runtime identifiers remain undocumented on this branch. Anything not listed in this matrix should be treated as unsupported until a future audited contract says otherwise.

## Import selection

`Import.ExcludeIf` remains unsupported. Native terminal-bar evaluation can select
an entire earlier history from future prices; it is refused before execution.
Local IncludeList/ExcludeList, Import date bounds, NoWeekends and daily RemoveLatest
are load-time admission controls. Their CSV support adds no runtime DSL fields.
