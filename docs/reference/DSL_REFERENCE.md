# DSL Expression Language Reference

Date: 2026-10-04
Status: current shipped DSL reference
Authority: single public authority for shipped Photon DSL syntax, support classes, and expression legality

PhotonTest's primary strategy authoring model uses **string expressions** on
`AdvancedStrategy` fields. The engine parses these expressions, computes
indicators, and evaluates entry/exit/order logic.

This document is the public authority for the shipped DSL surface.
Planning specs, status ledgers, completion reports, and migration guides may add rationale or governance context, but they do not override the shipped-language contract defined here.

## Support model

PhotonTest keeps three concepts separate in its public DSL contract:

| Concept | Allowed public values | Meaning |
|---------|------------------------|---------|
| Public support status | `First-class public support`, `Compatibility translation`, `Documented library recipe`, `Explicit reject with workaround` | What users should expect from the surfaced DSL behavior |
| Implementation backing | `Native-backed`, `External-backed`, `Custom-user-extension` | How the feature is implemented under the hood |
| Engine-path class | `Default-engine-and-live supported`, `Default-engine-only`, `Importer-translation-only` | Where the feature is allowed to run |

Author new strategies with canonical function calls such as `MA(20)`, `RSI(14)`, `HHV(H, 252)`,
and `ATR(14)`. Internal rewritten matrix names such as `ma_20`, `rsi_14`, and `highest_H_252`
remain valid runtime identities, but they are not the preferred public authoring surface.

Unless a row below says otherwise, the documented first-class functions in this reference are
`First-class public support`, use either `Native-backed` or `External-backed` implementations as noted,
and are `Default-engine-and-live supported` on the default Photon path.

## Strategy fields

### Required

| Field | Type | Description |
|-------|------|-------------|
| `name` | `str` | Unique strategy identifier |
| `side` | `str` | `"long"` or `"short"` |
| `entry_setup` | `str` | Boolean expression — when True, an entry signal fires |
| `exit_rule` | `str` | Boolean expression — when True, position is exited |

### Sizing & portfolio

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `position_mode` | `str` | `"orders"` | `"orders"` or signed desired-position `"target"` |
| `target_events` | `dict\|None` | `None` | Target mode: `{"next_open": formula, "this_close": formula}`, one owner trading at both events (Rust core only; live through the close route with `core: rust`; replaces `quantity_expr` and the timing). See [`TARGET_POSITION_MODE.md`](TARGET_POSITION_MODE.md#event-timed-targets) |
| `qty_type` | `str` | `"percent"` | Order mode: `"percent"` (of the sizing equity), `"fraction"` (of the cash: the account's, or the strategy's own with separate cash), `"shares"`, `"money"`; target mode also accepts `"weight"` and `"value"` |
| `quantity` | `float` | `0.2` | Position size (e.g. 0.2 = 20% of equity) |
| `max_positions` | `int` | `5` | Maximum concurrent positions |
| `max_setups` | `int\|str\|None` | `None` | Max entry orders per bar (None = max_positions) |
| `setup_score` | `str\|None` | `None` | Ranking expression — higher score enters first |
| `setup_skip` | `str\|None` | `None` | Boolean — skip this entry candidate when True |
| `quantity_expr` | `str\|None` | `None` | Dynamic position sizing expression |
| `exit_qty` | `str\|None` | `None` | Fraction of the current position closed by a rule exit; clamped to 0..1 |
| `exit_limit_qty` | `str\|None` | `None` | Fraction closed by an exit-limit fill; overrides `exit_qty` for that fill |
| `exit_stop_qty` | `str\|None` | `None` | Fraction closed by an exit-stop fill; overrides `exit_qty` for that fill |
| `entry_score` | `str\|None` | `None` | Post-allocation fill priority; higher values materialize first |
| `qty_final` | `str\|None` | `None` | Final entry-size replacement after normal sizing and allocation, in `qty_type` units like `quantity` (a percent strategy's QtyFinal is a fraction of the sizing equity), floored to the quantity step |
| `allocation` | `float` | `0` | Static initial sleeve weight; all-zero weights mean equal sleeves. This is not a daily allocation expression. |
| `allocation_basis` | `str\|None` | `None` | RealTest `Allocation` formula: the strategy's S.Alloc (percent base and `Equity`) is the account (`combined`), its own equity (`own`) or its fixed start (`start`) at the close before the fill bar, times `allocation_scale`; `None` keeps the default (the account, or the sleeve with `allocation`). See [RealTest compatibility](REALTEST_COMPATIBILITY.md#allocation-formulas). |
| `allocation_scale` | `float` | `1` | Positive factor on `allocation_basis` |
| `slippage` | `float\|str\|None` | `None` | Fixed amount or expression |

RealTest `ExitQty`, `ExitLimitQty`, and `ExitStopQty` are authored as absolute shares. The importer translates them to the fraction contract above using the live `position_shares`; Python-authored Photon strategies use fractions directly. RealTest `DynamicSizing: True` lowers to `position_mode="target"` with its explicit `Quantity` formula; with the PhotonTest fields `TargetNextOpen:` and `TargetThisClose:` (both or neither) it lowers to `target_events` instead (no `Quantity`, `EntryTime` or `ExitTime`), and `QtyType: Weight` to `qty_type="weight"` (a fraction, never divided by 100). The retired Photon-only `dynamic_sizing` field is rejected with a migration error. See [`TARGET_POSITION_MODE.md`](TARGET_POSITION_MODE.md). Static `StartPercent` with `Compounded: True` maps to isolated compounding sleeves. An `Allocation` of `Combined(S.Equity)`, `S.Equity` or `S.StartEquity`, optionally times or divided by a positive constant, imports as `allocation_basis`/`allocation_scale` (the documented default stays the default); these lowerable bases also support explicit `Compounded: False`. Other `Allocation` formulas and mixed per-strategy cash floors remain explicit import errors. Percent sizing and `Equity` read the account at the close of the bar before the fill bar (RealTest `S.Alloc`; see [RealTest compatibility](REALTEST_COMPATIBILITY.md#entry-sizing-base)).

### RTS Settings and TestData

Imported `.rts` Settings have a per-key applied/ignored/refused policy; unknown
keys and unmapped result-affecting controls are loader errors. Output/workflow
keys carry explicit ignored notes. Mode settings are separate block boundaries;
Settings and TestSettings apply in source order, with the last active declaration
winning even across repeated or misplaced blocks. Scan/Optimize/Order sections
are inactive in a direct test, with known controls ignored per key and unknown,
native-invalid or unsettled names refused. Native-rejected Ambiguity, QtyRound, Compounded and
PriceRound in Settings are import errors. TestData is preserved with an ignored note only when empty or
unreferenced by trading; trading dependencies are explicit errors naming the chain.
Dependencies follow authored Library calls and exclude comments and quoted literals;
unreferenced TestData dates remain metadata. Slash comments cannot change settings.
Native2 confirms known indented headers. Duplicate Data/Library names require
general Settings and active test AllowSameName permission; Parameters use the
last declaration regardless of the flag. Cross-namespace collisions remain errors.
When the two Parameters declarations come from different files (a book of `Include:` files), import and `-check`
add a warning naming both files. Strategy and Benchmark names are not namespaced: the same name defined in two
different files is an import error (inside one file the importer keeps its earlier behaviour). Books of sleeve
files: [Portfolio books guide](../guides/PORTFOLIO_BOOKS.md#15-books-of-sleeve-files).
Repeated settings import, audit and acknowledgement use the same merge.
See [Settings import policy](REALTEST_COMPATIBILITY.md#settings-import-policy-2026-10-03).
These rules apply to RTS import; Photon-native `.pts` Settings keep their contract.

`Settings Calendar: <name>` is a PhotonTest extension, not RealTest. It sets the engine option `calendar`
(`NYSE`, `XNYS`, `XLON`, ...), so period ends such as `EndOfWeek` see holidays. An unknown name is an import
error (also at `-check`). The same value also given as an engine option is fine; a different value is an error
naming both. Without the line nothing changes.

`Settings Dividends: True` is a PhotonTest extension, not RealTest. It sets the engine option
`corporate_action_policy="separate_actions"`: on each ex-date a long receives Shares x `dividend` and a short
pays it, where `dividend` is a data column with the cash per share on the ex-date row (build it with
`photontest.data_sources.dividends.dividend_cash`). `-check` refuses the setting when the DataFile has no
`dividend` column (an Import `EventListFile` supplies its own). `False` or no line changes nothing; `False`
cannot turn off an `EventListFile`'s dividends (an error). An engine option `corporate_action_policy="none"`
given with `Dividends: True` is an error.

### Imported RTS StratData (native evidence pending)

Imported RTS `StratData` has bounded, research-only support through the loop.
With `bar_core="auto"`, the compiled core uses its existing Unsupported route;
native parsing and timing remain unverified. See the [full formula and timing
contract](REALTEST_COMPATIBILITY.md#stratdata-f2-native-evidence-pending) and the
[consumer field matrix](dsl/DSL_FIELD_CONTEXT_MATRIX.md#imported-rts-stratdata-consumers-native-evidence-pending).

### RTS research compatibility fields

The normal RTS loader resolves named templates, local file bindings and
clocked Data definitions before invoking the shared engine. See
[RealTest compatibility](REALTEST_COMPATIBILITY.md) for exact boundaries and
native evidence limits.

| Field | Type | Omitted behavior | Contract |
| --- | --- | --- | --- |
| `qty_price` | `"order_price"`, `"fill_price"` or `None` | Sized at the order price | `"order_price"`: order-price sizing/fraction basis; `"fill_price"` (RTS `QtyPrice: FillPrice`): the entry is sized again at its fill price (not with `event_realism`); cash and PnL use actual fills |
| `qty_round` | nonnegative number or expression | Existing global rounding | Prepared step at setup; zero disables strategy rounding |
| `price_round` | nonnegative number or expression | Existing global rounding | Prepared step at order/fill rounding; explicit value overrides global step |
| `allow_no_volume` | boolean or `None` | Existing global policy | False blocks flat zero-volume bars; True still requires valid prices |
| `allow_missing_bar` | boolean or `None` | Existing routing | Explicit policy controls supported missing-bar routing; no fabricated quotes |

Price levels take optional directional `price_round_step_ge1` /
`price_round_step_lt1` first, then PriceRound last; final fill prices round after
slippage. A long limit 10.3 with global step .2 and PriceRound .25 becomes 10.25.
Explicit strategy rounding overrides the global step for that rounding stage;
missing historical TickSize is not inferred. See
[rounding contract](REALTEST_COMPATIBILITY.md#ambiguity-and-per-strategy-rounding).

Daily/Weekly/Monthly decisions aggregate the physical bars a symbol has in the
period; a missing first/last bar does not erase a partial period. A ThisClose
entry requires its execution bar, while close-time rule exits can use the period's
last observed close. Daily fill-day routing and Weekly target/price-order limits
are in [missing-bar rules](REALTEST_COMPATIBILITY.md#daily-entries-on-hourly-bars-when-a-symbol-lacks-bars)
and the imported execution edges below. These rules do not fabricate quotes.

These explicit strategy fields are research/backtest support, not live or
Python-protocol capability promotion. `Compounded: True` without StartPercent
uses combined equity. Static StartPercent retains the sleeve behavior above.
StatsGroup `MaxEntries` is a fill count, independent of MaxPositions and
pending-order capacity; see the compatibility reference for supported formulas.

### Imported RTS strategy and StatsGroup limits

The following admission limits are accepted on imported RTS strategies and
StatsGroups. They are import controls, not expression identifiers or new
Photon-authored `AdvancedStrategy` fields. Strategy limits lower to the
existing one-member group path; StatsGroup limits apply to the declared
membership, and `Combined` limits use the existing account-wide group.

| RTS field | Imported field | Contract |
| --- | --- | --- |
| `MaxPositions` | `max_positions` | Concurrent position count; a fractional value rounds half up. |
| `MaxNewPos` / `MaxNewPositions` | `max_new_positions` | New position count limit. |
| `MaxInvested` | `max_invested` | Gross invested value limit. |
| `MaxLongInv` / `MaxLongInvested`; `MaxShortInv` / `MaxShortInvested` | `max_long_invested`; `max_short_invested` | Directional invested-value limits. |
| `MaxLongExp`; `MaxShortExp` | `max_long_exposure`; `max_short_exposure` | Directional exposure limits. |
| `MinNetExp` / `MinNetExposure`; `MaxNetExp` / `MaxNetExposure` | `min_net_exposure`; `max_net_exposure` | Signed net exposure bounds, one-sided: a long is checked against the maximum only, a short against the minimum only (a trade that moves net back toward the band is never blocked or resized). |
| `MaxExposure` / `MaxGrossExp` | `max_gross_exposure` | Gross exposure limit. |
| `MaxNetInv`; `MinNetInv` | `max_net_invested`; `min_net_invested` | Signed net invested-value bounds. |
| `MaxNewExp`; `MaxNewInv` | `max_new_exposure`; `max_new_invested` | Selected-addition budget per execution bar, by exposure or invested value; reservations count even when unfilled or reduced by `QtyFinal`. |
| `MinFreeCash` | `min_free_cash` | Minimum free-cash floor; only the documented literal/parameter forms and supported account contexts import. |
| `MaxSymExp` | `max_symbol_exposure` | Gross logical symbol investment; `Combined: MaxSymExp` uses native gross semantics, including opposing strategy intentions. |
| `MaxCatExp`; `MaxCatInv` | `max_category_exposure`; `max_category_invested` | Gross exposure or invested-value limit for the frozen entry category, including category `0`. |

Static finite values and resolved parameters are supported for these limits;
unsupported runtime formulas and unsupported target/pyramid variants fail
import. Percentage-valued exposure caps use the RTS percentage scale; net
investment bounds are signed dollars. Ordinary futures `MinFreeCash` uses
signed collateral and candidate commission under its supported contract. With
`Reduce`, an admission may be reduced to satisfy applicable limits, but a
minimum bound is not waived merely because a candidate would reduce risk.
Boolean or numeric `Reduce` requires RealTest selection; enabling it with `sequential`,
`turns` or `global` raises a validation error. Imported RTS selects RealTest
automatically. The Python account `max_symbol_exposure` option also shrinks
entries with Reduce, retaining its signed netted-account interpretation;
RTS/StatsGroup `MaxSymExp` continues to count gross logical notional. Count
caps still skip. Numeric `Reduce: <dollars>` accepts finite non-negative literals
and resolved parameters; False/0 disables it. Only an entry actually shrunk by a
capacity cap is checked against the floor, after existing lot/QtyRound rounding,
using shares × constraint price × point value. Below-floor entries skip; equality
passes. Entries that fit at full size bypass the floor. True is a $1 floor, as
in RealTest. Floor semantics have native evidence pending in
`tests/fixtures/realtest_costs_caps/reduce_floor/`.
StatsGroup `MaxEntries` remains a separate filled-entry budget. Strategy
`MaxPerTurn` is a per-turn count: fractional values round half up, zero means
unlimited, and omission retains the native default of one. General
`MinFreeCash` formulas are refused. Benchmark imports currently accept only the
bounded `MaxInvested` case; other own cap forms, including `MinFreeCash`, are
refused.

### StatsGroup `Budget:` (PhotonTest extension)

`Budget: B` on a StatsGroup scales the sizing rule of each member to B percent. B is a number or a
`Parameters` name; it must be greater than 0. At import each member's `Quantity` (after its templates are
merged) becomes `(q) * (B / 100)`, so a script with Budget runs exactly like the same script with each
Quantity scaled by hand. This works the same for `QtyType` Percent, Value and Shares and for formula
quantities: a member trades B percent of the size its rule gives on its own.

Budget scales the authored sizing rule only. The rule keeps its compounding basis (Percent still sizes from
the book equity), its rounding and its caps. Budget does not reserve a shared pool of capital for the group,
and the group's caps (`MaxExposure`, `MaxPositions`, ...) and statistics stay as written, relative to the
whole book.

```text
StatsGroup: DipSleeve
    Using: DipA, DipB
    Budget: 40
```

Import errors: a strategy in two budgeted groups (one member can have one Budget; a group with caps only may
overlap), Budget on `Combined`, a formula or a value of 0 or less, a member with `StartPercent` or
`Allocation`, `QtyFinal`, `ExitQty`, `ExitLimitQty` or `ExitStopQty` (share counts Budget would not scale),
a member without an explicit `Quantity`, a Benchmark member, and a member that is not a Strategy (such as a
tracker name). Budgets that add up to more than 100 give a warning (a leveraged book is allowed). RealTest
has no Budget key.

### StatsGroup `Using: @Group` (PhotonTest extension)

In a StatsGroup's `Using` list, `@Name` stands for the members of the StatsGroup `Name`. The importer replaces
it with that group's strategies when it reads the script, so the rest of PhotonTest only sees plain names.
References may nest (`@Book` may name a group that itself uses `@Dips`); each strategy is listed once.

```text
StatsGroup: Dips
    Using: DipA, DipB
    MaxPositions: 4

StatsGroup: Book
    Using: @Dips, Trend
    MaxExposure: 80
```

Only the members are copied. The caps of the named group (`MaxPositions: 4` above) stay on that group and are
not applied to `Book`; a `Budget:` stays on its own group too. A strategy reached through `@` still counts as a
member for Budget, so a Budget on `Book` here is refused if `Dips` also has one (a strategy can have one Budget).
Import errors: an unknown group, `@Combined`, a group that references itself directly or through others, and a
reference to a group without `Using` members. RealTest has no `@` in StatsGroup `Using`.


### Strategy short forms `Default:`, `Hold:`, `Symbols:`, `Filter:` (PhotonTest extension)

Shorthand that the importer turns into plain RealTest items, so the rest of PhotonTest sees ordinary
strategies; a script with them runs exactly like its long form. `Default: Base` (a top-level line) gives every
Strategy and Benchmark without `Using:` the line `Using: Base`. `Hold: While X` becomes `EntrySetup: X` and
`ExitRule: not (X)`; `Hold: Overnight` becomes `ExitRule: 1` and `ExitTime: NextOpen` (inside the block, before
its template). After the template overlay, `Symbols: A 2, B 1` makes the EntrySetup `InSet(Symbol, $A, $B) and (E)`
and, with weights, the Quantity `(q) * IF(Symbol = $A, 2 / 3, 1 / 3)`; then `Filter: F` makes the EntrySetup
`(F) and (E)`. Rules, errors and an example: [RTS_LANGUAGE.md](../RTS_LANGUAGE.md#short-forms-photontest).

### Strategy `Ensemble:` and `Ensemble()` (PhotonTest extension)

The importer expands an `Ensemble` block into one ordinary strategy per combination of its axes: Parameters named
on an `Ensemble: N, Cut` line, or inline `Ensemble(a, b, ...)` calls (identical text is one axis). Each copy
(`block__N2_Cut10` or `block__2_10`) has the values written in and `Quantity` `(q) / count` after its templates
are merged; Data items that use an axis get one copy per value (`Pick__5`) at their own position; StatsGroups list
the copies and a StatsGroup named after the block holds them. The copies carry `RTSStrategy.ensemble` and the
parsed script lists the blocks in `RTSScript.ensembles`. A named axis is left out of `-optimize` parameters
(`{x}` on it is an error); `OptByStrategy`, Alone runs and `variant_source` keep or drop whole blocks. Rules,
errors and an example: [RTS_LANGUAGE.md](../RTS_LANGUAGE.md#ensembles-photontest).
### Imported RTS costs and dividend policy

RTS strategy `OpenSlip`, `CloseSlip`, `LimitSlip`, and `StopSlip` are optional
price-point expressions on the settled fill routes; zero and negative values
are meaningful, and non-finite results become zero. Close-qualified exits use
generic `Slippage`. `IgnoreDividends` must be a literal Boolean and suppresses
that strategy's separate dividend cash and trade P/L. `FeesList` is an RTS
data-file binding for dated account/strategy fees, not an expression field;
Benchmark-owned fee files are refused. Saved native controls cover the bounded
routes, while compounded native return reporting for `FeesList` remains an
explicitly partial-parity boundary. See [the compatibility reference](REALTEST_COMPATIBILITY.md#bounded-costs-and-capacity-ws_caps-2026-10-11).

### Imported account settings

RTS EndOfTestExits and UseAvailableBars map to the existing terminal/available-bar
options, with Boolean validation. MA(C,5) full/partial startup and terminal trade
costs are native-confirmed. Daily DaysPerYear supports literal 252/365, explicit
AccountType supports Margin, and the four interest settings accept literal zero.
Nonzero finite positive literals automatically select
`balances_v1`; they require shared cash, no StartPercent allocation and Compounded
True on every account strategy. MarginIntPct additionally requires explicit
AccountType Margin. CashIntPct -1 without RiskFreeRateSym maps to zero from the
isolated native no-reference-series case. Imported short partial-quantity/aggregate-
average-price cases remain errors. A Margin account (explicit, or the native default
when AccountType is omitted) borrows without a cash floor; an authored MinFreeCash there is an import error, since native
skips (or with Reduce shrinks) the entry that would breach it. Native CashSameDay/
CashNextDay skip oversized Reduce False orders where Photon clips; both remain errors.
Bare Cash and literal RiskFreeRate are native parse errors. Explicit zero DaysPerYear
and explicit hourly DaysPerYear remain errors for statistic-clock reasons; hourly
imports without DaysPerYear can accrue interest. Daily DaysPerYear 252/365 affects
statistic annualization only, not the 365.25 interest divisor. Seeded Random remains
an error. This bounded mapping does not claim complete account-model or native parity.
The existing `balances_v1` option now has the calendar-date behavior described in
[cost-realism options](#realtest-compat-cost-realism-options-ws3): this changes its
former per-bar semantics for Photon-native callers too. There is no switch back.
See [account-setting boundaries](REALTEST_COMPATIBILITY.md#account-setting-settlement-2026-10-04)
and the final native evidence.

`RiskFreeRateSym` accepts an imported symbol and extracts its annual-percent `C`
series before analysis-date filtering, retaining prior rates and removing that
symbol from trading data. Imported PhotonData reference-rate loading is refused
because it does not supply pre-start history; use complete CSV inputs or Python's
`risk_free_rate_series`. Provider loading without a reference rate is unchanged.
Group rate observations by calendar date in the run timezone (`timezone`, default
UTC), taking the last observation as that date's close. Account date D uses the
latest rate date strictly before D, frozen for all of D. `BarTimes: Start` labels
keep their calendar dates without availability conversion. The other
reference-rate rules are documented in the
[native-evidence-pending reference-rate contract](REALTEST_COMPATIBILITY.md#dated-reference-rate-interest-native-evidence-pending).

### Imported RealTest data inputs

Imported `MA(series,n)` counts the symbol's physical price bars, including across
gaps in other symbols' calendars. With `UseAvailableBars: True`, startup averages
`min(n, available physical bars)`; False or an omitted setting requires all n bars.
A missing expression value on a physical bar remains unavailable. The explicit available-bars form
`MA(series,min(BarNum,n))` retains its existing translation. MA lowering belongs to
the RTS importer; shared RealTest normalization and Photon-authored MA retain their
previous route. The legacy helper route was removed on 2026-11-16. Static symbol Extern evaluates imported MA on the source
symbol's history through the same kernel; a comparison with an unavailable MA is false
on a source price bar. Nested IsNan predicates remain valid Boolean availability tests.
Import `CSVDateFmt: MDY/DMY` controls CSV parsing; Import `DateInput` is a native error.
Settings DateInput with ISO bounds is ignored; slash-form test bounds remain refused.
Final native TestSettings probes retain DateInput/DateSym/NumBars but lose their
authored slash, symbolic or end-only dates. Missing/symbolic bounds and non-Daily
NumBars remain explicit errors; only the observed literal Daily window is supported.

Imported scoped `#DataValueFile` accepts Daily/intraday numeric fields and `Date,Symbol` or
`Date,Time,Symbol` CSV headers. A `.parquet` or `.pq` value file with the same long layout
is read and aligned the same way. Its Date may be text, a date or a naive timestamp;
timezone-aware timestamps are refused. Its fields must be number columns. A date or text
`DelistDate`, `Delist_Date`, `Currency` or `PointValue` column (any case) is left out of the
value fields; the importer reads it as delisting evidence when the file has a delisting date column. Reading parquet needs pyarrow:
`pip install 'photontest[parquet]'`. Delisting columns are read from both
kinds of value file. Separate Time is exact to the minute; subminute values
are refused to prevent native second-truncation lookahead. Timed values in Date are
refused too: native `dvf_hourly_combined_timestamp` discards their time. Date-only
records on intraday grids publish at next midnight or the first observed bar of a later
date, which proves the day complete; a last supplied mid-day bar is insufficient.
Daily producer grids retain their completed-day keys. Off-calendar and
out-of-lifecycle records are dropped; blank duplicate cells do not erase numeric values.
Fill is forward only, Pad fills empty physical slots with zero, and Fill wins over Pad.
Photon-authored Weekly/Monthly value files keep their closing-day keys: Align moves
in-lifecycle records to the next closing period; imported RTS refuses these clocks.
Supplied Daily data uses the completed-period broadcast. An unproven terminal session
keeps the last completed Daily value and its producer lags, instead of the native
current full Daily parent. Completed-only parent C/V and existing lagged parent C/MA
routes remain usable. Unlagged imported supplied-parent MA, including Data aliases,
retains its incomplete-terminal/native-warmup refusal; see
parent-consumer evidence.
The mixed raw/Align gap probes drop the aligned value in both declaration orders and
separate files containing both declared field names. Their CSV-column/file coupling
remains unresolved, so those aligned gap reads are refused; raw exact-date reads and
verified uniform alignment remain supported. See [the compatibility contract](REALTEST_COMPATIBILITY.md#import-and-shared-account-research-workflow)
and data settlement evidence.

<a id="imported-rts-execution-edges-batch-f-2026-10-04"></a>
### Imported RTS execution edges

Strategy MaxEntries lowers to a one-member StatsGroup fill limit, independently of
MaxSetups and MaxPositions. Shared/overlapping groups retain their existing caps.
Static QtyRound truncates imported absolute ExitQty/ExitLimitQty/ExitStopQty shares
before fraction conversion. Zero disables this rounding; omitted QtyRound is one.
Unscoped Shares in these exit fields refers to the current position; full residual exits
drain it. Decimal steps scale by their reciprocal before truncation; no tolerance
is added. Dynamic QtyRound with partial quantities refuses: early-entry native
controls retain the pre-change step, while late entries after the step becomes one
exit 12/12/6 for 11.5/11.5/residual requests. The capture/rounding rule remains
unsettled; the importer names this evidence rather than guessing a frozen step.
Self Extern(@Self,Shares) and single-strategy Combined(Shares) map to the current
position; wider scopes require an unavailable aggregate quantity and refuse.
Photon-native exit fractions stay unchanged.

Computed missing boolean values follow RealTest left-to-right short-circuit rules:
`false and missing` is 0, `missing and false` is missing, `true or missing`
is 1, `missing or true` is missing, and `not missing` is missing. This applies
to static, scalar and compiled runtime expressions. An unselected right-hand
assertion is not evaluated. A missing final EntrySetup or ExitRule result fires
no signal. A missing final SetupSkip or EntrySkip result skips the entry,
including scheduled-live decisions, as the pinned native skip control confirms. The literal-import
normalization rules below remain distinct from computed missing values.

Arithmetic, comparisons and `if()` follow the native controls in
`tests/fixtures/realtest_controls/w3_expr` in every evaluator: any value divided by
zero is 0; a comparison with a missing side is missing, and an infinite side compares
equal (`==`, `>=`, `<=` true; `!=`, `>`, `<` false); `if()` with a missing condition is
missing, while any other nonzero condition, infinity included, picks the first branch;
`abs()` of a missing value is missing. A cross-sectional filter or
`PositionSum`/`OrderSum` filter reads a missing value as false. Photon-only `//` and
`%` by zero stay missing. `min()`/`max()` still skip a missing operand: natively they
propagate missing bar data but skip an undefined `PrevExitStop`/`PrevExitLimit`, and
the evaluators cannot tell the two apart; Min/Max with an infinite operand is also
unsettled.

Imported direct IF(NaN,a,b) selects a, not NaN is zero, and leading literal word and/or
propagate NaN. Symbolic &, |, && and || refuse in RTS; Photon-native formulas keep
their syntax and semantics. Strategy and Library text is normalized as PhotonTest source.
These source rules run in the importer after shared syntax normalization; the shared
`normalize_expression(source="realtest")` entry point does not apply them. The legacy
helper route was removed on 2026-11-16.
Native followups
settle constant 0/0 as zero, right literal NaN with Boolean 0/1 operands as true,
and grouped (NaN) and 0/1 as 0/1. Boolean runtime self-difference division, literal-NaN
aliases and bare MA warmup Boolean conditions/aliases refuse where unavailable
provenance cannot be retained. Native4 nested constants now lower on both engines:
IF(NaN and 1,a,b) and not (NaN or 1) remain unavailable; grouped
IF((NaN) and 1,11,22) is 11 and not ((NaN) or 1) is zero. Other nested missing
conditions still refuse. Finite literal numeric OR selects the operand value
(5 or 7 is 5), while AND is Boolean (5 and 7 is 1). General runtime numeric
Boolean behavior remains unproved. Literal numeric OR with RHS NaN outside the
native 0/1 controls is a clear import error, including folded left operands.
Static nonfinite score
controls select +10; direct position-dependent SetupScore refuses and runtime
EntryScore remains on the loop through the existing eligibility gate.

Weekly market NextOpen executes on the first observed bar of the next week under
both AllowMissingBar values. Weekly ThisClose target reductions use the current
week's last observed close if its final symbol bar is missing; additions and the
new side of a reversal require an observed execution bar. Decision fields remain
at the original decision row. Held controls now support Weekly NextClose rule exits
at the following week's end and explicit ThisClose/NextClose limit/stop exits
qualified by the current week's last observed close. Zero levels make no order.
Weekly NextOpen target adjustments use the next week's first observed bar; target
NextClose remains a clear refusal because native held-position evidence is absent.
Daily/Weekly close queues retain their own clocks. See
[compatibility details](REALTEST_COMPATIBILITY.md#execution-edge-settlement-batch-f-2026-10-04)
and settlement findings.


### Strategy decision clock

The mixed intraday workflow uses separate source, test and strategy clocks. See
[MIXED_TIMEFRAME_BACKTESTS.md](MIXED_TIMEFRAME_BACKTESTS.md) for `decision_timeframe`,
RealTest `BarSize`, named sessions, independent Daily history, examples and current
compatibility limits. The subsection below records the original daily-grid clock
interface; its first-slice restrictions do not describe the entire mixed-clock path.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `bar_size` | `str \| None` | `None` | Not set: the data's timeframe. `daily` is a Daily clock (the same as `decision_timeframe: 1d`, also on intraday data); `weekly` or `monthly` is a completed-period calendar clock |

Weekly/monthly strategies calculate unqualified OHLCV, indicators, library formulas, and offsets
on completed strategy periods. Close decisions execute on the completed period's final base row;
`next_open` executes on the next available daily row. `BarsHeld` counts strategy decision bars,
while marks, cash, fees, caps, and portfolio equity remain daily. Target mode evaluates and adjusts
only on strategy decision rows. The first market-order slice
rejects stop/limit fields, `CalendarSym`, intraday input, quarterly/yearly clocks, and explicit
nested timeframe forms before execution. See
[`STRATEGY_CLOCKS.md`](STRATEGY_CLOCKS.md) for the alignment and incomplete-period contract.

Imported non-daily RealTest `BarSize` is labeled Photon-native: no native RealTest timing parity is
claimed without a frozen oracle for the exact case.

### Category capacity

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `category` | `str\|None` | `None` | Pure matrix expression resolving to a finite integer on each eligible setup |
| `max_same_cat` | `int\|None` | `None` | Per-strategy maximum for one nonzero category; `None` is unlimited and `0` rejects every categorized setup |

Category `0` is uncategorized and consumes no capacity. Negative integers are ordinary categories.
The value freezes when an entry is reserved and remains attached through pending and open states.
StatsGroups may declare `max_same_category` over their member strategies. See
[`CATEGORY_CAPS.md`](CATEGORY_CAPS.md) for lifecycle, compatibility, and refusal rules.
This zero-category rule is specific to slot-count `max_same_cat`; imported monetary
`MaxCatExp` and `MaxCatInv` treat category `0` as an ordinary category bucket.

### Order types

| Field | Type | Description |
|-------|------|-------------|
| `entry_limit` | `str\|None` | Limit entry price (buy below / sell above this price) |
| `entry_stop` | `str\|None` | Stop entry price (breakout entry above / below this price) |
| `exit_limit` | `str\|None` | Profit target (take-profit price expression) |
| `exit_stop` | `str\|None` | Stop loss price expression |

> **A NaN entry price means "no order" — NOT a market order.** When a strategy declares an
> `entry_limit` and/or `entry_stop`, a bar where that expression evaluates to `NaN` places **no
> order** for that bar (the engine does not silently fall back to a market entry). Market fallback
> applies only to a strategy with *no* entry-price field at all. To mix market and limit/stop entries
> in one strategy, use a **marketable limit** (a limit price that already crosses the open, so it
> fills at the open) or a **separate market-only strategy** — do not use `NaN` to mean "market".
>
> **Exactly 0 is not a price.** An entry stop or limit of exactly 0 is absent (native RealTest):
> with no other finite leg the entry is a market order sized at the decision close; beside a
> finite other leg it is ignored. A negative price is a literal order price. An `exit_stop` or `exit_limit`
> of exactly 0 places no exit order, so `IF(switch, level, 0)` turns a stop or target off.
>
> **Stop and limit together are a stop-limit order** (native RealTest): the stop triggers it,
> then it fills only within the limit. Triggered at the open, it fills at the open when the open is
> within the limit, else at the limit when the bar reaches it, else not at all. Triggered inside
> the bar, it fills at the stop when the stop is within the limit; with the limit beyond the stop
> the fill would need the bar's path after the trigger, so there is none (native skips it as
> ambiguous). A single-price entry (open or close only) fills at that price when both legs accept it.

### Working entry orders and limits (reservation contract)

An entry order is *placed* when the selection pass at its decision bar accepts it. A candidate whose
`entry_stop`/`entry_limit` is `NaN` (or not available) on its own decision row places no order: it
takes no slot and no money and is never retried in that pass. Every placed order holds a
*reservation* from that moment against each limit that applies to it:

| Limit | What the reservation holds |
|---|---|
| `max_positions` (strategy), StatsGroup and Combined `MaxPositions` | one slot |
| `max_same_symbol` (strategy, StatsGroup, Combined) | one same-symbol slot |
| account money caps (`MaxInvested`, long/short invested, net/gross exposure) | order price x the order's frozen shares (a market spill remainder at its position's fill price) |
| StatsGroup and exposure-group money caps | the order's frozen shares at the book's prices |
| category caps | one slot in the order's frozen category |

- **Fill.** A full fill turns the reservation into the position: the position is counted, the
  order no longer is; nothing is counted twice. A partial fill (volume spill) counts the filled
  part as the position and the working remainder keeps its money reservation until it fills, is
  cancelled or expires; the position and its remainder take one slot.
- **Release.** A reservation ends at a confirmed cancel or when the order expires (its bar, its
  `entry_order_days` bars, or its calendar days). An order that expires unfilled or is dropped at
  creation frees its reservations before that bar's `ThisClose` selection. After fills, intrabar
  exits and re-entry, the release pass re-ranks all `ThisClose` candidates, keeps earlier winners
  at their original size and queue position, frees displaced orders' reservations and queues
  new winners. An order of a `ThisClose` or `NextClose` strategy can
  still fill at the close, so it is never dead before it. A Daily order on an Hourly script dies
  at the session's last hour, so it frees its slot for that hour's `ThisClose` entries (F1b
  `q1_*_thisclose_vs_unfilled_limit`, `tc_*`).
- **Pass order.** A bar's ordinary orders (market, price and `NextClose`) rank before its
  `ThisClose` candidates, as native RealTest places them one pass earlier. Photon exhausts the
  ordinary cohort's selection turns before the `ThisClose` cohort, preserving strategy-score
  order within each and one running reservation book. Admission and sizing still use the
  existing causal bar context; expiry releases reservations only when the owning bar ends.
- **Opening exits.** A `NextOpen` exit, or a prior close's exit, frees its slot for the orders
  that fill at that open; an intraday stop or limit exit does not free a slot for that bar's
  orders. An exit decided at a bar's close never frees a slot earlier than that close.
- **No retry, no carry.** A candidate rejected by a limit is not retried in the same pass, and a
  rejected or expired order is not carried to a later bar.
- **`MaxEntries`** is a filled-entry budget: only fills count.
- **Cash and pyramid adds.** On a cash account (free cash may not go negative) a fill is cut to
  the account's cash at the fill price, frozen RealTest-selector sizes included. A pyramid add
  decided at the close counts the working orders, spill remainders and the `ThisClose` orders
  queued before it in the money caps, each at its order price.
- **Causality.** No rule reads whether an order will fill later: an order is dead only once its
  last bar's prices showed no fill. RealTest frees a Daily order on an Hourly script from the
  start of the day when the whole Daily bar shows it will not fill; Photon keeps the reservation
  until the order fills or expires (for `ThisClose` entries, until its last hour's close).
- **Volume remainders** (`volume_overflow="spill"`, Photon only; native RealTest has no partial
  fills) never expire, so a working remainder is never dead and keeps its reservation.

### Variables

| Field | Type | Description |
|-------|------|-------------|
| `vars` | `dict[str,str]\|None` | Text macros substituted before parsing (e.g. `{"lookback": "20"}`) |

---

## Expression syntax

### Operators

| Category | Operators | Example |
|----------|-----------|---------|
| Boolean | `and` `or` `not` (or `&` `\|` `~`) | `C > MA(20) and RSI(14) < 30` |
| Comparison | `>` `<` `>=` `<=` `==` `!=` | `C >= HHV(H, 20)[1]` |
| Arithmetic | `+` `-` `*` `**` `/` `//` `%` `MOD` | `fill_price * 1.05` |
| Unary | `-` `+` | `-RSI(14)` |
| Grouping | `( )` | `(C > MA(20)) & (ROC(5) > 0)` |

RealTest's case-insensitive infix `MOD` has the same precedence as `*` and `/`,
evaluated left to right. It preserves the dividend's sign: `-7 MOD 3` is `-1`,
`7 MOD -3` is `1`, and `7.5 MOD 2` is `1.5`. The existing `%` operator keeps its
Python remainder semantics (`-7 % 3` is `2`). Native receipt: `tt_rules/mod`.

### Lookback offset `[n]`

Access a value `n` bars ago. Applied to variables, function results, or parenthesized expressions.

```
C[1]                    # yesterday's close
MA(20)[1]               # moving average one bar ago (avoids lookahead)
HHV(H, 252)[1]          # 252-day high, lagged (critical for breakout strategies)
(C - MA(20))[1]         # spread one bar ago
```

**Gotcha:** `[0]` = current bar, `[1]` = 1 bar ago. For breakout levels, always
lag: `HHV(H, 20)[1]`, not `HHV(H, 20)` (which includes today = lookahead).

### Comments

Expressions support single-line and multi-line comments (ignored by the parser).

```
RSI(2) < 10          // buy extreme dips
& C > MA(C, 200)     // only in uptrend

/* Multi-line comment:
   This strategy combines short-term MR
   with long-term trend filtering */
& bars_held < 5
```

> **Note:** `#` is **not** a comment character — it's the cross-sectional prefix (`#rank()`).
> **Note:** `//` is dual-purpose for backward compatibility. If the text to the right continues as a valid expression, it parses as floor division. Otherwise the parser treats the remainder of the line as a single-line comment.

### Special constants

| Name | Value |
|------|-------|
| `true` / `false` | Boolean constants |
| `nan` | Not-a-number (float) |
| `inf` | Infinity |

---

### Imported RTS language subset

Imported RTS supports bounded source constants, native one-based `Symbol` and
`$SYM`/`$$SYM` literals, static `SymRef`, numeric-terminal `?Symbol` chains and
callable Library `Arg1`–`Arg9`. Captured Library arguments keep the caller's bar
and symbol; ordinary field legality still applies after expansion. General
runtime strings, dynamic symbol selectors and unsupported captures fail by name.

RTS `Month`, `Year` and `Week` use the expression's owning clock; native Week
values remain unverified. `Range`/`R` means `H-L`, `WAvg` aliases WMA, `PctChg`
aliases ROC, and `Contracts` uses the existing Shares context. Literal-window
RTS `Sum` uses physical-bar startup: strict zero prefix or available prefix sums
according to UseAvailableBars. Runtime/alias counts retain their existing route.
Ordinary Photon expressions keep their existing bindings and indicator rules.
See [RealTest compatibility](REALTEST_COMPATIBILITY.md#lang1-imported-language-subset-2026-10-11)
for evidence, refusals and native gaps.

## Built-in functions

Ordinary scalar helpers are available in expression fields that accept their
inputs. Stateful compatibility helpers have the narrower field and argument
contract called out below.

| Function | Description | Example |
|----------|-------------|---------|
| `if(cond, a, b)` | Conditional (also `IIF`) | `if(C > MA(20), 1, 0)` |
| `min(a, b, ...)` | Minimum of values | `min(O, C[1])` |
| `max(a, b, ...)` | Maximum of values | `max(H, H[1])` |
| `clamp(x, lo, hi)` | Clamp into inclusive bounds; a missing `x`, `lo` or `hi` gives missing | `clamp(RSI(14), 0, 100)` |
| `nz(x)` / `nz(x, replacement)` | Replace `NaN` with `0` or a fallback value | `nz(C[1], C)` |
| `abs(x)` | Absolute value | `abs(C - MA(20))` |
| `round(x, n)` | Round to n decimals | `round(RSI(14), 0)` |
| `sqrt(x)` | Square root | `sqrt(ATR(14))` |
| `log(x)` | Natural logarithm | `log(C / C[1])` |
| `pow(x, y)` or `x ** y` | Power | `(C / MA(20)) ** 2` |
| `sqr(x)` | Square, `x * x`. **Not** RealTest `Sqr`, which is a square root; RealTest-sourced formulas (RTS import, `source="realtest"`) lower `Sqr` to `sqrt` | `sqr(C / C[1] - 1)` |
| `isnan(x)` | 1 when `x` is missing, else 0 | `isnan(C[250])` |
| `sin(x)`, `cos(x)`, `tan(x)` | Trigonometry in radians (imported RealTest `Sine/Cosine/Tangent` use degrees) | `sin(C / C[1])` |
| `asin(x)`, `acos(x)`, `atan(x)` | Inverse trigonometry in radians; also `arcsin/arccos/arctan`; outside `[-1, 1]` `asin`/`acos` give missing | `atan(ROC(C, 20))` |
| `tanh(x)` | Hyperbolic tangent | `tanh(ROC(C, 20) / 10)` |
| `logit(p)` | Log-odds `log(p / (1 - p))`; `p` of 0 or 1 gives an infinite value, outside `[0, 1]` missing | `logit(0.6)` |
| `Cross(a, b)` | True when `a` crosses above `b` on this bar | `Cross(C, MA(50))` |
| `Ref(series, n)` | Lookback reference helper in the audited runtime fallback slice only; `n` must be a non-negative integer | `Ref(C, 5)` |
| `Top(series, n, window)` | Nth largest value inside the lookback window | `Top(C, 2, 20)` |
| `WhenTrue(condition_series, value_series, window?)` | Value from the most recent bar where the condition series was true | `WhenTrue(entry_signal, C, 50)` |
| `SumSince(condition_series, value_series, window?)` | Running sum of the value series since the condition series most recently became true | `SumSince(entry_signal, V, 20)` |
| `BarsSince(cond, window?)` | Bars since the condition was last true | `BarsSince(Cross(C, MA(50)), 100)` |
| `Peak(series, pct, nth)` | Causal zigzag peak; confirms only after the reversal threshold is observed | `Peak(C, 5, 1)` |
| `Trough(series, pct, nth)` | Causal zigzag trough; same confirmation rule as `Peak` | `Trough(C, 5, 1)` |
| `UntilTrue(condition_series, window?)` | Forward-looking bars until the condition series becomes true; backtest-only and rejected in live. Use `SinceTrue()` / `BarsSince()` for portable strategies. | `UntilTrue(exit_signal, 20)` |

Notes:

- Prefer ordinary `series[n]` lookbacks for standard historical access. `Ref(series, n)` is a bounded compatibility helper on this branch, not a broader forward-looking or cross-context runtime indirection feature.
- Photon-authored `Top`, `WhenTrue`, `SumSince`, `UntilTrue`, `Peak`, `PeakBars`, `Trough`, and `TroughBars` are executable only in `exit_rule`, `exit_limit`, and `exit_stop`. Their series inputs must be simple matrix-backed variables; inline expressions such as `WhenTrue(C > MA(20), C, 50)` are rejected rather than evaluated with different semantics. Imported RTS uses the separate bounded translations below.

### Imported RTS numeric functions

Native Batch C translations are source-specific; they do not redefine the
Photon-authored functions above. Arbitrary numeric input expressions can be
prepared in Data/Library and consumed by loop/core strategy fields. Rolling
controls must be literal integers after parameter substitution; dynamic windows
and unsupported runtime contexts remain errors.

| Imported function | Meaning and accepted shape |
|---|---|
| `Sine(x)`, `Cosine(x)`, `Tangent(x)` | Degrees; Photon `sin/cos/tan` retain radians. |
| `Exp(x)`, `Sign(x)`, `MaxN(n,a,b,...)` | Exponential, sign, nth largest value including duplicate ties. |
| `Rescale(x,a,b,c,d[,bounded])`, `NoNan(x[,replacement])` | Linear rescaling with optional clipping; NaN replacement defaults to 0. |
| `Select(cond,value,...[,default])`, `Switch(key,key1,value1,...[,default])` | First matching pair; omitted default is NaN. |
| `InSet(value,...)`, `Item("name")` | Numeric membership or folded constant case-insensitive strings; Item resolves a numeric variable. `Item("Factor{#}",2)` resolves Factor2; dynamic strings are refused. |
| `NthOfMonth(weekday,n)`, `Days(yyyymmdd,yyyymmdd)` | Calendar weekday occurrence (Monday 1 through Sunday 7; negative ordinal counts from month end); signed calendar days. |
| `SumSince(cond,value[,count[,nth]])` | Excludes the selected trigger; no match or immediate trigger gives 0. Literal count 0/all history only for nth 1, using a causal running segment sum with linear panel work; positive count and positive nth supported. A NaN after a trigger persists until the next trigger resets the segment. Unbounded nth 2 errors natively. |
| `Top(value,digits)` | Leading digits of the truncated nonnegative integer; literal positive digits. Negative values and tested Top(1234567890,4/10) error natively and are refused. |
| `DateDay(date)`, `DateMonth(date)` | Numeric YYYYMMDD day/month components. |
| `Find`, `Length`, `Match`, `ToNum` | Constant strings only, folded to numbers. Find is case-insensitive and 1-based, missing 0; Match supports `?`/`*`; ToNum leading numeric prefix or positive numeric occurrence, no number=0. |
| `Left/Right/Mid/GetField/Replace/ToLower/ToUpper/Format` | Constant chains must end in a numeric consumer. Mid start 0/1 selects first character; GetField is 1-based. Format supports constant `{#n}`, n=0..12, numeric values. No runtime strings. |
| `WhenTrue(cond,value[,count[,nth]])` | Backward match including current bar; count 0 means full past; default nth 1; positive nth only. |
| `Peak/PeakBars/Trough/TroughBars(expr,pct[,nth])` | Confirmed zigzag; pct 10 means 10%, pct .1 means 0.1%; bars measured from latest tied extremum. |
| `Product(expr,n)`, `Sequence(n,cond1,cond2,...)` | Full finite product window; ordered conditions on distinct bars within a full window. |
| `Rank(expr,n)`, `PercentRank(expr,n)` | Current time-series rank, highest 1 with best tied rank; PercentRank 0–100, n=1 returns 1. |
| `RankN(rank,expr,n)`, `PercentRankN(percentile,expr,n)` | Nth largest value; percentile value on 0–100 scale. |
| `YInt/Slope/LinReg/StdErr(expr[,x],n)`, `Skewness(expr,n)` | Regression X defaults to 0..n−1; StdErr divides residual square sum by n−2; population skewness. |
| `CountTrue(cond[,n])`, `Cross(a,b)` | Count uses available startup bars; omitted/zero n is cumulative. Cross needs current and previous inputs, first bar NaN. |
| `SigSpike(n)`, `HVOL(n,ppy)` | Percent ROC divided by prior-n ROC population deviation; log-return volatility annualized with explicit positive ppy. |
| `TradeStatAvg/Min/Max/Sum/StdDev(expr[,count[,symbol]])` | Existing trading-context reducers, with imported empty history yielding NaN. Current mapped numeric trade fields only; T.Points is refused. The symbol argument keeps the trades on the symbol with that index (`Symbol`: the evaluating one; truncated; missing reads 0), on the Python loop and Rust (the bar core hands it to the loop). |
| `T.DateIn`, `T.DateOut` | The trade's entry / exit date as a number yyyymmdd (RealTest guide 11744, 11748), also in a TradeStat item: the bar's date on the calendar `EntryDate` reads (intraday too); NaN before the first closed trade. Before row 44 (2026-12-14) Python read the grid row number and Rust refused them. Data with integer bar dates refuses them. |

Native-error source paths remain refused: Date, DateYear, date-looking ToDate
and FormatDate; digit-free invalid ToDate text returns 0. Dynamic strings and
standalone string results are refused. The exact 12 native-error cases are in
the settlement.
KAMA, AEMA/AESD, RRSI initialization, ICDF, market-calendar Days,
#OnePerDate/#SlowCalc and Random/RandomSeed remain unreplicated/refused.
Imported RsiF uses the native stored/inline rules pinned by
`tests/fixtures/realtest_controls/tt_rules/a_nested` and `a_rsif_price`:
stored calls seed from the first finite input and start at its nth value;
inline calls retain unavailable values until their precision window clears.
Stored zero-loss RsiF returns 100; inline returns 0. Built-in RSI retains its
separate startup and zero-loss rules.
Imported `#OnePerSym` refuses bar-dependent arguments throughout Data/Library,
effective strategy fields (including templates), and StatsGroup/Combined
controls, following bare and callable aliases transitively. Bar-independent
forms remain accepted. Other supported cross-sectional operators reduce only
the current date row, including explicitly supplied grouping/filter inputs.
The unbounded SumSince accumulator preserves all saved native split values
exactly; general floating-point inputs can differ from a repeated NumPy pairwise
reduction because additions now follow bar order.
DateBars uses future observations in the native split cases and stays refused;
Days with lagged dates has unsupported finite native startup values before
history exists and is refused. Forward UntilTrue and negative occurrences remain
refused. See [function settlement](REALTEST_COMPATIBILITY.md#imported-function-catalogue-native-settlement-2026-10-03)
for bounded evidence, existing Sum startup and This scope.

### Backtest-only functions

- `UntilTrue(cond, window?)` is intentionally backtest-only because it scans forward for a future firing bar. Live validation rejects it. For portable rules, use `SinceTrue()` / `BarsSince()` or a causal session helper such as `BarsLeft`.

Not shipped on this branch:

- `random()` / `Random(seed)` are not part of the public DSL. If you need stochastic inputs, precompute them in data or Python. Any future Photon DSL addition would be backtest-only and would need deterministic seeding plus an explicit live reject path.

---

## Indicator functions

These are rewritten to precomputed indicator names at compile time. All are
**case-insensitive** and auto-computed from OHLCV data.

This section summarizes the current public indicator families. The accepted normalized semantics for
these families are documented here at a high level, while the deeper per-family authority remains in
`docs/reference/dsl/DSL_INDICATOR_COVERAGE_MATRIX.md`.

### Moving averages

| Function | Canonical name | Description |
|----------|---------------|-------------|
| `MA(C, 20)` or `MA(20)` | `ma_20` | Simple moving average |
| `EMA(C, 20)` or `EMA(20)` | `ema_20` | Exponential moving average |
| `WMA(C, 20)` or `WMA(20)` | `wma_20` | Weighted moving average |
| `DEMA(C, 20)` or `DEMA(20)` | `dema_20` | Double EMA |
| `TEMA(C, 20)` or `TEMA(20)` | `tema_20` | Triple EMA |
| `VWMA(C, 20)` or `VWMA(20)` | `vwma_20` | Volume-weighted MA |
| `MA(V, 20)` | `ma_volume_20` | Volume moving average |
| `MA(V*C, 20)` | `ma_dollar_20` | Dollar-volume moving average |

**Available-bar variants** (no NaN warmup — uses `min(BarNum, n)` lookback):

| Function | Canonical name |
|----------|---------------|
| `MA(C, min(BarNum, 20))` | `ma_20_avail` |
| `MA(V, min(BarNum, 20))` | `ma_volume_20_avail` |
| `MA(V*C, min(BarNum, 20))` | `ma_dollar_20_avail` |

**Shorthand** (no parentheses): `MA20`, `EMA10`, `RSI14`, `ATR7`, `ROC30`, `ADX14`, `CCI20`.

### Oscillators & momentum

| Function | Canonical name | Description |
|----------|---------------|-------------|
| `RSI(14)` or `RSI(C, 14)` | `rsi_14` | Relative Strength Index |
| `ROC(5)` or `ROC(C, 5)` | `roc_5` | Rate of Change (%) |
| `CCI(14)` or `CCI(C, 14)` | `cci_14` | Commodity Channel Index |
| `ADX(14)` | `adx_14` | Average Directional Index |
| `PDI(14)` | `di_plus_14` | +DI (positive directional) |
| `MDI(14)` | `di_minus_14` | -DI (negative directional) |
| `STOC(14, 3)` | `stoc_14_3` | Stochastic oscillator |
| `OBV(14)` | `obv_14` | On-Balance Volume |

### Volume & money flow

| Function | Canonical name | Description |
|----------|---------------|-------------|
| `ADL()` | `adl` | Accumulation/Distribution Line |
| `CMF(20)` | `cmf_20` | Chaikin Money Flow |
| `PVT()` | `pvt` | Price-Volume Trend |
| `EOM(14)` | `eom_14` | Ease of Movement |
| `VO(12, 26)` | `vo_12_26` | Volume oscillator |
| `ChaikinOsc(3, 10)` | `chaikinosc_3_10` | Chaikin oscillator |

### Helper-derived price indicators

| Function | Canonical name | Description |
|----------|---------------|-------------|
| `KER(10)` or `KER(C, 10)` | `ker_10` | Kaufman Efficiency Ratio over close |
| `ATHC()` | `athc` | All-time high close carried forward each bar |

### Volatility

| Function | Canonical name | Description |
|----------|---------------|-------------|
| `ATR(14)` or `AvgTR(14)` | `atr_14` | Average True Range |
| `StdDev(C, 20)` | `stddev_C_20` | Standard deviation |
| `BBTOP(20, 2)` | `bbtop_20_2` | Bollinger upper band |
| `BBMID(20, 2)` | `bbmid_20_2` | Bollinger middle band |
| `BBBOT(20, 2)` | `bbbot_20_2` | Bollinger lower band |
| `BBPct(20, 2)` | `bbpct_20_2` | Bollinger %B |
| `BBWidth(20, 2)` | `bbwidth_20_2` | Bollinger bandwidth |

### Extremes & lookback

| Function | Canonical name | Description |
|----------|---------------|-------------|
| `Highest(H, 20)` or `HHV(H, 20)` | `highest_H_20` | Highest high over N bars |
| `Lowest(L, 20)` or `LLV(L, 20)` | `lowest_L_20` | Lowest low over N bars |
| `SinceHigh(252)` or `SinceHigh(H, 252)` | `since_high_252` | Bars since N-period high |
| `SinceLow(252)` or `SinceLow(L, 252)` | `since_low_252` | Bars since N-period low |
| `HighestBars(20)` or `HighestBars(H, 20)` | — | Bars since the most recent highest value in the lookback window |
| `LowestBars(20)` or `LowestBars(L, 20)` | — | Bars since the most recent lowest value in the lookback window |

`HighestBars` / `LowestBars` return `0` when the current bar sets the extreme, `1` when the prior bar is the most recent extreme, and so on. Ties resolve to the most recent matching bar within the window.

Any OHLCV base works: `Highest(C, 50)` → `highest_C_50`.

### Trend & regression

| Function | Canonical name | Description |
|----------|---------------|-------------|
| `MACD(12, 26)` | `macd_12_26` | MACD line |
| `MACDS(12, 26, 9)` | `macds_12_26_9` | MACD signal line |
| `MACDH(12, 26, 9)` | `macdh_12_26_9` | MACD histogram |
| `Slope(C, 20)` | `slope_C_20` | Linear regression slope |
| `LinReg(C, 20)` | `linreg_C_20` | Linear regression value |
| `Correl(C, V, 20)` | `correl_C_V_20` | Correlation |
| `Median(C, 20)` | `median_C_20` | Rolling median |

`Median`, `Slope`, `LinReg` and the other indicators the run reads only from a prepared column take a bare price field (`C`, `O`, `H`, `L`, `V`) as their series, not a formula or another item: `Median(C * V, 125)` is refused by the run and by `photontest -check` (code `expr.indicator_source`). `PercentRankN(50, x, n)` is the median of any series `x`.

### Counting & streaks

| Function | Canonical name | Description |
|----------|---------------|-------------|
| `Sum(C, 20)` | `sum_C_20` | Rolling sum |
| `PercentRank(C, 252)` | `percentrank_C_252` | Percentile rank |
| `CountTrue(C < C[1], 5)` | `down_days_5` | Count of down days |
| `CountTrue(C > C[1], 5)` | `up_days_5` | Count of up days |
| `TrueInRow(C < C[1], 5)` | `down_days_in_row_5` | Consecutive down days |
| `TrueInRow(C > C[1], 5)` | `up_days_in_row_5` | Consecutive up days |

### Expanded moving averages and smoothing

| Function | Accepted semantics | Notes |
|----------|--------------------|-------|
| `RMA(C, 14)` | Wilder's moving average over close or any supported series | Same smoothing family used by RSI and ATR |
| `HMA(C, 20)` | Hull moving average | `HAvg` is the legacy RealTest spelling |
| `KAMA(C, 30)` | Kaufman adaptive moving average | Library-backed first-class family |
| `AEMA(C, 20)` | Adaptive EMA | First-class public family |
| `ZLEMA(C, 20)` | Zero-lag EMA | First-class public family |

### Expanded oscillators, trend, and momentum

| Function | Accepted semantics | Notes |
|----------|--------------------|-------|
| `RSIF(expr, 14)` | Wilder RSI over an arbitrary expression instead of implicit close | First-class alias in the RSI family |
| `RRSI(14, target)` | Reverse RSI target price needed to reach the requested RSI value | First-class reverse-Wilder helper |
| `WILLR(14)` | Williams %R over high/low/close | First-class public family |
| `CMO(14)` | Chande Momentum Oscillator | First-class public family |
| `TSI(slow, fast[, signal])` | True Strength Index | First-class public family |
| `TRIX(length[, signal])` | Triple exponential rate of change | First-class public family |
| `PPO(fast, slow[, signal])` | Percentage Price Oscillator | First-class public family |
| `UO(fast, medium, slow)` | Ultimate Oscillator | First-class public family |
| `CRSI(3, 2, 100)` | Connors RSI normalized to the documented three-parameter form | Library-backed first-class family |
| `SAR(0.02, 0.2)` | Parabolic SAR over the current symbol's high/low/close | `SarF` is the legacy RT spelling |
| `SuperTrend(length, multiplier)` | SuperTrend family with canonical period/multiplier naming | Value family; use documented field naming when needed |
| `STOCHRSI(14, 14, 3)` | Stochastic RSI | First-class public family |
| `MFI(14)` | Money Flow Index over OHLCV | Library-backed first-class family |

### Expanded volatility, channel, and band families

| Function | Accepted semantics | Notes |
|----------|--------------------|-------|
| `TR()` or `TrueRange()` | Bar true range from current high/low/previous close | First-class no-arg aliases |
| `Variance(C, 20)` | Rolling variance over the series | First-class public family |
| `ESD(C, 20)` | Exponential standard deviation over the series | First-class public family |
| `AESD(C, 20)` | Adaptive exponential standard deviation over the series | First-class public family |
| `ChaikinVol(10)` | Chaikin volatility | First-class public family |
| `KCTOP(20, 2)` / `KCBOT(20, 2)` / `KCMID(20, 2)` | Keltner channel upper/lower/mid outputs | `KBTop` / `KBBot` are legacy RT spellings |
| `HVOL(20)` | Annualized log-return volatility | First-class public family |
| `NATR(14)` | Normalized average true range | First-class public family |
| `DCTOP(20)` / `DCBOT(20)` / `DCMID(20)` | Donchian upper/lower/mid channel outputs | First-class public family |
| `BBTrend(20, 50, 2)` | Bollinger trend spread family over close | First-class public family |
| `BBTopF(expr, period, mult)` / `BBBotF(expr, period, mult)` | Filtered Bollinger top/bottom over arbitrary static expressions | First-class post-process families |
| `BBPctF(expr, period, mult)` / `BBWidthF(expr, period, mult)` | Filtered Bollinger percent/width over arbitrary static expressions | First-class post-process families |
| `BBTrendF(expr, fast, slow, mult)` | Filtered Bollinger trend over arbitrary static expressions | First-class post-process family |

### Expanded statistics, ranking, and scalar families

| Function | Accepted semantics | Notes |
|----------|--------------------|-------|
| `VolRank(20)` or `VolRank(V, 20)` | Rolling volume percentile rank over the requested window | Distinct from a full-universe `VolRank` you define in the Library or supply as data |
| `PercentRankN(pctl, expr, count)` | Rank-threshold helper over a static inner expression | Analysis rewrite family |
| `Beta(series, benchmark, n)` | Rolling beta over two aligned series | Base-pair and static-expression forms are supported |
| `RankN(rank, expr, n)` | Nth ranked value over the lookback window | First-class statistics family |
| `RSquared(series, n)` | Rolling R-squared | First-class statistics family |
| `Spearman(a, b, n)` | Rolling Spearman rank correlation | Supports base-pair and static-expression forms |
| `CorrelAvg(filter, expr, n)` and related universe correlation functions | Correlation against a prepared symbol filter | Runtime `SetupScore` filters such as `IsOrder or Shares > 0` are refused; `GreedyScoring` remains unsupported |
| `Skewness(series, n)` | Rolling skewness | First-class statistics family |
| `Kurtosis(series, n)` | Rolling kurtosis | First-class statistics family |
| `StdErr(series, n)` or `StdErr(series, x_series, n)` | Standard error over one series or paired regression inputs | First-class statistics family |
| `SumSQ(series, n)` | Rolling sum of squares | First-class statistics family |
| `CDF(value)` / `ICDF(value)` | Standard normal CDF and inverse CDF | Scalar/vector helper families |
| `MinN(n, value1, value2, ...)` | Nth smallest scalar or row-wise value | Scalar/vector helper family |

> [!WARNING]
> **VolRank name collision:** Photon `VolRank(n)` is a rolling time-series indicator, while bare `VolRank` in many RealTest scripts is a cross-sectional Library value. Do not treat them as equivalent. Define the RealTest form explicitly:
>
> ```text
> Library:
>     VolRank: #rank MA(V*C, n)
> ```
>
> Then reference bare `VolRank` from strategy expressions. The importer and `rt-audit` emit this lowering when they see bare `VolRank` without that Library definition.

---

## Bar context variables

These are available in all expression fields and auto-computed per bar.

| Variable | Type | Description |
|----------|------|-------------|
| `O`, `H`, `L`, `C`, `V` | float | Current bar's OHLCV |
| `BarNum` | int | Bar number (1-based) |
| `BarDate` | int | Date as YYYYMMDD integer |
| `DayOfWeek` | int | 1=Monday ... 5=Friday |
| `DateMonth` | int | Month (1-12) |
| `EndOfDay` | bool | 1 on the scheduled final bar of the active session under the configured timeframe/session contract, 0 otherwise |
| `EndOfMonth` | bool | Last bar of the month |
| `TradingDayOfMonth` | int | Trading day number within the month: 1 on the month's first session, the same on every bar of a session |
| `TradingDaysLeftInMonth` | int | Scheduled trading days left in the month after the current session: 0 on the month's last session, the same on every bar of a session |
| `EndOfQuarter` | bool | Last bar of the quarter |
| `SessionBarNum` | int | Bar number within current session |

`TradingDaysLeftInMonth` counts the schedule `EndOfMonth` uses: the declared exchange `calendar`'s sessions
(holidays excluded), else Monday to Friday (every day for `market='crypto'`). It never looks at later bars, so a
missing bar does not change it, and `EndOfMonth == (TradingDaysLeftInMonth == 0)` on daily bars (on intraday bars
`EndOfMonth` is 1 only on the session's last bar). Where a declared schedule stops before the month ends the
count is unknown: NaN, and `EndOfMonth` is 0 there. `TradingDayOfMonth` counts the sessions seen so far this month
(on a declared calendar clock, the scheduled sessions). Where a run refuses `EndOfMonth` for want of declared
session boundaries ("requires declared calendar boundaries"), it refuses `TradingDaysLeftInMonth` too. Read
through `Weekly()`, `EndOfMonth` follows the next observed week while `TradingDaysLeftInMonth` keeps the Monday to
Friday schedule, so the two can differ in a week that ends on a month-end holiday. A data column of the same name
keeps its own values on both cores.

Month-to-date return, on daily data only (one bar per session): `C / C[TradingDayOfMonth] - 1` divides by the
last close of the previous month. On intraday bars `[k]` counts bars, not sessions, so this form is wrong there.

### Additional calendar and session helpers

| Variable / Function | Type | Description |
|---------------------|------|-------------|
| `PeriodSelected` | bool | True when the current bar is inside the active `analysis_start` / `analysis_end` window (or direct `start_date` / `end_date` aliases) |
| `DateBars` | int | Scheduled total bars in the current active session under the configured timeframe, market/session template, and optional `bars_per_session` override |
| `BarsLeft` | int | Scheduled bars remaining in the current active session after the current bar, under the configured timeframe, market/session template, and optional `bars_per_session` override |
| `EndOfWeek` | bool | True on the last bar of the ISO week |
| `EndOfYear` | bool | True on the last bar of the calendar year |
| `NthOfMonth(n)` | bool | True on the nth trading day of the current month |

### Per-bar exit context

> ⚠️ `entry_price` is NOT a valid DSL identifier.  
> Use `fill_price` instead — it is available in active-position `exit_*` expressions and `slippage`; see the field-context matrix for the exact contract.
> `fill_price` is NOT available in `entry_setup` or `entry_limit`.

Available in `exit_rule`, `exit_stop`, `exit_limit`, and exit-side `slippage`:

| Variable | Type | Description |
|----------|------|-------------|
| `fill_price` | float | Entry fill price of current position |
| `bars_held` | int | Bars since entry |
| `position_shares` | float | Absolute active position size |
| `is_exit` | bool | `True` in exit-side fill evaluation, `False` in entry-side fill evaluation |
| `high_since_entry` | float | Highest `H` seen since entry |
| `low_since_entry` | float | Lowest `L` seen since entry |
| `close_high_since_entry` | float | Highest `C` seen since entry |
| `close_low_since_entry` | float | Lowest `C` seen since entry |

The close watermarks contain only completed closes from the entry bar onward.
For an open or intraday entry they are `NaN` until that bar closes; for a close-time
entry they start at that close, excluding fill costs. Intraday stop/limit formulas
see prior completed closes, including attached exits on the entry bar; close-time
exit rules can see the newly completed close. Existing prior-bar formula timing
and close-entry phase ordering still apply. The high/low watermarks retain their
fill anchors and intratrade range updates, including the close-entry exclusions.

Exit-only lifecycle variables available in `exit_rule`, `exit_stop`, and `exit_limit`:

| Variable | Type | Description |
|----------|------|-------------|
| `StrategyEquity` | float | Live per-strategy equity scalar |
| `OwnEquity` | float | The strategy's own equity (RealTest `S.Equity` in a formula): its open positions at the formula bar's close plus its realized P&L, net of its commission, from AccountSize in one account without strategy allocations, else from its sleeve start. Also legal in `quantity_expr`, `qty_final`, `strategy_score`, `entry_skip` and `entry_score` |
| `AccountEquity` | float | The account (RealTest `Combined(S.Equity)` in a formula): cash plus every open position at the formula bar's close. Also legal in `quantity_expr`, `qty_final`, `strategy_score`, `entry_skip` and `entry_score` |
| `StrategyDrawdown` | float | Live per-strategy drawdown scalar |
| `t_profit` | float | Last-trade realized return ratio |
| `t_bars_held` | float | Last-trade holding-period scalar |
| `exit_num` | float | Number of partial exits already taken on the active position |
| `fill_qty` | float | Original fill quantity for the active trade |
| `unrealized_pnl` | float | Live mark-to-market PnL using the formula-bar close and formula-visible `fill_price` |
| `unrealized_pct` | float | Live signed return ratio on the same basis as `unrealized_pnl`; `0.05` means `+5%` |
| `mae` | float | Running maximum adverse excursion scalar for the active trade |
| `mfe` | float | Running maximum favorable excursion scalar for the active trade |

Compatibility aliases accepted in exit context:

- `highest_since_entry` -> `high_since_entry`
- `lowest_since_entry` -> `low_since_entry`
- `trailing_high` / `trail_high` -> `high_since_entry`
- `trailing_low` / `trail_low` -> `low_since_entry`

Use the `*_since_entry` names in docs and newly authored strategies. For trailing stops, prefer expressions such as `exit_stop="high_since_entry - 2 * atr_14"` instead of the older `HHV(..., bars_held+1)` workaround.

Allocator-only runtime identifiers such as `NetExp`, `PendingCount`, `Equity`, and `Cash` are legal in `setup_skip`, `max_setups`, and `quantity_expr`, but `fill_price`, `bars_held`, trailing-watermark variables, and exit-only lifecycle variables such as `unrealized_pnl` are intentionally not legal there. The authoritative per-field contract lives in `docs/reference/dsl/DSL_FIELD_CONTEXT_MATRIX.md`.

### Portfolio variables (S.*)

Supported today as a bounded audited alias set. These names inherit the same field legality as the underlying canonical runtime identifiers, so they are not universally legal in every expression field.

| Variable | Description |
|----------|-------------|
| `S.Equity` | Alias for `Equity` (RTS import maps a script's `S.Equity` to `OwnEquity` and `Combined(S.Equity)` to `AccountEquity`; see [RealTest compatibility](REALTEST_COMPATIBILITY.md#own-and-account-equity-in-formulas)) |
| `S.Cash` | Alias for `Cash` |
| `S.Positions` | Alias for `PosCount` |
| `S.Pending` | Alias for `PendingCount` |
| `S.NetExp` | Alias for `NetExp` |
| `S.LongExp` | Alias for `LongExp` |
| `S.ShortExp` | Alias for `ShortExp` |
| `S.GrossExp` | Alias for `GrossExp` |
| `S.M2M` | Alias for `StrategyM2M` in active-position exit fields |
| `S.MAE` | Alias for `StrategyMAE` in active-position exit fields |
| `S.MFE` | Alias for `StrategyMFE` in active-position exit fields |
| `S.DDPct` | Alias for `StrategyDrawdownPct` in active-position exit fields |
| `S.DDDlr` | Alias for `StrategyDrawdownDlr` in active-position exit fields |
| `S.DDBars` | Alias for `StrategyDrawdownBars` in active-position exit fields |
| `S.BPY` | Alias for `StrategyBarsPerYear` in runtime-evaluated fields |
| `S.BPQ` | Alias for `StrategyBarsPerQuarter` in runtime-evaluated fields |
| `S.BPM` | Alias for `StrategyBarsPerMonth` in runtime-evaluated fields |
| `S.BPW` | Alias for `StrategyBarsPerWeek` in runtime-evaluated fields |
| `S.Entries` | Alias for `StrategyEntries` in runtime-evaluated fields |
| `S.Exits` | Alias for `StrategyExits` in runtime-evaluated fields |
| `S.Wins` | Alias for `StrategyWins` in runtime-evaluated fields |
| `S.Losses` | Alias for `StrategyLosses` in runtime-evaluated fields |
| `S.WinPct` | Alias for `StrategyWinPct` in runtime-evaluated fields |
| `S.LossPct` | Alias for `StrategyLossPct` in runtime-evaluated fields |
| `S.WinPctAlloc` | Alias for `StrategyWinPctAlloc` in runtime-evaluated fields |
| `S.LossPctAlloc` | Alias for `StrategyLossPctAlloc` in runtime-evaluated fields |

Unsupported on this branch:

- Broader strategy-state aliases beyond the audited subset listed above. Treat the audited subset above as the intended public boundary on this branch.
- Imported `DaysHeld` and `S.NumPos` are refused because RealTest 2.0.99.22 rejects them at parse time. Photon-authored behavior is unchanged.

Notes:

- `S.Entries` and `S.Exits` are stat-period counts. In allocator and other entry-related runtime fields they expose the prior completed stat period; in exit fields they expose the live current stat period.
- `S.Wins`, `S.Losses`, `S.WinPct`, `S.LossPct`, `S.WinPctAlloc`, and `S.LossPctAlloc` follow the same timing split. Entry-related runtime fields see the prior completed stat period. Exit fields see the live current stat period. `S.WinPct` and `S.LossPct` are summed net win/loss percentages over closed trades, measured against trade position size. `S.WinPctAlloc` and `S.LossPctAlloc` use strategy allocation at trade entry as the denominator.

#### Imported RTS runtime-stat subset

Imported RTS also supports this source-specific set in the audited trading fields. These meanings
do not change Photon-authored aliases. See [RealTest compatibility](REALTEST_COMPATIBILITY.md#source-specific-runtime-statistics-and-holding-time-2026-10-04)
for the native evidence and limits.

| Imported name | Meaning |
|---|---|
| `S.Number` | Daily statistic-period count since test start, including on hourly data. A nonnegative literal `[n]` offset reads prior periods and is NaN before enough history; other statistic history is limited to the bare [1] forms below. |
| `S.StartEquity` | Initial strategy allocation; with default allocation and no `StartPercent`, this is the account. |
| `S.Exposure` | Live absolute market value divided by current `S.Alloc`; a missing formula-bar close uses the same executed-entry-price fallback as AccountEquity. Existing held-price validation remains enforced. |
| `S.WinAmt`, `S.LossAmt` | Closed-piece net P&L grouped by sign; partial and flat exits count as closed pieces. |
| `S.Entries`, `S.Exits`, `S.Wins`, `S.Losses` | Daily statistic-period counts. `Exits` counts closed pieces; wins and losses classify net P&L. |
| `S.WinPct`, `S.LossPct`, `S.WinPctAlloc`, `S.LossPctAlloc` | Sums of closed-piece returns classified by net P&L. `WinPct` sums positive fractional returns, not a win rate; loss percentages are positive magnitudes. The `Alloc` forms use allocation at entry. |
| `S.NetPct`, `S.TWEQ` | Bounded source reads; raw trading-field `NetPct` is zero, while TWEQ is read from the prior completed period. |
| `S.Compounded` | Imported native reporting flag. Own strategies retain independent flags; StatsGroup/Combined OR their members, excluding Benchmarks from Combined. |
| `S.FuturesMargin` | Live signed held contracts × entry-frozen per-contract FuturesMargin. Own, Extern, groups, Combined and completed history are supported on Daily/hourly clocks; Combined excludes Benchmarks. |
| `S.RollCosts` | Authored roll dollars allocated to closed pieces in the completed Daily period. Own, Extern, groups and Combined exclude analytic owners as applicable. Legacy-only supplied roll records contribute zero. |
| `S.DDPct`, `S.DDDlr`, `S.DDBars`, `S.MaxDDPct`, `S.MaxDDDlr`, `S.MaxDDBars` | Imported statistic/drawdown reads use the prior completed period. The existing Photon-authored drawdown aliases keep their current live-position meaning. |
| `Extern(@Group, S.DDPct)` and the other equity statistics | Over a StatsGroup of two or more strategies: the account statistics of the group's own P&L (its non-tracker members' summed period profit, the account's allocation and compounding). A one-strategy group reads its member's. PhotonTest extension (docs/PHOTONTEST_AND_REALTEST.md). |
| `StdDev(S.NetPct, n)` | Population standard deviation of the scope's `S.NetPct[1]` ... `S.NetPct[n]` (own, `Combined(...)`, `Extern(@Strategy or @Group, ...)`); `n` a constant from 2 to 2000; NaN until `n` bars have completed. PhotonTest extension. |

External deposits and withdrawals do not contribute to isolated-strategy statistic returns;
fees and other trading costs still do. Empty scopes have zero trade-period statistics. Scoped
exit rules accept the supported bare previous statistics through the same runtime-name contract.
Ordinary Combined excludes isolated Benchmark members, including compounding validation.
`EntryDate`/`RTBarDate` require calendar dates; integer bar fixtures cannot read calendar values.
StatsGroup cap expressions cannot use source RT/calendar names without a strategy-field context.

Daily period fields other than `S.Number`, `S.StartEquity`, `S.Exposure`, `S.FuturesMargin`, `S.RollCosts`, and `S.WinAmt` are refused on
intraday trading data. Intraday WinAmt accumulates only already closed pieces in the current
completion-date statistic period (native4 Quantity 151 after a 150 profitable close).
Intraday RollCosts totals already closed authored pieces for that Daily period.
Completed roll formulas exclude exits after their source row, including later exits
on the same calendar date.
Imported `S.FreeCash` is explicitly refused for own, Extern, Combined and historical
forms because its ordinary scoped formula timing has no settled runtime
mapping. FUT2 settles an internal futures cash-floor/interest view without
admitting that public field. Final native2 own/Extern/Combined trade-value hooks agree on shared-account
pre-fill cash, exclude short proceeds and allow negative cash for a leveraged long;
they do not establish ordinary-field timing, interest ownership or futures collateral.
`S.RiskFreeRate` runtime exposure remains refused. Dated reference-rate accounting
is supported under the bounded, native-evidence-pending rules in
[account-setting settlement](REALTEST_COMPATIBILITY.md#dated-reference-rate-interest-native-evidence-pending).
The current bounded reads do not claim all account carry, default-allocation, or compounding
shapes match numerically.

For imported calendar holding recipes, `Days(EntryDate, BarDate)` gives signed calendar days,
including weekends and holidays; a partial exit retains the original entry date. Midnight labels
on hourly Start/End values retain their calendar date. `DaysHeld` remains a clear source refusal.

The existing Daily RTS `BarDate` date-context refusal remains; Daily calendar checks use
transplanted engine predicates. Multi-member StatsGroup WinAmt/Exits are additive and supported.
Multi-member runtime TWEQ/drawdown history remains refused; Daily report groups instead
combine member profit before accumulating drawdown. Imported Daily TWEQ is dollar-valued
when `S.Compounded` is false and a return factor when true, including fixed-start allocation.
The importer detects native quantity/allocation dependencies through Library calls and
templates; `Item` preserves the native inference boundary, and inactive syntactic equity
branches still count. Explicit flags override this inference without rewriting Quantity.
Drawdown carries its separately proven allocation dependency: an explicit equity-based
Allocation can use peak-based DD even with a false flag. Fixed allocation with a false flag
uses start-equity DD; a true flag accumulates time-weighted returns.
Daily reporting uses calendar CAR/AAR from first fill to test end, with the native default
six-decimal years intermediate. Fees affect profit/TWEQ; external cash flows do not.
Owner-fee `DDDlr`/`MaxDDDlr` remains a named refusal because its native fee control disagrees
with net-equity dollar DD. Intraday results keep their per-bar RealTest accounting; metrics roll
it up to sessions with each session's intraday high in the drawdown peak, as the intraday testlist
(native `intraday_reports` controls).
See [runtime statistics and holding time](REALTEST_COMPATIBILITY.md#source-specific-runtime-statistics-and-holding-time-2026-10-04).
Source-statistic ExitQty/ExitStopQty/ExitLimitQty uses the same AST evaluator as trading rules
in both engines. Bare [1] WinAmt/WinPct/Exits/Entries/NetPct/TWEQ now
read the preceding completed daily period through existing records, counts and statistic slots;
no history arrays are added. Extern/Combined retain scope. Other/deeper and wrapped-expression
offsets remain clear errors, including DDPct[1]; the Daily compounding support does not add
drawdown history arrays.
Saved native TWEQ observations establish six-decimal precision only; Photon retains float64
accumulation. Native storage/read/output rounding and precision-sensitive sizing remain unverified.
Entries[1] is supported, but the native ThisClose same-bar reentry recipe retains the existing
execution limitation. TestScan outputs are preserved and ignored by a Photon backtest.
Dependencies on Equity, FreeCash, Alloc, StartEquity and default/noncompounded TWEQ
produce warnings because minimal native controls export no scan; explicitly compounded
scoped TWEQ has a successful native scan control. These warnings do not refuse an
otherwise supported trading field. Trading-field FreeCash remains refused; supported Daily
default/noncompounded TWEQ is no longer refused. The intraday restriction also covers a declared hourly series
with only one row per day. Wrapped statistic offsets share the same history restriction.

#### OwnEquity and AccountEquity

`Equity` / `S.Alloc` is the strategy's allocation base from the close before its
fill bar. `OwnEquity` is AccountSize plus that strategy's own net P&L without
StartPercent, or its sleeve equity with StartPercent. `AccountEquity` is the live
account equity. Own/account formula reads include already processed fills/exits
and marks at the formula bar; they do not take `allocation_scale`.
Imported `S.Equity` and `Combined(S.Equity)` map to these names outside Allocation.
Intraday imported reads are refused because native reads later closes; entry
setups also cannot read runtime account state. See
[own/account native evidence](REALTEST_COMPATIBILITY.md#own-and-account-equity-in-formulas).

### Selector Snapshot Outputs

Photon ships a bounded public selector-output alias family for selector-first workflows.

These aliases are ordinary DSL variables, but they bind scope-locally to the owning strategy selector or explicitly named shared selector scope.

| Alias | Meaning |
|------|---------|
| `EligibleToday` | Frozen boolean eligibility for the current session after the documented selector freeze |
| `SelectionScore` | Frozen selector score for the current session |
| `SelectionRank` | Frozen per-scope selector rank for the current session |
| `SelectedToday` | Frozen selected-symbol-day gate for the current session |
| `EligiblePrevSession` | Fail-closed carried boolean eligibility from the previous authoritative session for the same selector scope |
| `SelectionScorePrevSession` | Fail-closed carried selector score from the previous authoritative session for the same selector scope |
| `SelectionRankPrevSession` | Fail-closed carried selector rank from the previous authoritative session for the same selector scope |
| `SelectedPrevSession` | Fail-closed carried selected-symbol-day gate from the previous authoritative session for the same selector scope |

Notes:

- Photon does not expose one global unscoped `SelectedToday`-style matrix for the whole portfolio. Selector outputs stay strategy-local by default unless a named shared selector scope is configured explicitly.
- Today-scoped aliases become visible at the documented freeze row and remain frozen through the rest of that session.
- Previous-session aliases become visible from the target session open and carry selection state only. They do not imply fill carry, position carry, or execution-aware authority.
- Previous-session carry fails closed when no authoritative source session exists. Boolean aliases resolve to `False`, numeric aliases resolve to `NaN`, and the detailed reason remains in selector snapshot artifacts or canonical live planned-provenance payloads.

### Extern()

`Extern()` is intentionally cohort-bounded on this branch rather than one universal runtime feature.

| Form | Where it is supported | Meaning |
|------|-----------------------|---------|
| `Extern(strategy_name)` | Photon core: `entry_setup`, `setup_score`, `setup_skip`, `quantity_expr`; promoted live fields are listed below | Dependency marker only. It declares allocator ordering against another strategy and is stripped to a neutral constant in the compiled expression. |
| `Extern(@strategy, Shares = 0)` | Photon core: `entry_setup`; promoted live gate fields are listed below | Bounded cross-strategy gate against sleeve state. RealTest's single `=` spelling is accepted and normalized. |
| `Extern(SYMBOL, expr)` | Library/preprocessing plus the promoted live cohort below | Evaluate market-data `expr` in the referenced symbol context. Photon core strategy compilation still requires a precomputed matrix; the live allocator has its own bounded runtime snapshot evaluator. |

Promoted live expression fields `entry_setup`, `setup_score`, `setup_skip`, `quantity_expr`, `exit_rule`, `entry_limit`, `entry_stop`, `exit_limit`, `exit_stop`, `limit_extra` retain their previously tested Extern cohorts. The generic
validator serves both the research and live surfaces, so final acceptance is owned by
the selected compiler/allocator rather than inferred from validation alone.

Bounded live-safe gate fields `entry_setup`, `setup_skip`, `quantity_expr`, `exit_rule`, `entry_limit`, `entry_stop`, `exit_limit`, `exit_stop` evaluate the named flat-sleeve gate. Quoted simple symbol forms normalize to the same symbol identity as bare-token forms. Missing symbol resolves to `NaN` rather than crashing. Cross-symbol `Extern(SYMBOL, expr)` on non-promoted surfaces such as `limit_extra` remains unsupported.

Compatibility note: Cross-symbol `Extern(SYMBOL, expr)` on non-promoted surfaces such as `limit_extra`. Use a promoted live field or precompute the research matrix.

Unsupported on this branch:

- Wider cross-strategy runtime intrinsics such as `Extern(@strategy, FillPrice)`, `Extern(@strategy, BarsHeld)`, or `Extern(@strategy, S.M2M)`.
- Position or strategy runtime state inside a cross-symbol snapshot, such as `Extern(SPY, bars_held > 0)`, `Extern(SPY, fill_price > 0)`, or `Extern(SPY, S.M2M > 0)`. Keep the runtime predicate outside `Extern(SYMBOL, expr)`; the inner expression sees referenced-symbol market-data series only.
- Cross-symbol `Extern(SYMBOL, expr)` in Photon core strategy fields. Precompute the series in the library layer, or use the explicitly promoted live cohort.
- Nested `Extern()` and cross-aggregation inside `Extern()`.

If you need a cross-symbol research regime series, precompute it in the library layer first. Broader cross-strategy runtime-state reads remain explicit rejects outside the named live gate cohort.

### Combined()

`Combined(expr)` is retained only around supported portfolio aggregate guards in
`setup_skip`, `quantity_expr`, and `max_setups`, for example
`Combined(PositionSum(fill_price) > Equity)`. `Combined(S.M2M)` and other
selected-strategy-state forms are not executable in new Photon core/import workflows and
are rejected by audit and compilation. A historical reconciliation profile has one
explicit legacy escape hatch for its frozen `Combined(x) -> x` approximation; ordinary
product workflows do not. They are not general aliases for local strategy state.

### ta.* namespace

The `ta.*` namespace is a public beta, external-backed indicator surface implemented through `pandas_ta_classic` (the maintained, numpy-2-compatible fork) on the default Photon path. It is loaded via `photontest._pandas_ta_compat.load_pandas_ta()`; the legacy `pandas_ta` package is no longer used. Install the `pandas-ta-classic` dependency (declared in `pyproject.toml`) to enable `ta.*`.

Supported contract highlights:

- `ta.name(...)` calls are parsed, normalized into canonical request identities, and materialized through the normal shared-indicator cache.
- Multi-output calls use stable Photon-side field names, for example `ta.kc(20, 1.5).upper`, `ta.macd(12, 26, 9).signal`, and `ta.squeeze(20, 2, 1.5).on`.
- Timeframe-wrapped inferred-input forms normalize to one request identity. `Daily(ta.rsi(14))` and `ta.rsi(Daily(C), 14)` resolve to the same cached request.
- `Extern(SYMBOL, ta.*)` is legal in the library/preprocessing layer and follows the same symbol-broadcast contract as any other legal library expression.
- Volume-dependent `ta.*` indicators return all-`NaN` on symbols with no valid non-zero volume history instead of silently substituting zeros.
- Forward-looking `ta.*` options are rejected. This branch does not expose lookahead/backfill-style `ta.*` modes.
- In live mode the engine recomputes the full `ta.*` series and reads the last value; there is no separate custom streaming-state contract for `ta.*`.
- `ta.cdl_pattern(...)` currently exposes the validated native `inside` pattern directly on the public path. Broader candle patterns require TA-Lib and fail clearly when TA-Lib is not installed.

Notes:

- First-class Photon indicators remain the canonical contract when both forms exist. `RSI(14)` and `ta.rsi(14)` are both valid, but exact numerical identity is not promised unless the spec says so explicitly.
- Prefer first-class indicators when Photon already ships them natively and use `ta.*` for the external-backed long tail.

---

## Cross-sectional aggregations (#)

Operate across all symbols on the same bar. Use the `#` prefix.

| Function | Description | Example |
|----------|-------------|---------|
| `#rank(expr)` | Cross-sectional rank (1=highest, N=lowest) | `#rank(roc_5)` |
| `#sum(expr)` | Sum across all symbols | `#sum(C > ma_20)` |
| `#avg(expr)` | Average across all symbols | `#avg(rsi_14)` |
| `#count(expr)` | Count of symbols where expr has a value (not NaN), as in RealTest; a false comparison still counts. To count where a condition is true, use `#sum(cond)` | `#count(C)` |
| `#median(expr)` | Cross-sectional median value | `#median(C / ma_20)` |
| `#std(expr)` | Cross-sectional standard deviation | `#std(C - O)` |
| `#pctrank(expr)` | Cross-sectional percentile rank (0-100, highest = best) | `#pctrank(roc_20)` |
| `#zscore(expr)` | Cross-sectional z-score with safe zero-variance handling | `#zscore(C / ma_20)` |
| `#percentile(expr, p)` | Cross-sectional percentile value | `#percentile(C, 50)` |
| `#percentile(expr, filter, p)` | Filtered cross-sectional percentile value | `#percentile(C, C > ma_20, 75)` |
| `#denserank(expr)` | Cross-sectional dense rank (no gaps; 1 = worst, max = best) | `#denserank(roc_20)` |
| `#highest(expr)` | Cross-sectional maximum value | `#highest(C / ma_20)` |
| `#lowest(expr)` | Cross-sectional minimum value | `#lowest(C / ma_20)` |
| `#oneperdate(expr)` | Per-date selection mask; keep exactly one symbol per bar based on the truthy scoring expression | `#oneperdate(#rank(roc_20))` |
| `#onepersym(expr)` | Per-symbol selection mask across dates; keep exactly one bar per symbol based on the truthy scoring expression | `#onepersym(C == Lowest(C, 20))` |
| `#bysect(expr)` | Apply a primary cross-sectional function independently inside each sector bucket | `#bysect(#rank(roc_20))` |
| `#byindu(expr)` | Apply a primary cross-sectional function independently inside each industry bucket | `#byindu(#rank(roc_20))` |

**Example:** Only enter the top 3 by momentum:
```
entry_setup = "C > ma_20 and #rank(roc_5) <= 3"
```

`#rank(expr)` returns integer ranks from 1 through the number of finite
symbols, with 1 highest. In default mode, ties receive their average rank. In
realtest mode, ties are broken deterministically by symbol order. Symbols whose
value is NaN remain NaN; use `#pctrank` when a percentile rank is required.
`#pctrank(expr, filter)` with an explicit filter runs on the Python engine (the Rust core refuses it): give
excluded symbols NaN instead, `#pctrank(If(Cond, x, NaN))`, to keep it on the Rust core.

To rank a subset of symbols in imported RTS, give the others NaN:
`#Rank IF(Cond, x, NaN)`. Symbols outside `Cond` stay unranked and the rest are
ranked 1..n among themselves, on the Python, Numba and Rust cores alike. This is
an idiom, not a keyword. The fake-score form `#Rank IF(Cond, x, -1)` ranks the
excluded symbols last instead, so `Rank <= k` can pick excluded symbols when
fewer than k pass `Cond`. Native RealTest check pending for the NaN form
(`tests/test_rts_rank_nan_idiom.py`).

Imported `#DenseRank` instead uses 1=highest; imported `#PercentRank` keeps the
ordinal tie ordering of `#Rank` (highest=100). Imported grouping tags accept
either ordering, for example `#Count #ByCII C` or `#ByCII #Count C`. Supply
`group/group_code`, `market/market_code`, `econ/economic_sector`, `cii/cii_code`,
`list_num/listnum`, `industry/indu/gics_industry`, or `sector/sect/gics_sector`
for their respective tags. Classification IDs retain float64 cache precision
and compare exactly; absent metadata is a named error. Native positive
classification/provider and overlapping-list parity remain unproved. Imported
`#OnePerSym C` (including transitive bare/callable bar references) is a
native-invalid import error in definitions, effective strategy fields and
StatsGroup/Combined controls; use bar-independent expressions. The
Photon-authored selection forms in the table retain their existing behavior.

---

## Common patterns

### Momentum long

```python
AdvancedStrategy(
    name="momentum",
    side="long",
    entry_setup="C > MA(C, 20) and ROC(5) > 0",
    exit_rule="C < MA(C, 20) or bars_held >= 10",
    setup_score="ROC(5)",           # higher momentum enters first
    max_positions=5,
    qty_type="percent",
    quantity=0.2,
)
```

### Mean reversion with stop loss

```python
AdvancedStrategy(
    name="mr_oversold",
    side="long",
    entry_setup="RSI(2) < 15",
    exit_rule="RSI(2) > 50 or bars_held >= 10",
    exit_stop="fill_price * 0.92",  # 8% stop loss
    setup_score="-RSI(2)",          # most oversold first
    max_positions=3,
)
```

### Breakout with limit entry

```python
AdvancedStrategy(
    name="breakout",
    side="long",
    entry_setup="C > Highest(H, 20)[1]",     # new 20-day high (lagged!)
    entry_limit="Highest(H, 20)[1] * 1.001",  # buy just above breakout level
    exit_rule="C < MA(C, 10) or bars_held >= 20",
    exit_stop="fill_price * 0.95",
    max_positions=5,
)
```

### Short strategy

```python
AdvancedStrategy(
    name="short_overbought",
    side="short",
    entry_setup="RSI(14) > 80 and C > MA(C, 50)",
    exit_rule="RSI(14) < 45 or bars_held >= 5",
    exit_stop="fill_price * 1.05",  # 5% stop (above entry for shorts)
    setup_score="RSI(14)",          # most overbought first
    max_positions=3,
)
```

### Dynamic quantity (volatility sizing)

```python
AdvancedStrategy(
    name="vol_sized",
    side="long",
    entry_setup="RSI(14) < 30",
    exit_rule="RSI(14) > 60 or bars_held >= 5",
    qty_type="money",
    quantity=10000,                       # base $10k per position
    quantity_expr="10000 / ATR(14)",      # size inversely to volatility
    max_positions=5,
)
```

### Variable substitution

```python
AdvancedStrategy(
    name="param_strategy",
    side="long",
    entry_setup="RSI(rsi_period) < rsi_threshold",
    exit_rule="RSI(rsi_period) > exit_rsi or bars_held >= max_hold",
    vars={"rsi_period": "2", "rsi_threshold": "15", "exit_rsi": "50", "max_hold": "10"},
)
```

### Multi-strategy portfolio

```python
from photontest.engine_advanced_fast import run_backtest_advanced_fast

strategies = [momentum_long, mr_short]  # AdvancedStrategy instances
results = run_backtest_advanced_fast(
    strategies, df,
    initial_capital=100_000,
    options={"fee_model": "commission", "commission_rate": 10.0},
)
```

---

## Engine options (most common)

| Option | Default | Description |
|--------|---------|-------------|
| `fee_model` | `"price_impact"` | `"price_impact"` or `"commission"`; proportional/fixed commission fields apply only to the latter |
| `commission_rate` | `0.0` | Legacy alias setting both entry and exit commission rates, in basis points |
| `entry_fee_rate` | `0.0` | Entry commission in basis points (overrides `commission_rate`) |
| `exit_fee_rate` | `0.0` | Exit commission in basis points (overrides `commission_rate`) |
| `commission_fixed` | `0.0` | Fixed account-currency commission per fill |
| `price_on_market` | `"open"` | Fill price for market orders (`"open"` or `"close"`) |
| `allow_exit_rule_on_entry_bar` | `True` | Can exit_rule fire on the entry bar? |
| `liquidate_on_end` | `False` | Force-close open positions at end of data (`close_positions_on_end` remains a Python-protocol compatibility alias) |
| `rt_rank_mode` | `"default"` | Cross-rank tie semantics (`"default"` or `"realtest"`) |
| `time_index_guard` | `"warn"` | `"off"`, `"warn"`, `"strict"` — detect time-index alignment issues |
| `data_validation_mode` | `"strict"` | OHLCV data validation (`"off"`, `"warn"`, `"strict"`); `"strict"` stops on invalid OHLC |
| `bar_core` | `"auto"` | Compiled bar loop when eligible; `"off"` selects the Python loop. Diagnostics, hooks and unsupported runtime expressions use the existing fallback. |
| `parallel_indicators` | `True` | Enable thread-pool setup; False uses one worker |
| `max_workers` | `None` | Default up to four physical cores, one inside pooled optimizer/batch workers; an explicit positive integer overrides the cap |
| `setup_memory_fraction` | `0.5` | Estimated concurrent setup footprint as a share of available memory; range `(0, 1]`, oversized tasks run alone |

Setup options preserve results and run identity. Process setup and `parallel_backend`
are removed; a supplied `parallel_backend` is accepted and ignored. See
[setup on many cores](ENGINE_OPTIONS_QUICK_REF.md#setup-on-many-cores) for which
preparation stages run in parallel and the setup plan
for measurements. See `docs/reference/ENGINE_OPTIONS_QUICK_REF.md` for the full list.

### Measured trading costs for RTS scripts (`photontest.research.cost_preset`)

For US stocks and ETFs, the workspace cost model (a folder with `equity_formula.json` and
`equity_costs_by_symbol.csv`) becomes a per-fill `Commission` in two steps. PhotonTest holds none
of the model's numbers; they are read when the columns and the file are built.

```python
from photontest.research.cost_preset import cost_columns, write_cost_library

cols = cost_columns(panel, model_dir=MODEL, raw_close=raw_close, etfs=["SPY", "QQQ"])
panel.join(cols).to_parquet("panel.parquet")            # the script's Settings: DataFile
write_cost_library(MODEL, "costs.rts", level="default")  # also "conservative", "stress"
```

`cost_columns` adds `cm_price` (raw close), `cm_adv20` (20-day median of C x V on days with
volume, 10 days minimum), `cm_vol20` (20-day std of daily C returns x sqrt(252)), `cm_etf` and the
symbol's measured adjustments `cm_adj_open`, `cm_adj_close`, `cm_adj_mid` (1 when unmeasured), all
through each bar's close. The script adds `Include: costs.rts` and sets `Commission:` to the item
that matches its fill timing.

| Item | Use for | Model order |
|------|---------|-------------|
| `CostOpen` | NextOpen entries and exits | `moo` (open_30m spread) |
| `CostClose` | ThisClose entries and exits | `moc` (close_10m spread) |
| `CostMarket` | stop and limit orders (midday) | `market` |
| `CostStop` | stop and limit orders, x the stop multiplier | `stop` |

For ThisClose entries with NextOpen exits, use `Commission: If(IsExit, CostOpen, CostClose)`.
The default `CostMarket` and `CostStop` use `[1]` on all exits. This avoids fill-bar features
on ThisClose rule exits and forced closes and reads one bar early on NextOpen and resting
stop and limit exits. `write_cost_library(..., fill_kind=True)` applies `[1]` only to stop
and limit exits. This keeps close-timed stop and limit exits off their fill bar and reads
one bar earlier than needed on resting intrabar exits. NextOpen market exits use the last
completed bar. ThisClose rule exits and forced closes read their fill bar with this option.
The conditional uses `IsStopLimitFill`, which requires the Python loop or Numba.
A fill with missing features pays the scalar commission (0 by default) and emits a runtime warning.

| Name | Fields | Value |
|------|--------|-------|
| `IsStopLimitFill` | `Commission`, `Slippage` | 1 for a fill of a stop, limit or stop-limit order (entry or exit; a pyramid trailing stop counts as a stop), 0 for a market fill (NextOpen, ThisClose, market, forced and target fills). **PhotonTest addition, not RealTest.** Runs on the Python loop and the Numba core; the Rust core refuses it (Python fallback). Refused with a StatsGroup MinFreeCash cap, whose cost estimate has no fill kind. | Data columns are 32-bit floats, so costs match the model to about 1e-7 relative.
An ordinary RTS run rounds each fill's commission to cents.

### RealTest-compat cost-realism options (WS3)

RTS strategy `FuturesMargin` is a formula in dollars per contract, distinct from
the maintenance engine option of the same name. Imported Type Fut defaults to
InfoMargin. The formula uses the completed setup bar and stays frozen while
held; finite negative collateral is native-valid, and zero retains principal
cash rules. `S.FuturesMargin` reads the signed held requirement. Literal/parameter
MinFreeCash applies joint collateral reservations and candidate fee debits;
native Reduce enlargement or residual floor breaches refuse.
Orders-boundary seeds carry the frozen signed unit in `futures_margin_unit`.
New adoption of a data/runtime-dependent formula requires that captured unit.
Historical FuturesMargin offsets accept only finite nonnegative integer literals
or resolved parameters; fractional or arbitrary expression offsets refuse.

RTS strategy `RollCost` is total dollars for the held position at a validated
observed roll event. It uses the preceding completed strategy row and current
held Shares, with no second quantity/point-value scaling. The public input/cache
path must retain complete transition provenance; missing or conflicting supplied
money costs refuse. Existing Photon event posting charges cash/net reporting
once, then allocates the accrual to closed pieces. `T.RollCosts` is the allocated
cost, and Daily `S.RollCosts` totals those closed pieces. Legacy signed
`roll_cost` remains distinct; native RollCosts fields are zero on legacy-only
records. This explicit-evidence path follows documented
economics with Photon recognition; native CSI/Norgate roll-source/cash timing
is not established. See [the bounded futures contract](REALTEST_COMPATIBILITY.md#futures-slice-2-2026-10-11).

RT-cased aliases over the landed cost-realism surfaces. Each maps onto a snake-case native key;
the **native snake-case key wins** when both are supplied. Rates are RT **percent/yr** → annual
fraction. All default to the OFF/identity value (byte-identical when unset).

| Option | Snake-case target | Default | Description |
|--------|-------------------|---------|-------------|
| `AccountType` | `account_type` | `"cash"` | `"cash"` \| `"margin"` — `MarginIntPct` balance interest requires `"margin"` |
| `MarginIntPct` | `margin_interest_rate_annual` | — | Borrowed-cash balance debit rate (%/yr); requires `AccountType: Margin` |
| `ShortLoanIntPct` | `short_borrow_interest_rate_annual` | — | Short-loan balance debit rate (%/yr), based on entry execution price |
| `CashIntPct` | `cash_interest_rate_annual` | zero | Positive free-cash credit (%/yr); named rates select `balances_v1` automatically |
| `ShortPrcdsIntPct` | `short_proceeds_interest_rate_annual` | zero | Short-proceeds credit (%/yr), based on entry execution price |
| `FuturesMargin` | `futures_margin` | `0.0` | Python engine-option alias: per-contract margin for the existing maintenance check; distinct from the strategy formula above |
| `PointValue` | `point_value` | `1.0` | Contract multiplier (dollars-per-point); threads through sizing + cash + leverage + PnL + trade records |
| `TickSize` | `tick_size` → `fill_price_round_step` | — | Pure alias of `fill_price_round_step` (fill-price round step) |
| `RollCostBps` | `roll_cost_bps` | unset (1x) | **Multiplicative scale** on a supplied `futures_roll_cost` matrix (`scale = bps/1e4`; unset = 1x, `0` = no roll cost); it does not activate PC2's separate bounded 3.4.b preparation path |

> Native snake-case balance-rate keys are annual fractions; RealTest named rates are percentages
> per year. `balances_v1` posts at the first bar of each new date, before fills, dividends and
> cashflows, from prior-close balances. No first-test-date accrual occurs. The year fraction is
> calendar days since the prior date with bars divided by 365.25, regardless of timeframe or
> `DaysPerYear`. Free cash subtracts open non-tracker short entry price × remaining shares × point
> value; cash credit and margin debit apply the rate to positive and negative free cash
> respectively. Short loan debit and short-proceeds credit both use that entry-price basis. Net
> interest posts into cash and compounds on later dates. This is the settled `balances_v1`
> behavior; there is no switch to its prior per-bar semantics. Explicit
> `long_financing_rate_annual` / `short_borrow_rate_annual` with
> `accrue_financing_interest` retain the separate per-position, per-bar model.
> `balances_v1` rejects `financing_periods_per_year` and simultaneous
> `accrue_financing_interest`; nonzero balance rates require a dated bar grid. `RollCostBps` only
> *scales* an already-supplied roll-cost matrix. PC2 separately supports evidence-authorized
> `synthetic_notional_bps` preparation for `observed_complete` transitions. Installed-provider/exchange
> certification and automatic live held-position rolling remain open.

---

## Intraday strategies

### Engine options for intraday

| Option | Required | Example |
|--------|----------|---------|
| `timeframe` | **yes** | `"5m"`, `"1m"`, `"15m"`, `"1h"` |
| `bars_per_session` | auto | Override auto-lookup (e.g. `78` for 5m equity) |
| `trading_days_per_year` | auto | Default `252` for equity |

```python
options = {"timeframe": "5m", "bars_per_session": 78}
result = run_backtest_advanced_fast(strategy, df_5m, initial_capital=100_000, options=options)
```

### Intraday bar context variables

| Variable | Description |
|----------|-------------|
| `SessionBarNum` | Bar number within the session (1-based) |
| `SessionOpen` | Open price of the first bar in the session |
| `SessionHigh` | Running high since session start |
| `SessionLow` | Running low since session start |
| `SessionVWAP` | Volume-weighted typical price since session start: sum((H+L+C)/3 x V) / sum(V). Bars without volume are skipped; NaN until the session's first volume. Always the typical price, never a vendor `vwap` column (raw while OHLC may be adjusted) |
| `EndOfDay` | 1 on the scheduled final bar of each session, 0 otherwise |
| `BarTime` | Numeric time (HHMM), e.g. `930`, `1355` |

### Common intraday patterns

The default `exit_time` is `next_open`, so an exit rule fills at the open of the next bar. An exit rule that fires on
`EndOfDay == 1` therefore fills at the next session's open. To flatten inside the session, fire one bar earlier with
`BarsLeft <= 1` (a plain market exit at the open of the last bar), or keep `EndOfDay == 1` and set
`exit_time="session_close"` (fills at the official close; live it is a MOC order, PhotonOMS books only).

```python
# Opening range breakout (first-hour entries, flatten EOD)
AdvancedStrategy(
    entry_setup="H > SessionHigh[1] & SessionBarNum > 1 & SessionBarNum <= 12",
    exit_rule="BarsLeft <= 1",
    exit_stop="fill_price * 0.995",
)

# Intraday RSI mean reversion (skip first 30 min for warmup)
AdvancedStrategy(
    entry_setup="RSI(14) < 25 & SessionBarNum > 6",
    exit_rule="RSI(14) > 50 | BarsLeft <= 1",
    setup_score="-RSI(14)",
)

# Time-of-day filter (entries only 10:00–14:00)
AdvancedStrategy(
    entry_setup="C > MA(C, 20) & BarTime >= 1000 & BarTime <= 1400",
    exit_rule="BarsLeft <= 1",
)
```

### Supported timeframes (BARS_PER_SESSION)

| Timeframe | Equity (6.5h) | Crypto (24h) |
|-----------|--------------|--------------|
| 1d | 1 | 1 |
| 4h | 2 | 6 |
| 1h | 7 | 24 |
| 30m | 13 | 48 |
| 15m | 26 | 96 |
| 5m | 78 | 288 |
| 2m | 195 | 720 |
| 1m | 390 | 1440 |

### Gotchas (intraday-specific)

- **Half-day sessions** (e.g. Jul 3, Nov 29, Dec 24): the engine warns when sessions have fewer bars than expected. Trades still work but indicators crossing session boundaries may behave unexpectedly.
- **Indicator warmup**: RSI(14) on 5-min bars needs 14 *bars* (70 min) of warmup, not 14 days. Use `SessionBarNum > N` to skip early bars.
- **EndOfDay flatten**: Always include `EndOfDay == 1` in `exit_rule` for day-trading strategies to avoid overnight positions.
- **SessionHigh includes current bar**: `C > SessionHigh` is never true. Use `H > SessionHigh[1]` to detect new session highs.
- **SessionVWAP includes current bar**: like SessionHigh it is read on the base clock only; a coarser strategy clock refuses it.

---

## Multi-timeframe (MTF) expressions

Use higher-timeframe indicators on intraday bars. The engine loads or aggregates
HTF data, evaluates the inner expression on completed HTF bars, and broadcasts
the result back to each base bar.

### Syntax

| Function | Timeframe | Example |
|----------|-----------|---------|
| `Daily(expr)` | 1 day | `Daily(C) > Daily(MA(C, 20))` |
| `Hourly(expr)` | 1 hour | `Hourly(RSI(14)) > 40` |
| `Weekly(expr)` | 1 week | `Weekly(C) > Weekly(MA(C, 10))` |
| `TF(code, expr)` | Any | `TF(H4, ATR(10))` |

**TF codes:** `M1`, `M5`, `M15`, `M30`, `H1`, `H4`, `D1`, `W1`.

### Lag parameter (default = 1)

```
Daily(C)         # yesterday's close (lag=1, default — safe, no lookahead)
Daily(C, 1)      # same as above (explicit)
Daily(C, 0)      # today's FORMING close (updates every base bar!)
Daily(RSI(14), 0)  # forming daily RSI — live-updating intraday
```

- **`lag=1`** (default): uses the **last completed** HTF bar. Stable across all
  base bars in the current period. Safe from lookahead.
- **`lag=0`**: uses the **forming/incomplete** HTF bar. The engine builds a
  running candle (O=first open, H=cummax, L=cummin, C=current close, V=cumsum)
  that updates every base bar. Useful for detecting intraday when a daily
  indicator is approaching a threshold.
- **`lag=2`+**: uses N periods back (e.g. `Daily(C, 2)` = close 2 days ago).

### Mixing lag values

You can mix lag=0 and lag=1 in the same expression:

```
Daily(C, 0) < Daily(C) * 0.997    # today's price 0.3%+ below yesterday's close
```

### Rules & restrictions

- The wrapper timeframe must be at least the base timeframe and an integer
  multiple of it. Same-timeframe wrappers are allowed; their lag still applies
  (e.g. `Daily(C)` on daily bars reads the preceding daily bar).
- No nesting: `Daily(Hourly(C))` is **not** allowed.
- Direct `[n]` offsets on wrappers such as `Daily(C)[1]` are rejected; use
  the lag parameter, e.g. `Daily(C, 2)` for two daily periods back. An offset
  on a library item containing a wrapper shifts its broadcast series by
  **base bars**, not higher-timeframe periods.
- `fill_price` and `bars_held` are **not** available inside MTF inner expressions.
- Indicators inside MTF are computed on the HTF data (e.g. `Daily(RSI(14))` = 14-day RSI, not 14 bars of 5-min data).

### Engine setup for MTF

Set `timeframe` to match the base data. For example, with intraday base data:

```python
options = {"timeframe": "5m", "bars_per_session": 78}
result = run_backtest_advanced_fast(strategy, df_5m, initial_capital=100_000, options=options)
```

The engine automatically aggregates base bars to the HTF (or loads separate daily
data if provided via `tf_data`). A warning is emitted when aggregating intraday to
daily because auction prices may differ from actual daily data.

### Common MTF patterns

```python
# Daily trend + intraday breakout
AdvancedStrategy(
    entry_setup="Daily(C) > Daily(MA(C, 20)) & H > SessionHigh[1] & SessionBarNum > 6",
    exit_rule="EndOfDay == 1",
)

# Weekly + Daily + 5m triple alignment
AdvancedStrategy(
    entry_setup="Weekly(C) > Weekly(MA(C, 10)) & Daily(C) > Daily(MA(C, 20)) & RSI(14) < 30",
    exit_rule="RSI(14) > 60 | EndOfDay == 1",
)

# Forming bar: detect intraday when daily is dipping
AdvancedStrategy(
    entry_setup="Daily(C, 0) < Daily(C) * 0.997 & Daily(C) > Daily(MA(C, 20))",
    exit_rule="EndOfDay == 1",
)
```

---

## Gotchas

1. **Lookahead in breakout levels:** `Highest(H, 20)` includes today's bar.
   Always lag: `Highest(H, 20)[1]`. Same for `Lowest(L, 20)[1]`.

2. **Operator precedence:** comparisons bind tighter than `&`/`and`, and `&`
   binds tighter than `|`/`or` (unlike Python, where `&` and `|` bind tighter than
   `>`). So `C > ma_20 | rsi_14 < 30` means `(C > ma_20) | (rsi_14 < 30)`, and
   `a | b & c` means `a | (b & c)`. Chained comparisons work: `1 < x < 3` is
   `(1 < x) & (x < 3)`. Parentheses still help readers.

3. **Case insensitive:** `RSI(14)`, `rsi(14)`, `Rsi(14)` all work.
   `C`, `c`, `O`, `o` all work. Prefer uppercase OHLCV for clarity.

4. **Short exit_stop/exit_limit:** For short strategies, `exit_stop` is the
   price **above** entry (buy to cover), `exit_limit` is **below** (profit
   target). The engine handles the inversion automatically.

5. **`fill_price`, `bars_held`, and trailing watermark vars:** Only available in
    active-position exit fields (`exit_rule`, `exit_stop`, `exit_limit`) and
    exit-side `slippage`. They are not legal in `quantity_expr`, `setup_skip`,
    `max_setups`, `entry_setup`, or `setup_score`.

6. **Indicator warmup NaN:** Moving averages return NaN for the first `n-1`
   bars. `MA(C, 20)` is NaN for bars 0-18. Use `ma_20_avail` variant to
   avoid NaN (uses available bars instead of fixed window).

7. **`setup_score` direction:** Higher score = higher priority. For "most
   oversold first", use `-RSI(2)`, not `RSI(2)`.

8. **`[1]` on first bar:** `C[1]` on bar 0 returns NaN (no previous bar).
   Entry signals are naturally safe because `entry_setup` is usually False
   when indicators are NaN.

9. **`#rank` semantics:** `#rank` gives integer ranks with 1=highest and N=lowest
   among finite symbols. Default mode averages ties; realtest mode uses a
   deterministic symbol-order tie-break. Use `#pctrank` for percentile output.

10. **Variable substitution:** `vars` substitution is text-level (before
    parsing), whole-word, case-sensitive, and single-pass (a substituted value
    is not substituted again). It applies to every expression field, including
    `daily_setup` and selector expressions, so a var named like a column,
    feature, or parameter replaces that name. Ensure values are valid
    sub-expressions.
## Portfolio context, order state, and beta policy

The bounded portfolio-context surface is:

```text
PositionSum(expression[, symbol])
SetupSum(expression[, symbol])
OrderSum([expression[, symbol]])
Extern(@StrategyOrStatsGroup, expression)
Extern(@combined, expression)
```

On mixed Daily/Hourly tests, Combined/StatsGroup `PositionSum` excludes a Daily
pending limit until its actual intraday fill. A Daily open position continues
to count toward Combined MaxExposure until its actual ExitLimit/ExitStop fill.
These are causal boundaries on both engines; native beta confirmation of the
reported differences remains pending.

`PositionSum` is filled-position state. `SetupSum` and `OrderSum` are ephemeral current-decision collections; carried working orders never enter `OrderSum`. In RealTest's allocation a `SetupSkip`'s `OrderSum` counts the orders accepted earlier in the pass and the candidate's own order, sized before its `SetupSkip`, whenever the candidate's strategy is in the scope (plain or `Combined`); a skipped setup is no order and positions are not orders. `NetExp` in such a `SetupSkip` likewise includes the candidate's order, and under `setupskip_netexp_source="order_only"` (`OrderSum(Side * FillFraction)`) it is the strategy's own orders of the pass plus the candidate's. `EntrySkip` is a distinct post-selection execution gate. A nonzero or non-finite result skips the selected entry without rewriting selection or reallocating its slot. Like `QtyFinal` and every other entry formula, it reads bar data from the same setup row as `EntrySetup`, while runtime state is read when the entry is processed (see `docs/reference/dsl/DSL_FIELD_CONTEXT_MATRIX.md`).

Static-symbol rolling pairs compose directly, including `Correl(C, Extern(SPY, C), 60)`, `Beta(C, Extern(SPY, C), 60)`, and `Spearman(C, Extern(SPY, C), 60)`. Simple established forms retain their vectorized path; arbitrary pair expressions use the shared rolling kernel.

Benchmark beta controls are documented in `docs/reference/BENCHMARK_BETA_POLICY.md`.

### Imported RealTest Benchmark definitions

RTS `Benchmark: name` accepts strategy rules and `Using: template` through the
ordinary importer. It is an independent analytic strategy starting at AccountSize,
with its own trades/equity and current `Extern(@name, S.Equity)` / `S.Positions`
reads. It uses the existing tracker accounting mask, is excluded from portfolio
cash, Combined capacity and result aggregates, and does not generate a Tracker
copy. Daily and Weekly decision clocks and fixed-start `Compounded: False` run
on both engines. Returned strategy results use the existing `is_tracker` flag.

Daily/Weekly Benchmark cost accounting (Commission=2), Percent sizing beside
ordinary StartPercent sleeves and static MaxInvested are native-confirmed and run
through existing paths on both engines. Benchmark retains full AccountSize while
ordinary supported StartPercent/Allocation forms keep their existing bases.
Explicit StartPercent/Allocation on Benchmark itself, Tracker generation,
MinFreeCash and other own cap forms remain import errors.

Benchmark Extern offsets remain errors: native inner/outer [1] quantity probes
omit the first fill, then read current values rather than ordinary prior-close
history. Benchmark-authored Combined reads (including Library/Data dependencies)
remain errors: native Combined excludes Benchmark positions while the existing
Tracker caller includes analytics. `e4_intraday_fixed_quantity` confirms bounded
ordinary-account isolation beside an active 100-share Benchmark: fixed Consumer
trades/stats/account summary match the removal baseline. Intraday Benchmark
execution remains refused for native look-ahead: `e4_intraday_timing_control/future`
size the Jan7 11:00 NextOpen Consumer fill at3 shares, using BEN entry-bar close30
available at12:00 under `BarTimes: Start`. Prior close20 gives2; known entry
open25 gives2.5 with `QtyRound: 0`. Subsequent-bar OHLC40->90 leaves quantities1/3
unchanged, excluding that later bar but not entry-close leakage. This does not
establish a universal native timing algorithm or unexercised cash/cap parity.
No further native rounds are planned; unsettled forms keep explicit errors.
TestScan is preserved/ignored output metadata; its native S.Equity
error has a successful S.Positions control.

This RTS section does not configure Photon's benchmark beta policy. Imported
Benchmark definitions do not derive the ordinary account borrowing/cash-floor
policy. See [RealTest compatibility](REALTEST_COMPATIBILITY.md#named-benchmark-definitions-batch-e-2026-10-04)
for case names and the numeric fixture-recipe boundary.

### RTS fill values, previous exit levels and assertions (LANG45)

`EntryTradeValue` and `ExitTradeValue` map to `entry_trade_value` and
`exit_trade_value` on ordinary strategies. They execute only after a successful
fill using its causal formula row. Market NextOpen entry `FillPrice` is the prior
close; a priced entry sees its authored order anchor. Exit producers use the prior
row for an open exit and the current row for an intraday exit. `ExitNum` is the
upcoming one-based exit piece. `T.ValueIn` is retained across partial closes;
`T.ValueOut` belongs to each exit piece. Omitted producers are zero. The unfinished
producer context reads `T.Reason`, `T.ValueIn` and `T.ValueOut` as zero; other current
`T.*` producer reads are refused where native controls produced no output.

Executed `T.Reason` codes are market rule 1, limit 2 and stop 3. Photon terminal
exit kinds retain the named end-test 4/end-data 5 mapping; native forced-end custom
value evaluation remains unsettled. Latest-event entry reads also observe an
explicit EntrySkip as code 10, without inserting it in executed TradeStat history.
Zero quantity and unfilled limits do not update that latest reason. Other skipped
CAPS event timing is refused when a latest-event read needs it. Target/pyramid lot
identity, seeded producer values and all live use remain refused.

`PrevExitStop` and `PrevExitLimit` retain the last calculated rounded level for the
held ordinary position. They begin undefined, update once per causal formula row,
survive partial closes and reset on a new entry/full close. A formula sees its old
level during calculation; a subsequent exit producer sees the committed level.
Extern evaluation order and target/pyramid/seeded lifecycle forms remain refused.
Optional cells are allocated only for a referenced family.

Daily imported `S.Invested`, `S.LongInv` and `S.ShortInv` use the previous completed
close for trading formulas, including exit producers. MarkToMarket True investment
is marked notional and excludes accumulated dividends. `S.Dividends` is signed
date-level received/paid cash: entry and exit formulas see the current date.
Own, Extern, Combined and StatsGroup scopes sum
owner snapshots. Requested Graphs use completed current-date values through the
existing report capture path; dividend Graphs run that capture loop. MarkToMarket
False remains an account-equity import refusal. Native rejects `T.Dividends`.

Imported `Assert(condition[, constant text])` returns the successful numeric
condition, including values other than 1. False or NaN chooses headless Stop with
formula/strategy/symbol/date context. Unselected IF branches and unused Library
assertions remain inert. Dynamic text/string conditions are refused. The native
interactive Continue dialog is unavailable; no native Data assertion success is
claimed from its timed-out control. Saved controls and tests are linked from the
LANG45 report.
