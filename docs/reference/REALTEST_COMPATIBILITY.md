# RealTest Compatibility Overview

Last revised: 2026-11-05.
Authority: current feature-family boundaries for RealTest-facing research; detailed receipts remain authoritative for each claim.

PhotonTest has broad RealTest-facing compatibility, but not blanket source-compatible parity.
These are bounded audited subsets rather than broad family-wide promotion.
Do not treat one convenience feature, importer rewrite, or legacy helper bridge as proof
that an entire RealTest family is shipped. Photon V3 is the only engine; below,
loop/core means its Python and compiled execution implementations. Named-session behavior
is available through the `sessions` engine option and is covered by the engine session
contract; it does not imply a broker or deployment session is installed or enabled.

## Current Authorities

- `docs/reference/dsl/DSL_REALTEST_COMPATIBILITY_MATRIX.md` — public support classes.
- `docs/guides/migration/DSL_REALTEST_TO_PHOTON_TRANSLATION_GUIDE.md` — migration rules.
- `docs/guides/migration/DSL_REALTEST_MIGRATION_EXAMPLES.md` — migration examples.
- [DSL reference](DSL_REFERENCE.md) and [field/context matrix](dsl/DSL_FIELD_CONTEXT_MATRIX.md) — syntax and legality.
- [Measured RealTest rules](REALTEST_MEASURED_RULES.md) — individual behavior checks.
- Program status and progress records — implemented slices and remaining final gates.

## Current compatibility boundary

| Family | Current disposition | Remaining boundary |
|---|---|---|
| Source composition, names, templates and constants | Supported bounded RTS translation | Explicit whole-section file `Include` expansion is supported; physical file identity, native staging/Include-once behavior, general macros, Week and selected indicator initialization remain unsettled. |
| Numeric functions and available bars | Supported bounded imported forms | Dynamic/unmapped windows, RNG, general strings and forward-looking helpers refuse. |
| Local CSV, lists and test windows | Supported bounded conversion; native controls saved | No RTD/provider emulation; ambiguous inherited DMY and malformed-number coercion refuse. |
| Named sessions | Bounded Photon V3 engine session selectors | Engine/backtest behavior only; this does not establish data-provider session loading or live deployment-session support. |
| Supplied stock metadata, events and list formulas | Native-settled supplied subsets | No automatic Norgate, fundamentals or historical PIT guarantee; causal after-close publication differs. |
| Numeric DataValueFile | Supported bounded alignment/fill | Mixed raw/aligned gap coupling, timed Date and subminute publication refuse. |
| Orders, quantities, allocation and caps | Supported bounded research semantics | Dynamic caps/partial-exit rounding, target/pyramid cap variants and cash settlement refuse. |
| Trade values, investment/dividends and assertions | Supported bounded runtime subset | Seeded/target/pyramid producers, scoped prior levels and broader histories refuse; native Data Assert is unsettled. |
| Compounding, statistics and reports | Supported bounded Daily semantics; intraday test reports roll up per session | Intraday SavePositionsAs, fee dollar-DD and broader statistic history are unsettled/refused. |
| Futures | Supported supplied mixed economics, entry collateral and explicit-evidence rolls | CSI and provider-native roll recognition/cash timing remain unproved. |
| Scan, Optimize and requested CSV exports | Explicit CLI/Python research workflows | New PhotonDesk/Agent/MCP workflow UI and managed authored dispatch are out of scope; continuous RTS WFO refuses. |
| Orders (tomorrow's orders, CSV baskets) | `-orders` / `run_rts(mode="orders")` / PhotonDesk Orders: Text list and two-row Template baskets for Daily US equities at the next open, intraday and next close | Byte-identical to RealTest 2.0.99.22 on 47 controls; ThisClose exits, OrdersNetLiq/FreeCash, per-strategy files, Rebalance, OrderClerk, live data, futures and non-US mappings refuse. |
| Offset sleeves and storage | Supported Python research combination and compact preparation | Sleeve A3 experiment and combined product/performance gates remain separate. |
| Live execution | Existing dedicated-account scheduled contract | New imported simulation economics/runtime fields refuse before allocation; research evidence does not promote live support. |

The machine-readable whole-workflow denominator is
`photontest.realtest_workflow_inventory.workflow_inventory()` (schema
`photontest.realtest-workflow-inventory.v1`). PhotonDesk exposes it at
`GET /api/realtest/capabilities`, and `rt-audit --json` embeds it. Its notes and
replacement routes qualify non-direct rows; expression support is not desktop parity.

### Deliberate RealTest differences

`GreedyScoring` is currently refused at RTS import. `CorrelAvg` and related
cross-universe correlation functions support prepared Data/Library filters;
runtime selection filters (`IsOrder`, `Shares > 0`) in SetupScore refuse with a
named diagnostic. This does not support the native `optimal_diversity.rts` workflow.

Photon retains causal execution when native receipts expose later information:
later-open Daily fills, morning release of untouched Daily orders, intraday own/account
or Benchmark equity, future DateBars, subminute value files and after-close events.
Supplied Daily parents expose completed periods only. Historical source endings settle
at the last observed close rather than native Hourly first-eligible-final-date exits.
The account ruin block stays. Each feature below states its exact boundary; native
acceptance alone never authorizes look-ahead.

Mixed Daily/Hourly controls also pin two causal boundaries: an open Daily
position counts toward Combined MaxExposure until its ExitLimit/ExitStop fills,
and Combined/StatsGroup PositionSum excludes a pending Daily limit entry until
it fills. These apply on both loop and compiled paths. The reported native beta
morning exit-release and future-entry visibility would be deliberate differences;
fresh confirmation in RealTest for these two cases is pending.

Open (X-ARCH-20, 2026-11-07): W3-MINMAX-NAN and W3-MINMAX-INF. Native Min/Max propagate
missing bar data but skip an undefined PrevExitStop/PrevExitLimit, and Min/Max with an
infinite operand are unsettled. Imported RTS now follows the native missing-data and
previous-level rules (`rt_min`/`rt_max`, native controls from 2026-11-15); Python/PTS formulas keep
skipping a missing operand (`tests/fixtures/realtest_controls/w3_expr`, strict xfails in
`tests/test_expr_evaluator_parity.py`).

## Pre-Execution RTS Audit

Use `photontest rt-audit path/to/strategy.rts` (or `--json`) before migration.
It reuses the importer and reports `first-class`, `translated`, `recipe-required`,
`live-rejected` and `unsupported` findings. Unsupported findings produce exit 2
unless `--allow-unsupported` is passed; that flag does not make execution supported.
Loading alone preserves output metadata and writes no reports.

## Settings and account policy

### Settings import policy (2026-10-03)

For a direct historical test, the importer uses one per-key policy covering guide
§17.17.2 and the additional detail-page settings. `rt-audit` reports each authored
key as applied, ignored or refused; invalid values in an applied key are refused.
The normal loader raises `ConfigError` for every refusal. Unknown keys are errors,
including unknown `Save*` names. No desktop Settings Panel defaults are inherited.

| Outcome | Settings | Meaning |
| --- | --- | --- |
| applied | `AccountSize`, `BarSize`, `StartDate`, `EndDate`, `DataFile`, `AllowSameName`, `EndOfTestExits`, `UseAvailableBars`, `DateInput` | Initial capital, test clock/dates, local CSV/Parquet or explicit Import CSV source, duplicate-name parsing, terminal liquidation and available-bar indicators. Literal local test windows retain earlier source history for indicators. EndOfTestExits/UseAvailableBars require supported Boolean values; native MA startup is confirmed, not every indicator initialization. |
| conditionally applied | `DateSym`, `NumBars` | A single Daily local source is required. DateSym needs literal StartDate/EndDate and must exist and does not restrict a literal window's calendar. Positive integer NumBars selects the final N union dates within literal or resolved Earliest/Latest bounds; values beyond available history are refused as unsettled. |
| conditionally applied | `AccountType`, `DaysPerYear`, `CashIntPct`, `MarginIntPct`, `ShortLoanIntPct`, `ShortPrcdsIntPct`, `RiskFreeRateSym` | Explicit Margin and omitted AccountType use the native Margin borrowing default. Static scoped MinFreeCash is supported on ordinary RealTest selection; cash-account settlement variants remain errors. Daily literal DaysPerYear 252/365 affects statistics. Literal zero rates and CashIntPct -1 without RiskFreeRateSym retain their settled mappings; nonzero balance rates use `balances_v1` under the account-interest constraints below. RiskFreeRateSym must identify an imported data symbol; it is extracted before analysis-window filtering and excluded from trading data. |
| ignored | `AlwaysImport`, `DateDisplay`, `KeepTrades`, `OrderClerkFolder`, `OrdersComment`, `OrdersFile`, `OrdersMode`, `OrdersTemplate`, `ReportContent`, `ReportsFolder`, `ResultsFile`, `SaveChartsTo`, `SavePositionsAs`, `SaveScanAs`, `SaveStatsAs`, `SaveTestListAs`, `SaveTradesAs`, `SaveTradesType`, `ScanNoDefCols`, `ScanNoHeader`, `ScanNoWindow`, `TestName`, `TestOutput`, `TestScanAllDates`, `ExchangeMap`, `HolidayList`, `OptimizeSettings`, `OrdersFreeCash`, `OrdersLiveData`, `OrdersMktAsLmtPct`, `OrdersNetLiq`, `OrdersUseQtyIn`, `SkipTestIf`, `SymChangeList` | Output, refresh and workflow declarations are retained with an explicit ignored note. Photon exports its own normal results; loading alone launches no provider refresh, Scan/Optimize, Orders generation or follow-up action. Explicit CLI/Python workflow execution applies its supported output controls. |
| refused | `CommCurrency`, `Currency`, `RandomSeed`, `RiskFreeRate`, `StatsIncludeCash`, `Ambiguity`, `QtyRound`, `Compounded`, `PriceRound`, `StatsRollover`, `LogDetail`, `LogFile`, `SaveHistoryAs`, `SaveStatsInclude`, `ResultsByYear`, `OptNoStats` | Refused until mapped and settled. This includes literal reference-rate/RNG controls, uncertain native names and strategy elements placed in Settings. |

Settings `DateInput: MDY/DMY` applies to authored date constants, including slash forms.
Fresh API 0.7 authored controls supersede the earlier service-rewritten date evidence.
Import `DateInput` is a native parse error; Import `CSVDateFmt: MDY/DMY` controls CSV dates.

`TestSettings`, `ScanSettings`, `OptimizeSettings` and `OrderSettings` are block
boundaries and are preserved separately from general Settings and strategy fields.
Scan/Optimize/Order sections are inactive in a direct test. Their keys are validated
individually: known native controls (including unmapped economic controls) are
ignored with per-key notes; unknown, native-invalid and unsettled names are errors.
Inactive values are preserved without being applied or execution-value validated.
Native beta 2.0.99.22 evaluates **active declarations in source order**, including
repeated sections and general Settings after TestSettings; the last value wins.
NumBars and EndOfTestExits probes contradict the guide's unconditional
general-then-mode rule. The direct importer applies Settings and TestSettings through
the same per-key policy and existing value mappings. `raw_fields` records effective
direct-test settings; `mode_fields` also retains the authored mode blocks.
TestSettings is active in native Test, TestScan and Optimize; OptimizeSettings is
also active in Optimize, in source order. Photon executes bounded authored Scan/Optimize through the explicit CLI/Python workflow below. Regular Scan remains locally/manual verified because the API does not expose that mode. Native rejects Ambiguity, QtyRound, Compounded and PriceRound
inside Settings with "unrecognized setting name"; import raises a clear error.
The guide does not list a StatsSettings mode section. `TestScan` is also a section
boundary; its output formulas are preserved in the existing output metadata and
explicitly ignored, so they cannot leak into Settings or strategy fields.

Native `/* ... */` and `//` comments are stripped before both parser passes and the
AllowSameName probe, preserving quoted strings, line positions and `{TIF: ...}`
attributes. Known section headers are boundaries at any indentation, as documented
in guide §17.1. Existing scoped `DataValueFile` controls, `Benchmark.Strategy`
references and value-bearing items retain their item roles. Native2 probes confirm
indented headers after named sections and deeply indented known headers. The
original deep-header output folders were empty; the archived supplemental explicit
request succeeded. Those historical header probes do not independently settle authored capital/date precedence; later authored CSV controls govern date parsing.
Repeated Settings/TestSettings and inactive mode blocks share the same deterministic
merge in import, audit and acknowledgement.

Native2 confirms case-insensitive duplicate Data/Library items, within and across
blocks, require both general `Settings.AllowSameName` and active test permission.
False/default in general Settings fails native parsing even with TestSettings
True. Settings True/TestSettings False parses but fails native Test; both True
permit replacement. The importer retains the first name spelling and the last
definition, including the replacing Data row's clock/session scope. Data controls
can repeat independently. Parameters are different: native accepts duplicate
lists with either flag and uses the last list. Four distinct-value probes exported
parameter 3 and filled three shares after lists `1,2` then `3,4`.
Cross-section reuse among these namespaces remains an error even with True;
native Data/Library collisions explicitly fail with either flag. Sessions share
the parser's permission check, but their mode-override behavior and the other
cross-namespace pairs were not independently tested in this batch. This is not
a claim of complete native name/parser parity.

Empty or trading-unreferenced `TestData` is retained with an ignored note. TestData
referenced by a strategy or group trading field is refused with the dependency
chain, including references through Data/Library, authored Library calls and
resolved templates. Quoted literals and slash comments are not identifiers. Disabled
strategies receive the same refusal; enabling a gate must not change the meaning of
an imported configuration. Output-only references do not enable TestData execution.
General end-of-period TestData evaluation remains unsupported.
Unreferenced TestData date formulas are non-executed metadata and do not trigger
executable date-context validation. A trading reference still receives the
TestData dependency error, even when the referenced date formula would otherwise
be supported in Data or Library.

Reproducible native cases and current evidence:
batch A findings.
No engine option, runtime state or accounting mapping is added by this policy.

### Account-setting settlement (2026-10-04)

Literal Daily DaysPerYear 252/365 controls annualization; it is not an
interest divisor. Native g_days_zero_daily/hourly reports S.BPY=0 while interest
still accrues. Photon requires positive clock annualization; zero remains an error.
Hourly native statistics retain daily S.BPY, whereas Photon annualizes its strategy
clock, so explicit hourly DaysPerYear also remains an error.

Explicit AccountType Margin and a script without AccountType (the native default:
d_default_market `186571d2`, d_default_uncompounded `1b3c48d3`) import with
negative-cash borrowing (`allow_negative_free_cash`). WS_CAPS now maps static
MinFreeCash to the scoped setup cash floor: native skips the entry that would breach it
(d_minfreecash0 `712d0230`) or, with Reduce, shrinks it to the free cash left
(d_minfreecash0_reduce `f303c916`). See the bounded economic contract below.
CashSameDay/CashNextDay accept
their native names but skip oversized Reduce False orders (g_account_*_leverage);
Photon's current cash sizing clips them. CashNextDay also delays sale proceeds
(g_account_cashnextday). Both remain errors. Native g_cash_bare rejects bare Cash
as an unrecognized setting value. No cash-account fallback is substituted.

Nonzero finite positive literal CashIntPct, MarginIntPct, ShortLoanIntPct and
ShortPrcdsIntPct select `balances_v1` automatically for imported RTS. MarginIntPct
requires explicit AccountType Margin. Each account strategy must be Compounded True,
and interest is accepted only for shared cash with no StartPercent allocation.
`balances_v1` posts once at the first bar of each new date, before fills, dividends
and other cashflows, using prior-close cash and open shorts. The first test date has
no accrual. For date gap `days` from the prior date with bars, `years = days / 365.25`
regardless of timeframe or DaysPerYear. Free cash is cash minus entry execution
price × remaining shares × point value for open non-tracker shorts. CashIntPct
credits `rate × max(free cash, 0) × years`; MarginIntPct debits
`-rate × max(-free cash, 0) × years`. Short loan debit and short-proceeds credit
both use entry execution price × remaining shares × point value. The net amount is
posted to cash, so later dates compound. Native daily, calendar-gap, hourly and
moving-short observations are recorded in the findings.

The `balances_v1` semantics have changed to this calendar-date contract; there is
no compatibility switch for the prior per-bar behavior. Native RealTest named
rates select this model automatically. Snake-case balance-rate keys are annual
fractions. Explicit `long_financing_rate_annual` and `short_borrow_rate_annual`
with `accrue_financing_interest` retain the separate per-position, per-bar model.
`balances_v1` rejects `financing_periods_per_year` and simultaneous
`accrue_financing_interest`. A nonzero balance rate requires a dated bar grid.

Zero RT rate aliases leave the current account interest model unchanged. Nonzero aliases
with an explicit `account_interest_model="off"` raise a conflict error.
The imported-case runner forwards all imported engine options, with manifest overrides
then request overrides taking precedence.

Literal zero rates remain supported, as does the isolated CashIntPct -1 form
without RiskFreeRateSym, which maps to zero (g_cash_negative_without_rfr). Imported
short partial-quantity/aggregate-average-price cases remain refused. Negative rate
spreads without a reference series remain refused. Hourly imports without explicit DaysPerYear can accrue interest. Literal RiskFreeRate is a native unrecognized-setting-name
error (g_days_literal_rfr). `S.RiskFreeRate`, Random and RandomSeed remain errors.
S.FreeCash own/Extern/Combined and historical forms remain refused; existing
cash-account variants, RNG and S.FreeCash gaps are not resolved by this interest
mapping. This bounded mapping does not claim a complete account model or blanket
native parity.

### Dated reference-rate interest (native evidence pending)

Imported `RiskFreeRateSym` names a symbol in imported OHLCV data. Its `C` values
are annual percentages (5 means 5%). The importer extracts this rate series before
analysis-date filtering, preserving rates before the test start, then removes the
rate symbol from the trading panel. This supports complete CSV/file-backed rate
history. Imported PhotonData reference-rate loading is refused because the provider
input does not supply pre-start history; use a complete CSV input or Python's
`risk_free_rate_series`. This does not change provider loading when no reference
rate is requested. Confirmation in RealTest is pending.

Python exposes one `risk_free_rate_series` option: a `pandas.Series` with a
`DatetimeIndex`, or a date-to-rate mapping, in annual percent. Python series
observations are grouped by calendar date in the run timezone (`timezone`, default
UTC); the last observation on each date is that date's close. Reference rates select
`balances_v1` automatically. One prepared `prior_close_balance_rates` helper supplies
the same rate array to both the Python loop and compiled core. Account date D uses
the latest rate whose calendar date is strictly before D, frozen for every bar of
D. A midnight-stamped daily rate is therefore never used on its own date, even in
an hourly run. `BarTimes: Start` labels keep their dates without availability
conversion. It forward-carries missing dates after the first known
prior close; it does not backfill and accrues no reference-based interest before
one is known. There is no first-test-date accrual. Interest uses calendar days
divided by 365.25 and prior-close account balances, as in the existing model.
Existing shared-cash, no-StartPercent and stock `Compounded: True` constraints
remain. No-reference literal-rate results remain unchanged.

With a reference series, omitted or zero `CashIntPct` disables cash interest;
nonzero cash interest uses `max(0, reference rate + CashIntPct)`. `MarginIntPct`
is a signed annual-percent spread on borrowed cash only; omitted or zero means a
zero spread, so borrowed cash is still charged at the reference rate. Negative
effective margin rates are refused rather than floored or credited. Signed cash
or margin spreads are accepted only with a reference series. Nonzero
`ShortPrcdsIntPct` / Python
`short_proceeds_interest_rate_annual` with a reference series is refused;
`ShortLoanIntPct` retains its existing literal-rate behavior. `S.RiskFreeRate`
runtime exposure and dated excess Sharpe remain deferred; scalar metrics remain
unchanged. These choices follow the causal timing contract, but native evidence
is pending and this behavior is not native-settled.

S.FreeCash in own, Extern, Combined and historical forms fails with a cash-model
reason. Own/Extern/Combined trade-value hooks produce identical shared-account
pre-fill values in g_freecash_own/extern/combined; leveraged long reads go from
10000 to -5000, short reads stay 10000 despite receiving sale proceeds. These hooks
do not settle ordinary trading-field timing, separate accounts, interest ownership,
statistic history or futures collateral. Photon Cash is not aliased
to this statistic. The futures fixture has no positive contract-metadata margin
observation. Native TestScan equity/free-cash reads receive warnings because
backtests do not evaluate that output metadata.

MM-13 is a Photon result fix: when maintenance is requested, every result exposes
maintenance_decisions and maintenance_terminal_status from the existing state.
Sparse decisions use full-panel symbol indexes and the latest terminal status,
including None after a breach clears. Disabled maintenance preserves result shape.
This does not claim exchange liquidation or live execution parity.

<a id="public-realtest-style-conveniences"></a>

## Source and expression language

Case-insensitive OHLCV aliases (`Open`/`O`, `High`/`H`, `Low`/`L`, `Close`/`C`,
`Volume`/`Vol`/`V`), public indicator spellings such as `MA_20`/`RSI` and
case-insensitive lookbacks such as `Close[1]` remain supported. New authoring uses
canonical Photon syntax or documented library/data recipes. Imported source rules
do not redefine Photon-authored expressions.

### LANG1 imported language subset (2026-10-11)

Imported RTS supports explicit file `Include` expansion of whole sections,
conditional comments, active-mode Include selection, and file-local Namespace and path placeholders before parse/import/audit. Audit uses that same
effective source, digest and included file/line origins. Notes are inert; dotted
item names are preserved; reserved names and names longer than 80 characters are
rejected. Include-once and physical file identity follow the guide: the native
service inlines Includes before execution, so those behaviors remain unverified.

`Month`, `Year`, `Week`, `Range`/`R`, `WAvg`, `PctChg` and `Contracts` have bounded
lowerings. Calendar fields use the owning clock; local Week tests use Monday-based
Excel numbering, with native Week values still unverified. RTS `Symbol`, `$SYM`,
`$$SYM` and static `SymRef` use a separate one-based, alphabetically sorted full-panel
lookup. Requested per-symbol constants use one-row ClockRows. Ordinary Photon
`symbol` keeps its existing zero-based panel order. Numeric-terminal `?Symbol`
chains and literal comparisons are supported; general runtime strings and dynamic
selectors are refused. Missing/out-of-range SymRef is NaN; unavailable comparisons
and Boolean conditions refuse rather than silently return false.

Callable Library `Arg1`–`Arg9` is expanded as a bounded AST transformation before
ordinary folding. Captured arguments keep the caller's bar/symbol across callee
offsets and foreign scopes. Saved controls cover scalar rolling forms, missing
arguments and runtime FillPrice. Unsupported captured nonlinear/window/item-scope
forms, recursion and more than nine arguments fail by name. Numeric date constants
use source or admitted-window context; RunMode is lowercase `test`. GUI-formatted
dates refuse without DateDisplay, and authored/include ScriptName identity remains
unverified through the service.

The imported syntax was checked against 31 synthetic controls in RealTest.
Strategy Using gives the first template precedence and combines repeated Using declarations.
Repeated ordinary fields, numeric underscores and invalid strategy names refuse.
Ordinary brace comments preserve line locations; meaningful attributes survive.
Unindented fields follow parser membership. Whole quoted EntrySetup and ExitRule literals use
native truthiness (nonempty even when the string is "False"). Nested template
Using also gives the first parent precedence, including diamonds; local template
and strategy fields override inherited fields, matching authored 0.7.2 controls. Authored
0.7.2 controls settle spaced Strategy, Benchmark and Template declarations: spaces
are removed; Extern/@, StatsGroup members and Using require compact reference
spelling. General S.Positions EntrySetup reads keep their existing audit refusal;
the supported flat Shares gate executes with compact names. Indented Import
headers are accepted with the original indentation present in native
import-executed.rts. File-start UTF-8 BOM refuses clearly as unsettled: API 0.7.2
rejects a BOM-prefixed import bundle, and the alternate executed script has no
BOM bytes, so its native error does not settle BOM semantics. Single- and double-quoted ExitRule literals are native-settled: "True" and "0"
trigger exits; empty strings hold until another exit or end of test. Declaration
Boolean semantics retain their existing policy. See
WS_CHEAP for controls and limits.
See WS_SYNTAX.

### StratData F2 (native evidence pending)

Imported `StratData` stores its supported formulas after each completed
test-clock period, after fills, close marks and accounting, for every strategy,
Benchmark, StatsGroup and Combined. Combined excludes Benchmarks. Reads use the
latest completed stored period no later than the formula decision row: runtime
ThisClose on period *t* sees *t-1*; a NextOpen decision evaluated at close *t*
for *t+1* can see *t*. Prehistory is NaN and `[n]` counts stored test-clock
periods. `RTNumber` is that completed test-clock period count, including for
mixed strategy clocks. Same-period dependencies resolve topologically;
positive-lag self-recurrence is allowed and cycles refuse. Supported raw
`S.*[1]` aliases retain their prior completed statistic snapshots.
Existing indicator startup behavior and `UseAvailableBars` apply to stored periods.

The bounded formula language accepts numeric Parameters, arithmetic,
comparisons, scalar math, already-supported summary `S.*` statistics, other
StratData items and existing indicators over stored series. Existing intraday and
compounding restrictions on summary statistics still apply. Over a StatsGroup of
more than one strategy StratData stores what a formula may read there: the group
equity statistics (TWEQ, NetPct, DD*, MaxDD*) and the summed WinAmt, Exits,
investment, dividend, FuturesMargin and RollCosts values; another statistic
(`S.Entries`, `S.WinPct`, ...) refuses the run, as do the equity statistics over
a group of trackers only. Strategy formulas can read their
own items by name or use fixed strategy/Benchmark, StatsGroup or Combined `Extern` scopes. StratData consumers are
limited to `entry_setup`, `setup_score`, `setup_skip`, `max_setups`,
`quantity_expr`, `exit_rule`, `exit_limit`, `exit_stop`, `futures_margin` and
`roll_cost`. Symbol-specific formulas, cross-sectional operations, unsupported
consumer fields, dynamic or negative offsets, same-period cycles and indicators
mixing stored items with symbol or live-stat series are refused.

The compiled core declines StratData through its existing Unsupported route;
`bar_core="auto"` runs the existing research loop. This adds no execution mode
and does not promote live support. The timing and formula boundaries above are
causal implementation assumptions, not native-settled behavior: native parsing
and outputs remain pending.

### Imported function catalogue (native settlement 2026-10-03)

Batch C retains the original 40 pinned RealTest **2.0.99.22** jobs and now
settles 67 isolated forms from the seven failed grouped probes: **55 scans,
12 native runtime-error forms**. Each scan contains 192 rows. Native RealTest
suppresses the entire TestScan output if one item errors; parse/test exit zero
alone does not establish a working form. All 199 catalogue entries have bounded
supported, conditional or refused dispositions. Exact forms, all job IDs and
raw results are in the settlement.
The bounded catalogue is settled; this does not close whole-product gates.

These corrections apply to **imported RTS**. The importer applies source rules
through `normalize_imported_rts_expression` after shared syntax normalization;
`normalize_expression(source="realtest")` retains the existing catalogue-helper
meanings, with the explicit LANG1 RTS aliases, symbol bindings and literal-window
Sum rules above. Ordinary Photon normalization keeps its existing behavior. Both quote styles and digit-leading symbol literals
such as `$1000PEPEUSDT` preserve symbol identity. See the
source-boundary findings
and review repairs. Photon-authored temporal helpers,
radian trigonometry, adaptive averages and trade-statistic empty-history defaults
retain their existing meanings.

| Imported form | Settled bounded behavior |
|---|---|
| `Sine`, `Cosine`, `Tangent` | Degrees; inverse trigonometric aliases already use degrees. |
| `Exp`, `Sign`, `MaxN`, `Rescale`, `NoNan` | Scalar/vector/prepared numeric expressions; MaxN counts ties separately; Rescale extrapolates unless bounded; NoNan honors its replacement argument. |
| `Select`, `Switch`, `InSet`, `Item` | Conditional/key pairs with optional default (otherwise NaN); numeric InSet and constant case-insensitive string membership; Item requires a constant numeric item name or one constant integer `{#}` substitution. No string runtime. |
| `NthOfMonth(weekday,n)`, `Days(date1,date2)` | Calendar weekdays 1=Monday through 7=Sunday, signed ordinal; signed calendar-day difference, including weekends/holidays. |
| `SumSince(condition,value[,count[,nth]])` | Excludes the selected trigger bar; returns 0 immediately and when no trigger is found in the window. Count 0 is all history for nth=1, accumulated once per bar in linear panel work; positive literal count supports positive nth. NaN persists within a segment and resets on a new trigger. Count=0/nth=2 errors natively and unbounded multiple-occurrence forms are refused. |
| `Top(value,digits)` | Leading digits of the truncated nonnegative integer; zero, short values and fractional inputs supported. Negative values and tested `(1234567890,4)` / `(1234567890,10)` forms error natively and are refused. Literal positive digit count only; no blanket numerical claim for untested large values. |
| `DateDay(date)`, `DateMonth(date)` | Numeric YYYYMMDD components. Date(2024,2,29) and DateYear(BarDate) error natively; those function paths remain refused. |
| Constant string functions | Find is case-insensitive, 1-based, missing=0; Match supports case-insensitive `?`/`*`; Length; ToNum parses a leading number or a positive occurrence. Left/Right/Mid/GetField/Replace/ToLower/ToUpper/Format fold constant chains ending in a number. Mid start 0 and 1 both mean the first character; GetField is 1-based. Format accepts constant `{#n}` numeric formatting. No bar-dependent string runtime. |
| `WhenTrue(condition,value[,count[,nth]])` | Includes this bar, default count 0 means all past bars, positive nth searches backward. Literal nonnegative count and positive occurrence; arbitrary prepared numeric input expressions. |
| `Peak`, `PeakBars`, `Trough`, `TroughBars` | Confirmed causal zigzag extrema; percent units (`10` means 10%, `.1` means 0.1%); latest tied extremum, positive occurrence only. |
| `Product`, `Sequence`, `Rank`, `PercentRank`, `RankN`, `PercentRankN` | Full finite literal windows; ordered sequence matches use distinct bars. Time Rank ties get the best rank; PercentRank is 0–100 (count 1 returns 1). RankN returns the nth largest value; PercentRankN takes percentile, series, count. |
| `YInt`, `Slope`, `LinReg`, `StdErr`, `Skewness` | Full finite windows; default regression X is 0..N−1, optional numeric X series; StdErr uses N−2 residual degrees of freedom; Skewness is the population standardized third moment. |
| `CountTrue(condition[,count])`, `Cross(a,b)` | Omitted/zero count is cumulative; bounded CountTrue includes available startup bars. Cross requires current and previous inputs; first bar is NaN. |
| `SigSpike`, `HVOL(count,ppy)` | Current percent ROC divided by previous-count ROC population deviation; explicit positive periods-per-year annualization. Omitted HVOL annualization retains the existing Daily convention; other clock defaults are not newly certified. |

These numeric forms reuse expression evaluation and indicator preparation; the
compiled core consumes the same prepared matrices. Three seeded corpus wrappers
exercise the numeric families, supplied groups and source TradeStat lowering.

Imported `#Rank` ties use stable symbol order, `#DenseRank` ranks highest as 1,
and `#PercentRank` uses ordinal ties: values `[100,100,114]` give ranks `[2,3,1]`
and percentile ranks `[50,0,100]`. The Photon default ranking mode is unchanged.
`#ByGroup`, `#ByMkt`, `#ByEcon`, `#ByCII`, `#ByListNum`, `#ByIndu`, `#BySect`
reuse grouped reducers with explicitly supplied numeric/categorical columns.
Recognized classification columns preserve float64 IDs even with float32 prices;
nearby codes are compared exactly. Missing metadata raises a named error; no
market, classification or list membership is guessed. Native contract-root
grouping is confirmed with supplied market codes. Supplied stock classifications and list overlap now have DATA2/L6 controls below; provider-native classification acquisition remains unproved. Imported `#OnePerSym` refuses direct/transitive bar references
in Data/Library, effective strategy fields (including inherited templates), and
StatsGroup/Combined controls. Bare names and Library function aliases are
followed transitively; bar-independent formulas retain the existing storage
path. `#OnePerDate Extern($SYM, f)` lowers to plain `Extern($SYM, f)`:
native importer controls with ordinary, gapped and MA inputs produce the same
observations (`e870a8d9`/`81f7393e`, `04c253a7`/`46f57e8c`,
`2bb7c479`/`fed0dcd0`). Other `#OnePerDate` forms remain refused; bare
`#OnePerDate C` returns zero natively (`50070ba3`). `#SlowCalc` remains
refused: matching on split-free inputs does not settle split behavior.
Supported ranks, reducers and grouping wrappers use only the current date row;
later-row perturbation/prefix tests cover direct strategy expressions.

The SumSince accumulator is exactly equal to all seven saved successful native
split scans (1,344 cells) and the previous kernel on those inputs. Sequential
floating-point additions can differ from the former repeated NumPy reductions
on general decimal-valued inputs; decimal-native bit identity is not established.
The settlement records the measured numerical difference and performance check.

Native TradeStat reducers return NaN on empty history. Imported forms lower to
an existing trade-count guard and the existing reducer, preserving Photon’s
empty-history zero. Current mapped numeric trade fields run in loop/core trading
contexts; full native count/symbol/history selection parity remains unproved.
`T.Points` is explicitly refused: net split-adjusted points cannot be guessed
from gross price differences or a simplified fixture.

Native runtime-error forms are refused with RealTest named in the error:
SumSince count=0/nth=2 (three split cases), the three Top forms above,
Date(2024,2,29), DateYear(BarDate), ToDate("20240229"), ToDate("2/29/2024"),
ToDate("29-Feb-24") and ToNum(FormatDate(20240229,"yyyyMMdd")). Invalid
ToDate("not a date") returns 0; only digit-free constant invalid text is supported.
Standalone strings and nonconstant formatting/conversion remain clear errors.

DateBars(20240830) and DateBars(20240902) run natively but report negative
distances to future observations: refused under the no-look-ahead contract.
Days(BarDate[3],BarDate) runs but returns finite startup values before three
prior bars exist; lagged-date Days remains refused because causal reproduction
of that startup behavior is unsupported. Calendar Days without lagged dates
is confirmed. Market-calendar Days, general `#OnePerDate` forms, `#SlowCalc`,
adaptive/Wilder initialization, ICDF and native RNG remain explicitly
refused/unreplicated; the bounded Extern lowering above is the #OnePerDate
exception. Forward UntilTrue and negative match occurrences stay refused.
Unsupported context/provider forms remain errors; earlier unsubmitted diagnostics
are retained as history, not requirements for completing these settled split groups.

Existing bounded indicator paths are preserved without a blanket native parity
claim. The catalogue records their literal/field limits, including generic
`This` being available only in supported item contexts, literal-window Sum startup below, and CDF's standard-normal approximation (native CDF(1) differs by
5.63e−9). Native acceptance of broader argument forms does not expand these
paths silently. Completion means explicit bounded dispositions, not complete native numerical/provider coverage.

## Local prices, clocks and value files

### Import and shared-account research workflow

Named templates resolve inheritance and local overrides before strategy
conversion. Unknown bases, cycles and ambiguous names fail import. StatsGroup
`Using` remains membership, not template inheritance. `load(path,
file_bindings={authored_path: local_path})` binds existing local price and
DataValueFile inputs without editing the source. Unused bindings are errors.

A declared CSV Import supplies the test input even when Settings DataFile names
its RTD SaveAs output. A recipe consists of the DataSource groups through its
own SaveAs, keeping a Parent child with its parent. With several recipes,
Settings DataFile selects the matching SaveAs; without an explicit DataFile,
import fails and asks for the intended test input. An unmatched DataFile is an
error. Recipes are not merged.
The conversion note names the CSV used; Photon neither decodes RTD nor searches
for a nearby CSV. Missing sources, native providers and standalone RTD inputs
are errors. The native service accepts exactly one Import section, so
multiple-recipe selection is a documented Photon mapping, not native-settled
precedence. Native one-Import probes support unions of disjoint sources and
identical overlaps; conflicting rows produced no exports and settle no usable
conflict result.

Direct local CSV loading keeps source history and applies the test window.
The Daily-parent/intraday-child recipe loads independent histories and uses
the parent's universe; child-only symbols are excluded (native `0d840f59`).

Batch B native evidence supports literal Daily test windows and NumBars within
them. For January 3–14, NumBars 3 selects January 10, 13 and 14. DateSym SPARSE
does not change a literal January 2–17 window: NumBars 3 still selects January
15–17, although SPARSE ends on January 13. An absent DateSym is a native error.
The original service replaced missing/symbolic Settings dates with literal request
dates and rounded Hourly NumBars to full dates. Fresh WS_CSV controls now settle
local Earliest/Latest and single-Daily NumBars over resolved coverage. Other clocks
and multi-source or symbolic DateSym windows retain their clear import errors.

`ImportMode: Full` reads the declared CSV; AlwaysImport is ignored because the
source is read each run. Literal Import StartDate/EndDate crop source history
independently of the test bounds; pre-test rows within that range remain warmup.
CSVDateFmt MDY/DMY applies to source dates, with case-insensitive keys;
other formats remain refused.
`SymInfoFile`/`SymInfo`, EventListFile and ordered membership use the supplied-data contract below. With no CSV recipe, local Settings/Import DataFile may select an existing CSV/Parquet source. Other ImportMode values, Import NumBars/DateSym/UseAvailableBars and Classification remain refused.

Import DateInput remains a native parse error. Settings DateInput MDY/DMY,
ISO/compact dates, numeric two-digit years and dd-mmm-yy/yyyy forms now use
fresh authored controls. The independently established century cutoff is 49/50:
49 means 2049 and 50 means 1950. DateDisplay does not select CSV input format.
CSVDateFmt controls CSV dates independently. Split-import transport could not
settle inherited DMY parsing for ambiguous Import bounds or CSV tokens without
CSVDateFmt; those forms fail clearly. Missing test bounds resolve from admitted
local coverage. Settings Earliest/Latest and single-Daily NumBars over that
resolved calendar are supported; symbolic DateSym and other clocks remain bounded.

The WS_CSV recipe reader serves fixture execution, window projection, parent/child
loading and the managed adapter. Explicit CSVFields map positions, including
ignored empty slots; Auto/omitted fields detect headers or retain the first
headerless record. Native header/preamble, first normalized duplicate, uppercase
CSV symbol and literal-space rules are covered. Missing Open/High/Low use Close
or the observed extrema, missing Volume is zero, and missing Close removes the
row. Generic Photon loaders retain their prior behavior. Native permissive
malformed-number coercions deliberately receive named local errors.

CSVDelim Comma/Semicolon/Tab and CSVNumFmt Point/Comma support quoted grouping.
List declarations union in order, then exclusions apply; matching ignores case
and retains the first authored spelling. CSV list columns containing symbol,
ticker or underlying contribute symbols. DataPath reads immediate CSV files,
uses filename identities and merges later source overlaps while preserving other
dates. CSVFile and a contiguous folder group may coexist in either order;
interleaving folders across CSVFile fails clearly because grouped metadata cannot
retain that priority. Explicit CSVFile requires Symbol; generic Photon filename
fallback remains available outside an RTS recipe.

NoWeekends applies before latest removal. RemoveLatest removes the globally latest
admitted daily date after lists, Import bounds and weekend filtering; Hourly
controls show no removal. Import filters determine source history, while Settings
bounds preserve earlier admitted warmup. ExcludeIf remains refused because native
terminal-bar evaluation changes earlier admission when future prices change.
Native remembered-RTD/default-data context for extreme-year Import Earliest/Latest
is unresolved; no fixed historical/future cutoff is inferred. Local CSV mapping
resolves supplied coverage and does not emulate that external native context.
DATA2/L6 authored controls now settle tagged-list numeric membership; service Include/Namespace staging remains qualified separately.
Evidence and exact boundaries: WS_CSV native controls.

### Available bars and supplied parents

Imported literal-period `MA(series,n)` counts physical symbol price bars rather than union-calendar gaps. False/omitted UseAvailableBars requires the full window; True permits the available prefix. A missing expression value on a physical bar poisons its window. Scalar, vector, prepared, static Extern and strategy-clock paths share this imported lowering; Photon-authored MA retains its route.

Literal-window imported `Sum` likewise returns zero until ready with False, or prefix sums with True. Captured missing Library arguments preserve the strict zero prefix. Literal fractional MinN ranks truncate for RTS; Photon behavior is unchanged. Highest, Lowest, MA, PercentRank and Avg have bounded `min(BarNum,n)` available-bar forms with static n; arbitrary varying counts and other unimplemented functions refuse. ROC still needs n preceding bars. Median, NthOfMonth and available-bar controls have saved witnesses; RSI startup/seeding retains an expected failure.

Authored Data/Library PeriodSelected shadows the built-in item; undefined PeriodSelected refuses. Unused string Data is dropped with a note; referenced strings refuse. Imported #OnePerDate/#OnePerSym boundaries are in the catalogue above.

Supplied Daily-parent/child recipes retain independent source windows and parent universe. An unproven terminal child day retains the last completed parent, including lags. Unlagged supplied-parent MA reads then refuse where independent parent warmup differs from native; completed C/V and lagged C/MA remain usable. An End-labelled bar reaching the logical day boundary proves completion. Native full-current-parent visibility is a deliberate causal difference.

Evidence: MA correction, available-bars E2, LANG1, parent-consumer repair.

### Numeric DataValueFile

DataValueFile reads named numeric columns with symbol isolation and supports Daily or
intraday Data clocks; imported Weekly/Monthly declarations are native parse errors.
Photon-authored Weekly/Monthly value files retain closing-day keys, with Align moving
an in-lifecycle record to the next period close. A separate
`Time` column supplies exact minute timestamps. Native `dvf_hourly_combined_timestamp`
ignores combined times in `Date` and places them at the day's final supplied bar.
Photon refuses timed Date fields to prevent publication before the authored timestamp.
Date-only records on an intraday grid publish only at an End-labelled bar reaching next
midnight or the first observed bar of a later date. An arbitrary last mid-day bar proves
neither timestamp nor day completion. Daily producer grids retain completed-day keys.
This causal difference keeps historical publication stable when input is extended.
Subminute Time records are refused because native truncates seconds and can expose a
record before its authored timestamp. Data `BarTimes: Start/End` is retained and ignored
with a note: these probes have the same exact-Time matching.

Records outside each symbol's observed lifecycle are discarded. Dates absent from the
union calendar (including weekends) are discarded even with Align. Uniformly aligned
declarations can move a union-calendar record over an interior symbol gap.
The final raw-first, aligned-first and separate-file probes all drop GAP's January 8
record rather than moving it to January 9. Declaration order is ruled out; the
separate aligned file still contains both raw and aligned field names. The broader
CSV-column/file coupling remains unresolved. Aligned gap reads from CSVs containing
both declared modes are refused, including those separate-file bindings; raw exact-date
reads and previously verified uniform alignment remain supported. Blank
cells do not overwrite earlier numeric duplicates; the last numeric value wins.
Fill carries available values forward over physical bars without backfilling; Pad
sets empty physical slots to zero, and Fill takes precedence when both are declared.
The paired later-record perturbation preserves all earlier scan values and trades.

## Supplied stock metadata, events and lists

Local literal/TXT/CSV IncludeList occurrences retain order, names and overlaps in
`realtest_source.ordered_include_lists`. `RealTestSourceModel.first_list_number`
and `is_in_list` expose the shared payload. Literal `InList("name")`/`InList(n)`,
`ListNum` and `#ByListNum` use that payload on the managed and direct backtest
paths. Native 2.0.99.22/API 0.7.1 scans settle ordinal and tagged overlap,
case-insensitive tag lookup, union membership for repeated tags, empty-list
ordinals, and implicit list 1 when no IncludeList was authored. Missing names or
ordinals yield zero membership; ListNum is the first containing list's number.
Each requested numeric binding stores one per-symbol ClockRows row; grouped
calculations use the existing list_num group column. No membership panel is added
to price data. Dynamic/noninteger selectors refuse. The namespace native control
qualifies import tags before the service's separate Import stage; this is a
staging correction, not evidence for native Include/composition behavior.
See `tests/fixtures/realtest_ws_lang/l6/` and `tests/test_realtest_ws_lang_lists.py`.
Provider watchlist names remain unsettled. Daily S.LongInv/S.ShortInv now use L4 completed-owner investment snapshots; instantaneous exported exposure is not substituted.

Explicit SymInfoFile/SymInfo CSV files merge stock fields in authored file and
row order: the last nonblank field wins; blanks and absent columns retain prior
values. Native controls settle Sector/Industry/Name/Exchange/Currency/Type
literal predicates, their missing `n/a` text default, case-insensitive comparison,
leading-space removal and retained trailing spaces. Sector/industry group labels
are case-insensitive. Missing grouping classifications still refuse: native
returns the input value rather than a rank for the observed missing-group rows;
that behavior is not implemented. Bare metadata string output remains refused.

Native numeric controls settle Shares/Float/GICS and InfoDelist, with zero for
missing symbols/fields. Shares/Float retain fractions, GICS retains its integer
code and InfoDelist encodes an ISO or YYYYMMDD supplied date as YYYYMMDD. These
extras retain float64 precision in float32 price caches. Other date formats
remain refused at the existing lifecycle boundary; the single native MDY probe
does not establish a general date policy. Repeated stock metadata rows are
settled. FUT1 native controls also settle later nonblank/nonzero instrument
economics; zeros retain earlier supplied values and otherwise use native defaults
(PointValue/PriceMult 1, TickSize/Margin 0). Currency predicates do not set accounting economics, and
InfoDelist does not invent a date-driven exit. Explicit lifecycle evidence and
cross-source contradiction checks remain. Current metadata is not historical
PIT evidence.

Import EventListFile accepts named Symbol/Date/Type/Value and optional Time on
daily bars. Native controls settle literal Event(type[, latest]) exact/latest
values, zero updates, before-open/same-day events, dividends/Event(-1), and
in-range off-grid latest carry. An off-grid event has exact zero and updates
latest on the next physical symbol bar; rows before the symbol's first bar are
ignored. No event creates price rows. CSVDateFmt applies per file; ambiguous
inherited DMY dates require an explicit format.

**Deliberate causal difference:** native daily scans expose numeric 160001 and
clock 16:00:01/17:00:00 announcements on the event date. Photon retains its
next-physical-bar shift for after-close events and terminal-event warnings;
copying native here would expose an announcement before the completed bar.
Conflicting duplicate native events do not establish a reliable authored-order
rule, so conflicts and shifted collisions remain refused. Intraday and unsafe
early-close timing also refuse. Dividend and Event(-1) share one authoritative
series; cash entitlement still requires the explicit action policy and coherent
price basis. No action policy is inferred from a DIV column.

The covered subsets above are **native-settled**, replacing the earlier API
0.7.0 service-refusal boundary. Numeric TestScan export attempts failed despite
successful parsing; numeric conclusions come from retained native trade-value
exports, not those failures. Authored sources, successful exports, job outcomes
and complete receipts are in
`tests/fixtures/realtest_stock_data/native_071/`. This does not establish provider
PIT, taxonomy or adjustment parity.

The shared `load_realtest_stock_recipe` reads explicitly supplied PhotonData
recipes with sync/realtime disabled, explicit symbols and exact resolved-symbol
checks. A Current & Past supplied union requires independent entity identities
and expected bar keys. Requested $SPX membership uses offline GSPC.INDX member
pairs and requires independently supplied covered session dates; it retains
all union bars and does not exit held positions. This is supplied-data support,
not native Norgate source parity. Automatic Norgate aliases, adjustment modes,
dividend acquisition, current profile backfill and F.xxx/F.xxx.Date remain
deferred and cannot silently fall through to an economically different import.

## Order execution, rounding and missing bars

### Execution edge settlement (batch F, 2026-10-04)

Strategy `MaxEntries` uses the existing one-member StatsGroup entry limit. It counts
actual fills within the strategy period; unfilled limits consume no allowance, and
opening exits release capacity before replacements. It is independent of MaxSetups
and MaxPositions. Templates and existing parameter/S.Positions group formulas use
the same route; unsupported group-limit combinations remain clear errors.

Imported absolute `ExitQty`, `ExitLimitQty` and `ExitStopQty` round down by a static
`QtyRound` before conversion to the engine's fraction of the current position.
Zero disables rounding, omitted QtyRound retains the RTS default of one share,
below-step quantities make no fill, and an explicit full exit drains the residual.
Unscoped `Shares` and `Extern(@Self,Shares)` in these fields mean the current
position; `Combined(Shares)` maps there only in a single-strategy script. Wider
scopes refuse because the exit context has no aggregate position quantity.
Decimal steps use reciprocal scaling before truncation, with no added tolerance:
native .1/.3/.5 and .1+.2 controls retain the intended lot boundaries.
Dynamic QtyRound with authored partial quantities still refuses. Early-entry native
controls retain the pre-change step; late-entry controls after the step changes to
one exit 12/12/6 shares for requests 11.5/11.5/residual, under both close and next-open
timing. These are neither the proposed initial-step 10 nor truncated entry-step 11;
the capture/rounding rule remains unsettled. No frozen-step state or guessed rounding
rule is added.
Photon-native fractional exit quantities retain their behavior.

Direct literal `IF(NaN,a,b)` chooses `a`, `not NaN` is zero, and leading literal NaN in word
`and`/`or` propagates NaN, matching saved native controls across all evaluation paths.
Imported `&`, `|`, `&&` and `||` are native syntax errors and are refused, including
in preserved output formulas; quoted strings are unchanged. Computed NaNs remain
incomplete: scalar/vector/prepared IF/not use NumPy/Python coercion, while FlatExpr
uses finite/nonzero coercion; native computed word-Boolean cases do not establish a
general short-circuit rule. These differences are documented, not native parity.
Follow-up native controls settle `0/0` as zero, right literal NaN as true for
Boolean 0/1 operands, and `(NaN) and 0/1` as 0/1; bare `NaN and 0/1` still
propagates missing. Boolean conditions using runtime self-difference division,
literal-NaN aliases
and bare MA warmup conditions (including aliases) now produce clear import errors
where the existing evaluators cannot preserve native missing-value provenance.
Availability predicates and comparisons are Boolean boundaries in the importer refusal
check, including nested `not IsNan(#Avg(IF(filter,value,NaN)))`. Native `cross_basic`
confirms that #Avg excludes the NaN-selected members. Missing-value producer refusals
still apply outside those boundaries. Explicit comparisons retain their existing contract. Native4 settles the bounded
nested forms: `IF(NaN and 1,a,b)` and `not (NaN or 1)` stay unavailable,
`IF((NaN) and 1,11,22)` returns 11, and `not ((NaN) or 1)` returns zero.
These source forms lower to constants/missing numeric expressions on both engines;
other nested missing conditions still refuse. Finite literal numeric OR preserves
the selected operand (`5 or 7` is 5); numeric AND stays Boolean (`5 and 7` is 1).
General runtime numeric word-Boolean behavior is not settled by these constants.
Literal numeric OR with RHS NaN outside the proven 0/1 operands refuses, including
when its left child folds to such a number; no mixed numeric/NaN result is guessed.
Saved score controls select +10 ahead
of NaN/Inf and -10; direct position-dependent SetupScore is explicitly refused,
and runtime EntryScore uses the existing loop eligibility fallback.

Weekly market NextOpen uses the first observed symbol bar of the next week under
both AllowMissingBar policies, retaining the original decision row. Weekly target
ThisClose reductions use the last observed close within the current week when its
last symbol bar is missing. Adds and the new leg of a reversal need an observed
execution bar. Both engines preserve the decision and order records; daily and
monthly target behavior is unchanged because native F supplies no answer there.
Held follow-up controls now support Weekly NextClose rule exits at the following
week's close and Weekly ExitLimit/ExitStop with explicit ThisClose/NextClose
timing. Price levels qualify the last observed close of the current week at its
end; zero levels make no order and future prices cannot qualify the current week.
Daily and Weekly queued close exits retain independent clocks. Weekly NextOpen
targets add, trim, flatten and reverse on the next week's first observed bar.
Weekly target NextClose still refuses: even corrected native controls never hold.
Monthly and unsupported price-order boundaries remain unchanged. Local projections
retain Photon's causal trailing-period policy. Native evidence and all check receipts are in
batch F findings.

Owner-approved diagnostics now label the quantity formula actually selected and
qualify zero-trade counts as compiled/static, excluding runtime/gated signals.
The existing publication collector already deduplicates identical structured
warnings; snapshot-only and distinct warnings are retained. Backtest
`statsgroup_exited_this_bar_mode` / `sg_exited_mode` accepts `free` or `blocked`;
the removed `cross_strategy` value raises a clear error. The live allocator still
accepts it and was outside this change.

### Engine batch settlement (0.10.0, 2026-10-05)

Native RealTest 2.0.99.22 evidence is saved in the
F1b findings,
including six ThisClose follow-ups, and the
defect findings.
Fixtures in `tests/fixtures/realtest_f1b` and
`tests/fixtures/realtest_engine_batch` exercise both engines.

A placed entry order reserves slots, categories and money from creation until
fill, cancellation or expiry. A stop/limit candidate with an unavailable price
on its own decision row places no order. A rejected candidate is not retried
in the same selection pass; rejected or expired orders are not carried.
MaxEntries remains a filled-entry budget. Photon-only spill remainders retain
their money reservation; a partial position and its remainder occupy one slot.
The [reservation contract](DSL_REFERENCE.md#working-entry-orders-and-limits-reservation-contract)
defines each limit. The working-order/materialization switches are removed;
their result-equivalent values are dropped and other values raise a migration
error even under permissive validation. See
[removed options](ENGINE_OPTIONS_QUICK_REF.md#removed-in-0100).

An order whose last bar ended unfilled now releases its reservation after the
bar's fills, intrabar exits and re-entry pass, before a new allocation pass for
unadmitted ThisClose candidates. A Daily order on Hourly data expires at the
session's last hour. Native daily/hourly cases `5d127287`/`0bd40136` and
follow-ups `tc_two_dead` (`5af96038`),
`tc_mixed_daily_order_hourly_tc_last_hour` (`2eba17f3`) and
`tc_daily_strats_on_hourly` (`697c7dec`) match this release. An order still
eligible to fill at the close is not released before that fill; spill remainders
do not expire in Photon's spill model.

Ordinary price orders are ranked before same-bar ThisClose entries, as native
places the bar's price orders before its ThisClose selection; the former
strict xfails `tc_rank_first_filled` (`fdf57506`) and `tc_dead_and_filled`
(`ee717116`) pass on both engines. Photon also retains the causal reservation for a Daily order on Hourly
data until fill or expiry, instead of native's morning release based on its
later Daily non-fill (`fa417bc0`, `adb75257`, `63e0409d`).

The `t1_exit_limit`/`t1_exit_stop` controls retain a Daily position's Combined
MaxExposure until the actual intraday exit. The `t1_positionsum_combined` and
`t1_positionsum_group` controls exclude a Daily pending limit from PositionSum
before its intraday fill and include it afterwards. Each has a no-touch control
changing only the later high/low and its Daily aggregate; morning decisions stay
identical. These pin existing Photon semantics, with no engine change. Native
confirmation for these cases in RealTest 2.0.99.30 remains pending.

A NextOpen exit decided at a bar's close cannot free a slot for that bar's open
entries (defect A: `3f57af18`, `487037c4`). Percent and Value quantities use
the order price without a fill-price clip (defect B: `15269be9`, `87c5574a`,
`c528c24e`). `QtyPrice: FillPrice` maps to `qty_price="fill_price"` and sizes
at the fill (`aec5c718`, `1a135d1e`, `e9edfbf1`, `4cd00cf8`). An entry
stop/limit of exactly zero is absent; with neither leg left the entry is a
market order (defect C: `f911368b`, `c1a92082`, `6417da2f`, `438b08d9` and
short mirrors). Negative levels stay literal. Omitted AccountType imports as
Margin; static MinFreeCash is supported on the ordinary RealTest allocation path
(see the bounded economic contract below).

Stop and limit together form a stop-limit order: the stop triggers it and the
limit bounds its fill (`c734743e`, `1c2bbdb8`, `f37a1df7`, `bac4ab3d`).
Native ambiguous timing with a limit below the long stop gives no fill
(`52a0e99c`); see the DSL reference for the full rule. EntrySkip `O` reads
the setup bar's open, as Photon already did (`35d9dae1`).

In SetupSkip, plain OrderSum reads the strategy's accepted orders in the
current allocation pass plus the candidate; Combined reads all strategies'
orders plus the candidate (`1c26b1bd`, `431dea94`, `004fb21f`, `08caecfa`).
Skipped candidates and positions are excluded (`891579c0`, `f57105c0`).
Order values use the order-price anchor, without a future fill-open read.
The same candidate-inclusive rule applies to NetExp and stripped NetExp guards.
The imported `order_only` form, `OrderSum(Side * FillFraction)`, sums the
strategy's own orders of the pass plus its candidate (`29a4d40a`, `9c33ea52`,
`5d37a0a5`). Re-entry starts a new pass. F6 removes the opt-in sparse allocator and its
shadow paths; supported runs use the remaining allocator and eligible core.

In Orders mode, `stale_symbols` explicitly reports per-bar data failures.
A held reported symbol keeps its position without a symbol-end exit, receives
no orders and is listed without a bar. An unreported missing tail keeps the
backtest's symbol-end behavior, so actual delistings are not guessed away.
Photon fixes also clip frozen RealTest-selector fills to a cash account's
available cash, count queued ThisClose orders in pyramid caps and restore
EntryScore fill priority.

### Ambiguity and per-strategy rounding

`.pts` Settings Ambiguity and uniform/template `.rts` Ambiguity map to
`engine_options.ambiguity_mode`. Omitted RTS Ambiguity maps to `default`.

Explicit RTS `QtyRound` and `PriceRound` accept nonnegative scalar steps or
prepared market/Data expressions independently per strategy. Zero disables
that strategy's rounding; omission retains existing global defaults. Imported
omitted QtyRound retains the whole-share default. Quantity steps truncate
shares, while price steps use the existing nearest-step price rounding.
Explicit strategy steps take precedence over global rounding. Exchange lot
constraints still apply where instrument metadata provides them.

Quantity steps use the order's setup context, including carried orders. Final
fill-price steps use the fill context. Pinned RealTest 2.0.99.22 synthetic
controls exercise changing steps and non-grid prices. These checks do not
establish every possible order-trigger or partial-exit rounding combination.
At every order level, Photon applies its optional directional
`price_round_step_ge1` / `price_round_step_lt1` first, then strategy/global
PriceRound last. For a long limit 10.3, a global step .2 gives 10.2 and
PriceRound .25 gives the executable level 10.25. Fresh, scheduled and carried
orders use the same sequence; final modeled trade prices round after slippage.
RealTest uses PriceRound alone. FUT1 native controls settle the supplied
SymInfoFile TickSize default: omitted PriceRound uses TickSize; explicit 0
disables rounding. TickSize does not quantize source bars, and Photon does not
infer historical ticks from today's exchange values. Explicit PriceRound
and the configured `rt_price_round_field` remain supported. See
price-step evidence.
Formula-valued steps accept prepared data and parameters, not position or
allocator runtime state. Explicit per-strategy rounding is research-only;
unsupported live/protocol paths reject it.

### Per-strategy missing-bar and zero-volume policies

`.rts` import maps explicitly authored literal `AllowMissingBar: True|False`
and `AllowNoVolume: True|False` values to per-strategy research/backtest
policies. Omitted fields remain unset so existing Photon/Python global policy
defaults and previously supported configuration identities do not change.
Scripts that require native omitted defaults for parity should author both
fields explicitly.

`AllowNoVolume: False` rejects flat zero-volume padding bars but permits a
nonflat finite OHLC quote whose volume is zero, matching the pinned native
controls. `AllowNoVolume: True` bypasses only the volume restriction; it does
not make a missing or nonfinite price executable. These policy fields are not
promoted on Python-protocol or live-safe paths and those paths reject explicit
use rather than ignoring it.

### Missing quotes and valuation

Imported scripts enable `rt_source_lifecycle`: a wholly absent OHLC bar carries
its last observed positive close for valuation, without supplying an executable
quote or advancing the observed-bar count. A temporary gap followed by a returning
quote does not end the symbol. Partially invalid bars and observed zero prices
remain data errors.

Historical runs settle open positions when a symbol's physical source history ends
before the rest of the dataset, on that symbol's **last bar, at its close**, with
`exit_kind="end_of_data"`. This is independent of `EndOfTestExits`, which continues
to govern global end-of-test liquidation. The existing loop and compiled core use
the same settlement path and authored settlement costs. The old
`liquidate_on_symbol_end=True` input is result-neutral; False is refused because
historical endings now always settle. Explicit live `stale_symbols` still retains
positions through reported missing bars rather than declaring an ending.

Every result includes `symbol_data_endings`: symbol, last bar/date, whether explicit
delisting evidence backs that date, and the supplied delist date/source. A matching
`DelistDate` from SymInfoFile or `DelistDate`/`delist_date` from an explicitly imported
exchange-specs DataValueFile backs the report. Missing or mismatched evidence emits
“data ended early, not a known delisting”. It does not block ordinary runs, even
with strict exception handling. Delisting information confirms the source ending;
it does not impose another date-driven liquidation, except with a settlement price:
`instrument_metadata_by_symbol` `delist_price` (cash per share, a PhotonTest extension)
with a `delist_date` on or after the last bar closes open positions at that price
on the first row on or after the delisting date, with `exit_kind="end_of_data"`,
even when the symbol has no bar that day (Rust core). No ending record is invented
for a symbol with no source bars, and no date is invented for an undated low-level
matrix input.

**Native boundary:** four fresh RealTest 2.0.99.22 cases on 2026-10-06 confirm Daily
last-date close settlement. Hourly native instead closes an existing position on
the first eligible bar of its final calendar date, and a position entered that date
on the next eligible bar, even when later hourly bars remain. Photon follows the
owner's explicit last-bar-close contract and therefore differs from that native
hourly behavior. The 12:00/16:00 final-source controls both exit natively at 10:00,
150. Photon settles at 12:00/152 and 16:00/156 respectively.

### Daily entries on hourly bars when a symbol lacks bars

RealTest 2.0.99.22 fills a Daily NextOpen entry at the symbol's first bar from the
next day's first bar on: a later bar that day when the first is missing, or the next
day it trades. A Daily NextClose entry fills at the symbol's last bar of the day
holding its next bar (the last available close when the day's last bar is missing)
and places no order ("no data") when the symbol lacks that day's first bar (job
`c9cc5c25`; also `0ca286b3`, `2f6eb95b`). With `AllowMissingBar: False` neither
carries past the next day: a symbol without any bar that day places no order (job
`0ef0d6d4`; `AllowMissingBar: True` behaves as the default, job `42d93552`). Photon
does the same on both execution paths through per-symbol execution rows
(`allow_missing_bar=False` keeps the fill in the next day); nothing changes for
symbols that have the bars. Target strategies (`DynamicSizing`) keep their common
rows: RealTest's behaviour for them is not settled. Example: decided on Wednesday, a symbol without Thursday's 10:00 bar buys at
the 11:00 bar's open (NextOpen) or not at all (NextClose); one without Thursday's
12:00 bar buys a NextClose at the 11:00 close.

On the decision day, Daily/Weekly/Monthly calendar periods use the bars the symbol
actually has: first open, high/low extrema, last close and summed volume. A partial
period counts as a decision if it has any physical bar; a wholly absent period
does not. Daily NextOpen/NextClose decisions therefore survive missing first or
last decision-day bars. A Daily ThisClose entry still requires the execution bar.
Close-time rule exits can settle at the period end using its last observed close;
NextClose waits for the next period end with a bar. AllowMissingBar does not
alter the decision-period aggregate. Intraday coarse clocks still require every
base bar. Native cases `DD_daily_values`, `DD_exits_carry` and
`DD_weekly_on_daily` are in the
decision-day settlement.
Weekly fill-day and target/price-order boundaries are described in
[execution edges](#execution-edge-settlement-batch-f-2026-10-04).

## Sizing, capacity and costs

### MaxPositions and disabled entries

MaxPositions is an integer slot cap after native half-up resolution (2.5/3.2/3.7
becomes 3/3/4). `QtyChangeMaxPositions`/`SetMaxPositions` are quantity-context
multipliers only: they never scale the literal or expression cap. The obsolete
`dynamic_max_positions_v2` switch refuses. Direct, managed, loop/core and live cap
resolution share this boundary. An imported full-panel crypto control changes
its trade count under the corrected MaxPositions rules.

Imported numeric Quantity zero disables new entries while retaining the strategy,
config and signal probes. Non-imported Python numeric constructors still require
positive quantity; deliberate disabled entries can use `quantity_expr="0"`.
Negative quantities, target/live validation and registered Python quantities are unchanged.

### Entry formula timing

RealTest evaluates entry formulas using the same bar as EntrySetup:
the bar before the entry bar for NextOpen, Intraday and NextClose entries, and
the entry bar for ThisClose. Photon applies the same row to compiled and
runtime entry formulas alike, including `Quantity`, `QtyFinal`, `SetupSkip`,
`EntrySkip` and `EntryScore`, so adding a runtime term such as `S.Equity * 0`
never changes which bar a formula reads. Account and position state inside
those formulas is read when the entry is processed. `entry_quantity_expr_timing`
defaults to `"setup_bar"` in RealTest compatibility runs. See the entry scenarios
and Quantity in the [RealTest documentation](https://mhptrading.com/docs/). ThisClose
entries with an entry limit or stop follow Photon's unshifted ThisClose rule;
the guide is not consistent about that case.

### Entry sizing base

RealTest 2.0.99.22 evaluates a strategy's allocation (`S.Alloc`) at the start
of each date, so an entry sizes from the account at the close of the bar
before its fill bar: the decision bar's close for NextOpen, NextClose and
NextOpen limit or stop orders, and the previous close for ThisClose (not the
ThisClose bar's open or close). StartPercent sleeves follow the same rule on
each sleeve's own equity.
Example: an account worth 1,000,000 at Tuesday's close and 1,180,000 at
Wednesday's open sizes a 1% NextOpen entry decided on Tuesday at 10,000.

Photon's percent base and its `Equity` formula variable are that allocation,
on both execution paths (outside `alloc_base_mode="cash"`, which keeps the
cash at the open). `S.Alloc` is an alias of `Equity`. RealTest's `S.Equity`
and `Combined(S.Equity)` in a formula are different values, read live; see
the next section.

### Own and account equity in formulas

In a formula (outside `Allocation`), RealTest 2.0.99.22 reads `S.Equity` as the
strategy's own equity and `Combined(S.Equity)` as the account, both live when the
formula runs: open positions at the formula bar's close, realized P&L and cash as
they stand (an exit at the fill bar's open counts). The own equity is AccountSize
plus the strategy's own P&L net of its commission without StartPercent (also beside
`Compounded: False` or an `Allocation` formula), its sleeve with StartPercent.
Photon provides them as `OwnEquity` and `AccountEquity` (Quantity, QtyFinal, exit
rules and levels, StrategyScore, EntrySkip), on both execution paths; the RTS import
maps `S.Equity` and `Combined(S.Equity)` in strategy formulas to them (`Extern(...)`
arguments keep their scope meaning). Example: in a shared account of 1,000,000 a
strategy whose own position gained 50,000 by Wednesday's close sizes a NextOpen
`S.Equity / 1000` entry decided on Wednesday at 1050 shares, whatever the other
strategies did; if that position is sold at Thursday's open at a higher price, the
entry at the same open reads the realized price.

On intraday bars RealTest reads both from later bars than the order's (an Hourly
ThisClose reads the day's last close; an order filling at a day's first bar reads
that day's second bar close; jobs `9d0974bc`, `78e35fff`, `ec5c98f0`, `70171a1a`).
That is a look-ahead, so the import refuses `S.Equity` and `Combined(S.Equity)` in
formulas on intraday data with a clear error. Entry setups read no runtime state in
Photon, so they stay import errors there too.

### Allocation formulas

RealTest's `Allocation` sets a strategy's `S.Alloc`, evaluated at the start of each date
like the default (so at the close of the bar before the fill bar). Photon imports the
three documented bases, optionally times or divided by a positive constant (a number or a
numeric Parameter, on either side of `*`), as the strategy's `allocation_basis` and
`allocation_scale`:

| RTS `Allocation` | Photon | S.Alloc (RealTest 2.0.99.22) |
|---|---|---|
| `Combined(S.Equity)` without StartPercent | default | the account |
| `S.Equity` with StartPercent | default | the strategy's sleeve |
| `Combined(S.Equity) * k` (any other case) | `combined`, `k` | the account times k (a sleeve strategy included, idle capital counted) |
| `S.Equity * k` (any other case) | `own`, `k` | the strategy's own equity: AccountSize plus its own P&L net of commission without StartPercent, its sleeve with StartPercent |
| `S.StartEquity * k` | `start`, `k` | the fixed start: AccountSize without StartPercent, the sleeve start with it; losses do not change it |

Example: in a shared account of
1,000,000, a strategy with `Allocation: S.Equity` that made 50,000 and paid 30,000
commission sizes a 1% NextOpen entry from 1,020,000 while the account is 880,000.

The basis feeds every use of the strategy's S.Alloc on both execution paths: percent and
value sizing, `Equity` in its formulas (entry, SetupSkip, scores, QtyFinal), pyramiding,
Reduce and the percent StatsGroup/Combined limits. RealTest rejects a percent literal (`Allocation: 25%` is a
syntax error, job `6d80e010`). Other formulas, trackers, target strategies (`DynamicSizing`, which size
from the account times their static allocation), `QtyPrice: OrderPrice`, capital sizing,
`alloc_minus_orders` and cash sizing bases are refused with a clear error. `S.Equity` in another
formula is the strategy's own equity whatever its Allocation (`OwnEquity`, job `5fe2ac74`).

### Group exposure limits use the entering strategy's allocation

RealTest 2.0.99.22 checks percent-based StatsGroup and Combined limits
(MaxExposure, MaxLongExp, MaxShortExp and the net limits) by dividing the
group's dollars, including the new order, by the allocation (`S.Alloc`) of the
strategy that is entering. Sixteen native controls reproduced this behavior.
Example: StartPercent sleeves A/B/C = 30/30/10 on 100,000, Combined
`MaxExposure: 50`, B holding 12,000 and C ordering 2,000: 14,000 / 10,000 =
140%, so C is skipped. The same holds in a shared account when a strategy has
its own `Allocation` formula. With one shared account and default allocations
the base is account equity.

Photon does the same (ledger CASH-8, decision 2026-10-01): a percent StatsGroup
or Combined limit divides the group's dollars, including the new order, by the
entering strategy's sizing base. With one shared account and combined equity
(the default) that is the account equity, as before. With StartPercent sleeves
(separate accounts), or a shared account without combined equity where each
strategy has its own `allocation`, it is that strategy's own equity base.
Dollar limits (MaxInvested and its long/short forms) and Photon's account-level
exposure options are unchanged. A strategy with an Allocation formula uses its own
S.Alloc here too (see [Allocation formulas](#allocation-formulas)). Consequence to know: a small sleeve can be
blocked by the positions of larger sleeves in the same group, because the
group's dollars are measured against the small sleeve's allocation.

<a id="bounded-costs-and-capacity-ws_caps-2026-10-11"></a>

### Costs, caps and dividend ownership

The saved native controls are in `tests/fixtures/realtest_costs_caps/`; the
managed native tests assert actual compiled-core execution as well as loop
results. This scope does not implement general dynamic cap expressions.

OpenSlip, CloseSlip, LimitSlip and StopSlip are strategy expressions in price
points. An authored slot, including zero, replaces generic Slippage only on
that fill route. Gap fills use OpenSlip. Close-qualified ExitStop/ExitLimit and
end-of-test liquidation keep generic Slippage. Native DynamicSizing reductions also keep generic Slippage, while
their entries use the open/close slots. Actual-close Photon pyramid adds use
CloseSlip; that aggregate-pyramid route is a local contract check, rather than
a claimed native RTS pyramid mapping. Existing generic/bps costs, commission and price rounding retain
their paths. IgnoreDividends is a static Boolean suppressing that owner's
separate dividend cash and trade P/L, including FIFO target partial exits; it
does not change adjusted prices or splits. FeesList binds the first two CSV columns once, sums duplicate dates,
and credits signed amounts once to its owner and the physical account.
Nontrading dates advance to the next trading date. Native hourly tests omit
fees on their first actual test date. Fees affect net P/L and equity rather
than external-capital CashList accounting. The statistics contract below settles bounded Daily
fee profit/TWEQ and calendar CAR/AAR; net-dollar fee parity alone
does not establish other owner return-percent conventions, intraday native metrics,
or fee-affected native dollar drawdown.

Static literal/parameter MaxNetInv, MinNetInv, MaxNewExp, MaxNewInv, MinFreeCash,
MaxSymExp, MaxCatExp and MaxCatInv use an optional eight-column group table;
the existing ten-column table is unchanged. Strategy, StatsGroup and Combined
membership and allocation bases use the existing group machinery. Exposure
percent points are converted once. Net dollar bounds are signed and zero is
a real bound. Reduce clips upper headroom, then rechecks every bound.
MinNetInv alone skips an oversized short even with Reduce; another cap can
reduce the candidate before its final lower-bound check. The net bounds are
one-sided (owner decision 2026-11-15; native RealTest differs):
a long meets only MaxNetInv/MaxNetExp and a short only MinNetInv/MinNetExp, so
a risk-reducing entry is never blocked or resized by the bound it moves toward.
Every decision-time cap values held positions at quantity × the decision-close
mark and divides by that close's equity, whatever `QtyPrice` says (owner
decision A3, 2026-11-15); the fill's buying-power check keeps the
open marks. A stop or limit order resting from an earlier bar counts at quantity
× its order price (the guide's OrderPrice rule), not at the current mark.

MaxNewInv/MaxNewExp count original selected entry notional, including unfilled
orders and zero/partial QtyFinal. Native controls settle the reset at each
execution bar, including hourly bars on the same date. Symbol/category
monetary caps count gross logical notional; opposite sides do not net.
Category zero is active and each held/reserved entry keeps its entry category.
MinFreeCash checks signed setup cash and candidate commission. Native accepted
reservations add commission to the setup book for either side; this behavior
is isolated from actual fill cash, which debits commission normally.

These new caps require ordinary RealTest allocation. Target/pyramid variants
and general MinFreeCash formulas remain named refusals. Ordinary futures
MinFreeCash uses signed collateral and debits candidate commission, as settled
by the slice 2 native controls; the stock reservation rule above is unchanged.
Cash-account settlement remains unsupported. The existing Photon global
max_symbol_exposure retains its prior netted-account interpretation.
With Reduce enabled, this account cap now participates in the existing
shrink calculation in both the loop and compiled core, with the final signed
cap rechecked after sizing. Count caps still skip. Enabled Reduce requires
RealTest selection; sequential, turns and global selectors reject it explicitly.
Numeric `Reduce: <dollars>` accepts finite non-negative literals/resolved
parameters. False/0 disables Reduce. The floor applies only when a capacity cap
actually shrinks an entry, after existing lot/QtyRound rounding. Its dollar value
is shares × the same constraint price × point value; below-floor entries skip,
equality passes, and full-size entries bypass the floor. Python strategy and
engine overrides accept Boolean or numeric values; True is a $1 floor, as the
manual defines it. These floor semantics have native evidence
pending. The strategy-scope MaxSymExp shrink control is also pending: the
existing native strategy fixture enables Reduce but does not bind.
The pending inputs and native-service blocker are recorded in
`tests/fixtures/realtest_costs_caps/reduce_floor/README.md`.
MaxPerTurn accepts half-up fractional counts and zero means unlimited.
StatsGroup MaxPositions accepts half-up fractional counts. Positive finite
literal Allocation lowers to start basis scaled by resolved owner start
capital; harmless parentheses around supported bases are accepted.
The proven lowerable Allocation bases also accept explicit Compounded False; unsupported
general Allocation formulas remain named refusals (see the L5 reporting evidence below).

Live uses one pre-allocation validator at the adapter and direct allocator.
It refuses these simulation-only costs/caps before creating any order spec,
and refuses basis-sensitive allocation forms without identical broker sizing.
Absence of these features packs empty new books, fee/slip/dividend inputs,
and performs no new feature bookkeeping.

StatsGroup `MaxEntries` counts actual entries, not orders. Each group's
allowance is sampled at its first entry attempt after opening exits in the
member clock period; overlapping groups enforce their limits independently.
Scalar/parameter expressions and `S.Positions` are supported. Empty groups,
mixed-clock members, target sizing and pyramiding are rejected for this new
constraint. Use MaxPositions when a position capacity is intended instead.

Imported RTS commissions round per fill to native cents. E2EFIX also settles
post-slip PriceRound, held stop gaps at the open and producer FillPrice. Managed
ExitQty/ExitLimitQty/ExitStopQty survive config/constructor conversion, so a
10-share full exit can become two 5-share pieces under the authored rule.
Manifest Positions counts held symbols, not exit lots. Full resting-order native
CSV export remains refused. OPT delivery
and E2EFIX retain old → new controls.

## Runtime values, compounding and statistics

### Fill values, previous exits and Assert

The bounded L4 implementation adds successful-fill EntryTradeValue/ExitTradeValue,
T.ValueIn/T.ValueOut and numeric executed/latest-event T.Reason, previous exit
levels, Daily owner S.Invested/S.LongInv/S.ShortInv investment and signed S.Dividends snapshots and headless Assert Stop.
These share the existing runtime, compiled core, continuation and report paths;
F39/TR32 remain unchanged. The shared live preallocation validator refuses these
runtime additions for both flat and held books before ordinary or target orders.

Native evidence corrects two manual statements: previous exit levels start as
undefined rather than zero, and MarkToMarket True invested value excludes accrued
dividends. Native rejects T.Dividends, so only signed S.Dividends is admitted.
EntrySkip10 latest-event timing is distinct from executed TradeStat history;
zero-quantity and unfilled-limit controls retain the preceding event. Unsettled
CAPS skip timing refuses latest-event reads. Native producer-current Reason and
ValueIn/Out are zero; other current trade-field contexts, scoped previous levels,
target/pyramid and seeded producer lifecycle remain refused. MarkToMarket False
remains the existing broad account-equity refusal, despite saved investment
observations. Split/reentry investment alias native parity is not established.

Assert true/nonboolean/masked controls succeed; false/NaN controls parse but fail
to publish successful native output, supporting the headless Stop boundary.
Native interactive Continue/Stop UI was not exercised. The isolated Data assertion
control timed out and is retained as unsettled. Photon Data evaluation stops with
context; this is local behavior, not a native Data parity claim.

See [the DSL contract](DSL_REFERENCE.md#rts-fill-values-previous-exit-levels-and-assertions-lang45),
the LANG45 report, and the retained
synthetic receipts in `tests/fixtures/realtest_ws_lang/runtime45/`.

Daily investment snapshots use completed owner exposure, with splits/reentry native parity unproved. Dynamic entry Category is frozen for producer output, held positions and resting reservations; scoped/aggregate Category producers remain refused. Benchmark EntryTradeValue/ExitTradeValue are native-settled and remain isolated from account equity; integration controls retain the witnesses.

### Source-specific runtime statistics and holding time (2026-10-04)

The following meanings apply to imported RTS expressions in trading fields. They do not redefine
Photon-authored aliases. The bounded implementation and evidence are recorded in the
Batch D settlement.

| Imported statistic | Settled meaning and boundary |
|---|---|
| `S.Number` | Number of daily statistic periods since the test began, including on hourly data. Nonnegative literal offsets read prior daily periods and return NaN before that history exists; other statistic history is limited to the bare [1] forms below. |
| `S.StartEquity` | Initial strategy allocation; without `StartPercent`, the default allocation is the account. |
| `S.Exposure` | Live absolute market value divided by current `S.Alloc`; a missing formula-bar close uses the same executed-entry-price fallback as AccountEquity. Existing held-price validation remains enforced. |
| `S.WinAmt`, `S.LossAmt`, `S.Entries`, `S.Exits`, `S.Wins`, `S.Losses`, `S.WinPct`, `S.LossPct`, `S.WinPctAlloc`, `S.LossPctAlloc` | Daily statistic-period values. Closed exit pieces count individually, including partial and flat pieces. Win/loss classification uses net P&L; loss returns use positive magnitudes. `S.WinPct` sums positive fractional trade returns, so it is not a win rate. Entry-related fields use the prior completed period; daily exit fields use the live period. |
| `S.NetPct`, `S.TWEQ`, `S.DDPct`, `S.DDDlr`, `S.DDBars`, `S.MaxDDPct`, `S.MaxDDDlr`, `S.MaxDDBars` | Imported statistic-period reads are bounded: raw trading-field `S.NetPct` currently reads zero, and TWEQ/drawdown reads use the prior completed period. These observations do not establish numerical parity for every account carry, default-allocation, or compounding shape. |

Isolated-strategy returns exclude the strategy's allocated external cash-flow share;
trading costs still count. Empty scopes seed zero trade-period values. Calendar runtime
reads require calendar dates, and StatsGroup caps refuse source statistic/calendar
reads without a strategy-field context. Scoped previous exit reads and ordinary Combined
Benchmark exclusions follow the same runtime contract; see
repair evidence.

On intraday trading data, statistic-period fields are refused except `S.Number`, `S.StartEquity`,
`S.Exposure`, native4-settled causal `S.WinAmt`, FUT2's held `S.FuturesMargin`
and Daily authored `S.RollCosts`.
Other mixed-clock trading timing remains
unsupported. The follow-up executable controls confirm Quantity and ExitQty for WinAmt,
WinPct, Exits and Exposure on daily data: zero prior-period quantities produce one share;
partial ExitQty produces one share (1.12 with .12 live Exposure). Source-statistic exit
quantities use the existing AST evaluator on both engines. `S.FreeCash` remains an explicit
source error: its ordinary scoped formula timing is not mapped. FUT2's internal
futures cash-floor/interest view does not admit that public statistic.

Minimal TestScan controls with ordinary date output produce no scan for `S.Equity`,
`S.FreeCash`, `S.Alloc` and `S.StartEquity`, in own, Extern and Combined forms. Imported RTS
warns about those TestScan dependencies, including through Data/Library definitions; a backtest
does not execute TestScan output metadata. Native
parse/test return codes are zero and error logs empty; this is a missing native scan export,
not a claimed parse error. Noncompounded/default TWEQ scans also produce no export; explicit
compounded strategy TWEQ scans succeed and remain accepted.

Multi-member StatsGroup WinAmt and Exits are supported as additive closed-piece values.
Multi-member runtime TWEQ/drawdown history remains a clear refusal. Daily report groups
combine member profit before accumulating DD; they do not sum member drawdowns.
WS_LANG L5 carries native `S.Compounded` independently for each strategy and ORs it for
StatsGroup/Combined, excluding Benchmarks from Combined. Inference follows native Library,
template and syntactic quantity/allocation dependencies, retaining the native `Item` boundary.
Explicit flags override inference without rewriting Quantity.

Daily default/False TWEQ is dollar-valued; True TWEQ is a time-weighted return factor,
including `Allocation: S.StartEquity`. Start-allocation DD now supports the proven True/False
distinction. Flag and allocation-driven DD remain separate: `combined_explicit_false_v4`
and `default_false_rebound_v4` both report flag zero, but final DD is .004950 versus .005000.
The importer retains that dependency even when explicit Combined equity collapses to the
default allocation representation. Lowerable explicit Allocation bases accept False;
arbitrary Allocation formulas remain refused.

Daily metric metadata applies calendar CAR for true flags and AAR for false flags, from
first filled entry to test end, using the native default six-decimal years intermediate.
Native `fixed_default_v2` reports -9.13% AAR and .011 DD; `fixed_true_v2` reports -8.73% CAR
and .010891 DD. Owner FeesList affects profit/TWEQ; external flows do not. Native
`fees_true` reports TWEQ 1.099 but dollar DD 1110 rather than net-equity DD 110, so
fee-affected `S.DDDlr`/`S.MaxDDDlr` remains explicitly refused. Intraday native compounding
metrics remain unsettled: Photon metric definitions continue with a `realtest_reporting_status`
note, and Daily runtime-history restrictions remain enforced. Results without RTS metadata
retain their previous Photon metric definitions.

The completed `d4_positive_history_*` cases settle bare `[1]` WinAmt/WinPct/Exits/Entries/
NetPct/TWEQ. These read existing prior-period records, counts and
completed statistic slots on both engines, including inside Extern/Combined. Positive native
entry reads are 200, .2, 1, 1, .02 and 1.02. The Entries statistic is supported; its native
ThisClose same-bar reentry recipe retains the existing execution limitation. DDPct[1]
remains refused because this support does not add drawdown history arrays.
Other/deeper and wrapped-expression history remains a clear error; no history arrays are added.
Saved TWEQ observations have six-decimal precision: native 1.018964 versus Photon
1.018963556988. Photon preserves its float64 accumulator; tests compare these observations
at absolute tolerance .5e-6. Whether native rounds storage, runtime reads or output is
unsettled. Precision-sensitive thresholds and amplified sizing are not validated by these cases.
`d4_mixed_field_quantity_winamt` settles causal intraday WinAmt: a prior 11:00 close earns
150 and the 12:00 Quantity is 151. WinAmt accumulates already closed pieces in the current
completion-date statistic period; a later close cannot affect an earlier read. Other
intraday period statistics remain refused, including sparse declared-hourly data. All 14
native4 cases are settled for this bounded round; no further native cases are planned.

RealTest 2.0.99.22 rejects `DaysHeld` and `S.NumPos` at parse time. Imported RTS refuses both
names clearly in formula and output contexts; this does not change Photon-authored expressions.
For calendar holding labels, `Days(EntryDate, BarDate)` counts signed calendar days, including
weekends and holidays. Intraday Start/End values labeled at midnight retain their calendar date,
and a partial exit retains the original entry date. Dynamic target mode has no settled target-lot
identifier for this recipe, and independent same-symbol pyramid lots remain refused by the
existing `MaxSameSym` boundary.

Daily BarDate itself now imports in Data, Library and strategy expressions;
Weekly/Monthly BarDate remains refused. The original Daily calendar controls
used transplanted engine predicates. Their NextClose same-bar output observation
does not settle EntryDate in a before-fill ExitRule predicate, so the imported
`Days(EntryDate, BarDate)` holding-time recipe remains refused. General Daily
BarDate support does not remove that separate recipe boundary.

<a id="named-benchmark-definitions-batch-e-2026-10-04"></a>

### Named Benchmark definitions

`Benchmark: name` contains strategy elements and resolves `Using: template` through
exactly the same converter as `Strategy`. It creates one independent analytic
strategy named `name`, with the full `AccountSize` as its starting basis. Native
`e_bench_alone/beside`, `e_isolation_*`, and Daily/Weekly `e_rules_*` exports confirm
that its trades/equity are separate and leave ordinary trades, Combined equity,
cash-constrained fills and Combined position capacity unchanged. It uses the
existing `is_tracker` accounting mask and `allocation: 1`, without generating a
Tracker twin. `Compounded: False` uses the existing fixed-start allocation path on
both loop and core. Strategy results retain its name, trades, equity curve and
`is_tracker: true`; the portfolio and RTS test-list aggregate exclude it.

Current `Extern(@name, S.Equity)` and `Extern(@name, S.Positions)` work through
existing runtime scopes. The six `e2_extern_*` every-date quantity probes settle
`[1]` placement: inner and outer lags omit the first Consumer fill, then return
exactly the current statistic on all remaining 24 dates. That native convention
is not ordinary prior-close history; the existing scoped runtime cannot execute
it. Imported Benchmark Extern offsets remain explicit errors, including
Library/Data formulas, with this evidence rather than a pending-timing reason.

`e2_cost_baseline/bench` confirms Commission=2 per side: Benchmark profit 1196,
final equity 2196; Combined final 981 with or without Benchmark. Existing cost
accounting runs this on both engines. `e2_allocation_baseline/bench` confirms
ordinary StartPercent 25/75 sleeves remain unchanged; Benchmark still starts at
AccountSize 1000 and Percent Quantity 50 buys 50 shares at 10, ending at 1750.
Ordinary supported StartPercent/Allocation forms are therefore accepted beside
Benchmark. Explicit Allocation/StartPercent authored on Benchmark itself remains
unverified and refused. `e2_benchmark_cap_bench` rejects an 800-dollar Benchmark
order under its own MaxInvested=50 while ordinary trades and Combined results
match the removal control. Static Benchmark MaxInvested uses the existing
one-member strategy cap group on both engines; other own cap forms remain refused
because this native probe did not exercise them.

`e2_combined_bench` proves a Benchmark caller's Combined(S.Positions) excludes
Benchmark positions: later one-share attempts occur while its first position is
still held and ordinary strategies are flat. Benchmark-authored Combined reads
(including Library/Data dependencies) remain errors: the existing Tracker caller
includes analytic rows, and selected-state Combined in Quantity is unsupported.
Tracker semantics are preserved; no alternate scope or interpreter is added.

TestScan outputs remain preserved/ignored metadata rather than a Photon execution
channel. `e2_scan_equity` fails to export scan.csv while its positions-only twin
`e2_scan_positions` succeeds with 100 rows; the S.Equity failure is specific to
native TestScan and does not invalidate successful strategy-field reads.
`e4_intraday_fixed_quantity` settles bounded intraday isolation: its active
100-share BEN Benchmark retains native3 fills/equity 2000/3000, while fixed-1
Consumer trades, stats and account summary exactly match the native3 removal
baseline. It does not exercise additional cash/cap constraints.
`e4_intraday_timing_control/future` settle native look-ahead at the Jan 7
Consumer NextOpen fill: the 11:00 order buys 3 shares, implying Benchmark equity
3000 from BEN's entry-bar close30. Known signal close20 gives 2 shares; entry
open25 gives 2.5, with `QtyRound: 0` preserving fractions. Under `BarTimes: Start`,
the CSV 11:00 bar completes at12:00; raw scan labels shift CSV09:00 to10:00,
while the 11:00 trade price55 matches OBS's CSV11:00 open. The quantity therefore
uses a close unavailable at the fill. Changing only the subsequent BEN bar's
OHLC40 to90 leaves quantities1/3 and Consumer/account results identical, while
Benchmark final equity changes4000 to9000. This excludes that subsequent bar
as the sizing source; it does not make entry-close leakage causal. Jan6's
quantity1 does not establish an always-entry-close algorithm.
All three cases succeed on RealTest2.0.99.22/service0.5.1 with allow_partial_data.
Photon keeps the explicit **intraday Benchmark import error**, documenting
this native look-ahead rather than copying it. There is no intraday local
execution/parity claim and no further native round. Other unsettled forms
retain clear errors.

Unsupported strategy elements remain converter errors. Benchmark Tracker,
explicit StartPercent/Allocation and MinFreeCash remain refused. EntryTradeValue/ExitTradeValue now have isolated native 17/29 controls; these are not general Benchmark runtime support. Daily and
intraday BarDate, and base-path `Symbol = $SYM`, are supported in ordinary
executable expressions; account-setting constraints still apply. The original Benchmark
fixtures used numeric date/symbol columns and establish the bounded Benchmark
behavior, not whole-script import or numerical parity. See
batch E findings
and the importer/E2 evidence linked in the language/data sections.

Benchmark defaults and Compounded settings do not derive the account cash floor or
borrowing policy; the AccountType does (see the account-setting settlement).

### Exposure statistics (AvgExp / MaxExp)

PhotonTest emits bar-aligned exposure from the closing position book, including
positions still open at the test boundary. Each strategy's long and short
notional is `abs(shares) * valuation_close * point_value`; gross is their sum,
net their difference. Strategy fractions use the net reporting equity curve;
portfolio fractions use account equity and exclude tracker positions. The mean
and maximum are reported as percentages. Flat bars (including an exit at the
close or end-of-test liquidation) contribute zero. Intraday headline metrics
retain the existing completed-session sampling policy.

This matches RealTest's **overnight/closing-book** exposure convention, rather
than `S.Usage` (positions held at any time during a period). Native same-day
protective-exit receipts have `AvgExp = MaxExp = 0` despite a filled trade:
`docs/research/native-api-05/probes/day-exit-day/results/summary.json`.
RealTest documents `S.Exposure` as open-position value divided by **allocation**,
with marking affected by `MarkToMarket` and `QtyPrice`. PhotonTest's statistic
uses current closing prices and reported equity; it does **not** claim native
parity for alternative allocation, QtyPrice, or MarkToMarket settings, or exact
final-date open-position treatment without a focused native oracle.

Primary definitions: [S.Exposure](https://mhptrading.com/docs/topics/idh-topic2740.htm),
[S.Usage](https://mhptrading.com/docs/topics/idh-topic11710.htm),
[S.Alloc](https://mhptrading.com/docs/topics/idh-topic2630.htm),
[MarkToMarket](https://mhptrading.com/docs/topics/idh-topic10993.htm), and
[QtyPrice](https://mhptrading.com/docs/topics/idh-topic11237.htm).

Older saved results without a position-book exposure series retain their
trade-based approximation. New PhotonDesk runs persist the engine series;
period averages use only the selected holding bars, excluding the preceding
bar used to supply opening capital for returns.

### Shared-account result attribution

Account equity and net trade PnL include direct costs. `equity_curve_alloc_net`
is the reporting curve used by managed charts, strategy metrics and reconciliation;
existing runtime/`equity_curve_alloc` bases retain their sizing semantics. Position-owner
funding, dividends, roll and financing carry are attributed to net strategy reporting.
The equity statistics read inside formulas (`S.TWEQ`, `S.NetPct`, drawdowns, own and
StatsGroup) advance on that net reporting curve too, carry included, on every core
(543 X1, native `combined_dividends_statistics`), and so does own-basis sizing (`S.Equity`
in a formula, own-basis `S.Alloc`; 543 D1). An owner CashList amount is left out of their profit.
External cash flows retain their capital-flow classification. Older results use the
existing field fallback. Combined excludes analytic Benchmark duplication.

## Futures economics and explicit roll evidence

<a id="futures-slice-1-2026-10-11"></a>
<a id="futures-slice-2-2026-10-11"></a>

SymInfo Type Fut (case-insensitive prefix), PointValue, PriceMult, TickSize and
InfoMargin have supplied-file native mappings. Mixed symbols use aligned point
values (stocks 1); homogeneous books retain scalar economics. PriceMult divides
OHLC once during CSV admission; nonunit Parquet conversion refuses. TickSize is
the omitted PriceRound default; explicit zero disables it. Numeric economics
use compact one-row bindings and retain field-wise merge/default rules above.
The PhotonData loader accepts ROOT.N.0 only in market='futures', requests the root
once and preserves genuine contract metadata; no roll/expiry identity is invented.

CSI remains refused without a real UA futuresinfo.txt and corresponding price
export. Python scalar maintenance and roll policies still apply.

The native controls in
`tests/fixtures/realtest_futures_economics/native_071_slice2/` settle mixed
PointValue, entry collateral, literal/parameter cash floors and positive cash
interest. The implementation shares Photon V3 loop/core, allocation and
continuation paths. Imported futures economics and authored FuturesMargin or
RollCost refuse live at the shared pre-allocation boundary, for flat and held
books.

FuturesMargin is a strategy formula in dollars per contract, defaulting to
InfoMargin for imported Type Fut symbols. It evaluates at the completed setup
bar and stays frozen while held; partial exits release the corresponding
quantity. Finite signed values are native-valid. Zero margin uses the existing
principal-funded stock cash rule. Collateral is a cash requirement, not another
P&L debit. `S.FuturesMargin` sums the held signed requirements; Combined excludes
Benchmarks. Existing Python scalar maintenance is unchanged.
Orders-boundary seeds carry the frozen signed unit in the existing optional
`futures_margin_unit` field. New adoption of an authored data/runtime-dependent
formula requires this capture; static literal/default/fixed-side formulas can be
reconstructed. An identical existing holding preserves its known unit when the
seed omits the field. Captured nonzero units require an active collateral basis
for that owner and symbol. Historical FuturesMargin offsets accept only finite
nonnegative integer literals or resolved parameters, including Library aliases;
fractional and arbitrary expression offsets refuse rather than truncate.

Noncompounded native free cash uses starting account capital less stock
commitments and held/reserved collateral. A compounded owner uses actual
account cash with held futures entry principal restored, less collateral; it
includes the whole physical account's realized P&L, fees and interest. Combined
compounding ORs real owner flags; Benchmarks remain isolated. CashIntPct accrues
on prior-close free cash at the first bar of a new calendar date, over 365.25,
with no first-date accrual. This futures cash view does not admit public
`S.FreeCash`, general cash-account settlement or unrelated interest forms.

Futures MinFreeCash reserves collateral jointly across candidates and debits
candidate commission at admission, then credits commission in the accepted
setup reservation, retaining the existing CAPS book sign. The asymmetric native
q16 ES/MES control admits both at floor 4999 with fees 2000/1000, while no fees
skip MES. Its later noncompounded held free cash is 4000; the setup floor is not
a hard post-fill minimum. Native Reduce uses notional headroom rather than margin
headroom: the frozen q35 control shrinks to 19. Its pathological enlargement
or residual floor breach is refused clearly rather than copied. General
MinFreeCash formulas and target/pyramid cash-floor variants remain refused.
Target owners with authored FuturesMargin, or a target book containing nonzero
imported default margin, also refuse because their execution path does not
apply ordinary entry collateral. Ordinary pyramid adds retain weighted
entry-frozen units. An add that mixes zero principal-fallback units with nonzero
collateral units, or cancels signed weighted units exactly to zero, refuses;
those native-unsettled forms cannot be represented by the existing aggregate
position without losing cash classification. Mixed PointValue target arithmetic
itself remains supported.
Authored FuturesMargin (including explicit zero) or nonzero imported collateral
requires ordinary `realtest` selection. Other selectors retain their existing
principal rules and refuse that new collateral feature; zero imported margin
and generic Python scalar maintenance retain their previous admission.

Authored RollCost returns total dollars for the held position at a validated
`observed_complete` transition; it is not multiplied by quantity, PointValue or
side again. The formula reads the preceding completed strategy row, while
Shares is the quantity held at the boundary. A same-boundary new entry pays no
earlier roll. Missing evidence and overlapping supplied money costs refuse.
Event labels and provenance must remain valid through public cache, symbol
and date remaps.
Completed formula statistics exclude later exits even on the same date.

Existing Photon roll posting determines recognition: cash and net reporting
charge once at the event, accrued costs allocate to partial/full closed pieces,
and authored costs reduce closed-trade pnl. `T.RollCosts` is positive cost
(negative for a rebate); `S.RollCosts` totals closed pieces in the daily period.
On intraday execution grids it accumulates already closed pieces in that date,
including when no piece closed on the immediately preceding bar.
Legacy signed `roll_cost` and supplied directional/absolute policies retain
their meanings. Native RollCosts fields describe authored costs only and are
zero on legacy-only records; they do not reinterpret directional gap P&L.
Shared-owner runtime equity retains its existing gross basis;
the separate net reporting curve includes the roll carry. Native CSV Extra or
expiry changes did not trigger native rolls, and no genuine CSI/Norgate pair
was available. Thus this explicit-evidence research path implements the
documented dollar economics with existing Photon recognition, not native
provider-import or cash-timing parity.

## Explicit Test, Scan, Optimize, Orders and CSV outputs

These workflows are CLI/Python-only: `photontest -test`, `-scan`, `-optimize`, `-orders`, or
`photontest.realtest_execution.run_rts(path, mode=..., output_dir=...)`.
Their tests use the existing research execution path. Import/load or a managed
backtest alone does not dispatch authored Scan/Optimize or write native-style
exports. PhotonDesk/Agent/MCP can run supported imported test strategies through
load → config round trip → managed adapter → execution; no new workflow UI or
authored Scan/Optimize dispatcher is claimed there.

The public source snapshot omits the default ExchangeMap and the two RealTest basket templates.
For RTS Orders, supply your own `ExchangeMap` CSV. For `OrdersMode: Template`, also supply your
own `OrdersTemplate` CSV.

| Workflow | Supported subset | Refused/unsettled boundary |
|---|---|---|
| Scan | Strategy-free regular scan; Filter, ordered numeric/hidden columns, visible Sort, SaveScanAs and ScanNoDefCols/NoHeader/NoWindow. NoWindow requires a destination and bypasses sorting. | Regular native Scan comparison unavailable; TestScan execution, multi-row/FilterNum, title/format attributes and conflicting precedence refuse. |
| Optimize | Numeric Parameters choices and `{x}` selectors; candidate re-lowering; grid/random/default/sequential proposals; supported Results scoring; full trial history, visible retention, skip/strategy/symbol/date expansion; Days Start/End/sliding intervals and original-trial Multi Save. | Continuous RTS WalkForward and calendar windows refuse under amendment 6; the refusals name `photontest.research.rts_walk_forward.walk_forward_script`, a Python walk-forward in one continuous run that carries positions (not native window or scoring parity). Independent Python WFO is unchanged. Native random-stream identity and Multi Save filename/sort parity are unproved. |
| Orders | Daily RTS Test run plus one synthetic next bar (`engine.orders_mode`), with same-day children of resting stop/limit entries priced at the entry's order price (`price_entry_children`, RTS Orders only). OrderSettings and OrdersInclude apply; the next order date comes from HolidayList (file, `us_auto`/`us_auto_log` with NYSE regular holidays and early closes, exceptional closures excluded) before the synthetic bar is built, else the next weekday. Text list always; `OrdersMode: Template` adds a CSV basket from a two-row template (header copied, lower-case tokens `date act sym rtsym strat side exit type tif gtd gat qty qty0 dlr frac lmt stp id parent oca exch curr sectype primary allhours note extra1-9 maxent`, other values literal). Mapping (15.2, ExchangeMap row by SymInfo exchange or Match1/Match2, with a `*` fallback row when present): NextOpen market `MKT DAY`, NextOpen limit `LMT OPG` (or `GTD LastOpenTime` without HasOpg), NextOpen stop/stop-limit `GTD LastOpenTime`; intraday `LMT`/`STP`/`STP LMT DAY`; NextClose market `MOC` (or MKT GAT NearCloseTime), limit `LOC` (or LMT GAT), stop `STP` GAT NearCloseTime; day-trade (EntryLimit, ExitRule 1, ThisClose) parent `LMT GTD LastMocTime` plus child `MOC`; early-close days use the Early* times. Ids: each held position, then each of its market exits, in strategy order, then entries; 2+ resting exits share the position's id as `oca`; children carry `parent` (and `oca` when 2+). Text list per strategy (exits, then entries, `(no exit orders)` / `(no setups)`, MaxEntries caveat, OrdersComment line, OrderNote after entry lines), sized as `%g` % of AccountSize; prices trimmed up to 4 decimals, else 8 fixed decimals. `OrdersFile`, else `<script>_<yyyymmdd>_orders.txt/.csv` under the output folder (CLI default `Output/Orders` beside the script). | Byte-identical `.txt`/`.csv` with native on 47 controls in `orders/` (see each folder's README). Refused before any write: ThisClose exits, undetermined strategies, symbols without a last bar, children whose levels read position state or close part of a position, children of stop-limit or NextOpen entries, other OrdersModes (Rebalance, OrderClerk), OrderClerkFolder, OrdersLiveData, OrdersNetLiq, OrdersFreeCash, strategy-level OrdersFile/OrdersTemplate, futures, non-USD or suffix/market map rows, SymChangeList, formula OrderNote/OrderExtra/OrdersComment and values with commas (native writes no file), the `nocomma` token (native writes no file), market-as-limit prices beyond 4 decimals (native formatting inconsistent), OrdersFile path macros, an OrdersFile that would overwrite the script, data or template, and unsupported template tokens. |
| Test exports | Requested Daily native Full trades (21 columns), positions (9), default stats/test-list, bounded Results/Graphs arithmetic/history; terminal holdings captured before optional liquidation without changing raw engine state. | Resting-entry/exit Full exports and intraday SavePositionsAs refuse; intraday test reports have one row per session and clock-time trade rows. Charts/native binary artifacts/custom Trades formulas and unsupported histories/formatting refuse. |

Daily reports separate owner, StatsGroup and account Combined. Groups aggregate
profit before drawdown and retain unallocated cash; tracker rows stay analytic and
never double account equity/physical positions. Results evaluates the terminal
statistic date, Graphs each date. Supported previous aliases, constant nonnegative
lookbacks and bounded numeric functions retain native six-decimal intermediates.
Partial-exit statistic histories and unsupported allocation-dependent exports remain
refused. Cheap equity/count formulas and settled fixed-start Allocation exports remain usable.

Writes happen only on explicit execution, for requested artifacts. Local relative
paths resolve against source/output root; Windows/UNC/native substitutions require
an explicit file binding. Write errors report artifacts already created. RTD/RTR,
TradeList playback is a separate replay/accounting workflow and stays refused;
existing import-trades analysis and Photon scheduled orders do not emulate it.
Orders mode writes only its order files, never Save*As exports.

Direct optimization tests compare the results with RealTest and
cover all 40 trial summaries. Managed authored scan/optimization remain named
scope skips, not passing native comparisons.

## Core, compact storage and offset sleeves

`bar_core="auto"` is the default: eligible runs use the compiled bar loop;
`"off"` selects the Python loop. Both share preparation and result contracts.
Eligible resumed StepSession advances now restore their snapshot and continue on
the core, including the main, re-entry and expiry-release phases. Diagnostics,
traces, hooks and unsupported expression/program shapes retain the loop path;
target-program continuation also remains on the loop. Eligibility does not
expand the RTS support boundary. Runtime EntryScore and dynamic exits containing
imported `rt_ma`, for example, retain their documented fallback.

`photontest warmup` runs small built-in portfolios through the public backtest
path and checks compiled execution and cache reuse. Run it after install or
upgrade as the intended user, with the intended `NUMBA_CACHE_DIR`; `--check`
runs the same cases and fails if compilation occurs; a cold-cache check can
populate cache files before failing. See the [warm-up guide](../guides/QUICK_START.md#python-engine-warmup).
A helper-module change invalidates stale kernel code
in an explicit Numba cache as well as the package cache.

Setup uses threads. `parallel_indicators=True`, `max_workers=None` and
`setup_memory_fraction=0.5` are the defaults. Workers default to up to four
physical cores, or one inside pooled optimizer/batch workers; an explicit
positive worker count overrides the cap. The memory fraction limits concurrent
estimated output/temporary memory; an oversized task runs alone. These controls
preserve results and run identity. Process setup and `parallel_backend` are
removed. See [setup options](ENGINE_OPTIONS_QUICK_REF.md#setup-on-many-cores).

`photontest.engine.session.StepSession(run).advance(end)` keeps in-memory
snapshots and checks program/input changes before reusing a simulation prefix.
Loading, preparation and results follow the full-run path; `verify(end)` compares
against a fresh full run. Sessions are not persisted to disk. See the
[StepSession guide](../guides/STEP_SESSIONS.md).

Live-cycle `seed`, `fill_corrections`, `account_value` and `stale_symbols` inputs
act on their own bars in the loop; the core can run an eligible prefix before
the first input bar. Replaying that short tail on the loop is deliberate.
Orders output carries `order_key` for fill feedback and uses the same simulation
state. It emits Photon plans, not broker submissions; RTS `-orders` renders them as
RealTest order files (above).

WS_MEM keeps requested scalar/per-symbol inputs compact, omits absent economics
books and releases preparation owners when possible. Exact controls preserve
853 → 853 trades; measured allocation reductions do not prove repeatable whole-run
RSS or causal speed savings. MEM evidence
qualifies every measurement. No persistent state or service is added.

Python `photontest.sleeves.run_sleeves` runs independent offset books and combines additive dollar
PnL after subtracting each initial capital. Supplied weights/capital, time grids,
positions and funding retain the explicit checks in WS_SLEEVES.
Part A1–A2 is implemented; the A3 experiment remains pending. This research
combination is not shared-account broker coordination.

`photontest.offset_set.run_offset_set` is the general offset-set runner (the `Offsets:` semantics, also
behind the RTS `Offsets:` section, see [RTS_LANGUAGE.md](../RTS_LANGUAGE.md#offsets-photontest)): any fine UTC
bars, daily or hourly offsets, per-offset parameters and weights, a Compare run, and the real-clock combiner
(`run_sleeves` keeps its own daily combiner). The smallest run:

```python
import numpy as np
import pandas as pd
import photontest as pt
from photontest.offset_set import OffsetSpec, run_offset_set

# 5-minute UTC bars stamped at their open (Binance Vision): (date, symbol) index, O/H/L/C/V.
stamps = pd.date_range("2024-01-01", periods=288 * 6, freq="5min", tz="UTC")
price = 100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.002, len(stamps))))
fine = pd.DataFrame({"O": price, "H": price * 1.001, "L": price * 0.999, "C": price, "V": 1000.0},
                    index=pd.MultiIndex.from_arrays([stamps, ["AAA"] * len(stamps)], names=["date", "symbol"]))
config = {"strategies": [pt.AdvancedStrategy(name="trend", side="long", entry_setup="C > MA(C, Len)",
                                             exit_rule="bars_held >= 3", qty_type="percent", quantity=0.5)],
          "initial_capital": 100_000, "parameters": {"Len": 24}, "engine_options": {"core": "rust_only"}}
# m50 with Len 12 at 40% and m20 as written at 60%, hourly bars, plus the m00 Compare run
result = run_offset_set(config, [OffsetSpec(-50, 0.4, {"Len": 12}), OffsetSpec(-20, 0.6)], fine,
                        bar="1h", label="start")
print(result["metrics"]["sharpe"], result["offset_set"]["vs_compare"]["sharpe"])
```

## RealTest comparison and causal timing

### F2 native-comparison boundary (2026-10-06)

Corrections to Commission, MA and decimal price steps reduced differences in
the RealTest comparison. Numerical differences remain. In that comparison, some midnight
Daily trades use a same-day 22:00 source open, and untouched Daily orders free
morning capacity based on later prices. Without a native event trace, late fill
labeling versus a future-data read is unresolved; Photon uses the available open
and retains reservations until expiry. It does not copy noncausal exports or
attribute every mismatch to them. Intraday own/account and Benchmark equity reads,
NextClose future-state rules and Hourly first-final-date liquidation retain their
named differences and refusals above. To check a specific script and dataset, see the
[RealTest comparison guide](../guides/COMPARE_WITH_NATIVE_REALTEST.md).

### Confirmed native beta timing exception

Native acceptance of a later open, close or terminal-history decision never
promotes it under the causal contract. The recorded exception is deliberately
retained, rather than reproduced, on every public execution path.

## What This Overview Does Not Claim

Supported research does not certify every script, provider, desktop artifact,
statistic history, broker capability, publication or deployment. New economic
and runtime fields fail before live order creation at both adapter and allocator;
flat and held books share that validation. The dedicated-account scheduled-live
contract and protective capability matrix remain the only live authorities.
Final whole-product suite, combined speed/memory gates, independent whole-diff
review, named evidence gaps and owner acceptance belong to the integrator.

## Manual chapters 1–6: end-to-end crosswalk (2026-10-11)

| Guide chapter | Applicability to this engine acceptance pack |
|---|---|
| 1. Welcome | Product introduction; no executable engine rule. |
| 2. Computer Requirements | Native Windows installation requirements; not PhotonTest engine semantics. |
| 3. File Types | RTS source and CSV exports apply; proprietary RTD/RTR readers and native desktop artifacts are outside this pack. |
| 4. File Paths | Local relative inputs/includes and explicitly bound private inputs apply; native default folders and drive letters are not emulated. |
| 5. Backups | Native application backup procedure; not a backtest-engine contract. |
| 6. Examples and Tutorials | Synthetic inputs cover all four whole-script tutorials. RealTest UI, dialog and chart operations are outside this comparison. |

The comparison covers prices, commissions, dividends and statistic precision.
Direct comparisons check native trades and statistics; managed comparisons
check exact direct execution, account/owner equity and closing holdings while
retaining PhotonTest metric definitions. Direct optimization checks all 40
authored trial summaries; managed authored scan/optimization remain named skips.
The strategy-free scan retains its native service refusal and an independent
local calculation. Full resting-order export remains omitted only from the
combined metadata case.

The FUT2 merge removes the
futures-margin pending marker. Its margin-only native control preserves every
prior trade/statistic/summary cell. The original CSV RollCost request remains
a hash-bound explicit refusal control because observed roll events are absent.
Prepared-event roll support retains its own FUT2 controls; provider-native roll
recognition remains unsettled. These bounded checks do not establish whole
manual-chapter parity.
